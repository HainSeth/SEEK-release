#!/usr/bin/env python3
"""Run all SEEK future-generation tasks with one persistent vLLM engine."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.inference.vllm_future_engine import VLLMFutureEngine


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--block-tokens", type=int, default=256)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--restart", action="store_true")
    return p


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _task_label(task_manifest: dict[str, Any]) -> str:
    """Use panel names for v1.1 telemetry while preserving legacy task labels."""

    return str(task_manifest.get("panel") or task_manifest["task"])


def _complete_lane_result(manifest: dict[str, Any]) -> dict[str, Any] | None:
    lane_path = Path(manifest["lane_result"])
    if not lane_path.exists():
        return None
    result = _read(lane_path)
    for task in result.get("tasks", []) or []:
        for shard in task.get("shards", []) or []:
            if not Path(shard["raw_rollouts"]).exists() or not Path(shard["result"]).exists():
                return None
    return result


def main() -> None:
    args = _parser().parse_args()
    if int(args.block_tokens) < 1:
        raise ValueError("--block-tokens must be positive")
    if int(args.max_num_seqs) < 1:
        raise ValueError("--max-num-seqs must be positive")
    if not 0.0 < float(args.gpu_memory_utilization) <= 1.0:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")

    manifest_path = args.manifest.resolve()
    manifest = _read(manifest_path)
    if args.restart:
        for task in manifest["tasks"]:
            task_result = Path(task["task_result"])
            if task_result.exists():
                task_result.unlink()
            for shard in task["workload"]["shards"]:
                for key in ("raw_rollouts", "result"):
                    path = Path(shard[key])
                    if path.exists():
                        path.unlink()
        lane_path = Path(manifest["lane_result"])
        if lane_path.exists():
            lane_path.unlink()

    existing = _complete_lane_result(manifest)
    if existing is not None and not args.restart:
        print("=== VLLM FUTURE LANE (preserved) ===")
        print(f"Result: {manifest['lane_result']}")
        return

    print("=== PERSISTENT VLLM FUTURE LANE ===", flush=True)
    print(f"Manifest:                 {manifest_path}", flush=True)
    print(
        f"Tasks:                    {[_task_label(dict(row)) for row in manifest['tasks']]}",
        flush=True,
    )
    print(f"Block tokens:             {int(args.block_tokens):,}", flush=True)
    print(f"max_num_seqs:             {int(args.max_num_seqs):,}", flush=True)
    print(f"GPU memory utilization:   {float(args.gpu_memory_utilization):.2f}", flush=True)
    print(f"Prefix caching:           {not bool(args.no_prefix_caching)}", flush=True)
    print("CUDA frontend query:      deferred until after LLM construction", flush=True)

    engine_measurement = PhaseMeasurement(
        name="vllm_engine_load",
        scope="subphase",
        category="model_load",
        backend="vllm",
    )
    with measure_phase(engine_measurement):
        engine = VLLMFutureEngine(
            model=dict(manifest["model"]),
            base_seed=int(manifest["base_seed"]),
            gpu_memory_utilization=float(args.gpu_memory_utilization),
            max_num_seqs=int(args.max_num_seqs),
            prefix_caching=not bool(args.no_prefix_caching),
        )
    print(f"Engine/model load:        {engine.engine_load_seconds:.3f}s", flush=True)
    print(f"vLLM:                     {engine.vllm_version}", flush=True)
    print(f"PyTorch:                  {engine.torch_version}", flush=True)
    print(f"GPU:                      {engine.gpu_name}", flush=True)

    task_results: list[dict[str, Any]] = []
    for task_manifest in manifest["tasks"]:
        task = str(task_manifest["task"])
        label = _task_label(dict(task_manifest))
        task_result_path = Path(task_manifest["task_result"])
        print(f"\n=== FUTURE TASK: {label} ===", flush=True)

        task_measurement = PhaseMeasurement(
            name=f"future_{label}_generation",
            scope="subphase",
            category="model_forward",
            backend="vllm-blockwise-prefix-cache-v1",
        )
        with measure_phase(task_measurement):
            shard_rows: list[dict[str, Any]] = []
            generation_seconds = 0.0
            llm_seconds = 0.0
            semantic_seconds = 0.0
            scheduling_seconds = 0.0
            kept_tokens = 0
            delivered_tokens = 0
            stop_counts: Counter[str] = Counter()
            reused_shards = 0

            for shard in task_manifest["workload"]["shards"]:
                shard_index = int(shard["shard_index"])
                raw_path = Path(shard["raw_rollouts"])
                result_path = Path(shard["result"])
                if result_path.exists() and raw_path.exists() and not args.restart:
                    result = _read(result_path)
                    reused_shards += 1
                    print(
                        f"{label} shard={shard_index:05d} preserved "
                        f"requests={int(shard['request_count']):,}",
                        flush=True,
                    )
                else:
                    shard_manifest = {
                        **dict(task_manifest),
                        "workload": {
                            "path": str(Path(shard["path"]).resolve()),
                            "request_count": int(shard["request_count"]),
                        },
                    }
                    result = engine.generate_task(
                        task_manifest=shard_manifest,
                        output_path=raw_path,
                        result_path=result_path,
                        block_tokens=int(args.block_tokens),
                        progress=True,
                    )

                shard_row = {
                    "shard_index": shard_index,
                    "request_count": int(shard["request_count"]),
                    "raw_rollouts": str(raw_path.resolve()),
                    "result": str(result_path.resolve()),
                    "generation_seconds": float(result.get("generation_seconds") or 0.0),
                    "kept_tokens": int(result.get("kept_tokens") or 0),
                    "engine_delivered_tokens": int(
                        result.get("engine_delivered_tokens") or 0
                    ),
                }
                shard_rows.append(shard_row)
                generation_seconds += float(result.get("generation_seconds") or 0.0)
                llm_seconds += float(result.get("llm_generate_seconds") or 0.0)
                semantic_seconds += float(result.get("semantic_cpu_seconds") or 0.0)
                scheduling_seconds += float(result.get("scheduling_seconds") or 0.0)
                kept_tokens += int(result.get("kept_tokens") or 0)
                delivered_tokens += int(result.get("engine_delivered_tokens") or 0)
                stop_counts.update(result.get("stop_reason_counts") or {})

            task_measurement.work = {
                "requests": int(task_manifest["workload"]["request_count"]),
                "kept_tokens": int(kept_tokens),
                "engine_delivered_tokens": int(delivered_tokens),
            }

        telemetry_record = task_measurement.record or {}
        task_result = {
            "format_version": "seek-vllm-future-task-aggregate-v1",
            "task": task,
            "task_label": label,
            "panel": task_manifest.get("panel"),
            "request_count": int(task_manifest["workload"]["request_count"]),
            "request_window_size": int(
                task_manifest["workload"]["request_window_size"]
            ),
            "shard_count": len(shard_rows),
            "reused_shards": int(reused_shards),
            "generation_seconds": float(generation_seconds),
            "llm_generate_seconds": float(llm_seconds),
            "semantic_cpu_seconds": float(semantic_seconds),
            "scheduling_seconds": float(scheduling_seconds),
            "kept_tokens": int(kept_tokens),
            "engine_delivered_tokens": int(delivered_tokens),
            "kept_tokens_per_second": (
                float(kept_tokens / generation_seconds) if generation_seconds else 0.0
            ),
            "engine_only_tokens_per_second": (
                float(delivered_tokens / llm_seconds) if llm_seconds else 0.0
            ),
            "over_generation_ratio": (
                float(delivered_tokens / kept_tokens) if kept_tokens else 0.0
            ),
            "stop_reason_counts": dict(sorted(stop_counts.items())),
            "telemetry": {
                "wall_seconds": telemetry_record.get("wall_seconds"),
                "gpu_energy_joules": ((telemetry_record.get("energy") or {}).get("gpu") or {}).get("energy_joules"),
                "cpu_energy_joules": ((telemetry_record.get("energy") or {}).get("cpu") or {}).get("energy_joules"),
            },
            "shards": shard_rows,
        }
        _atomic_json(task_result_path, task_result)
        task_results.append(task_result)
        print(
            f"{label}: generation={generation_seconds:.3f}s "
            f"kept_tok/s={task_result['kept_tokens_per_second']:,.1f} "
            f"reused_shards={reused_shards}/{len(shard_rows)}",
            flush=True,
        )

    engine_record = engine_measurement.record or {}
    lane_result = {
        "format_version": "seek-vllm-future-lane-result-v1",
        "manifest": str(manifest_path),
        "engine_load_seconds": float(engine.engine_load_seconds),
        "engine_load_telemetry": {
            "wall_seconds": engine_record.get("wall_seconds"),
            "gpu_energy_joules": ((engine_record.get("energy") or {}).get("gpu") or {}).get("energy_joules"),
            "cpu_energy_joules": ((engine_record.get("energy") or {}).get("cpu") or {}).get("energy_joules"),
        },
        "vllm_version": engine.vllm_version,
        "torch_version": engine.torch_version,
        "cuda_runtime": engine.cuda_runtime,
        "gpu": engine.gpu_name,
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "max_num_seqs": int(args.max_num_seqs),
        "prefix_caching": not bool(args.no_prefix_caching),
        "block_tokens": int(args.block_tokens),
        "tasks": task_results,
    }
    lane_result_path = Path(manifest["lane_result"])
    _atomic_json(lane_result_path, lane_result)
    print("\n=== VLLM FUTURE LANE COMPLETE ===", flush=True)
    print(f"Result:                   {lane_result_path}", flush=True)


if __name__ == "__main__":
    main()
