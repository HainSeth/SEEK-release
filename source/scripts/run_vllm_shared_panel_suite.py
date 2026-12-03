#!/usr/bin/env python3
"""Generate SEEK Evaluation v1.1 shared future panels with one vLLM engine.

This is the generation-only qualification/production entry point. It verifies the
committed cohort-set lock, prepares compact prompt-reference workloads in the
normal SEEK environment, then launches the existing vLLM future lane. Outcome
scoring is deliberately a separate later stage.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.inference.vllm_runtime import resolve_vllm_python
from seek.inference.vllm_shared_panel_pipeline import (
    PANEL_ORDER,
    prepare_vllm_shared_panel_lane,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = Path("models/foundation")
DEFAULT_COHORT_ROOT = Path("benchmarks/seek-foundation-v1.1.0/cohorts")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    p.add_argument("--model-run", required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--cohort-root", type=Path, default=DEFAULT_COHORT_ROOT)
    p.add_argument("--workspace-root", type=Path)
    p.add_argument("--vllm-python", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--request-window-size", type=int, default=4096)
    p.add_argument("--block-tokens", type=int, default=256)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--restart", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--skip-model-hash-verification", action="store_true")
    return p


def _resolve(project_root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (project_root / value).resolve()


def _artifact_label(value: str) -> str:
    return f"step_{int(value):08d}" if str(value).isdigit() else str(value)


def _read(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _transport_bytes(lane_manifest: dict) -> int:
    paths: set[Path] = set()
    for task in lane_manifest["tasks"]:
        paths.add(Path(task["prompt_table"]))
        for shard in task["workload"]["shards"]:
            paths.add(Path(shard["path"]))
    return sum(path.stat().st_size for path in paths if path.exists())


def main() -> None:
    args = _parser().parse_args()
    if args.limit is not None and int(args.limit) < 1:
        raise ValueError("--limit must be positive")
    if args.limit is not None and args.workspace_root is None:
        raise ValueError(
            "--limit requires --workspace-root so a qualification run cannot "
            "collide with a later full production run"
        )
    if int(args.request_window_size) < 1 or int(args.block_tokens) < 1:
        raise ValueError("request window and block token counts must be positive")

    project_root = args.project_root.resolve()
    model_root = _resolve(project_root, args.model_root)
    cohort_root = _resolve(project_root, args.cohort_root)
    artifact_label = _artifact_label(str(args.artifact))
    workspace_root = (
        args.workspace_root.resolve()
        if args.workspace_root is not None
        else project_root
        / "reports"
        / "inference"
        / "seek-foundation-v1.1.0"
        / str(args.model_run)
        / artifact_label
        / "vllm_shared_panel_lane"
    )
    vllm_python = resolve_vllm_python(
        project_root=project_root,
        explicit=args.vllm_python,
    )

    print("=== SEEK v1.1 SHARED-PANEL VLLM SUITE ===")
    print(f"Run/artifact:             {args.model_run} / {args.artifact}")
    print(f"Frozen cohorts:           {cohort_root}")
    print(f"Workspace:                {workspace_root}")
    print(f"vLLM Python:              {vllm_python}")
    print(f"Case limit/panel:         {args.limit}")
    print(f"Panels:                   {list(PANEL_ORDER)}")

    prepare_measurement = PhaseMeasurement(
        name="v1_1_shared_panel_workload_preparation",
        scope="subphase",
        category="preparation",
        backend="vllm-shared-panel-pipeline-v1",
    )
    with measure_phase(prepare_measurement):
        manifest_path = prepare_vllm_shared_panel_lane(
            project_root=project_root,
            model_root=model_root,
            model_run=str(args.model_run),
            artifact=str(args.artifact),
            cohort_root=cohort_root,
            workspace_root=workspace_root,
            limit=None if args.limit is None else int(args.limit),
            request_window_size=int(args.request_window_size),
            verify_model_hashes=not bool(args.skip_model_hash_verification),
            restart=bool(args.restart),
        )

    lane_manifest = _read(manifest_path)
    print(f"Lane manifest:            {manifest_path}")
    for task in lane_manifest["tasks"]:
        print(
            f"  {str(task['panel']):20s} "
            f"cases={int(task['cohort']['case_count']):,} "
            f"requests={int(task['workload']['request_count']):,} "
            f"horizon={int(task['semantics']['horizon_days']):,}d "
            f"max_tokens={int(task['sampling']['max_new_tokens']):,}"
        )
    transport_bytes = _transport_bytes(lane_manifest)
    print(f"Compact workload bytes:   {transport_bytes:,} ({transport_bytes / (1024 * 1024):.2f} MiB)")

    if args.prepare_only:
        print("Preparation-only gate:    PASS; vLLM not launched")
        return

    command = [
        str(vllm_python),
        str(project_root / "scripts/run_vllm_future_lane.py"),
        "--manifest",
        str(manifest_path),
        "--block-tokens",
        str(int(args.block_tokens)),
        "--gpu-memory-utilization",
        str(float(args.gpu_memory_utilization)),
        "--max-num-seqs",
        str(int(args.max_num_seqs)),
    ]
    if args.no_prefix_caching:
        command.append("--no-prefix-caching")
    if args.restart:
        command.append("--restart")

    print("\n=== LAUNCHING VLLM SHARED-PANEL LANE ===", flush=True)
    subprocess.run(command, cwd=project_root, check=True)

    lane_result_path = Path(lane_manifest["lane_result"])
    lane_result = _read(lane_result_path)
    print("\n=== v1.1 SHARED-PANEL GENERATION COMPLETE ===")
    print(f"Engine load:              {float(lane_result['engine_load_seconds']):.3f}s")
    for result in lane_result.get("tasks", []):
        label = str(result.get("task_label") or result.get("panel") or result["task"])
        print(
            f"  {label:20s} "
            f"requests={int(result['request_count']):,} "
            f"generation={float(result['generation_seconds']):.3f}s "
            f"kept_tok/s={float(result['kept_tokens_per_second']):,.1f} "
            f"stops={result.get('stop_reason_counts', {})}"
        )
    print(f"Lane result:              {lane_result_path}")
    print("Scoring/materialization:  not run (generation qualification only)")


if __name__ == "__main__":
    main()
