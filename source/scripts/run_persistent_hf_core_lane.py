#!/usr/bin/env python3
"""Run SEEK token-loss/current-encounter/history with one resident HF checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import seek.evaluation.history_ablation as history_module
import seek.evaluation.token_loss as token_loss_module
from seek.evaluation.batched_encounter_rollout import run_batched_encounter_cohort
from seek.evaluation.benchmark import benchmark_protocol_sha256, load_benchmark_spec
from seek.evaluation.preloaded_bundle_adapter import reuse_preloaded_bundle
from seek.evaluation.progress import ProgressReporter
from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.evaluation.token_loss import load_token_loss_sample, write_token_loss_evaluation
from seek.inference.loading import load_model_bundle
from seek.inference.schemas import RolloutSamplingConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = Path("config/evaluation/seek_foundation_v1_0_2.yaml")
FORMAT_VERSION = "seek-persistent-hf-core-lane-v1"
SUBSTAGES = ("token_loss", "current_encounter", "history")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    p.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    p.add_argument("--model-run", required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attention-implementation", default="sdpa")
    p.add_argument("--encounter-batch-size", type=int, default=512)
    p.add_argument("--encounter-case-window-size", type=int, default=16)
    p.add_argument("--progress-interval-seconds", type=float, default=10.0)
    p.add_argument("--restart", action="store_true")
    p.add_argument("--skip-hash-verification", action="store_true")
    return p


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _artifact_label(artifact: str) -> str:
    return f"step_{int(artifact):08d}" if str(artifact).isdigit() else str(artifact)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _encounter_sampling(generation: dict[str, Any]) -> RolloutSamplingConfig:
    return RolloutSamplingConfig(
        num_rollouts=int(generation["num_rollouts"]),
        max_new_tokens=int(generation["max_new_tokens"]),
        do_sample=bool(generation.get("do_sample", True)),
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        top_k=int(generation["top_k"]),
        repetition_penalty=float(generation["repetition_penalty"]),
        base_seed=int(generation["base_seed"]),
        context_policy=str(generation["context_policy"]),
        include_token_log_probabilities=False,
    )


def _cleanup_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _roots(
    *,
    project_root: Path,
    spec: dict[str, Any],
    model_run: str,
    artifact: str,
    override: Path | None,
) -> dict[str, Path]:
    if override is not None:
        base = override.resolve()
        return {
            "state": base,
            "token_loss": base / "token_loss",
            "history": base / "history",
            "current_encounter": base / "current_encounter",
        }
    benchmark = str(spec["benchmark"]["name"])
    label = _artifact_label(artifact)
    eval_root = (
        project_root
        / "reports/evaluation"
        / benchmark
        / "runs"
        / model_run
        / label
    )
    infer_root = project_root / "reports/inference" / benchmark / model_run / label
    return {
        "state": eval_root,
        "token_loss": eval_root / "token_loss",
        "history": eval_root / "history",
        "current_encounter": infer_root / "current_encounter",
    }


def _stage_telemetry(stage: str) -> tuple[str, str, str]:
    mapping = {
        "token_loss": ("token_loss", "model_forward", "huggingface-preloaded"),
        "current_encounter": (
            "current_encounter_generation",
            "model_forward",
            "adaptive-batched-v1",
        ),
        "history": ("history_ablation", "model_forward", "huggingface-preloaded"),
    }
    return mapping[stage]


def main() -> None:
    args = _parser().parse_args()
    if args.limit is not None and int(args.limit) < 1:
        raise ValueError("--limit must be positive")
    if args.limit is not None and args.output_root is None:
        raise ValueError("--limit requires --output-root")
    if min(int(args.encounter_batch_size), int(args.encounter_case_window_size)) < 1:
        raise ValueError("encounter batch/window sizes must be positive")

    project_root = args.project_root.resolve()
    spec_path = _resolve(project_root, args.spec)
    spec = load_benchmark_spec(spec_path)
    model_root = _resolve(project_root, args.model_root)
    roots = _roots(
        project_root=project_root,
        spec=spec,
        model_run=str(args.model_run),
        artifact=str(args.artifact),
        override=args.output_root,
    )
    state_path = roots["state"] / "hf_core_lane_state.json"
    if args.restart and args.output_root is not None and roots["state"].exists():
        shutil.rmtree(roots["state"])
    roots["state"].mkdir(parents=True, exist_ok=True)

    process_started = time.perf_counter()
    print("=== PERSISTENT HF CORE EVALUATION LANE ===")
    load_measurement = PhaseMeasurement(
        name="hf_checkpoint_load",
        scope="subphase",
        category="model_load",
        backend="huggingface",
    )
    with measure_phase(load_measurement):
        bundle = load_model_bundle(
            model_root=model_root,
            run=args.model_run,
            artifact=args.artifact,
            device=args.device,
            dtype=args.dtype,
            attention_implementation=args.attention_implementation,
            verify_hashes=not args.skip_hash_verification,
        )
    load_wall = float((load_measurement.record or {}).get("wall_seconds") or 0.0)
    print(f"Process/import startup:       {load_measurement.record and 0.0 or 0.0:.3f}s")
    print(f"Checkpoint load + CUDA:       {load_wall:.3f}s")
    print(f"Run/artifact:                 {bundle.run_name} / {bundle.artifact.name}")

    identity = {
        "format_version": FORMAT_VERSION,
        "benchmark_name": str(spec["benchmark"]["name"]),
        "protocol_sha256": benchmark_protocol_sha256(spec_path),
        "model_run": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "device": str(args.device),
        "dtype": str(args.dtype),
        "attention_implementation": str(args.attention_implementation),
        "limit": None if args.limit is None else int(args.limit),
        "encounter_batch_size": int(args.encounter_batch_size),
        "encounter_case_window_size": int(args.encounter_case_window_size),
    }
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        mismatches = [key for key, value in identity.items() if state.get(key) != value]
        if mismatches:
            raise ValueError(
                "Existing HF core lane state is incompatible: " + ", ".join(mismatches)
            )
    else:
        state = {
            **identity,
            "status": "running",
            "created_at_utc": _utc_now(),
            "completed_substages": [],
            "substages": {},
        }
        _write_json(state_path, state)

    completed = list(state.get("completed_substages", []))
    if completed != list(SUBSTAGES[: len(completed)]):
        raise ValueError("HF core completed substages are not a prefix of the plan")

    def run_stage(stage: str, fn: Callable[[], tuple[int, Path]]) -> None:
        nonlocal completed, state
        existing = (state.get("substages") or {}).get(stage) or {}
        if stage in completed:
            marker = Path(str(existing.get("marker") or ""))
            if not marker.exists():
                raise FileNotFoundError(
                    f"HF core state marks {stage} complete but marker is missing: {marker}"
                )
            print(f"\n=== {stage} (preserved) ===\nmarker: {marker}")
            return
        expected = SUBSTAGES[len(completed)]
        if stage != expected:
            raise RuntimeError(f"Expected {expected}, got {stage}")
        print(f"\n=== {stage} ===")
        telemetry_name, category, backend = _stage_telemetry(stage)
        measurement = PhaseMeasurement(
            name=telemetry_name,
            scope="subphase",
            category=category,
            backend=backend,
        )
        with measure_phase(measurement):
            work, marker = fn()
            measurement.work = {"count": int(work)}
        record = measurement.record or {}
        wall = float(record.get("wall_seconds") or 0.0)
        state.setdefault("substages", {})[stage] = {
            "status": "passed",
            "wall_seconds": float(wall),
            "work": int(work),
            "marker": str(Path(marker).resolve()),
            "completed_at_utc": _utc_now(),
            "telemetry": {
                "gpu_energy_joules": ((record.get("energy") or {}).get("gpu") or {}).get("energy_joules"),
                "cpu_energy_joules": ((record.get("energy") or {}).get("cpu") or {}).get("energy_joules"),
            },
        }
        completed.append(stage)
        state["completed_substages"] = list(completed)
        state["updated_at_utc"] = _utc_now()
        _write_json(state_path, state)
        print(f"{stage} wall: {wall:.3f}s; work={int(work):,}")
        _cleanup_cuda()

    dataset_size = str(bundle.metadata.dataset_size)
    stream_root = project_root / "data/cache/training/streams" / dataset_size
    tokenized_root = project_root / "data/processed/tokenized" / dataset_size
    smoke_mode = args.limit is not None
    token_cfg = (
        spec["local_smoke"]["token_loss_sample"]
        if smoke_mode
        else spec["frozen_inputs"]["token_loss_sample"]
    )
    history_cfg = (
        spec["local_smoke"]["history_sample"]
        if smoke_mode
        else spec["frozen_inputs"]["history_sample"]
    )

    def token_stage() -> tuple[int, Path]:
        sample = load_token_loss_sample(_resolve(project_root, token_cfg["path"]))
        with reuse_preloaded_bundle(token_loss_module, bundle):
            result = token_loss_module.evaluate_token_loss(
                model_root=model_root,
                run=args.model_run,
                artifact=args.artifact,
                stream_root=stream_root,
                split=str(spec["benchmark"]["held_out_split"]),
                device=args.device,
                dtype=args.dtype,
                attention_implementation=args.attention_implementation,
                sample=sample,
                verify_hashes=not args.skip_hash_verification,
            )
        files = write_token_loss_evaluation(result=result, output_root=roots["token_loss"])
        return int((result.get("overall") or {}).get("target_count") or 0), files[
            "summary_json"
        ]

    run_stage("token_loss", token_stage)

    encounter_cfg = spec["encounter_completion"]

    def encounter_stage() -> tuple[int, Path]:
        result = run_batched_encounter_cohort(
            bundle=bundle,
            cohort_root=_resolve(project_root, encounter_cfg["cohort"]["path"]),
            sampling=_encounter_sampling(dict(encounter_cfg["generation"])),
            boundary_policy=str(encounter_cfg["generation"]["boundary_policy"]),
            output_root=roots["current_encounter"],
            generation_batch_size=int(args.encounter_batch_size),
            case_window_size=int(args.encounter_case_window_size),
            limit=None if args.limit is None else int(args.limit),
            restart=False,
        )
        return int(result["completed_cases"]), Path(result["manifest"])

    run_stage("current_encounter", encounter_stage)

    def history_stage() -> tuple[int, Path]:
        with reuse_preloaded_bundle(history_module, bundle):
            result = history_module.evaluate_history_ablation(
                model_root=model_root,
                run=args.model_run,
                artifact=args.artifact,
                cohort_path=None,
                tokenized_root=tokenized_root,
                sample_path=_resolve(project_root, history_cfg["path"]),
                split=str(spec["benchmark"]["held_out_split"]),
                device=args.device,
                dtype=args.dtype,
                attention_implementation=args.attention_implementation,
                bootstrap_samples=int(spec["statistics"]["bootstrap_samples"]),
                bootstrap_seed=int(spec["statistics"]["bootstrap_seed"]),
                confidence_level=float(spec["statistics"]["confidence_level"]),
                verify_hashes=not args.skip_hash_verification,
                progress=ProgressReporter(
                    "persistent-hf/history",
                    heartbeat_seconds=float(args.progress_interval_seconds),
                ),
            )
        files = history_module.write_history_ablation(
            result=result,
            output_root=roots["history"],
        )
        return len(result.get("case_contexts", []) or []), files["summary_json"]

    run_stage("history", history_stage)

    state["status"] = "passed"
    state["completed_at_utc"] = _utc_now()
    state["updated_at_utc"] = state["completed_at_utc"]
    _write_json(state_path, state)
    print("\n=== HF CORE LANE COMPLETE ===")
    print(f"State: {state_path}")


if __name__ == "__main__":
    main()
