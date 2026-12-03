#!/usr/bin/env python3
"""Run locked SEEK Evaluation with hybrid persistent HF + vLLM GPU execution.

Scientific definitions remain in the locked benchmark specification. Token loss,
current encounter, and history share one resident Hugging Face checkpoint. All
future forecasting tasks share one resident vLLM engine in an isolated runtime.
CPU scoring/reporting remains separately checkpointed suite stages.

Runtime telemetry wraps each suite stage without changing its scientific command.
The wrapper records wall time plus GPU/CPU hardware energy counters when exposed
by the host. Persistent GPU lanes additionally emit named subphase telemetry.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.benchmark import (
    benchmark_protocol_sha256,
    execute_suite_commands,
    load_benchmark_spec,
    validate_locked_suite,
    validate_model_against_lock,
)
from seek.evaluation.runtime_telemetry import FORMAT_VERSION as TELEMETRY_FORMAT_VERSION
from seek.workflows.evaluation_gpu import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_ENCOUNTER_BATCH_SIZE,
    DEFAULT_ENCOUNTER_CASE_WINDOW_SIZE,
    DEFAULT_WINDOW_SIZE,
)
from seek.workflows.evaluation_gpu_persistent import (
    DEFAULT_SHORT_HORIZON_BATCH_SIZE,
    DEFAULT_VLLM_BLOCK_TOKENS,
    DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
    DEFAULT_VLLM_MAX_NUM_SEQS,
    DEFAULT_VLLM_REQUEST_WINDOW_SIZE,
    PERSISTENT_GPU_LANE_VERSION,
    PERSISTENT_GPU_PLAN_VERSION,
    persistent_gpu_suite_commands,
)

# Backward-compatible import surface used by tests and downstream automation.
gpu_suite_commands = persistent_gpu_suite_commands

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = Path("config/evaluation/seek_foundation_v1_0_2.yaml")


def _resolve(project_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _artifact_label(artifact: str) -> str:
    return f"step_{int(artifact):08d}" if str(artifact).isdigit() else str(artifact)


def _q(value: Any) -> str:
    return shlex.quote(str(value))


def _telemetry_stage_metadata(stage: str) -> tuple[str, str]:
    mapping = {
        "persistent_hf_core_lane": ("model_forward", "persistent-hf-core-v1"),
        "persistent_vllm_future_lane": ("model_forward", "vllm-blockwise-prefix-cache-v1"),
        "encounter_summary": ("scoring", "indexed-current-encounter-scorer-v1"),
        "current_calibration": ("calibration", "canonical-calibration"),
        "current_rollout_convergence": ("convergence", "indexed-current-convergence-v1"),
        "next_encounter_evaluation": ("scoring", "canonical-future-scorer"),
        "next_encounter_rollout_convergence": ("convergence", "memory-bounded-future-convergence"),
        "short_horizon_evaluation": ("scoring", "indexed-short-horizon-scorer-v1"),
        "short_horizon_rollout_convergence": ("convergence", "vectorized-short-convergence-v1"),
        "disease_risk_evaluation": ("scoring", "compact-disease-scorer"),
        "disease_risk_rollout_convergence": ("convergence", "compact-disease-convergence"),
    }
    return mapping.get(stage, ("uncategorized", "unknown"))


def instrument_suite_commands(
    commands: Sequence[Mapping[str, Any]],
    *,
    project_root: Path,
    telemetry_root: Path,
) -> list[dict[str, Any]]:
    """Wrap suite commands with low-overhead boundary-counter telemetry."""

    runner = project_root / "scripts/run_with_telemetry.py"
    result: list[dict[str, Any]] = []
    for row in commands:
        stage = str(row["stage"])
        category, backend = _telemetry_stage_metadata(stage)
        command = (
            f"{_q(sys.executable)} {_q(runner)} "
            f"--telemetry-root {_q(telemetry_root)} "
            f"--stage {_q(stage)} --category {_q(category)} --backend {_q(backend)} "
            f"--command {_q(str(row['command']))}"
        )
        result.append({**dict(row), "command": command})
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--model-run", required=True)
    parser.add_argument("--artifact", default="final")
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("float32", "float16", "bfloat16"),
    )
    parser.add_argument(
        "--attention-implementation",
        default="sdpa",
        choices=("auto", "eager", "sdpa", "flash_attention_2"),
    )

    # Legacy HF future-generation knobs remain accepted so existing automation
    # does not break. The hybrid plan uses the vLLM controls below instead.
    parser.add_argument("--generation-batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--short-horizon-generation-batch-size",
        type=int,
        default=DEFAULT_SHORT_HORIZON_BATCH_SIZE,
    )
    parser.add_argument("--generation-window-size", type=int, default=DEFAULT_WINDOW_SIZE)

    parser.add_argument(
        "--encounter-generation-batch-size",
        type=int,
        default=DEFAULT_ENCOUNTER_BATCH_SIZE,
        help="Current-encounter HF batch-size ceiling.",
    )
    parser.add_argument(
        "--encounter-case-window-size",
        type=int,
        default=DEFAULT_ENCOUNTER_CASE_WINDOW_SIZE,
        help="Current-encounter resumable case window size.",
    )
    parser.add_argument(
        "--vllm-request-window-size",
        type=int,
        default=DEFAULT_VLLM_REQUEST_WINDOW_SIZE,
        help="Number of future rollout requests per durable vLLM work shard.",
    )
    parser.add_argument(
        "--vllm-block-tokens",
        type=int,
        default=DEFAULT_VLLM_BLOCK_TOKENS,
        help="Tokens generated internally between incremental SEEK semantic checks.",
    )
    parser.add_argument(
        "--vllm-max-num-seqs",
        type=int,
        default=DEFAULT_VLLM_MAX_NUM_SEQS,
        help="vLLM scheduler sequence-concurrency ceiling.",
    )
    parser.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
        help="Fraction of GPU memory vLLM may reserve for model/KV cache.",
    )

    parser.add_argument("--lock-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--from-stage",
        help=(
            "Explicitly begin at one suite stage and mark earlier stages complete. "
            "Use only when those earlier outputs have been independently verified."
        ),
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    project_root = args.project_root.resolve()
    spec_path = _resolve(project_root, args.spec)
    spec = load_benchmark_spec(spec_path)
    benchmark_name = str(spec["benchmark"]["name"])
    lock_root = (
        args.lock_root.resolve()
        if args.lock_root is not None
        else project_root / "benchmarks" / benchmark_name
    )

    locked = validate_locked_suite(
        spec_path=spec_path,
        project_root=project_root,
        lock_root=lock_root,
    )
    if locked.get("status") != "passed":
        raise ValueError(
            "Locked SEEK Evaluation validation failed: "
            + "; ".join(str(value) for value in locked.get("issues", []))
        )
    validate_model_against_lock(
        project_root=project_root,
        model_run=args.model_run,
        lock_root=lock_root,
    )

    commands = gpu_suite_commands(
        spec_path=spec_path,
        project_root=project_root,
        model_run=args.model_run,
        artifact=str(args.artifact),
        device=args.device,
        dtype=args.dtype,
        attention_implementation=args.attention_implementation,
        generation_batch_size=args.generation_batch_size,
        short_horizon_generation_batch_size=args.short_horizon_generation_batch_size,
        generation_window_size=args.generation_window_size,
        encounter_generation_batch_size=args.encounter_generation_batch_size,
        encounter_case_window_size=args.encounter_case_window_size,
        vllm_request_window_size=args.vllm_request_window_size,
        vllm_block_tokens=args.vllm_block_tokens,
        vllm_max_num_seqs=args.vllm_max_num_seqs,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
    )
    stage_names = [str(row["stage"]) for row in commands]
    if args.from_stage is not None and args.from_stage not in stage_names:
        raise ValueError(
            f"Unknown --from-stage {args.from_stage!r}; choose one of: "
            + ", ".join(stage_names)
        )

    run_root = (
        project_root
        / "reports/evaluation"
        / benchmark_name
        / "runs"
        / str(args.model_run)
        / _artifact_label(str(args.artifact))
    )
    state_path = run_root / "suite_run_state.json"
    telemetry_root = run_root / "runtime_telemetry"
    instrumented_commands = instrument_suite_commands(
        commands,
        project_root=project_root,
        telemetry_root=telemetry_root,
    )
    state_metadata = {
        "benchmark_name": benchmark_name,
        "protocol_version": str(spec["benchmark"]["protocol_version"]),
        "protocol_sha256": benchmark_protocol_sha256(spec_path),
        "model_run": str(args.model_run),
        "artifact": str(args.artifact),
        "mode": "full",
        "device": str(args.device),
        "dtype": str(args.dtype),
        "attention_implementation": str(args.attention_implementation),
        "gpu_execution_plan": PERSISTENT_GPU_PLAN_VERSION,
        "gpu_lane_version": PERSISTENT_GPU_LANE_VERSION,
        "hf_core_backend": "persistent-hf-core-v1",
        "encounter_generation_backend": "adaptive_batched_v1",
        "encounter_scoring_backend": "indexed-current-encounter-scorer-v1",
        "current_convergence_backend": "indexed-current-convergence-v1",
        "encounter_generation_batch_size_ceiling": int(
            args.encounter_generation_batch_size
        ),
        "encounter_case_window_size": int(args.encounter_case_window_size),
        "future_generation_backend": "vllm-blockwise-prefix-cache-v1",
        "future_seed_policy": (
            "base_seed + case_index * num_rollouts + rollout_id; "
            "continuation adds segment_index * 1000003"
        ),
        "short_horizon_scoring_backend": "indexed-short-horizon-scorer-v1",
        "short_horizon_convergence_backend": "vectorized-short-convergence-v1",
        "vllm_request_window_size": int(args.vllm_request_window_size),
        "vllm_block_tokens": int(args.vllm_block_tokens),
        "vllm_max_num_seqs": int(args.vllm_max_num_seqs),
        "vllm_gpu_memory_utilization": float(args.vllm_gpu_memory_utilization),
        "vllm_prefix_caching": True,
        "runtime_telemetry_format_version": TELEMETRY_FORMAT_VERSION,
        "runtime_telemetry_root": str(telemetry_root),
        "runtime_telemetry_energy_policy": "hardware-counters-only-no-estimation",
    }

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    execute_suite_commands(
        instrumented_commands,
        dry_run=not args.execute,
        state_path=state_path,
        state_metadata=state_metadata,
        resume=bool(args.resume),
        from_stage=args.from_stage,
    )

    if args.execute:
        subprocess.run(
            [
                sys.executable,
                str(project_root / "scripts/summarize_evaluation_telemetry.py"),
                "--telemetry-root",
                str(telemetry_root),
            ],
            cwd=project_root,
            check=True,
        )


if __name__ == "__main__":
    main()
