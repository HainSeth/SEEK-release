"""Hybrid persistent-GPU execution plan for the locked SEEK evaluation suite.

The normal PyTorch environment owns token loss, current encounter, and history
ablation. A separate isolated vLLM process owns all future-trajectory generation
with one resident engine. CPU scoring/reporting remains scientifically frozen,
with qualified indexed/vectorized execution paths for expensive current-encounter
and short-horizon scoring/convergence stages.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Any

from seek.workflows.evaluation_gpu import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_ENCOUNTER_BATCH_SIZE,
    DEFAULT_ENCOUNTER_CASE_WINDOW_SIZE,
    DEFAULT_WINDOW_SIZE,
    gpu_suite_commands as _legacy_optimized_gpu_suite_commands,
)

DEFAULT_SHORT_HORIZON_BATCH_SIZE = 64
DEFAULT_VLLM_REQUEST_WINDOW_SIZE = 4096
DEFAULT_VLLM_BLOCK_TOKENS = 256
DEFAULT_VLLM_MAX_NUM_SEQS = 512
DEFAULT_VLLM_GPU_MEMORY_UTILIZATION = 0.90
PERSISTENT_GPU_LANE_VERSION = "seek-hybrid-persistent-evaluation-gpu-lane-v3"
PERSISTENT_GPU_PLAN_VERSION = "seek-hybrid-persistent-gpu-suite-v6"

GPU_STAGES_REPLACED_BY_LANES = (
    "token_loss",
    "encounter_rollouts",
    "history",
    "next_encounter_rollouts",
    "short_horizon_rollouts",
    "disease_risk_rollouts",
)


def _q(value: Any) -> str:
    return shlex.quote(str(value))


def _persistent_hf_core_command(
    *,
    spec_path: Path,
    project_root: Path,
    model_run: str,
    artifact: str,
    device: str,
    dtype: str,
    attention_implementation: str,
    encounter_generation_batch_size: int,
    encounter_case_window_size: int,
) -> str:
    runner = project_root / "scripts/run_persistent_hf_core_lane.py"
    return (
        f"{_q(sys.executable)} {_q(runner)} "
        f"--project-root {_q(project_root)} --spec {_q(spec_path)} "
        f"--model-run {_q(model_run)} --artifact {_q(artifact)} "
        f"--device {_q(device)} --dtype {_q(dtype)} "
        f"--attention-implementation {_q(attention_implementation)} "
        f"--encounter-batch-size {int(encounter_generation_batch_size)} "
        f"--encounter-case-window-size {int(encounter_case_window_size)}"
    )


def _persistent_vllm_future_command(
    *,
    spec_path: Path,
    project_root: Path,
    model_run: str,
    artifact: str,
    request_window_size: int,
    block_tokens: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
) -> str:
    runner = project_root / "scripts/run_vllm_future_suite.py"
    return (
        f"{_q(sys.executable)} {_q(runner)} "
        f"--project-root {_q(project_root)} --spec {_q(spec_path)} "
        f"--model-run {_q(model_run)} --artifact {_q(artifact)} "
        f"--request-window-size {int(request_window_size)} "
        f"--block-tokens {int(block_tokens)} "
        f"--max-num-seqs {int(max_num_seqs)} "
        f"--gpu-memory-utilization {float(gpu_memory_utilization)}"
    )


def _indexed_current_evaluation_command(
    command: str, *, project_root: Path, expected_subcommand: str
) -> str:
    """Route a qualified current-encounter CPU stage through the guarded cache."""

    old_runner = _q(project_root / "src/seek/evaluation/foundation_model_evaluation.py")
    new_runner = _q(project_root / "scripts/run_indexed_current_evaluation.py")
    old = f"{old_runner} {expected_subcommand}"
    if old not in command:
        raise ValueError(
            "Optimized current-encounter command no longer uses the expected "
            f"canonical evaluator/subcommand: {expected_subcommand}"
        )
    return command.replace(old, f"{new_runner} {expected_subcommand}", 1)


def _indexed_short_evaluation_command(command: str, *, project_root: Path) -> str:
    """Swap only the qualified short-horizon event lookup implementation."""

    old_runner = _q(project_root / "src/seek/evaluation/foundation_model_evaluation.py")
    new_runner = _q(project_root / "scripts/run_indexed_future_evaluation.py")
    old = f"{old_runner} evaluate-future-forecast"
    if old not in command:
        raise ValueError(
            "Optimized short-horizon evaluation command no longer uses the "
            "expected canonical future evaluator"
        )
    return command.replace(old, new_runner, 1)


def _vectorized_short_convergence_command(
    command: str, *, project_root: Path
) -> str:
    """Swap the qualified short-horizon convergence implementation only."""

    old_runner = _q(project_root / "scripts/run_memory_bounded_future_convergence.py")
    new_runner = _q(project_root / "scripts/run_vectorized_short_convergence.py")
    if old_runner not in command:
        raise ValueError(
            "Optimized short-horizon convergence command no longer uses the "
            "expected memory-bounded runner"
        )
    return command.replace(old_runner, new_runner, 1)


def persistent_gpu_suite_commands(
    *,
    spec_path: Path,
    project_root: Path,
    model_run: str,
    artifact: str,
    device: str = "cuda",
    dtype: str = "bfloat16",
    attention_implementation: str = "sdpa",
    # Retained for API compatibility with the pre-vLLM planner. Future vLLM
    # execution has independent scheduling controls below.
    generation_batch_size: int = DEFAULT_BATCH_SIZE,
    short_horizon_generation_batch_size: int = DEFAULT_SHORT_HORIZON_BATCH_SIZE,
    generation_window_size: int = DEFAULT_WINDOW_SIZE,
    encounter_generation_batch_size: int = DEFAULT_ENCOUNTER_BATCH_SIZE,
    encounter_case_window_size: int = DEFAULT_ENCOUNTER_CASE_WINDOW_SIZE,
    vllm_request_window_size: int = DEFAULT_VLLM_REQUEST_WINDOW_SIZE,
    vllm_block_tokens: int = DEFAULT_VLLM_BLOCK_TOKENS,
    vllm_max_num_seqs: int = DEFAULT_VLLM_MAX_NUM_SEQS,
    vllm_gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
) -> list[dict[str, Any]]:
    """Return HF-core lane, vLLM-future lane, then qualified CPU stages."""

    del generation_batch_size, short_horizon_generation_batch_size, generation_window_size
    if min(
        int(encounter_generation_batch_size),
        int(encounter_case_window_size),
        int(vllm_request_window_size),
        int(vllm_block_tokens),
        int(vllm_max_num_seqs),
    ) < 1:
        raise ValueError("persistent GPU lane sizes must be positive")
    if not 0.0 < float(vllm_gpu_memory_utilization) <= 1.0:
        raise ValueError("vLLM GPU memory utilization must be in (0, 1]")

    optimized = _legacy_optimized_gpu_suite_commands(
        spec_path=spec_path,
        project_root=project_root,
        model_run=model_run,
        artifact=artifact,
        device=device,
        dtype=dtype,
        attention_implementation=attention_implementation,
        encounter_generation_batch_size=encounter_generation_batch_size,
        encounter_case_window_size=encounter_case_window_size,
    )
    by_stage = {str(row["stage"]): row for row in optimized}
    missing = sorted(set(GPU_STAGES_REPLACED_BY_LANES) - set(by_stage))
    if missing:
        raise ValueError(
            "Optimized suite no longer contains expected hybrid-lane GPU stages: "
            + ", ".join(missing)
        )

    lanes = [
        {
            "stage": "persistent_hf_core_lane",
            "command": _persistent_hf_core_command(
                spec_path=Path(spec_path).resolve(),
                project_root=Path(project_root).resolve(),
                model_run=model_run,
                artifact=artifact,
                device=device,
                dtype=dtype,
                attention_implementation=attention_implementation,
                encounter_generation_batch_size=encounter_generation_batch_size,
                encounter_case_window_size=encounter_case_window_size,
            ),
        },
        {
            "stage": "persistent_vllm_future_lane",
            "command": _persistent_vllm_future_command(
                spec_path=Path(spec_path).resolve(),
                project_root=Path(project_root).resolve(),
                model_run=model_run,
                artifact=artifact,
                request_window_size=vllm_request_window_size,
                block_tokens=vllm_block_tokens,
                max_num_seqs=vllm_max_num_seqs,
                gpu_memory_utilization=vllm_gpu_memory_utilization,
            ),
        },
    ]

    removed = set(GPU_STAGES_REPLACED_BY_LANES)
    cpu_rows = [row for row in optimized if str(row["stage"]) not in removed]
    expected_cpu_stages = (
        "encounter_summary",
        "current_calibration",
        "current_rollout_convergence",
        "next_encounter_evaluation",
        "next_encounter_rollout_convergence",
        "short_horizon_evaluation",
        "short_horizon_rollout_convergence",
        "disease_risk_evaluation",
        "disease_risk_rollout_convergence",
    )
    observed_cpu = tuple(str(row["stage"]) for row in cpu_rows)
    if observed_cpu != expected_cpu_stages:
        raise ValueError(
            "CPU stage plan changed unexpectedly after hybrid-lane projection: "
            f"observed={observed_cpu!r}, expected={expected_cpu_stages!r}"
        )

    qualified_cpu_rows: list[dict[str, Any]] = []
    for row in cpu_rows:
        stage = str(row["stage"])
        if stage == "encounter_summary":
            qualified_cpu_rows.append(
                {
                    **row,
                    "command": _indexed_current_evaluation_command(
                        str(row["command"]),
                        project_root=Path(project_root).resolve(),
                        expected_subcommand="summarize-cohort",
                    ),
                }
            )
        elif stage == "current_rollout_convergence":
            qualified_cpu_rows.append(
                {
                    **row,
                    "command": _indexed_current_evaluation_command(
                        str(row["command"]),
                        project_root=Path(project_root).resolve(),
                        expected_subcommand="rollout-convergence",
                    ),
                }
            )
        elif stage == "short_horizon_evaluation":
            qualified_cpu_rows.append(
                {
                    **row,
                    "command": _indexed_short_evaluation_command(
                        str(row["command"]), project_root=Path(project_root).resolve()
                    ),
                }
            )
        elif stage == "short_horizon_rollout_convergence":
            qualified_cpu_rows.append(
                {
                    **row,
                    "command": _vectorized_short_convergence_command(
                        str(row["command"]), project_root=Path(project_root).resolve()
                    ),
                }
            )
        else:
            qualified_cpu_rows.append(row)

    return [*lanes, *qualified_cpu_rows]
