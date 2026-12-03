"""Reusable GPU execution plan for the locked SEEK evaluation suite.

Scientific cohorts, outcomes, metrics, and sampling remain defined by the locked
benchmark specification. This module selects qualified execution backends for
each stage and records generated outputs outside the immutable benchmark tree.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Any, Mapping

from seek.evaluation.benchmark import load_benchmark_spec, suite_commands

DEFAULT_BATCH_SIZE = 4096
DEFAULT_WINDOW_SIZE = 4096
DEFAULT_ENCOUNTER_BATCH_SIZE = 512
DEFAULT_ENCOUNTER_CASE_WINDOW_SIZE = 16
DEFAULT_NEXT_ENCOUNTER_BATCH_SIZE = 64


def _q(value: Any) -> str:
    return shlex.quote(str(value))


def _resolve(project_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _artifact_label(artifact: str) -> str:
    return f"step_{int(artifact):08d}" if str(artifact).isdigit() else str(artifact)


def _generated_output_command(command: str, *, project_root: Path, benchmark_name: str) -> str:
    old_eval = project_root / "reports/evaluation/benchmarks" / benchmark_name
    new_eval = project_root / "reports/evaluation" / benchmark_name
    old_infer = project_root / "reports/inference/benchmarks" / benchmark_name
    new_infer = project_root / "reports/inference" / benchmark_name
    return command.replace(str(old_eval), str(new_eval)).replace(str(old_infer), str(new_infer))


def _future_output_root(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str, task_name: str) -> Path:
    cfg = spec["future_forecasting"][task_name]
    return project_root / "reports/inference" / str(spec["benchmark"]["name"]) / model_run / _artifact_label(artifact) / "future" / str(cfg["cohort"]["name"])


def _future_eval_root(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str, task_name: str) -> Path:
    cfg = spec["future_forecasting"][task_name]
    return project_root / "reports/evaluation" / str(spec["benchmark"]["name"]) / "runs" / model_run / _artifact_label(artifact) / "future" / str(cfg["cohort"]["name"])


def _batched_encounter_command(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str, device: str, dtype: str, attention_implementation: str, generation_batch_size: int, case_window_size: int) -> str:
    encounter = spec["encounter_completion"]
    generation = encounter["generation"]
    if str(generation.get("context_policy")) != "left":
        raise ValueError("high-throughput encounter runner requires context_policy=left")
    cohort = _resolve(project_root, Path(encounter["cohort"]["path"]))
    output_root = project_root / "reports/inference" / str(spec["benchmark"]["name"]) / model_run / _artifact_label(artifact) / "current_encounter"
    runner = project_root / "scripts/run_batched_encounter_rollouts.py"
    command = (
        f"{_q(sys.executable)} {_q(runner)} --model-run {_q(model_run)} --artifact {_q(artifact)} "
        f"--cohort {_q(cohort)} --output-root {_q(output_root)} --num-rollouts {int(generation['num_rollouts'])} "
        f"--max-new-tokens {int(generation['max_new_tokens'])} --generation-batch-size {int(generation_batch_size)} "
        f"--case-window-size {int(case_window_size)} --base-seed {int(generation['base_seed'])} "
        f"--temperature {float(generation['temperature'])} --top-p {float(generation['top_p'])} --top-k {int(generation['top_k'])} "
        f"--repetition-penalty {float(generation['repetition_penalty'])} --boundary-policy {_q(generation['boundary_policy'])} "
        f"--device {_q(device)} --dtype {_q(dtype)} --attention-implementation {_q(attention_implementation)}"
    )
    if not bool(generation.get("do_sample", True)):
        command += " --no-sample"
    return command


def _batched_future_command(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str, task_name: str, device: str, dtype: str, attention_implementation: str, generation_batch_size: int, generation_window_size: int) -> str:
    common = spec["future_forecasting"]["common_generation"]
    cfg = spec["future_forecasting"][task_name]
    if str(common.get("context_policy")) != "left":
        raise ValueError("high-throughput future runner requires context_policy=left")
    cohort = _resolve(project_root, Path(cfg["cohort"]["path"]))
    runner = project_root / "scripts/run_batched_future_rollouts.py"
    output_root = _future_output_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name=task_name)
    command = (
        f"{_q(sys.executable)} {_q(runner)} --model-run {_q(model_run)} --artifact {_q(artifact)} --cohort {_q(cohort)} "
        f"--output-root {_q(output_root)} --num-rollouts {int(common['num_rollouts'])} --max-new-tokens {int(cfg['rollout']['max_new_tokens'])} "
        f"--chunk-new-tokens {int(common['chunk_new_tokens'])} --generation-batch-size {int(generation_batch_size)} "
        f"--generation-window-size {int(generation_window_size)} --base-seed {int(common['base_seed'])} "
        f"--temperature {float(common['temperature'])} --top-p {float(common['top_p'])} --top-k {int(common['top_k'])} "
        f"--repetition-penalty {float(common['repetition_penalty'])} --device {_q(device)} --dtype {_q(dtype)} "
        f"--attention-implementation {_q(attention_implementation)}"
    )
    if not bool(common.get("do_sample", True)):
        command += " --no-sample"
    return command


def _approx_grouped_next_command(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str, device: str, dtype: str, attention_implementation: str, generation_window_size: int, generation_batch_size: int = DEFAULT_NEXT_ENCOUNTER_BATCH_SIZE) -> str:
    common = spec["future_forecasting"]["common_generation"]
    cfg = spec["future_forecasting"]["next_encounter"]
    if str(common.get("context_policy")) != "left" or not bool(common.get("do_sample", True)):
        raise ValueError("approximate grouped next runner requires sampled left-context generation")
    if float(common.get("temperature", 1.0)) != 1.0 or float(common.get("top_p", 1.0)) != 1.0 or int(common.get("top_k", 0)) != 0 or float(common.get("repetition_penalty", 1.0)) != 1.0:
        raise ValueError("approximate grouped next runner requires neutral sampling settings")
    cohort = _resolve(project_root, Path(cfg["cohort"]["path"]))
    runner = project_root / "scripts/run_approx_grouped_next_rollouts.py"
    output_root = _future_output_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name="next_encounter")
    return (
        f"{_q(sys.executable)} {_q(runner)} --model-run {_q(model_run)} --artifact {_q(artifact)} --cohort {_q(cohort)} "
        f"--output-root {_q(output_root)} --num-rollouts {int(common['num_rollouts'])} --max-new-tokens {int(cfg['rollout']['max_new_tokens'])} "
        f"--chunk-new-tokens {int(common['chunk_new_tokens'])} --generation-batch-size {int(generation_batch_size)} "
        f"--generation-window-size {int(generation_window_size)} --base-seed {int(common['base_seed'])} "
        f"--temperature {float(common['temperature'])} --top-p {float(common['top_p'])} --top-k {int(common['top_k'])} "
        f"--repetition-penalty {float(common['repetition_penalty'])} --device {_q(device)} --dtype {_q(dtype)} "
        f"--attention-implementation {_q(attention_implementation)}"
    )


def _optimized_disease_rollout_command(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str, device: str, dtype: str, attention_implementation: str, generation_batch_size: int, generation_window_size: int) -> str:
    common = spec["future_forecasting"]["common_generation"]
    cfg = spec["future_forecasting"]["disease_risk"]
    if str(common.get("context_policy")) != "left" or not bool(common.get("do_sample", True)):
        raise ValueError("optimized disease generation requires sampled left-context generation")
    if float(common.get("temperature", 1.0)) != 1.0 or float(common.get("top_p", 1.0)) != 1.0 or int(common.get("top_k", 0)) != 0 or float(common.get("repetition_penalty", 1.0)) != 1.0:
        raise ValueError("optimized disease generation requires neutral sampling settings")
    cohort = _resolve(project_root, Path(cfg["cohort"]["path"]))
    runner = project_root / "scripts/run_optimized_disease_rollouts.py"
    output_root = _future_output_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name="disease_risk")
    return (
        f"{_q(sys.executable)} {_q(runner)} --model-run {_q(model_run)} --artifact {_q(artifact)} --cohort {_q(cohort)} "
        f"--output-root {_q(output_root)} --num-rollouts {int(common['num_rollouts'])} --max-new-tokens {int(cfg['rollout']['max_new_tokens'])} "
        f"--chunk-new-tokens {int(common['chunk_new_tokens'])} --generation-batch-size {int(generation_batch_size)} "
        f"--generation-window-size {int(generation_window_size)} --base-seed {int(common['base_seed'])} "
        f"--temperature {float(common['temperature'])} --top-p {float(common['top_p'])} --top-k {int(common['top_k'])} "
        f"--repetition-penalty {float(common['repetition_penalty'])} --device {_q(device)} --dtype {_q(dtype)} "
        f"--attention-implementation {_q(attention_implementation)}"
    )


def _compact_disease_evaluation_command(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str) -> str:
    stats = spec["statistics"]
    cfg = spec["future_forecasting"]["disease_risk"]
    minimum = int(spec["future_forecasting"]["event_universe"]["minimum_observed_cases"])
    cohort = _resolve(project_root, Path(cfg["cohort"]["path"]))
    runner = project_root / "scripts/evaluate_compact_disease.py"
    return (
        f"{_q(sys.executable)} {_q(runner)} --cohort {_q(cohort)} "
        f"--rollouts {_q(_future_output_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name='disease_risk'))} "
        f"--output-root {_q(_future_eval_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name='disease_risk'))} "
        f"--minimum-event-cases {minimum} --bootstrap-samples {int(stats['bootstrap_samples'])} --bootstrap-seed {int(stats['bootstrap_seed'])} "
        f"--confidence-level {float(stats['confidence_level'])} --reliability-bins {int(stats['reliability_bins'])}"
    )


def _compact_disease_convergence_command(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str) -> str:
    stats = spec["statistics"]
    cfg = spec["future_forecasting"]["disease_risk"]
    minimum = int(spec["future_forecasting"]["event_universe"]["minimum_observed_cases"])
    cohort = _resolve(project_root, Path(cfg["cohort"]["path"]))
    counts = "".join(f" --rollout-count {int(value)}" for value in spec["future_forecasting"]["rollout_count_convergence"])
    runner = project_root / "scripts/run_compact_disease_convergence.py"
    return (
        f"{_q(sys.executable)} {_q(runner)} --cohort {_q(cohort)} "
        f"--rollouts {_q(_future_output_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name='disease_risk'))} "
        f"--output-root {_q(_future_eval_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name='disease_risk') / 'rollout_convergence')}{counts} "
        f"--minimum-event-cases {minimum} --bootstrap-samples {int(stats['bootstrap_samples'])} --bootstrap-seed {int(stats['bootstrap_seed'])} "
        f"--confidence-level {float(stats['confidence_level'])} --reliability-bins {int(stats['reliability_bins'])}"
    )


def _memory_bounded_convergence_command(command: str, *, project_root: Path) -> str:
    original = f"{_q(sys.executable)} {_q(project_root / 'src/seek/evaluation/foundation_model_evaluation.py')} future-rollout-convergence"
    replacement = f"{_q(sys.executable)} {_q(project_root / 'scripts/run_memory_bounded_future_convergence.py')}"
    if original not in command:
        raise ValueError("locked suite future convergence command changed unexpectedly")
    return command.replace(original, replacement, 1)


def gpu_suite_commands(*, spec_path: Path, project_root: Path, model_run: str, artifact: str, device: str = "cuda", dtype: str = "bfloat16", attention_implementation: str = "sdpa", generation_batch_size: int = DEFAULT_BATCH_SIZE, generation_window_size: int = DEFAULT_WINDOW_SIZE, encounter_generation_batch_size: int = DEFAULT_ENCOUNTER_BATCH_SIZE, encounter_case_window_size: int = DEFAULT_ENCOUNTER_CASE_WINDOW_SIZE) -> list[dict[str, Any]]:
    if device != "cuda":
        raise ValueError("GPU evaluation workflow requires device=cuda")
    if generation_batch_size < 1 or generation_window_size < 1:
        raise ValueError("generation batch/window sizes must be positive")
    if encounter_generation_batch_size < 1 or encounter_case_window_size < 1:
        raise ValueError("encounter generation batch/window sizes must be positive")

    spec = load_benchmark_spec(spec_path)
    benchmark_name = str(spec["benchmark"]["name"])
    commands = suite_commands(spec_path=spec_path, project_root=project_root, model_run=model_run, artifact=artifact, mode="full", device=device, dtype=dtype, attention_implementation=attention_implementation)
    commands = [{**row, "command": _generated_output_command(str(row["command"]), project_root=project_root, benchmark_name=benchmark_name)} for row in commands]
    by_stage = {str(row["stage"]): str(row["command"]) for row in commands}

    replacements: dict[str, str] = {
        "encounter_rollouts": _batched_encounter_command(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, device=device, dtype=dtype, attention_implementation=attention_implementation, generation_batch_size=encounter_generation_batch_size, case_window_size=encounter_case_window_size),
        "next_encounter_rollouts": _approx_grouped_next_command(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, device=device, dtype=dtype, attention_implementation=attention_implementation, generation_batch_size=min(DEFAULT_NEXT_ENCOUNTER_BATCH_SIZE, int(generation_batch_size)), generation_window_size=generation_window_size),
        "short_horizon_rollouts": _batched_future_command(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, task_name="short_horizon", device=device, dtype=dtype, attention_implementation=attention_implementation, generation_batch_size=generation_batch_size, generation_window_size=generation_window_size),
        "disease_risk_rollouts": _optimized_disease_rollout_command(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact, device=device, dtype=dtype, attention_implementation=attention_implementation, generation_batch_size=generation_batch_size, generation_window_size=generation_window_size),
        "disease_risk_evaluation": _compact_disease_evaluation_command(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact),
        "disease_risk_rollout_convergence": _compact_disease_convergence_command(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact),
    }
    for task_name in ("next_encounter", "short_horizon"):
        stage = f"{task_name}_rollout_convergence"
        if stage not in by_stage:
            raise ValueError(f"Locked suite no longer contains expected stage: {stage}")
        replacements[stage] = _memory_bounded_convergence_command(by_stage[stage], project_root=project_root)

    observed = {str(row["stage"]) for row in commands}
    missing = sorted(set(replacements) - observed)
    if missing:
        raise ValueError("Locked suite no longer contains expected optimized stages: " + ", ".join(missing))
    return [{**row, "command": replacements.get(str(row["stage"]), str(row["command"]))} for row in commands]
