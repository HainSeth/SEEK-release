"""Fast approximate next-encounter rollouts with grouped duplicate RNG streams.

This execution backend preserves the frozen SEEK cohort, prompt, seed, chunking,
and evaluation contracts, but it does not promise token-for-token identity with
the reference independent-sampling backend.  SEEK-T/A100 qualification showed
substantial throughput improvement with negligible forecast-metric shifts.

The backend deliberately remains task-specific.  Requests keep the canonical
case-major order, are processed in fixed draining groups, and split downward on
CUDA OOM.  Every completed window is durable and resumable.  Execution metadata
identifies the approximate backend so artifacts cannot be mistaken for frozen
reference trajectories.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from seek.evaluation.batched_future_rollout import (
    _atomic_write_json,
    _concat_parquets,
    _result_payload,
    _window_manifest_path,
    _window_root,
    _write_window,
    batched_execution_metadata,
)
from seek.evaluation.future_cohort import load_future_forecast_cohort
from seek.evaluation.future_rollout import (
    FUTURE_ROLLOUT_FORMAT_VERSION,
    _next_encounter_match,
    _sampling_manifest,
)
from seek.evaluation.progress import ProgressReporter
from seek.inference.batched_generation import GenerationRequest, GenerationResult
from seek.inference.grouped_seed_generation import generate_chunked_batch_grouped_seed
from seek.inference.loading import SeekModelBundle
from seek.inference.schemas import RolloutSamplingConfig

APPROX_GROUPED_NEXT_EXECUTION_VERSION = "seek-next-encounter-grouped-seed-approx-v1"
APPROX_GROUPED_NEXT_WINDOW_VERSION = "seek-next-encounter-grouped-seed-window-v1"
DEFAULT_GENERATION_BATCH_SIZE = 64
DEFAULT_GENERATION_WINDOW_SIZE = 4096


def _require_neutral_sampling(config: RolloutSamplingConfig) -> None:
    if not bool(config.do_sample):
        raise ValueError("Approximate grouped next-encounter backend requires sampling")
    if (
        float(config.temperature) != 1.0
        or float(config.top_p) != 1.0
        or int(config.top_k) != 0
        or float(config.repetition_penalty) != 1.0
    ):
        raise ValueError(
            "Approximate grouped next-encounter backend requires temperature=1, "
            "top_p=1, top_k=0, repetition_penalty=1"
        )


def _groups(total: int, target: int) -> list[int]:
    if total < 0 or target < 1:
        raise ValueError("invalid group geometry")
    result: list[int] = []
    remaining = int(total)
    while remaining:
        size = min(int(target), remaining)
        result.append(size)
        remaining -= size
    return result


@dataclass(slots=True)
class _GroupResult:
    results: list[GenerationResult]
    attempted_sizes: list[int]
    successful_sizes: list[int]
    oom_count: int
    runtime_seconds: float
    successful_runtime_seconds: float
    oom_runtime_seconds: float


def _merge(parts: Sequence[_GroupResult]) -> _GroupResult:
    return _GroupResult(
        results=[row for part in parts for row in part.results],
        attempted_sizes=[value for part in parts for value in part.attempted_sizes],
        successful_sizes=[value for part in parts for value in part.successful_sizes],
        oom_count=sum(part.oom_count for part in parts),
        runtime_seconds=sum(part.runtime_seconds for part in parts),
        successful_runtime_seconds=sum(part.successful_runtime_seconds for part in parts),
        oom_runtime_seconds=sum(part.oom_runtime_seconds for part in parts),
    )


def _generate_group(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    matcher: Callable[[GenerationRequest, tuple[int, ...]], tuple[int, str, bool] | None],
    oom_backoff: bool,
) -> _GroupResult:
    import torch

    if not requests:
        return _GroupResult([], [], [], 0, 0.0, 0.0, 0.0)

    size = len(requests)
    started = time.perf_counter()
    try:
        generated = generate_chunked_batch_grouped_seed(
            bundle=bundle,
            requests=requests,
            config=sampling,
            chunk_new_tokens=int(chunk_new_tokens),
            batch_size=size,
            matcher=matcher,
        )
    except torch.OutOfMemoryError:
        elapsed = time.perf_counter() - started
        if not oom_backoff or bundle.device.type != "cuda" or size <= 1:
            raise
        gc.collect()
        torch.cuda.empty_cache()
        child_target = max(1, size // 2)
        parts: list[_GroupResult] = []
        offset = 0
        for child_size in _groups(size, child_target):
            child = requests[offset : offset + child_size]
            offset += child_size
            parts.append(
                _generate_group(
                    bundle=bundle,
                    requests=child,
                    sampling=sampling,
                    chunk_new_tokens=chunk_new_tokens,
                    matcher=matcher,
                    oom_backoff=oom_backoff,
                )
            )
        merged = _merge(parts)
        merged.attempted_sizes.insert(0, size)
        merged.oom_count += 1
        merged.runtime_seconds += elapsed
        merged.oom_runtime_seconds += elapsed
        return merged

    elapsed = time.perf_counter() - started
    return _GroupResult(
        results=list(generated),
        attempted_sizes=[size],
        successful_sizes=[size],
        oom_count=0,
        runtime_seconds=elapsed,
        successful_runtime_seconds=elapsed,
        oom_runtime_seconds=0.0,
    )


def _generate_window(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    target_batch_size: int,
    matcher: Callable[[GenerationRequest, tuple[int, ...]], tuple[int, str, bool] | None],
    oom_backoff: bool,
) -> _GroupResult:
    parts: list[_GroupResult] = []
    offset = 0
    for size in _groups(len(requests), int(target_batch_size)):
        group = requests[offset : offset + size]
        offset += size
        parts.append(
            _generate_group(
                bundle=bundle,
                requests=group,
                sampling=sampling,
                chunk_new_tokens=chunk_new_tokens,
                matcher=matcher,
                oom_backoff=oom_backoff,
            )
        )
    return _merge(parts)


def run_approx_grouped_next_encounter_rollouts(
    *,
    bundle: SeekModelBundle,
    cohort_root: Path,
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    generation_batch_size: int = DEFAULT_GENERATION_BATCH_SIZE,
    generation_window_size: int = DEFAULT_GENERATION_WINDOW_SIZE,
    limit: int | None = None,
    progress: ProgressReporter | None = None,
    output_root: Path,
    restart: bool = False,
    oom_backoff: bool = True,
) -> dict[str, Any]:
    """Generate resumable approximate next-encounter rollouts."""

    _require_neutral_sampling(sampling)
    if chunk_new_tokens < 1 or generation_batch_size < 1 or generation_window_size < 1:
        raise ValueError("chunk/batch/window sizes must be positive")

    root = Path(output_root).resolve()
    if restart and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    if str(cohort_manifest.get("task")) != "next_encounter":
        raise ValueError("Approximate grouped runner requires a next_encounter cohort")
    if limit is not None:
        if int(limit) < 1:
            raise ValueError("limit must be positive")
        cases = cases[: int(limit)]

    batch_ceiling = min(int(generation_batch_size), int(generation_window_size))
    sampling_manifest = _sampling_manifest(
        sampling,
        chunk_new_tokens=int(chunk_new_tokens),
        task="next_encounter",
    )
    execution = batched_execution_metadata(
        bundle,
        generation_batch_size=batch_ceiling,
        generation_window_size=int(generation_window_size),
    )
    execution.update(
        {
            "generation_engine": APPROX_GROUPED_NEXT_EXECUTION_VERSION,
            "generation_sampling_backend": "grouped_seed_approx_v1",
            "generation_batch_layout": "case_major_fixed_draining",
            "generation_batch_size_policy": (
                "fixed_ceiling_split_on_oom_v1" if oom_backoff else "fixed_ceiling_v1"
            ),
            "requested_generation_batch_size": int(generation_batch_size),
            "maximum_generation_batch_size": int(batch_ceiling),
            "metric_qualification_reference": {
                "model_run": "seek-t-full-8192-v1",
                "artifact": "step_00001500",
                "cases": 128,
                "rollouts": 4096,
                "token_mismatch_fraction": 0.015381,
                "probability_mean_absolute_delta": 0.000285,
                "max_abs_mean_brier_delta": 0.000355,
            },
        }
    )

    state = {
        "format_version": APPROX_GROUPED_NEXT_EXECUTION_VERSION,
        "task": "next_encounter",
        "cohort_name": cohort_manifest["name"],
        "cohort_identity": cohort_manifest["cohort_identity"],
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "sampling": sampling_manifest,
        "execution": execution,
        "limit": None if limit is None else int(limit),
    }
    state_path = root / "approx_grouped_rollout_state.json"
    if state_path.exists():
        observed = json.loads(state_path.read_text(encoding="utf-8"))
        mismatches = [key for key, value in state.items() if observed.get(key) != value]
        if mismatches:
            raise ValueError(
                "Existing approximate grouped rollout output is incompatible: "
                + ", ".join(mismatches)
            )
    else:
        _atomic_write_json(state_path, state)

    units: list[tuple[dict[str, Any], int]] = []
    for case in cases:
        for rollout_id in range(int(sampling.num_rollouts)):
            units.append((case, rollout_id))
    window_count = math.ceil(len(units) / int(generation_window_size)) if units else 0

    def matcher(request: GenerationRequest, generated: tuple[int, ...]):
        del request
        return _next_encounter_match(generated, vocabulary=bundle.vocabulary)

    if progress is not None:
        progress.reset(label="future-rollout/next_encounter/grouped-approx")

    completed_units = 0
    reused_windows = 0
    runtime_current = 0.0
    total_oom_retries = 0
    all_attempted: list[int] = []
    window_group_sizes: list[list[int]] = []

    for window_index in range(window_count):
        start = window_index * int(generation_window_size)
        stop = min(len(units), start + int(generation_window_size))
        window_units = units[start:stop]
        manifest_path = _window_manifest_path(root, window_index)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = (
                APPROX_GROUPED_NEXT_WINDOW_VERSION,
                window_index,
                start,
                stop,
                state["cohort_identity"],
                execution,
            )
            observed = (
                manifest.get("format_version"),
                manifest.get("window_index"),
                manifest.get("unit_start"),
                manifest.get("unit_stop"),
                manifest.get("cohort_identity"),
                manifest.get("execution"),
            )
            if observed != expected:
                raise ValueError(f"Incompatible completed generation window: {manifest_path}")
            groups = [int(value) for value in manifest.get("successful_generation_group_sizes", [])]
            window_group_sizes.append(groups)
            all_attempted.extend(
                int(value) for value in manifest.get("attempted_generation_batch_sizes", groups)
            )
            total_oom_retries += int(manifest.get("oom_retry_count") or 0)
            completed_units += len(window_units)
            reused_windows += 1
            if progress is not None:
                progress.progress(
                    completed_units,
                    len(units),
                    message=f"reused window {window_index + 1}/{window_count}",
                )
            continue

        case_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        requests: list[GenerationRequest] = []
        for case, rollout_id in window_units:
            key = (str(case["evaluation_case_id"]), int(rollout_id))
            case_by_key[key] = case
            requests.append(
                GenerationRequest(
                    request_id=key,
                    prompt_token_ids=tuple(int(value) for value in case["prompt_token_ids"]),
                    seed=int(sampling.base_seed) + int(rollout_id),
                )
            )

        drain = _generate_window(
            bundle=bundle,
            requests=requests,
            sampling=sampling,
            chunk_new_tokens=int(chunk_new_tokens),
            target_batch_size=int(batch_ceiling),
            matcher=matcher,
            oom_backoff=bool(oom_backoff),
        )
        runtime_current += drain.runtime_seconds
        total_oom_retries += drain.oom_count
        all_attempted.extend(drain.attempted_sizes)
        window_group_sizes.append([int(value) for value in drain.successful_sizes])

        rollout_rows: list[dict[str, Any]] = []
        event_rows: list[dict[str, Any]] = []
        for result in drain.results:
            case = case_by_key[result.request_id]
            rollout, events = _result_payload(
                result,
                case=case,
                task="next_encounter",
                vocabulary=bundle.vocabulary,
            )
            rollout_rows.append(rollout)
            event_rows.extend(events)
        if len(rollout_rows) != len(window_units):
            raise RuntimeError(
                f"Window {window_index} returned {len(rollout_rows)} rollouts "
                f"for {len(window_units)} requests"
            )

        _write_window(
            root,
            window_index,
            rollout_rows=rollout_rows,
            event_rows=event_rows,
            manifest={
                "format_version": APPROX_GROUPED_NEXT_WINDOW_VERSION,
                "window_index": int(window_index),
                "unit_start": int(start),
                "unit_stop": int(stop),
                "cohort_identity": state["cohort_identity"],
                "execution": execution,
                "requested_generation_batch_size": int(generation_batch_size),
                "resolved_generation_batch_size": int(
                    max(drain.successful_sizes) if drain.successful_sizes else 1
                ),
                "successful_generation_group_sizes": [
                    int(value) for value in drain.successful_sizes
                ],
                "attempted_generation_batch_sizes": [
                    int(value) for value in drain.attempted_sizes
                ],
                "oom_retry_count": int(drain.oom_count),
                "runtime_seconds": float(drain.runtime_seconds),
                "successful_generation_runtime_seconds": float(
                    drain.successful_runtime_seconds
                ),
                "oom_retry_runtime_seconds": float(drain.oom_runtime_seconds),
            },
        )
        completed_units += len(window_units)
        if progress is not None:
            progress.progress(
                completed_units,
                len(units),
                message=(
                    f"window {window_index + 1}/{window_count}; "
                    f"groups={drain.successful_sizes}; retries={drain.oom_count}"
                ),
                force=True,
            )

    manifests = [
        json.loads(_window_manifest_path(root, index).read_text(encoding="utf-8"))
        for index in range(window_count)
    ]
    rollout_parts = [
        _window_root(root, index) / manifests[index]["files"]["rollouts"]
        for index in range(window_count)
    ]
    event_parts = [
        _window_root(root, index) / manifests[index]["files"]["events"]
        for index in range(window_count)
    ]
    rollout_path = root / "future_rollouts.parquet"
    event_path = root / "future_events.parquet"
    _concat_parquets(rollout_parts, rollout_path)
    _concat_parquets(event_parts, event_path)

    rollout_count = sum(int(row["rollout_count"]) for row in manifests)
    event_count = sum(int(row["event_count"]) for row in manifests)
    total_runtime = sum(float(row.get("runtime_seconds") or 0.0) for row in manifests)
    resolved_batch = max(
        (max(groups) for groups in window_group_sizes if groups),
        default=1,
    )

    final_execution = dict(execution)
    final_execution["resolved_generation_batch_size"] = int(resolved_batch)
    final_manifest = {
        "format_version": FUTURE_ROLLOUT_FORMAT_VERSION,
        "task": "next_encounter",
        "cohort": {
            "name": cohort_manifest["name"],
            "identity": cohort_manifest["cohort_identity"],
            "case_count": len(cases),
            "source_case_count": len(cases),
        },
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "sampling": sampling_manifest,
        "execution": final_execution,
        "runtime_seconds": float(total_runtime),
        "invocation_runtime_seconds": float(runtime_current),
        "cohort_outcome_rows": len(outcomes),
        "work": {
            "generation_engine": APPROX_GROUPED_NEXT_EXECUTION_VERSION,
            "generation_sampling_backend": "grouped_seed_approx_v1",
            "generation_batch_size_policy": execution["generation_batch_size_policy"],
            "requested_generation_batch_size": int(generation_batch_size),
            "maximum_generation_batch_size": int(batch_ceiling),
            "resolved_generation_batch_size": int(resolved_batch),
            "window_generation_group_sizes": window_group_sizes,
            "attempted_generation_batch_sizes": all_attempted,
            "oom_retry_count": int(total_oom_retries),
            "generation_window_size": int(generation_window_size),
            "window_count": int(window_count),
            "reused_windows": int(reused_windows),
        },
        "rollout_count": int(rollout_count),
        "event_count": int(event_count),
        "files": {
            "rollouts": rollout_path.name,
            "events": event_path.name,
        },
    }
    manifest_path = root / "future_rollout_manifest.json"
    _atomic_write_json(manifest_path, final_manifest)

    complete_state = dict(state)
    complete_state.update(
        {
            "status": "complete",
            "window_count": int(window_count),
            "rollout_count": int(rollout_count),
            "event_count": int(event_count),
            "resolved_generation_batch_size": int(resolved_batch),
            "oom_retry_count": int(total_oom_retries),
        }
    )
    _atomic_write_json(state_path, complete_state)

    return {
        "manifest": manifest_path,
        "rollouts": rollout_path,
        "events": event_path,
        "rollout_count": int(rollout_count),
        "event_count": int(event_count),
        "runtime_seconds": float(total_runtime),
        "invocation_runtime_seconds": float(runtime_current),
        "reused_windows": int(reused_windows),
        "requested_generation_batch_size": int(generation_batch_size),
        "resolved_generation_batch_size": int(resolved_batch),
        "oom_retry_count": int(total_oom_retries),
        "window_generation_group_sizes": window_group_sizes,
    }
