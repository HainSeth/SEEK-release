"""Adaptive high-throughput future rollouts with draining CUDA batches.

The executor treats generation batch size as an execution-tuning parameter.  A
window is processed as one or more *draining* groups: every request in a group
starts together and no new requests refill slots as trajectories finish.  This
avoids the pathological long-context padding behavior observed with a smaller
continuously refilled batch.

When a draining group OOMs on CUDA, only that unfinished group is split and
retried.  Once a stable group size has been learned, later windows periodically
probe upward.  Failed probes fall back to the known-good size and increase the
probe cooldown; successful probes become the new stable size.
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from seek.evaluation.batched_future_rollout import (
    BATCHED_FUTURE_EXECUTION_VERSION,
    BATCHED_WINDOW_FORMAT_VERSION,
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
    _disease_outcome_match,
    _horizon_match,
    _next_encounter_match,
    _sampling_manifest,
)
from seek.evaluation.progress import ProgressReporter
from seek.inference.batched_generation import (
    GenerationRequest,
    GenerationResult,
    generate_chunked_batch,
)
from seek.inference.loading import SeekModelBundle
from seek.inference.schemas import RolloutSamplingConfig

ADAPTIVE_BATCH_POLICY = "draining_split_probe_v2"
DEFAULT_PROBE_GROWTH = 1.5
DEFAULT_PROBE_COOLDOWN = 2
MAX_PROBE_COOLDOWN = 16


def _next_batch_size(current: int) -> int:
    """Halve a failed batch size while keeping one trajectory as the floor."""

    current = int(current)
    if current < 1:
        raise ValueError("batch size must be positive")
    return max(1, current // 2)


def _next_probe_size(current: int, maximum: int, *, growth: float = DEFAULT_PROBE_GROWTH) -> int:
    """Return a strictly larger probe size capped at the configured maximum."""

    current = int(current)
    maximum = int(maximum)
    if current < 1 or maximum < 1:
        raise ValueError("batch sizes must be positive")
    if current >= maximum:
        return maximum
    candidate = max(current + 1, int(math.ceil(current * float(growth))))
    return min(maximum, candidate)


def _next_probe_cooldown(current: int) -> int:
    """Exponentially reduce probe frequency after repeated failed probes."""

    current = max(1, int(current))
    return min(MAX_PROBE_COOLDOWN, current * 2)


def _group_sizes(total: int, target: int) -> list[int]:
    """Partition a window into draining groups with no refill between groups."""

    total = int(total)
    target = int(target)
    if total < 0:
        raise ValueError("total must be nonnegative")
    if target < 1:
        raise ValueError("target must be positive")
    groups: list[int] = []
    remaining = total
    while remaining:
        size = min(target, remaining)
        groups.append(size)
        remaining -= size
    return groups


@dataclass(slots=True)
class _DrainResult:
    results: list[GenerationResult]
    successful_group_sizes: list[int]
    attempted_group_sizes: list[int]
    oom_count: int
    runtime_seconds: float
    successful_runtime_seconds: float
    oom_runtime_seconds: float


def _merge_drain_results(parts: Sequence[_DrainResult]) -> _DrainResult:
    return _DrainResult(
        results=[result for part in parts for result in part.results],
        successful_group_sizes=[size for part in parts for size in part.successful_group_sizes],
        attempted_group_sizes=[size for part in parts for size in part.attempted_group_sizes],
        oom_count=sum(part.oom_count for part in parts),
        runtime_seconds=sum(part.runtime_seconds for part in parts),
        successful_runtime_seconds=sum(part.successful_runtime_seconds for part in parts),
        oom_runtime_seconds=sum(part.oom_runtime_seconds for part in parts),
    )


def _generate_draining_group(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    config: RolloutSamplingConfig,
    chunk_new_tokens: int,
    matcher: Callable[[GenerationRequest, tuple[int, ...]], tuple[int, str, bool] | None],
    oom_backoff: bool,
    fallback_batch_size: int | None,
    progress: ProgressReporter | None,
    window_index: int,
    window_count: int,
) -> _DrainResult:
    """Generate one draining group, splitting only this group after CUDA OOM."""

    import torch

    if not requests:
        return _DrainResult([], [], [], 0, 0.0, 0.0, 0.0)

    size = len(requests)
    started = time.perf_counter()
    try:
        results = generate_chunked_batch(
            bundle=bundle,
            requests=requests,
            config=config,
            chunk_new_tokens=chunk_new_tokens,
            # Critical: batch == request count means no pending queue can refill
            # freed slots.  The group only shrinks as trajectories terminate.
            batch_size=size,
            matcher=matcher,
        )
    except torch.OutOfMemoryError:
        elapsed = time.perf_counter() - started
        if not oom_backoff or bundle.device.type != "cuda" or size <= 1:
            raise

        gc.collect()
        torch.cuda.empty_cache()

        if fallback_batch_size is not None and 0 < int(fallback_batch_size) < size:
            child_target = int(fallback_batch_size)
            reason = f"known-good batch={child_target}"
        else:
            child_target = _next_batch_size(size)
            reason = f"split batch={child_target}"

        if progress is not None:
            progress.message(
                f"CUDA OOM in window {window_index + 1}/{window_count} "
                f"for draining batch={size}; retrying unfinished group via {reason}"
            )

        parts: list[_DrainResult] = []
        offset = 0
        for child_size in _group_sizes(size, child_target):
            child = requests[offset : offset + child_size]
            offset += child_size
            parts.append(
                _generate_draining_group(
                    bundle=bundle,
                    requests=child,
                    config=config,
                    chunk_new_tokens=chunk_new_tokens,
                    matcher=matcher,
                    oom_backoff=oom_backoff,
                    # Once the group is at or below the fallback, another OOM
                    # means the known-good size is no longer safe for this harder
                    # group, so recursive calls halve normally.
                    fallback_batch_size=(
                        None
                        if fallback_batch_size is None or child_size <= int(fallback_batch_size)
                        else int(fallback_batch_size)
                    ),
                    progress=progress,
                    window_index=window_index,
                    window_count=window_count,
                )
            )
        merged = _merge_drain_results(parts)
        merged.attempted_group_sizes.insert(0, size)
        merged.oom_count += 1
        merged.runtime_seconds += elapsed
        merged.oom_runtime_seconds += elapsed
        return merged

    elapsed = time.perf_counter() - started
    return _DrainResult(
        results=list(results),
        successful_group_sizes=[size],
        attempted_group_sizes=[size],
        oom_count=0,
        runtime_seconds=elapsed,
        successful_runtime_seconds=elapsed,
        oom_runtime_seconds=0.0,
    )


def _generate_draining_window(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    config: RolloutSamplingConfig,
    chunk_new_tokens: int,
    target_batch_size: int,
    matcher: Callable[[GenerationRequest, tuple[int, ...]], tuple[int, str, bool] | None],
    oom_backoff: bool,
    fallback_batch_size: int | None,
    progress: ProgressReporter | None,
    window_index: int,
    window_count: int,
) -> _DrainResult:
    """Generate a whole window as sequential draining groups."""

    parts: list[_DrainResult] = []
    offset = 0
    for size in _group_sizes(len(requests), target_batch_size):
        group = requests[offset : offset + size]
        offset += size
        parts.append(
            _generate_draining_group(
                bundle=bundle,
                requests=group,
                config=config,
                chunk_new_tokens=chunk_new_tokens,
                matcher=matcher,
                oom_backoff=oom_backoff,
                fallback_batch_size=fallback_batch_size,
                progress=progress,
                window_index=window_index,
                window_count=window_count,
            )
        )
    return _merge_drain_results(parts)


def run_adaptive_batched_future_forecast_rollouts(
    *,
    bundle: SeekModelBundle,
    cohort_root: Path,
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    generation_batch_size: int | None,
    generation_window_size: int = 4096,
    limit: int | None = None,
    progress: ProgressReporter | None = None,
    output_root: Path,
    restart: bool = False,
    oom_backoff: bool = True,
    probe_growth: float = DEFAULT_PROBE_GROWTH,
    probe_cooldown: int = DEFAULT_PROBE_COOLDOWN,
) -> dict[str, Any]:
    """Generate resumable future rollouts with draining split/backoff/probing."""

    import shutil

    if generation_window_size < 1:
        raise ValueError("generation_window_size must be positive")
    if chunk_new_tokens < 1:
        raise ValueError("chunk_new_tokens must be positive")
    if probe_growth <= 1.0:
        raise ValueError("probe_growth must be greater than one")
    if probe_cooldown < 1:
        raise ValueError("probe_cooldown must be positive")

    requested_batch_size = int(
        generation_window_size if generation_batch_size is None else generation_batch_size
    )
    if requested_batch_size < 1:
        raise ValueError("generation_batch_size must be positive")
    maximum_batch_size = min(requested_batch_size, int(generation_window_size))

    root = Path(output_root).resolve()
    if restart and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:limit]

    task = str(cohort_manifest["task"])
    parameters = cohort_manifest.get("parameters") or {}
    horizons = [int(value) for value in parameters.get("horizons_days", [])]
    max_horizon = max(horizons) if horizons else None
    horizon_seconds = None if max_horizon is None else float(max_horizon) * 86400.0
    outcome_prefixes = tuple(
        str(value) for value in parameters.get("outcome_code_prefixes", []) or []
    )
    outcome_exact_codes = tuple(
        str(value) for value in parameters.get("outcome_exact_codes", []) or []
    )

    sampling_manifest = _sampling_manifest(
        sampling,
        chunk_new_tokens=chunk_new_tokens,
        task=task,
    )
    execution = batched_execution_metadata(
        bundle,
        generation_batch_size=maximum_batch_size,
        generation_window_size=generation_window_size,
    )
    execution.update(
        {
            "requested_generation_batch_size": requested_batch_size,
            "maximum_generation_batch_size": maximum_batch_size,
            "generation_batch_size_policy": (
                ADAPTIVE_BATCH_POLICY if oom_backoff else "fixed_draining_v1"
            ),
            "probe_growth": float(probe_growth),
            "initial_probe_cooldown_windows": int(probe_cooldown),
            "maximum_probe_cooldown_windows": int(MAX_PROBE_COOLDOWN),
        }
    )

    state = {
        "format_version": BATCHED_FUTURE_EXECUTION_VERSION,
        "task": task,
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
    state_path = root / "batched_rollout_state.json"
    if state_path.exists():
        observed = json.loads(state_path.read_text(encoding="utf-8"))
        mismatches = [key for key, value in state.items() if observed.get(key) != value]
        if mismatches:
            raise ValueError(
                "Existing adaptive batched rollout output is incompatible with this invocation: "
                + ", ".join(mismatches)
            )
    else:
        _atomic_write_json(state_path, state)

    units: list[tuple[dict[str, Any], int]] = []
    for case in cases:
        for rollout_id in range(int(sampling.num_rollouts)):
            units.append((case, rollout_id))
    window_count = math.ceil(len(units) / generation_window_size) if units else 0

    def matcher(request: GenerationRequest, generated: tuple[int, ...]):
        if task == "next_encounter":
            return _next_encounter_match(generated, vocabulary=bundle.vocabulary)
        if horizon_seconds is None:
            raise ValueError(f"{task} requires a horizon")
        horizon_match = _horizon_match(
            generated,
            vocabulary=bundle.vocabulary,
            horizon_seconds=horizon_seconds,
        )
        if task != "disease_risk":
            return horizon_match
        outcome_match = _disease_outcome_match(
            generated_token_ids=generated,
            vocabulary=bundle.vocabulary,
            outcome_prefixes=outcome_prefixes,
            outcome_exact_codes=outcome_exact_codes,
            horizon_seconds=horizon_seconds,
        )
        candidates = [value for value in (horizon_match, outcome_match) if value is not None]
        return min(candidates, key=lambda value: value[0]) if candidates else None

    completed_units = 0
    reused_windows = 0
    runtime_current = 0.0
    stable_batch_size = maximum_batch_size
    has_known_good = False
    clean_windows = 0
    current_probe_cooldown = int(probe_cooldown)
    total_oom_retries = 0
    probe_attempt_count = 0
    probe_oom_count = 0
    all_attempted_batch_sizes: list[int] = []
    window_batch_sizes: list[int] = []
    window_group_sizes: list[list[int]] = []

    if progress is not None:
        progress.reset(label=f"future-rollout/{task}/adaptive-batched")

    for window_index in range(window_count):
        start = window_index * generation_window_size
        stop = min(len(units), start + generation_window_size)
        window_units = units[start:stop]
        manifest_path = _window_manifest_path(root, window_index)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_keys = (
                BATCHED_WINDOW_FORMAT_VERSION,
                window_index,
                start,
                stop,
                state["cohort_identity"],
                execution,
            )
            observed_keys = (
                manifest.get("format_version"),
                manifest.get("window_index"),
                manifest.get("unit_start"),
                manifest.get("unit_stop"),
                manifest.get("cohort_identity"),
                manifest.get("execution"),
            )
            if observed_keys != expected_keys:
                raise ValueError(f"Incompatible completed generation window: {manifest_path}")

            stable_batch_size = int(
                manifest.get("controller_stable_batch_size_after")
                or manifest.get("resolved_generation_batch_size")
                or stable_batch_size
            )
            has_known_good = True
            clean_windows = int(manifest.get("controller_clean_windows_after") or 0)
            current_probe_cooldown = int(
                manifest.get("controller_probe_cooldown_after") or probe_cooldown
            )
            resolved = int(manifest.get("resolved_generation_batch_size") or stable_batch_size)
            groups = [int(value) for value in manifest.get("successful_generation_group_sizes", [resolved])]
            window_batch_sizes.append(resolved)
            window_group_sizes.append(groups)
            total_oom_retries += int(manifest.get("oom_retry_count") or 0)
            probe_attempt_count += int(bool(manifest.get("was_probe")))
            probe_oom_count += int(bool(manifest.get("probe_failed")))
            all_attempted_batch_sizes.extend(
                int(value) for value in manifest.get("attempted_generation_batch_sizes", groups)
            )
            completed_units += len(window_units)
            reused_windows += 1
            if progress is not None:
                progress.progress(
                    completed_units,
                    len(units),
                    message=(
                        f"reused window {window_index + 1}/{window_count}, "
                        f"stable={stable_batch_size}"
                    ),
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

        was_probe = False
        target_batch_size = min(stable_batch_size, len(requests))
        if (
            oom_backoff
            and has_known_good
            and stable_batch_size < maximum_batch_size
            and clean_windows >= current_probe_cooldown
        ):
            target_batch_size = min(
                len(requests),
                _next_probe_size(
                    stable_batch_size,
                    maximum_batch_size,
                    growth=probe_growth,
                ),
            )
            was_probe = target_batch_size > stable_batch_size
            if was_probe:
                probe_attempt_count += 1

        fallback = stable_batch_size if was_probe and has_known_good else None
        drain = _generate_draining_window(
            bundle=bundle,
            requests=requests,
            config=sampling,
            chunk_new_tokens=chunk_new_tokens,
            target_batch_size=target_batch_size,
            matcher=matcher,
            oom_backoff=oom_backoff,
            fallback_batch_size=fallback,
            progress=progress,
            window_index=window_index,
            window_count=window_count,
        )
        runtime_current += drain.runtime_seconds
        total_oom_retries += drain.oom_count
        all_attempted_batch_sizes.extend(drain.attempted_group_sizes)

        probe_failed = bool(was_probe and drain.oom_count > 0)
        if probe_failed:
            probe_oom_count += 1
            clean_windows = 0
            current_probe_cooldown = _next_probe_cooldown(current_probe_cooldown)
            # Keep the prior known-good stable size.  The failed probe may have
            # completed via smaller draining groups, but it does not redefine
            # the controller's stable target.
        elif was_probe:
            stable_batch_size = target_batch_size
            has_known_good = True
            clean_windows = 0
            current_probe_cooldown = int(probe_cooldown)
        elif drain.oom_count > 0:
            stable_batch_size = max(1, min(drain.successful_group_sizes))
            has_known_good = True
            clean_windows = 0
            current_probe_cooldown = int(probe_cooldown)
        else:
            stable_batch_size = target_batch_size
            has_known_good = True
            clean_windows += 1

        resolved_batch = max(drain.successful_group_sizes) if drain.successful_group_sizes else 1
        window_batch_sizes.append(int(resolved_batch))
        window_group_sizes.append([int(value) for value in drain.successful_group_sizes])

        rollout_rows: list[dict[str, Any]] = []
        event_rows: list[dict[str, Any]] = []
        for result in drain.results:
            case = case_by_key[result.request_id]
            rollout, events = _result_payload(
                result,
                case=case,
                task=task,
                vocabulary=bundle.vocabulary,
            )
            rollout_rows.append(rollout)
            event_rows.extend(events)
        if len(rollout_rows) != len(window_units):
            raise RuntimeError(
                f"Generation window {window_index} returned {len(rollout_rows)} "
                f"rollouts for {len(window_units)} requests"
            )

        _write_window(
            root,
            window_index,
            rollout_rows=rollout_rows,
            event_rows=event_rows,
            manifest={
                "format_version": BATCHED_WINDOW_FORMAT_VERSION,
                "window_index": int(window_index),
                "unit_start": int(start),
                "unit_stop": int(stop),
                "cohort_identity": state["cohort_identity"],
                "execution": execution,
                "requested_generation_batch_size": requested_batch_size,
                "target_generation_batch_size": int(target_batch_size),
                "resolved_generation_batch_size": int(resolved_batch),
                "successful_generation_group_sizes": [
                    int(value) for value in drain.successful_group_sizes
                ],
                "attempted_generation_batch_sizes": [
                    int(value) for value in drain.attempted_group_sizes
                ],
                "oom_retry_count": int(drain.oom_count),
                "was_probe": bool(was_probe),
                "probe_failed": bool(probe_failed),
                "controller_stable_batch_size_after": int(stable_batch_size),
                "controller_clean_windows_after": int(clean_windows),
                "controller_probe_cooldown_after": int(current_probe_cooldown),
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
                    f"window {window_index + 1}/{window_count}, target={target_batch_size}, "
                    f"groups={drain.successful_group_sizes}, stable={stable_batch_size}, "
                    f"retries={drain.oom_count}, probe={was_probe}"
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

    rollout_count = sum(int(manifest["rollout_count"]) for manifest in manifests)
    event_count = sum(int(manifest["event_count"]) for manifest in manifests)
    total_runtime = sum(float(manifest.get("runtime_seconds") or 0.0) for manifest in manifests)

    final_execution = dict(execution)
    final_execution["resolved_generation_batch_size"] = int(stable_batch_size)
    final_manifest = {
        "format_version": FUTURE_ROLLOUT_FORMAT_VERSION,
        "task": task,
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
            "generation_engine": BATCHED_FUTURE_EXECUTION_VERSION,
            "generation_batch_size_policy": execution["generation_batch_size_policy"],
            "requested_generation_batch_size": requested_batch_size,
            "maximum_generation_batch_size": maximum_batch_size,
            "resolved_generation_batch_size": int(stable_batch_size),
            "window_generation_batch_sizes": window_batch_sizes,
            "window_generation_group_sizes": window_group_sizes,
            "attempted_generation_batch_sizes": all_attempted_batch_sizes,
            "oom_retry_count": int(total_oom_retries),
            "probe_attempt_count": int(probe_attempt_count),
            "probe_oom_count": int(probe_oom_count),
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
            "resolved_generation_batch_size": int(stable_batch_size),
            "oom_retry_count": int(total_oom_retries),
            "probe_attempt_count": int(probe_attempt_count),
            "probe_oom_count": int(probe_oom_count),
        }
    )
    _atomic_write_json(state_path, complete_state)

    return {
        "manifest": manifest_path,
        "rollouts": rollout_path,
        "events": event_path,
        "rollout_count": rollout_count,
        "event_count": event_count,
        "runtime_seconds": total_runtime,
        "invocation_runtime_seconds": runtime_current,
        "reused_windows": reused_windows,
        "requested_generation_batch_size": requested_batch_size,
        "resolved_generation_batch_size": int(stable_batch_size),
        "oom_retry_count": total_oom_retries,
        "probe_attempt_count": probe_attempt_count,
        "probe_oom_count": probe_oom_count,
        "window_generation_batch_sizes": window_batch_sizes,
        "window_generation_group_sizes": window_group_sizes,
    }
