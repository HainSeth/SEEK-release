"""Optimized disease-risk generation and rollout-sufficient-stat evaluation.

The frozen SEEK v1.0.2 disease-risk task has two properties that allow a much
cheaper execution backend without changing the scientific estimand:

* sampling uses ``base_seed + rollout_id`` across cases, so rows with the same
  rollout id share an identical RNG stream;
* generation stops at the first incident target outcome, so disease positivity
  at a horizon is fully determined by ``stop_reason`` plus covered time.

This module keeps those task-specific optimizations isolated from next-encounter
and short-horizon forecasting.  It intentionally preserves generated token
sequences and all disease-scientific rollout fields while dropping auxiliary
next-encounter metadata and materialized clinical event rows.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.batched_future_rollout import (
    _atomic_write_json,
    _concat_parquets,
    _write_window,
    batched_execution_metadata,
)
from seek.evaluation.fast_future_match import FastDiseaseRiskMatcher
from seek.evaluation.future_cohort import load_future_forecast_cohort
from seek.evaluation.future_evaluation import (
    FUTURE_EVALUATION_FORMAT_VERSION,
    PROBABILITY_MODES,
    _binary_metrics,
    _bootstrap_mean,
    _future_case_brier_rows,
    write_future_forecast_evaluation,
    write_future_rollout_convergence,
)
from seek.evaluation.future_rollout import (
    FUTURE_ROLLOUT_FORMAT_VERSION,
    _sampling_manifest,
    generated_elapsed_seconds,
)
from seek.inference.batched_generation import GenerationRequest, GenerationResult
from seek.inference.grouped_seed_generation import generate_chunked_batch_grouped_seed
from seek.inference.loading import SeekModelBundle
from seek.inference.schemas import RolloutSamplingConfig

OPTIMIZED_DISEASE_EXECUTION_VERSION = "seek-optimized-disease-v1"
OPTIMIZED_DISEASE_WINDOW_VERSION = "seek-optimized-disease-window-v1"
OPTIMIZED_DISEASE_SAMPLING_BACKEND = "grouped-seed-exact-v1"
OPTIMIZED_DISEASE_MATCHER_BACKEND = "fast-disease-risk-v1"
OPTIMIZED_DISEASE_STORAGE = "rollout-sufficient-stats-v1"


def _neutral_sampling(config: RolloutSamplingConfig) -> bool:
    return bool(
        config.do_sample
        and float(config.temperature) == 1.0
        and float(config.top_p) == 1.0
        and int(config.top_k) == 0
        and float(config.repetition_penalty) == 1.0
    )


def _window_root(root: Path, index: int) -> Path:
    return root / "parts" / f"window-{int(index):05d}"


def _window_manifest_path(root: Path, index: int) -> Path:
    return _window_root(root, index) / "window_manifest.json"


def _group_sizes(total: int, target: int) -> list[int]:
    if total < 0 or target < 1:
        raise ValueError("invalid group size")
    result: list[int] = []
    remaining = int(total)
    while remaining:
        size = min(int(target), remaining)
        result.append(size)
        remaining -= size
    return result


@dataclass(slots=True)
class _GenerationGroupResult:
    results: list[GenerationResult]
    successful_group_sizes: list[int]
    attempted_group_sizes: list[int]
    failed_group_sizes: list[int]
    oom_count: int
    runtime_seconds: float


def _merge_group_results(parts: Sequence[_GenerationGroupResult]) -> _GenerationGroupResult:
    return _GenerationGroupResult(
        results=[row for part in parts for row in part.results],
        successful_group_sizes=[n for part in parts for n in part.successful_group_sizes],
        attempted_group_sizes=[n for part in parts for n in part.attempted_group_sizes],
        failed_group_sizes=[n for part in parts for n in part.failed_group_sizes],
        oom_count=sum(part.oom_count for part in parts),
        runtime_seconds=sum(part.runtime_seconds for part in parts),
    )


def _generate_group(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    matcher: Any,
    oom_backoff: bool,
) -> _GenerationGroupResult:
    import torch

    if not requests:
        return _GenerationGroupResult([], [], [], [], 0, 0.0)
    size = len(requests)
    started = time.perf_counter()
    try:
        results = generate_chunked_batch_grouped_seed(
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
        parts: list[_GenerationGroupResult] = []
        offset = 0
        for child_size in _group_sizes(size, child_target):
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
        merged = _merge_group_results(parts)
        merged.attempted_group_sizes.insert(0, size)
        merged.failed_group_sizes.insert(0, size)
        merged.oom_count += 1
        merged.runtime_seconds += elapsed
        return merged

    return _GenerationGroupResult(
        results=list(results),
        successful_group_sizes=[size],
        attempted_group_sizes=[size],
        failed_group_sizes=[],
        oom_count=0,
        runtime_seconds=time.perf_counter() - started,
    )


def _compact_rollout_row(
    result: GenerationResult,
    *,
    case: Mapping[str, Any],
    vocabulary: Any,
) -> dict[str, Any]:
    generated = tuple(int(v) for v in result.generated_token_ids)
    covered_seconds = generated_elapsed_seconds(generated, vocabulary=vocabulary)
    case_id, rollout_id = result.request_id
    return {
        "evaluation_case_id": str(case_id),
        "subject_id": int(case["subject_id"]),
        "selection_order": int(case["selection_order"]),
        "task": "disease_risk",
        "rollout_id": int(rollout_id),
        "seed": int(result.seed),
        "generated_token_count": len(generated),
        "stop_reason": str(result.stop_reason),
        "reached_requested_stop": bool(result.reached_requested_stop),
        "covered_representative_seconds": float(covered_seconds),
        "covered_representative_days": float(covered_seconds) / 86400.0,
        "logical_prompt_token_count": len(case["prompt_token_ids"]),
        "prompt_tokens_removed_max": int(result.prompt_tokens_removed_max),
        "used_sliding_window": bool(result.used_sliding_window),
        "wall_seconds": float(result.elapsed_seconds),
        # These generic future-rollout columns are irrelevant to disease risk.
        "predicted_next_encounter_type": None,
        "predicted_next_delay_days": None,
        "death_before_requested_boundary": str(result.stop_reason) == "death_before_horizon",
        "generated_token_ids": list(generated),
    }


def run_optimized_disease_rollouts(
    *,
    bundle: SeekModelBundle,
    cohort_root: Path,
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    generation_batch_size: int,
    generation_window_size: int,
    output_root: Path,
    limit: int | None = None,
    restart: bool = False,
    oom_backoff: bool = True,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Generate resumable compact disease-risk windows with adaptive OOM backoff."""

    import shutil

    if not _neutral_sampling(sampling):
        raise ValueError(
            "optimized disease generation requires do_sample=True, temperature=1, "
            "top_p=1, top_k=0, repetition_penalty=1"
        )
    if generation_batch_size < 1 or generation_window_size < 1:
        raise ValueError("generation batch/window sizes must be positive")

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    if str(cohort_manifest.get("task")) != "disease_risk":
        raise ValueError("optimized disease runner requires a disease_risk cohort")
    if limit is not None:
        if int(limit) < 1:
            raise ValueError("limit must be positive")
        cases = cases[: int(limit)]

    parameters = cohort_manifest.get("parameters") or {}
    horizons = [int(v) for v in parameters.get("horizons_days", [])]
    if not horizons:
        raise ValueError("disease cohort requires horizons_days")
    matcher_impl = FastDiseaseRiskMatcher(
        vocabulary=bundle.vocabulary,
        horizon_seconds=float(max(horizons)) * 86400.0,
        outcome_prefixes=tuple(str(v) for v in parameters.get("outcome_code_prefixes", []) or []),
        outcome_exact_codes=tuple(str(v) for v in parameters.get("outcome_exact_codes", []) or []),
    )

    def matcher(request: GenerationRequest, generated: tuple[int, ...]):
        del request
        return matcher_impl(generated)

    root = Path(output_root).resolve()
    if restart and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    maximum_batch_size = min(int(generation_batch_size), int(generation_window_size))
    sampling_manifest = _sampling_manifest(
        sampling,
        chunk_new_tokens=int(chunk_new_tokens),
        task="disease_risk",
    )
    execution = batched_execution_metadata(
        bundle,
        generation_batch_size=maximum_batch_size,
        generation_window_size=int(generation_window_size),
    )
    execution.update(
        {
            "generation_engine": OPTIMIZED_DISEASE_EXECUTION_VERSION,
            "sampling_backend": OPTIMIZED_DISEASE_SAMPLING_BACKEND,
            "matcher_backend": OPTIMIZED_DISEASE_MATCHER_BACKEND,
            "event_materialization": OPTIMIZED_DISEASE_STORAGE,
            "requested_generation_batch_size": int(generation_batch_size),
            "maximum_generation_batch_size": int(maximum_batch_size),
            "generation_batch_size_policy": "learned_oom_ceiling_v1" if oom_backoff else "fixed_v1",
        }
    )
    state = {
        "format_version": OPTIMIZED_DISEASE_EXECUTION_VERSION,
        "task": "disease_risk",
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
    state_path = root / "optimized_disease_state.json"
    if state_path.exists():
        observed_state = json.loads(state_path.read_text(encoding="utf-8"))
        mismatches = [key for key, value in state.items() if observed_state.get(key) != value]
        if mismatches:
            raise ValueError(
                "Existing optimized disease output is incompatible with this invocation: "
                + ", ".join(mismatches)
            )
    else:
        _atomic_write_json(state_path, state)

    units: list[tuple[dict[str, Any], int]] = [
        (case, rollout_id)
        for case in cases
        for rollout_id in range(int(sampling.num_rollouts))
    ]
    window_count = math.ceil(len(units) / int(generation_window_size)) if units else 0
    stable_batch_size = maximum_batch_size
    runtime_current = 0.0
    reused_windows = 0
    total_oom_retries = 0
    attempted_batch_sizes: list[int] = []
    successful_group_sizes: list[list[int]] = []

    if progress is not None:
        progress.reset(label="future-rollout/disease_risk/optimized")

    completed_units = 0
    for window_index in range(window_count):
        start = window_index * int(generation_window_size)
        stop = min(len(units), start + int(generation_window_size))
        window_units = units[start:stop]
        manifest_path = _window_manifest_path(root, window_index)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = (
                OPTIMIZED_DISEASE_WINDOW_VERSION,
                int(window_index),
                int(start),
                int(stop),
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
                raise ValueError(f"Incompatible completed optimized disease window: {manifest_path}")
            stable_batch_size = int(manifest.get("stable_batch_size_after") or stable_batch_size)
            total_oom_retries += int(manifest.get("oom_retry_count") or 0)
            attempted_batch_sizes.extend(int(v) for v in manifest.get("attempted_generation_batch_sizes", []))
            successful_group_sizes.append([int(v) for v in manifest.get("successful_generation_group_sizes", [])])
            reused_windows += 1
            completed_units += len(window_units)
            if progress is not None:
                progress.progress(completed_units, len(units), message=f"reused window {window_index + 1}/{window_count}")
            continue

        case_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        requests: list[GenerationRequest] = []
        for case, rollout_id in window_units:
            key = (str(case["evaluation_case_id"]), int(rollout_id))
            case_by_key[key] = case
            requests.append(
                GenerationRequest(
                    request_id=key,
                    prompt_token_ids=tuple(int(v) for v in case["prompt_token_ids"]),
                    seed=int(sampling.base_seed) + int(rollout_id),
                )
            )

        target = min(int(stable_batch_size), len(requests))
        parts: list[_GenerationGroupResult] = []
        offset = 0
        for size in _group_sizes(len(requests), target):
            group = requests[offset : offset + size]
            offset += size
            parts.append(
                _generate_group(
                    bundle=bundle,
                    requests=group,
                    sampling=sampling,
                    chunk_new_tokens=int(chunk_new_tokens),
                    matcher=matcher,
                    oom_backoff=bool(oom_backoff),
                )
            )
        generated = _merge_group_results(parts)
        runtime_current += generated.runtime_seconds
        total_oom_retries += generated.oom_count
        attempted_batch_sizes.extend(generated.attempted_group_sizes)
        successful_group_sizes.append([int(v) for v in generated.successful_group_sizes])

        if generated.failed_group_sizes:
            safe_from_failures = min(max(1, int(v) // 2) for v in generated.failed_group_sizes)
            stable_batch_size = min(stable_batch_size, safe_from_failures)
        else:
            stable_batch_size = target

        rollout_rows = [
            _compact_rollout_row(
                result,
                case=case_by_key[result.request_id],
                vocabulary=bundle.vocabulary,
            )
            for result in generated.results
        ]
        if len(rollout_rows) != len(window_units):
            raise RuntimeError(
                f"Optimized disease window returned {len(rollout_rows)} rollouts "
                f"for {len(window_units)} requests"
            )
        _write_window(
            root,
            window_index,
            rollout_rows=rollout_rows,
            event_rows=[],
            manifest={
                "format_version": OPTIMIZED_DISEASE_WINDOW_VERSION,
                "window_index": int(window_index),
                "unit_start": int(start),
                "unit_stop": int(stop),
                "cohort_identity": state["cohort_identity"],
                "execution": execution,
                "target_generation_batch_size": int(target),
                "stable_batch_size_after": int(stable_batch_size),
                "successful_generation_group_sizes": [int(v) for v in generated.successful_group_sizes],
                "attempted_generation_batch_sizes": [int(v) for v in generated.attempted_group_sizes],
                "oom_retry_count": int(generated.oom_count),
                "runtime_seconds": float(generated.runtime_seconds),
            },
        )
        completed_units += len(window_units)
        if progress is not None:
            progress.progress(
                completed_units,
                len(units),
                message=(
                    f"window {window_index + 1}/{window_count}; target={target}; "
                    f"stable={stable_batch_size}; retries={generated.oom_count}"
                ),
                force=True,
            )

    manifests = [
        json.loads(_window_manifest_path(root, index).read_text(encoding="utf-8"))
        for index in range(window_count)
    ]
    rollout_parts = [
        _window_root(root, index) / str(manifests[index]["files"]["rollouts"])
        for index in range(window_count)
    ]
    event_parts = [
        _window_root(root, index) / str(manifests[index]["files"]["events"])
        for index in range(window_count)
    ]
    rollout_path = root / "future_rollouts.parquet"
    event_path = root / "future_events.parquet"
    _concat_parquets(rollout_parts, rollout_path)
    _concat_parquets(event_parts, event_path)

    rollout_count = sum(int(row["rollout_count"]) for row in manifests)
    total_runtime = sum(float(row.get("runtime_seconds") or 0.0) for row in manifests)
    final_execution = dict(execution)
    final_execution["resolved_generation_batch_size"] = int(stable_batch_size)
    final_manifest = {
        "format_version": FUTURE_ROLLOUT_FORMAT_VERSION,
        "task": "disease_risk",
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
            "generation_engine": OPTIMIZED_DISEASE_EXECUTION_VERSION,
            "sampling_backend": OPTIMIZED_DISEASE_SAMPLING_BACKEND,
            "matcher_backend": OPTIMIZED_DISEASE_MATCHER_BACKEND,
            "event_materialization": OPTIMIZED_DISEASE_STORAGE,
            "requested_generation_batch_size": int(generation_batch_size),
            "resolved_generation_batch_size": int(stable_batch_size),
            "generation_window_size": int(generation_window_size),
            "window_count": int(window_count),
            "reused_windows": int(reused_windows),
            "oom_retry_count": int(total_oom_retries),
            "attempted_generation_batch_sizes": attempted_batch_sizes,
            "window_generation_group_sizes": successful_group_sizes,
        },
        "rollout_count": int(rollout_count),
        "event_count": 0,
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
            "event_count": 0,
            "resolved_generation_batch_size": int(stable_batch_size),
            "oom_retry_count": int(total_oom_retries),
        }
    )
    _atomic_write_json(state_path, complete_state)
    return {
        "manifest": manifest_path,
        "rollouts": rollout_path,
        "events": event_path,
        "rollout_count": int(rollout_count),
        "event_count": 0,
        "runtime_seconds": float(total_runtime),
        "invocation_runtime_seconds": float(runtime_current),
        "reused_windows": int(reused_windows),
        "requested_generation_batch_size": int(generation_batch_size),
        "resolved_generation_batch_size": int(stable_batch_size),
        "oom_retry_count": int(total_oom_retries),
    }


_DISEASE_EVAL_COLUMNS = (
    "evaluation_case_id",
    "rollout_id",
    "stop_reason",
    "death_before_requested_boundary",
    "covered_representative_days",
    "used_sliding_window",
)


def _load_compact_rollouts(
    rollout_root: Path,
    *,
    max_rollouts_per_case: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import polars as pl

    root = Path(rollout_root).resolve()
    if root.is_file():
        root = root.parent
    manifest = json.loads((root / "future_rollout_manifest.json").read_text(encoding="utf-8"))
    path = root / str((manifest.get("files") or {})["rollouts"])
    frame = pl.read_parquet(path, columns=list(_DISEASE_EVAL_COLUMNS)).sort(
        ["evaluation_case_id", "rollout_id"]
    )
    if max_rollouts_per_case is not None:
        maximum = int(max_rollouts_per_case)
        if maximum < 1:
            raise ValueError("max_rollouts_per_case must be at least one")
        frame = frame.group_by("evaluation_case_id", maintain_order=True).head(maximum)
    return manifest, frame.to_dicts()


def _group_rollouts(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    result: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        result[str(row["evaluation_case_id"])].append(row)
    return dict(result)


def _eligible_rollouts_for_horizon(
    rows: Sequence[Mapping[str, Any]], horizon_days: int
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if bool(row.get("death_before_requested_boundary"))
        or str(row.get("stop_reason")) == "outcome_reached"
        or float(row.get("covered_representative_days") or 0.0) >= float(horizon_days)
    ]


def _evaluate_disease_from_rollouts(
    *,
    cases: Sequence[Mapping[str, Any]],
    outcomes: Sequence[Mapping[str, Any]],
    rollouts_by_case: Mapping[str, Sequence[Mapping[str, Any]]],
    horizons: Sequence[int],
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
    reliability_bins: int,
) -> dict[str, Any]:
    labels = {
        (str(row["evaluation_case_id"]), int(row["horizon_days"])): row
        for row in outcomes
        if row.get("horizon_days") is not None
    }
    summary_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    case_probability_rows: list[dict[str, Any]] = []
    case_score_rows: list[dict[str, Any]] = []
    by_case_horizon_mode: dict[tuple[str, int, str], float] = {}

    for horizon in horizons:
        for mode in PROBABILITY_MODES:
            probs: list[float] = []
            ys: list[int] = []
            ids: list[str] = []
            for case in cases:
                case_id = str(case["evaluation_case_id"])
                truth = labels.get((case_id, int(horizon)))
                if truth is None or truth.get("label") is None:
                    continue
                all_rows = list(rollouts_by_case.get(case_id, ()))
                selected = (
                    all_rows
                    if mode == "end_to_end"
                    else _eligible_rollouts_for_horizon(all_rows, int(horizon))
                )
                if not selected:
                    continue
                positives = sum(
                    str(row.get("stop_reason")) == "outcome_reached"
                    and float(row.get("covered_representative_days") or 0.0)
                    <= float(horizon)
                    for row in selected
                )
                p = positives / len(selected)
                probs.append(float(p))
                ys.append(int(truth["label"]))
                ids.append(case_id)
                by_case_horizon_mode[(case_id, int(horizon), mode)] = float(p)

            metrics, reliability, case_rows = _binary_metrics(
                probabilities=probs,
                labels=ys,
                case_ids=ids,
                bootstrap_samples=int(bootstrap_samples),
                bootstrap_seed=int(bootstrap_seed) + int(horizon),
                confidence_level=float(confidence_level),
                reliability_bins=int(reliability_bins),
            )
            summary_rows.append(
                {
                    "probability_mode": mode,
                    "group_type": "disease_risk",
                    "horizon_days": int(horizon),
                    **metrics,
                }
            )
            reliability_rows.extend(
                {"probability_mode": mode, "horizon_days": int(horizon), **row}
                for row in reliability
            )
            for row in case_rows:
                case_probability_rows.append(
                    {"probability_mode": mode, "horizon_days": int(horizon), **row}
                )
                case_score_rows.append(
                    {
                        "evaluation_case_id": row["evaluation_case_id"],
                        "probability_mode": mode,
                        "group_type": "disease_risk",
                        "horizon_days": int(horizon),
                        "brier_score": row["brier_loss"],
                    }
                )

    coherence_rows: list[dict[str, Any]] = []
    sorted_horizons = sorted(int(v) for v in horizons)
    for case in cases:
        case_id = str(case["evaluation_case_id"])
        for mode in PROBABILITY_MODES:
            values = [by_case_horizon_mode.get((case_id, h, mode)) for h in sorted_horizons]
            available = [value for value in values if value is not None]
            if len(available) < 2:
                continue
            violations = sum(
                float(right) + 1e-12 < float(left)
                for left, right in zip(available, available[1:])
            )
            coherence_rows.append(
                {
                    "evaluation_case_id": case_id,
                    "probability_mode": mode,
                    "horizons_days": sorted_horizons,
                    "probabilities": available,
                    "monotonicity_violations": violations,
                }
            )
    coherence_summary = {
        mode: {
            "cases": len([row for row in coherence_rows if row["probability_mode"] == mode]),
            "violation_case_fraction": (
                float(
                    np.mean(
                        [
                            row["monotonicity_violations"] > 0
                            for row in coherence_rows
                            if row["probability_mode"] == mode
                        ]
                    )
                )
                if any(row["probability_mode"] == mode for row in coherence_rows)
                else None
            ),
        }
        for mode in PROBABILITY_MODES
    }
    return {
        "summary_rows": summary_rows,
        "reliability": reliability_rows,
        "case_probabilities": case_probability_rows,
        "case_scores": case_score_rows,
        "temporal_coherence": coherence_rows,
        "temporal_coherence_summary": coherence_summary,
    }


def evaluate_compact_disease_forecast(
    *,
    cohort_root: Path,
    rollout_root: Path,
    minimum_event_cases: int = 5,
    reliability_bins: int = 10,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    max_rollouts_per_case: int | None = None,
) -> dict[str, Any]:
    """Evaluate disease risk without reading generated tokens or event rows."""

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    if str(cohort_manifest.get("task")) != "disease_risk":
        raise ValueError("compact disease evaluator requires a disease_risk cohort")
    rollout_manifest, rollouts = _load_compact_rollouts(
        rollout_root,
        max_rollouts_per_case=max_rollouts_per_case,
    )
    if cohort_manifest["cohort_identity"] != (rollout_manifest.get("cohort") or {}).get("identity"):
        raise ValueError("Future cohort and rollout cohort identities differ")
    if str(rollout_manifest.get("task")) != "disease_risk":
        raise ValueError("Rollout artifact is not disease_risk")

    rollout_case_ids = {str(row["evaluation_case_id"]) for row in rollouts}
    if rollout_case_ids:
        cases = [row for row in cases if str(row["evaluation_case_id"]) in rollout_case_ids]
        outcomes = [row for row in outcomes if str(row["evaluation_case_id"]) in rollout_case_ids]
    by_case = _group_rollouts(rollouts)
    parameters = cohort_manifest.get("parameters") or {}
    horizons = [int(v) for v in parameters.get("horizons_days", [])]

    stop_counts = Counter(str(row.get("stop_reason")) for row in rollouts)
    rollout_coverage: list[dict[str, Any]] = []
    for horizon in horizons:
        eligible_count = sum(
            bool(row.get("death_before_requested_boundary"))
            or str(row.get("stop_reason")) == "outcome_reached"
            or float(row.get("covered_representative_days") or 0.0) >= float(horizon)
            for row in rollouts
        )
        rollout_coverage.append(
            {
                "horizon_days": int(horizon),
                "rollouts": len(rollouts),
                "usable_rollouts": int(eligible_count),
                "usable_fraction": eligible_count / len(rollouts) if rollouts else 0.0,
            }
        )
    rollout_diagnostics = {
        "rollout_count": len(rollouts),
        "stop_reason_counts": dict(sorted(stop_counts.items())),
        "sliding_context_fraction": (
            float(np.mean([bool(row.get("used_sliding_window")) for row in rollouts]))
            if rollouts
            else 0.0
        ),
        "max_new_tokens_fraction": (
            float(np.mean([str(row.get("stop_reason")) == "max_new_tokens" for row in rollouts]))
            if rollouts
            else 0.0
        ),
    }
    analysis = _evaluate_disease_from_rollouts(
        cases=cases,
        outcomes=outcomes,
        rollouts_by_case=by_case,
        horizons=horizons,
        bootstrap_samples=int(bootstrap_samples),
        bootstrap_seed=int(bootstrap_seed),
        confidence_level=float(confidence_level),
        reliability_bins=int(reliability_bins),
    )
    return {
        "format_version": FUTURE_EVALUATION_FORMAT_VERSION,
        "evaluation_type": "future_disease_risk",
        "task": "disease_risk",
        "run_name": rollout_manifest.get("run_name"),
        "run_identity": rollout_manifest.get("run_identity"),
        "artifact_name": rollout_manifest.get("artifact_name"),
        "artifact_step": rollout_manifest.get("artifact_step"),
        "cohort": {
            "name": cohort_manifest["name"],
            "identity": cohort_manifest["cohort_identity"],
            "case_count": cohort_manifest["case_count"],
            "evaluated_case_count": len(cases),
        },
        "cohort_parameters": parameters,
        "sampling": rollout_manifest.get("sampling"),
        "max_rollouts_per_case": max_rollouts_per_case,
        "minimum_event_cases": int(minimum_event_cases),
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "reliability_bins": int(reliability_bins),
        "rollout_diagnostics": rollout_diagnostics,
        "rollout_coverage": rollout_coverage,
        **analysis,
    }


def evaluate_compact_disease_convergence(
    *,
    cohort_root: Path,
    rollout_root: Path,
    rollout_counts: Sequence[int] = (1, 2, 4, 8, 16, 32),
    minimum_event_cases: int = 5,
    reliability_bins: int = 10,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Evaluate nested rollout prefixes using only compact rollout columns."""

    _, all_rollouts = _load_compact_rollouts(rollout_root)
    by_case: dict[str, set[int]] = defaultdict(set)
    for row in all_rollouts:
        by_case[str(row["evaluation_case_id"])].add(int(row["rollout_id"]))
    if not by_case:
        raise ValueError("No persisted disease rollouts available for convergence")
    maximum_available = min(len(values) for values in by_case.values())
    counts = tuple(sorted({int(v) for v in rollout_counts}))
    if not counts or counts[0] < 1:
        raise ValueError("rollout_counts must contain positive integers")
    invalid = [value for value in counts if value > maximum_available]
    if invalid:
        raise ValueError(
            f"Requested rollout counts {invalid} exceed minimum persisted count {maximum_available}"
        )
    reference_n = max(counts)

    evaluations = {
        n: evaluate_compact_disease_forecast(
            cohort_root=cohort_root,
            rollout_root=rollout_root,
            minimum_event_cases=minimum_event_cases,
            reliability_bins=reliability_bins,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level,
            max_rollouts_per_case=n,
        )
        for n in counts
    }

    summary_rows: list[dict[str, Any]] = []
    for n, result in evaluations.items():
        for row in result.get("summary_rows", []) or []:
            if row.get("brier_score") is not None:
                summary_rows.append({"rollouts_per_case": n, **dict(row)})

    case_maps: dict[int, dict[tuple[str, str, str, int | None], float]] = {}
    for n, result in evaluations.items():
        mapping: dict[tuple[str, str, str, int | None], float] = {}
        for row in _future_case_brier_rows(result):
            mapping[
                (
                    str(row["evaluation_case_id"]),
                    str(row.get("probability_mode")),
                    str(row.get("group_type")),
                    None if row.get("horizon_days") is None else int(row["horizon_days"]),
                )
            ] = float(row["brier_score"])
        case_maps[n] = mapping

    reference = case_maps[reference_n]
    paired: list[dict[str, Any]] = []
    for n in counts:
        if n == reference_n:
            continue
        common = sorted(set(case_maps[n]) & set(reference))
        grouped: dict[tuple[str, str, int | None], list[float]] = defaultdict(list)
        for key in common:
            _, mode, group_type, horizon = key
            grouped[(mode, group_type, horizon)].append(case_maps[n][key] - reference[key])
        for (mode, group_type, horizon), values in sorted(
            grouped.items(),
            key=lambda item: (
                item[0][0],
                item[0][1],
                -1 if item[0][2] is None else item[0][2],
            ),
        ):
            arr = np.asarray(values, dtype=np.float64)
            lower, upper = _bootstrap_mean(
                arr,
                samples=int(bootstrap_samples),
                seed=int(bootstrap_seed) + int(n),
                confidence_level=float(confidence_level),
            )
            paired.append(
                {
                    "rollouts_per_case": int(n),
                    "reference_rollouts_per_case": int(reference_n),
                    "probability_mode": mode,
                    "group_type": group_type,
                    "horizon_days": horizon,
                    "paired_cases": int(arr.size),
                    "brier_delta_vs_reference": float(arr.mean()),
                    "ci_lower": lower,
                    "ci_upper": upper,
                }
            )

    reference_result = evaluations[reference_n]
    return {
        "format_version": "seek-future-rollout-convergence-v1",
        "task": "disease_risk",
        "run_name": reference_result.get("run_name"),
        "artifact_name": reference_result.get("artifact_name"),
        "cohort": reference_result.get("cohort"),
        "rollout_counts": list(counts),
        "reference_rollouts_per_case": int(reference_n),
        "summary_rows": summary_rows,
        "paired_brier_deltas": paired,
        "bootstrap": {
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "confidence_level": float(confidence_level),
        },
    }
