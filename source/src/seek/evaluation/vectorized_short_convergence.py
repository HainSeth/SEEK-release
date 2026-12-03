"""Vectorized nested-prefix convergence for SEEK short-horizon forecasts.

The frozen convergence prefixes are nested samples of the same persisted
trajectories.  Instead of reloading and rescanning the event table independently
for n=1/2/4/8/16, this implementation loads the largest non-reference prefix
once, converts it to compact case x rollout x event presence arrays, and derives
all smaller prefixes by reductions.  The maximum prefix (normally 32) is reused
from the canonical full evaluation, matching the reference convergence path.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.future_cohort import load_future_forecast_cohort
from seek.evaluation.future_evaluation import (
    _bootstrap_mean,
    _common_observed_universe,
    _event_key,
    _reliability,
    write_future_rollout_convergence,
)
from seek.evaluation.memory_bounded_future_convergence import (
    _available_rollouts_per_case,
    _case_map,
    _load_reference_evaluation,
    _rollout_files,
    _rollout_key_frame,
    _selected_prefix_keys,
)

_KEY_COLUMNS = ("evaluation_case_id", "rollout_id")
_EVENT_COLUMNS = (
    "evaluation_case_id",
    "rollout_id",
    "event_type",
    "code",
    "value",
    "relative_elapsed_seconds",
    "is_valid",
)


def _rank_map(selected_keys: Any) -> dict[tuple[str, int], int]:
    result: dict[tuple[str, int], int] = {}
    next_rank: dict[str, int] = defaultdict(int)
    for row in selected_keys.to_dicts():
        case_id = str(row["evaluation_case_id"])
        result[(case_id, int(row["rollout_id"]))] = next_rank[case_id]
        next_rank[case_id] += 1
    return result


def _load_prefix_frames(*, rollout_path: Path, event_path: Path, key_frame: Any, n: int):
    import polars as pl
    import pyarrow.parquet as pq

    selected = _selected_prefix_keys(key_frame, int(n)).sort(list(_KEY_COLUMNS))
    selected_lazy = selected.lazy()
    rollouts = (
        pl.scan_parquet(rollout_path)
        .join(selected_lazy, on=list(_KEY_COLUMNS), how="semi")
        .collect()
        .sort(list(_KEY_COLUMNS))
    )
    schema_names = set(pq.ParquetFile(event_path).schema_arrow.names)
    columns = [name for name in _EVENT_COLUMNS if name in schema_names]
    required = {"evaluation_case_id", "rollout_id", "code", "relative_elapsed_seconds"}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(f"Future event parquet is missing required columns: {missing}")
    events = (
        pl.scan_parquet(event_path)
        .select(columns)
        .join(selected_lazy, on=list(_KEY_COLUMNS), how="semi")
        .collect()
    )
    return selected, rollouts, events


def _observed_matrix(
    *, case_ids: Sequence[str], outcomes: Sequence[Mapping[str, Any]],
    universe: Sequence[tuple[str, str, str | None]], horizon_days: int,
) -> np.ndarray:
    case_index = {case_id: i for i, case_id in enumerate(case_ids)}
    event_index = {key: i for i, key in enumerate(universe)}
    result = np.zeros((len(case_ids), len(universe)), dtype=np.bool_)
    for row in outcomes:
        observed_horizon = row.get("horizon_days")
        if observed_horizon is None or int(observed_horizon) != int(horizon_days):
            continue
        if int(row.get("label") or 0) != 1:
            continue
        ci = case_index.get(str(row["evaluation_case_id"]))
        ei = event_index.get(_event_key(row))
        if ci is not None and ei is not None:
            result[ci, ei] = True
    return result


def _presence_matrix(
    *, case_ids: Sequence[str], rank_by_key: Mapping[tuple[str, int], int],
    event_rows: Sequence[Mapping[str, Any]],
    universe: Sequence[tuple[str, str, str | None]], horizon_days: int,
    rollout_count: int,
) -> np.ndarray:
    case_index = {case_id: i for i, case_id in enumerate(case_ids)}
    event_index = {key: i for i, key in enumerate(universe)}
    result = np.zeros(
        (len(case_ids), int(rollout_count), len(universe)), dtype=np.bool_
    )
    max_seconds = float(horizon_days) * 86400.0
    for row in event_rows:
        if not bool(row.get("is_valid", True)):
            continue
        if float(row.get("relative_elapsed_seconds") or 0.0) > max_seconds:
            continue
        case_id = str(row["evaluation_case_id"])
        ci = case_index.get(case_id)
        ri = rank_by_key.get((case_id, int(row["rollout_id"])))
        ei = event_index.get(_event_key(row))
        if ci is not None and ri is not None and ri < rollout_count and ei is not None:
            result[ci, ri, ei] = True
    return result


def _eligibility_matrix(
    *, case_ids: Sequence[str], rank_by_key: Mapping[tuple[str, int], int],
    rollout_rows: Sequence[Mapping[str, Any]], horizon_days: int,
    rollout_count: int,
) -> np.ndarray:
    case_index = {case_id: i for i, case_id in enumerate(case_ids)}
    result = np.zeros((len(case_ids), int(rollout_count)), dtype=np.bool_)
    for row in rollout_rows:
        case_id = str(row["evaluation_case_id"])
        ci = case_index.get(case_id)
        ri = rank_by_key.get((case_id, int(row["rollout_id"])))
        if ci is None or ri is None or ri >= rollout_count:
            continue
        result[ci, ri] = (
            bool(row.get("death_before_requested_boundary"))
            or str(row.get("stop_reason")) == "outcome_reached"
            or float(row.get("covered_representative_days") or 0.0)
            >= float(horizon_days)
        )
    return result


def _summarize(
    *, case_ids: Sequence[str], probabilities: np.ndarray, observed: np.ndarray,
    valid_cases: np.ndarray, universe: Sequence[tuple[str, str, str | None]],
    probability_mode: str, horizon_days: int, bootstrap_samples: int,
    bootstrap_seed: int, confidence_level: float, reliability_bins: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Match ``_event_probability_analysis`` summary/case-Brier semantics."""

    families = sorted({key[0] for key in universe})
    groups: list[tuple[str, str, str | None]] = [("overall", "clinical_events", None)]
    groups.extend(("family", family, family) for family in families)
    case_indices = np.flatnonzero(valid_cases)
    if case_indices.size == 0:
        return [], []

    summaries: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    for group_type, group_value, family in groups:
        event_indices = np.asarray(
            [i for i, key in enumerate(universe) if family is None or key[0] == family],
            dtype=np.int64,
        )
        if event_indices.size == 0:
            continue
        p = probabilities[np.ix_(case_indices, event_indices)]
        y = observed[np.ix_(case_indices, event_indices)].astype(np.float64)
        losses = (p - y) ** 2
        case_losses = losses.mean(axis=1)
        brier = float(losses.mean())
        prevalence = y.mean(axis=0)
        baseline = float(((prevalence[None, :] - y) ** 2).mean())
        ci_lower, ci_upper = _bootstrap_mean(
            case_losses,
            samples=int(bootstrap_samples),
            seed=int(bootstrap_seed) + int(horizon_days),
            confidence_level=float(confidence_level),
        )
        _, ece = _reliability(p.reshape(-1), y.reshape(-1), bins=int(reliability_bins))
        summaries.append(
            {
                "probability_mode": probability_mode,
                "group_type": group_type,
                "group_value": group_value,
                "horizon_days": int(horizon_days),
                "cases": int(case_indices.size),
                "event_universe_size": int(event_indices.size),
                "brier_score": brier,
                "brier_ci_lower": ci_lower,
                "brier_ci_upper": ci_upper,
                "prevalence_baseline_brier": baseline,
                "brier_skill_score": None if baseline <= 0 else 1.0 - brier / baseline,
                "expected_calibration_error": ece,
            }
        )
        for offset, ci in enumerate(case_indices.tolist()):
            case_rows.append(
                {
                    "evaluation_case_id": case_ids[ci],
                    "probability_mode": probability_mode,
                    "group_type": group_type,
                    "group_value": group_value,
                    "horizon_days": int(horizon_days),
                    "brier_score": float(case_losses[offset]),
                }
            )
    return summaries, case_rows


def evaluate_short_horizon_convergence_vectorized(
    *, cohort_root: Path, rollout_root: Path, output_root: Path,
    rollout_counts: Sequence[int] = (1, 2, 4, 8, 16, 32),
    minimum_event_cases: int = 5, reliability_bins: int = 10,
    bootstrap_samples: int = 2000, bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    reference_evaluation_root: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    counts = tuple(sorted({int(value) for value in rollout_counts}))
    if not counts or counts[0] < 1:
        raise ValueError("rollout_counts must contain positive integers")
    reference_n = max(counts)
    non_reference = [n for n in counts if n != reference_n]
    if not non_reference:
        raise ValueError("At least one non-reference rollout prefix is required")
    max_prefix = max(non_reference)

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    task = str(cohort_manifest["task"])
    if task != "short_horizon":
        raise ValueError(f"Vectorized convergence supports short_horizon only, got {task!r}")
    parameters = cohort_manifest.get("parameters") or {}
    horizons = [int(value) for value in parameters.get("horizons_days", [])]
    if not horizons:
        raise ValueError("Short-horizon cohort has no horizons_days")

    rollout_manifest, rollout_path, event_path = _rollout_files(rollout_root)
    if str((rollout_manifest.get("cohort") or {}).get("identity")) != str(
        cohort_manifest["cohort_identity"]
    ):
        raise ValueError("Future cohort and rollout cohort identities differ")
    if str(rollout_manifest.get("task")) != task:
        raise ValueError("Future cohort and rollout task differ")

    key_frame = _rollout_key_frame(rollout_path)
    maximum_available = _available_rollouts_per_case(key_frame)
    invalid = [n for n in counts if n > maximum_available]
    if invalid:
        raise ValueError(
            f"Requested rollout counts {invalid} exceed minimum persisted count {maximum_available}"
        )

    reference_root = (
        Path(reference_evaluation_root).resolve()
        if reference_evaluation_root is not None
        else Path(output_root).resolve().parent
    )
    reference_summary, reference_summary_rows, reference_case_rows = _load_reference_evaluation(
        reference_root=reference_root,
        expected_task=task,
        expected_cohort_identity=str(cohort_manifest["cohort_identity"]),
        expected_rollouts_per_case=reference_n,
    )

    print(
        f"vectorized-short-convergence: loading largest non-reference prefix n={max_prefix}",
        flush=True,
    )
    selected_keys, rollout_frame, event_frame = _load_prefix_frames(
        rollout_path=rollout_path, event_path=event_path, key_frame=key_frame, n=max_prefix
    )
    rollout_rows = rollout_frame.to_dicts()
    event_rows = event_frame.to_dicts()
    rank_by_key = _rank_map(selected_keys)
    print(
        f"vectorized-short-convergence: loaded rollouts={len(rollout_rows):,}; "
        f"events={len(event_rows):,}",
        flush=True,
    )

    case_ids = [str(row["evaluation_case_id"]) for row in cases]
    state: dict[int, dict[str, Any]] = {}
    for horizon in horizons:
        universe = _common_observed_universe(
            outcomes, horizon_days=horizon, minimum_event_cases=int(minimum_event_cases)
        )
        state[horizon] = {
            "universe": universe,
            "observed": _observed_matrix(
                case_ids=case_ids, outcomes=outcomes, universe=universe,
                horizon_days=horizon,
            ),
            "presence": _presence_matrix(
                case_ids=case_ids, rank_by_key=rank_by_key, event_rows=event_rows,
                universe=universe, horizon_days=horizon, rollout_count=max_prefix,
            ),
            "eligible": _eligibility_matrix(
                case_ids=case_ids, rank_by_key=rank_by_key, rollout_rows=rollout_rows,
                horizon_days=horizon, rollout_count=max_prefix,
            ),
        }

    summary_rows: list[dict[str, Any]] = []
    case_maps: dict[int, dict[tuple[str, str, str, int | None], float]] = {}
    for n in counts:
        if n == reference_n:
            summary_rows.extend(
                {"rollouts_per_case": n, **dict(row)} for row in reference_summary_rows
            )
            case_maps[n] = _case_map(reference_case_rows)
            print(
                f"vectorized-short-convergence: n={n} reused full evaluation; "
                f"case_scores={len(reference_case_rows):,}",
                flush=True,
            )
            continue

        prefix_summary: list[dict[str, Any]] = []
        prefix_cases: list[dict[str, Any]] = []
        for horizon in horizons:
            universe = state[horizon]["universe"]
            if not universe:
                continue
            presence = state[horizon]["presence"][:, :n, :]
            eligible = state[horizon]["eligible"][:, :n]
            observed = state[horizon]["observed"]

            end_prob = presence.sum(axis=1, dtype=np.int32).astype(np.float64) / float(n)
            rows, case_rows = _summarize(
                case_ids=case_ids, probabilities=end_prob, observed=observed,
                valid_cases=np.ones(len(case_ids), dtype=np.bool_), universe=universe,
                probability_mode="end_to_end", horizon_days=horizon,
                bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed,
                confidence_level=confidence_level, reliability_bins=reliability_bins,
            )
            prefix_summary.extend(rows)
            prefix_cases.extend(case_rows)

            denominators = eligible.sum(axis=1, dtype=np.int32)
            valid = denominators > 0
            counts_conditional = (presence & eligible[:, :, None]).sum(
                axis=1, dtype=np.int32
            )
            conditional_prob = np.zeros_like(end_prob)
            conditional_prob[valid] = (
                counts_conditional[valid].astype(np.float64)
                / denominators[valid, None].astype(np.float64)
            )
            rows, case_rows = _summarize(
                case_ids=case_ids, probabilities=conditional_prob, observed=observed,
                valid_cases=valid, universe=universe,
                probability_mode="conditional_usable", horizon_days=horizon,
                bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed,
                confidence_level=confidence_level, reliability_bins=reliability_bins,
            )
            prefix_summary.extend(rows)
            prefix_cases.extend(case_rows)

        summary_rows.extend(
            {"rollouts_per_case": n, **dict(row)}
            for row in prefix_summary
            if row.get("brier_score") is not None
        )
        case_maps[n] = _case_map(prefix_cases)
        print(
            f"vectorized-short-convergence: n={n} complete; "
            f"summary_rows={len(prefix_summary):,}; case_scores={len(prefix_cases):,}",
            flush=True,
        )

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
                item[0][0], item[0][1],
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

    result = {
        "format_version": "seek-future-rollout-convergence-v1",
        "task": task,
        "run_name": reference_summary.get("run_name"),
        "artifact_name": reference_summary.get("artifact_name"),
        "cohort": reference_summary.get("cohort"),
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
    write_future_rollout_convergence(result, Path(output_root))
    print(
        f"vectorized-short-convergence: total elapsed={time.perf_counter() - started:.3f}s",
        flush=True,
    )
    return result
