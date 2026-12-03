"""Paired checkpoint comparison across frozen SEEK encounter cohorts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DEFAULT_COHORT_COMPARISON_METRICS = (
    "usable_fraction",
    "scoreable_usable_fraction",
    "closure_accuracy",
    "valid_event_fraction",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "end_to_end_macro_case_f1",
    "macro_task_score",
    "conditional_macro_case_f1",
    "macro_scoreable_case_f1",
    "mean_case_rollout_f1",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def resolve_cohort_evaluation_root(path: Path) -> Path:
    path = Path(path).resolve()
    if (path / "summary.json").exists() and (path / "case_metrics.parquet").exists():
        return path
    nested = path / "encounter_completion"
    if (nested / "summary.json").exists() and (nested / "case_metrics.parquet").exists():
        return nested
    raise FileNotFoundError(
        "Expected a cohort evaluation directory containing summary.json and "
        f"case_metrics.parquet: {path}"
    )


def _read_optional_parquet(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    import polars as pl

    return [dict(row) for row in pl.read_parquet(path).iter_rows(named=True)]


def load_cohort_evaluation(path: Path, *, label: str | None = None) -> dict[str, Any]:
    root = resolve_cohort_evaluation_root(path)
    summary = _read_json(root / "summary.json")
    derived_label = label or str(summary.get("artifact_name") or root.parent.name)
    return {
        "root": root,
        "label": derived_label,
        "summary": summary,
        "case_metrics": _read_optional_parquet(root / "case_metrics.parquet"),
        "stratum_metrics": _read_optional_parquet(root / "stratum_metrics.parquet"),
        "rollout_boundaries": _read_optional_parquet(
            root / "rollout_boundaries.parquet"
        ),
        "rollout_metrics": _read_optional_parquet(root / "rollout_metrics.parquet"),
        "observed_event_coverage": _read_optional_parquet(
            root / "observed_event_coverage.parquet"
        ),
    }


def _validate_bundles(bundles: Sequence[Mapping[str, Any]]) -> None:
    if len(bundles) < 2:
        raise ValueError("At least two cohort evaluations are required")
    labels = [str(bundle["label"]) for bundle in bundles]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Comparison labels must be unique: {labels}")
    baseline = bundles[0]["summary"]
    signature = (
        baseline.get("cohort_identity"),
        baseline.get("cohort_cases"),
        baseline.get("boundary_policy"),
        tuple(baseline.get("scored_event_types", [])),
    )
    baseline_case_ids = {
        str(row["evaluation_case_id"]) for row in bundles[0]["case_metrics"]
    }
    for bundle in bundles[1:]:
        current = bundle["summary"]
        current_signature = (
            current.get("cohort_identity"),
            current.get("cohort_cases"),
            current.get("boundary_policy"),
            tuple(current.get("scored_event_types", [])),
        )
        if current_signature != signature:
            raise ValueError(
                "Cohort evaluations are not directly comparable: "
                f"{bundles[0]['label']} vs {bundle['label']}"
            )
        current_case_ids = {
            str(row["evaluation_case_id"]) for row in bundle["case_metrics"]
        }
        if current_case_ids != baseline_case_ids:
            raise ValueError(
                "Cohort evaluations do not contain the same case IDs: "
                f"{bundles[0]['label']} vs {bundle['label']}"
            )


def _float(value: Any) -> float | None:
    return None if value is None else float(value)




BOOTSTRAP_METRICS = (
    "usable_fraction",
    "closure_accuracy",
    "micro_f1",
    "end_to_end_macro_case_f1",
    "macro_task_score",
)


def _safe_divide(numerator: int | float, denominator: int | float) -> float | None:
    return None if denominator == 0 else float(numerator) / float(denominator)


def _f1_from_counts(tp: int, fp: int, fn: int) -> float | None:
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _mean(values: Sequence[float]) -> float | None:
    return None if not values else float(np.mean(values))


def _confidence_bounds(
    values: Sequence[float] | np.ndarray,
    *,
    confidence_level: float,
) -> tuple[float | None, float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None, None
    alpha = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(array, [alpha, 1.0 - alpha], method="linear")
    return float(lower), float(upper)


def _case_level_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    requested = sum(int(row.get("requested_rollouts", 0)) for row in rows)
    usable = sum(int(row.get("usable_rollouts", 0)) for row in rows)
    matching = sum(
        int(row.get("matching_encounter_end_rollouts", 0)) for row in rows
    )
    mismatched = sum(
        int(row.get("mismatched_encounter_end_rollouts", 0)) for row in rows
    )
    scoreable = [row for row in rows if bool(row.get("clinical_scoreable"))]
    tp = sum(int(row.get("true_positives", 0)) for row in scoreable)
    fp = sum(int(row.get("false_positives", 0)) for row in scoreable)
    fn = sum(int(row.get("false_negatives", 0)) for row in scoreable)
    e2e = [
        float(row["end_to_end_case_f1"])
        for row in scoreable
        if row.get("end_to_end_case_f1") is not None
    ]
    task = [
        float(row["task_score"])
        for row in scoreable
        if row.get("task_score") is not None
    ]
    return {
        "usable_fraction": _safe_divide(usable, requested),
        "closure_accuracy": _safe_divide(matching, matching + mismatched),
        "micro_f1": _f1_from_counts(tp, fp, fn),
        "end_to_end_macro_case_f1": _mean(e2e),
        "macro_task_score": _mean(task),
    }


def _case_rows_by_id(bundle: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["evaluation_case_id"]): dict(row)
        for row in bundle["case_metrics"]
    }


def _bootstrap_case_indices(
    case_count: int,
    *,
    samples: int,
    seed: int,
) -> np.ndarray:
    if samples <= 0:
        return np.empty((0, case_count), dtype=np.int64)
    rng = np.random.default_rng(seed)
    return rng.integers(
        0, case_count, size=(samples, case_count), dtype=np.int64
    )


def _case_metric_arrays(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    scoreable = np.fromiter(
        (bool(row.get("clinical_scoreable")) for row in rows),
        dtype=np.bool_,
        count=len(rows),
    )

    def integers(name: str) -> np.ndarray:
        return np.fromiter(
            (int(row.get(name, 0)) for row in rows),
            dtype=np.int64,
            count=len(rows),
        )

    def score(name: str) -> np.ndarray:
        return np.asarray(
            [
                float(row[name])
                if scoreable[index] and row.get(name) is not None
                else np.nan
                for index, row in enumerate(rows)
            ],
            dtype=np.float64,
        )

    return {
        "requested": integers("requested_rollouts"),
        "usable": integers("usable_rollouts"),
        "matching": integers("matching_encounter_end_rollouts"),
        "mismatched": integers("mismatched_encounter_end_rollouts"),
        "tp": integers("true_positives") * scoreable,
        "fp": integers("false_positives") * scoreable,
        "fn": integers("false_negatives") * scoreable,
        "e2e": score("end_to_end_case_f1"),
        "task": score("task_score"),
    }


def _array_divide(
    numerator: np.ndarray, denominator: np.ndarray
) -> np.ndarray:
    result = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(
        numerator,
        denominator,
        out=result,
        where=denominator != 0,
    )
    return result


def _rowwise_nanmean(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    sums = np.where(finite, values, 0.0).sum(axis=1)
    return _array_divide(sums, counts)


def _bootstrap_metric_distributions(
    rows: Sequence[Mapping[str, Any]],
    bootstrap_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    if bootstrap_indices.shape[0] == 0:
        return {metric: np.empty(0, dtype=np.float64) for metric in BOOTSTRAP_METRICS}

    arrays = _case_metric_arrays(rows)

    def sampled_sum(name: str) -> np.ndarray:
        return arrays[name][bootstrap_indices].sum(axis=1)

    requested = sampled_sum("requested")
    usable = sampled_sum("usable")
    matching = sampled_sum("matching")
    mismatched = sampled_sum("mismatched")
    tp = sampled_sum("tp")
    fp = sampled_sum("fp")
    fn = sampled_sum("fn")

    precision = _array_divide(tp, tp + fp)
    recall = _array_divide(tp, tp + fn)
    micro_f1 = np.full(tp.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(precision) & np.isfinite(recall)
    denominator = precision + recall
    zero = valid & (denominator == 0.0)
    micro_f1[zero] = 0.0
    nonzero = valid & ~zero
    micro_f1[nonzero] = (
        2.0
        * precision[nonzero]
        * recall[nonzero]
        / denominator[nonzero]
    )

    return {
        "usable_fraction": _array_divide(usable, requested),
        "closure_accuracy": _array_divide(matching, matching + mismatched),
        "micro_f1": micro_f1,
        "end_to_end_macro_case_f1": _rowwise_nanmean(
            arrays["e2e"][bootstrap_indices]
        ),
        "macro_task_score": _rowwise_nanmean(
            arrays["task"][bootstrap_indices]
        ),
    }


def _bootstrap_context(
    bundles: Sequence[Mapping[str, Any]],
    *,
    samples: int,
    seed: int,
) -> tuple[
    list[list[dict[str, Any]]],
    list[dict[str, np.ndarray]],
]:
    case_ids = sorted(_case_rows_by_id(bundles[0]))
    bootstrap_indices = _bootstrap_case_indices(
        len(case_ids), samples=samples, seed=seed
    )
    ordered_rows: list[list[dict[str, Any]]] = []
    distributions: list[dict[str, np.ndarray]] = []
    for bundle in bundles:
        by_id = _case_rows_by_id(bundle)
        rows = [by_id[case_id] for case_id in case_ids]
        ordered_rows.append(rows)
        distributions.append(
            _bootstrap_metric_distributions(rows, bootstrap_indices)
        )
    return ordered_rows, distributions


def _bootstrap_checkpoint_rows(
    bundles: Sequence[Mapping[str, Any]],
    *,
    ordered_rows: Sequence[Sequence[Mapping[str, Any]]],
    distributions: Sequence[Mapping[str, np.ndarray]],
    samples: int,
    seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bundle, bundle_rows, bundle_distributions in zip(
        bundles, ordered_rows, distributions, strict=True
    ):
        estimate = _case_level_metrics(bundle_rows)
        for metric in BOOTSTRAP_METRICS:
            lower, upper = _confidence_bounds(
                bundle_distributions[metric],
                confidence_level=confidence_level,
            )
            rows.append(
                {
                    "label": str(bundle["label"]),
                    "artifact_step": bundle["summary"].get("artifact_step"),
                    "metric": metric,
                    "estimate": estimate.get(metric),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence_level": confidence_level,
                    "bootstrap_samples": samples,
                    "bootstrap_seed": seed,
                    "resampling_unit": "case",
                }
            )
    return rows


def _comparison_pairs(count: int) -> list[tuple[int, int, str]]:
    roles: dict[tuple[int, int], set[str]] = {}
    for index in range(1, count):
        roles.setdefault((0, index), set()).add("baseline")
        roles.setdefault((index - 1, index), set()).add("sequential")
    pairs: list[tuple[int, int, str]] = []
    for (left, right), pair_roles in sorted(roles.items()):
        scope = (
            "baseline_and_sequential"
            if pair_roles == {"baseline", "sequential"}
            else next(iter(pair_roles))
        )
        pairs.append((left, right, scope))
    return pairs


def _bootstrap_paired_delta_rows(
    bundles: Sequence[Mapping[str, Any]],
    *,
    ordered_rows: Sequence[Sequence[Mapping[str, Any]]],
    distributions: Sequence[Mapping[str, np.ndarray]],
    samples: int,
    seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    estimates = [_case_level_metrics(rows) for rows in ordered_rows]
    rows: list[dict[str, Any]] = []
    for left_index, right_index, scope in _comparison_pairs(len(bundles)):
        left_estimate = estimates[left_index]
        right_estimate = estimates[right_index]
        for metric in BOOTSTRAP_METRICS:
            left_value = left_estimate.get(metric)
            right_value = right_estimate.get(metric)
            estimate = (
                None
                if left_value is None or right_value is None
                else float(right_value) - float(left_value)
            )
            delta_distribution = (
                distributions[right_index][metric]
                - distributions[left_index][metric]
            )
            lower, upper = _confidence_bounds(
                delta_distribution, confidence_level=confidence_level
            )
            rows.append(
                {
                    "comparison_scope": scope,
                    "from_label": str(bundles[left_index]["label"]),
                    "to_label": str(bundles[right_index]["label"]),
                    "from_step": bundles[left_index]["summary"].get("artifact_step"),
                    "to_step": bundles[right_index]["summary"].get("artifact_step"),
                    "metric": metric,
                    "from_estimate": left_value,
                    "to_estimate": right_value,
                    "delta": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence_level": confidence_level,
                    "bootstrap_samples": samples,
                    "bootstrap_seed": seed,
                    "resampling_unit": "paired_case",
                }
            )
    return rows


def _hard_case_rows(
    bundles: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_bundle = [_case_rows_by_id(bundle) for bundle in bundles]
    case_ids = sorted(by_bundle[0])
    rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        trajectory = [bundle_rows[case_id] for bundle_rows in by_bundle]
        baseline = trajectory[0]
        latest = trajectory[-1]
        usable_fractions = [
            _safe_divide(
                int(row.get("usable_rollouts", 0)),
                int(row.get("requested_rollouts", 0)),
            )
            or 0.0
            for row in trajectory
        ]
        task_scores = [
            float(row.get("task_score") or 0.0) for row in trajectory
        ]
        e2e_scores = [
            float(row.get("end_to_end_case_f1") or 0.0) for row in trajectory
        ]
        rows.append(
            {
                "evaluation_case_id": case_id,
                "encounter_type": baseline.get("encounter_type"),
                "target_length_bin": baseline.get("target_length_bin"),
                "stratum": baseline.get("stratum"),
                "baseline_label": str(bundles[0]["label"]),
                "latest_label": str(bundles[-1]["label"]),
                "baseline_usable_fraction": usable_fractions[0],
                "latest_usable_fraction": usable_fractions[-1],
                "min_usable_fraction": min(usable_fractions),
                "zero_usable_checkpoint_count": sum(
                    fraction == 0.0 for fraction in usable_fractions
                ),
                "baseline_end_to_end_case_f1": e2e_scores[0],
                "latest_end_to_end_case_f1": e2e_scores[-1],
                "end_to_end_case_f1_change": e2e_scores[-1] - e2e_scores[0],
                "baseline_task_score": task_scores[0],
                "latest_task_score": task_scores[-1],
                "min_task_score": min(task_scores),
                "mean_task_score": sum(task_scores) / len(task_scores),
                "task_score_change": task_scores[-1] - task_scores[0],
            }
        )
    rows.sort(
        key=lambda row: (
            float(row["latest_task_score"]),
            float(row["latest_usable_fraction"]),
            -int(row["zero_usable_checkpoint_count"]),
            str(row["evaluation_case_id"]),
        )
    )
    for rank, row in enumerate(rows, start=1):
        row["hardness_rank"] = rank
    return rows


def _case_checkpoint_metric_rows(
    bundles: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Long-form case metrics across checkpoints for analysis and exploration."""

    rows: list[dict[str, Any]] = []
    for order, bundle in enumerate(bundles):
        label = str(bundle["label"])
        step = bundle["summary"].get("artifact_step")
        for case in bundle["case_metrics"]:
            requested = int(case.get("requested_rollouts", 0))
            usable = int(case.get("usable_rollouts", 0))
            rows.append(
                {
                    "comparison_order": order,
                    "label": label,
                    "artifact_step": step,
                    "evaluation_case_id": str(case["evaluation_case_id"]),
                    "encounter_type": case.get("encounter_type"),
                    "target_length_bin": case.get("target_length_bin"),
                    "stratum": case.get("stratum"),
                    "clinical_scoreable": case.get("clinical_scoreable"),
                    "requested_rollouts": requested,
                    "usable_rollouts": usable,
                    "usable_fraction": _safe_divide(usable, requested),
                    "closure_accuracy": _float(case.get("closure_accuracy")),
                    "micro_f1": _float(case.get("micro_f1")),
                    "end_to_end_case_f1": _float(
                        case.get("end_to_end_case_f1")
                    ),
                    "task_score": _float(case.get("task_score")),
                }
            )
    return rows


def _stratum_summary_rows(
    bundles: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Long-form checkpoint-by-stratum metrics for plots and downstream analysis."""

    rows: list[dict[str, Any]] = []
    for order, bundle in enumerate(bundles):
        for row in bundle["stratum_metrics"]:
            rows.append(
                {
                    "comparison_order": order,
                    "label": str(bundle["label"]),
                    "artifact_step": bundle["summary"].get("artifact_step"),
                    **dict(row),
                }
            )
    return rows


def _checkpoint_row(bundle: Mapping[str, Any], *, order: int) -> dict[str, Any]:
    summary = bundle["summary"]
    overall = summary["overall"]
    micro = overall["micro"]
    return {
        "comparison_order": order,
        "label": str(bundle["label"]),
        "input_root": str(bundle["root"]),
        "run_name": summary.get("run_name"),
        "artifact_name": summary.get("artifact_name"),
        "artifact_step": summary.get("artifact_step"),
        "cases": int(overall["cases"]),
        "scoreable_cases": int(overall.get("scoreable_cases", 0)),
        "cases_with_defined_f1": int(overall.get("cases_with_defined_f1", 0)),
        "cases_with_zero_usable_rollouts": int(
            overall.get("cases_with_zero_usable_rollouts", 0)
        ),
        "requested_rollouts": int(overall["requested_rollouts"]),
        "usable_rollouts": int(overall["usable_rollouts"]),
        "usable_fraction": _float(overall.get("usable_fraction")),
        "scoreable_usable_fraction": _float(
            overall.get("scoreable_usable_fraction")
        ),
        "closure_accuracy": _float(overall.get("closure_accuracy")),
        "valid_event_fraction": _float(overall.get("valid_event_fraction")),
        "micro_precision": _float(micro.get("precision")),
        "micro_recall": _float(micro.get("recall")),
        "micro_f1": _float(micro.get("f1")),
        "end_to_end_macro_case_f1": _float(
            overall.get("end_to_end_macro_case_f1")
        ),
        "macro_task_score": _float(overall.get("macro_task_score")),
        "conditional_macro_case_f1": _float(
            overall.get(
                "conditional_macro_case_f1",
                overall.get("macro_scoreable_case_f1"),
            )
        ),
        "macro_scoreable_case_f1": _float(
            overall.get("macro_scoreable_case_f1")
        ),
        "mean_case_rollout_f1": _float(overall.get("mean_case_rollout_f1")),
        "total_elapsed_seconds": _float(overall.get("total_elapsed_seconds")),
    }


def _metric_change_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    metrics: Iterable[str] = DEFAULT_COHORT_COMPARISON_METRICS,
) -> list[dict[str, Any]]:
    baseline = rows[0]
    changes: list[dict[str, Any]] = []
    for current in rows[1:]:
        for metric in metrics:
            baseline_value = _float(baseline.get(metric))
            current_value = _float(current.get(metric))
            absolute = (
                None
                if baseline_value is None or current_value is None
                else current_value - baseline_value
            )
            relative = (
                None
                if absolute is None or baseline_value == 0
                else absolute / abs(baseline_value)
            )
            changes.append(
                {
                    "baseline_label": baseline["label"],
                    "comparison_label": current["label"],
                    "metric": metric,
                    "baseline_value": baseline_value,
                    "comparison_value": current_value,
                    "absolute_change": absolute,
                    "relative_change": relative,
                }
            )
    return changes


def _rows_by_key(
    rows: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
) -> dict[tuple[Any, ...], dict[str, Any]]:
    result: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row.get(name) for name in keys)
        if key in result:
            raise ValueError(f"Duplicate comparison key {key} for columns {keys}")
        result[key] = dict(row)
    return result


def _usability_transition(baseline: bool, current: bool) -> str:
    return (
        "usable_to_usable"
        if baseline and current
        else "usable_to_failed"
        if baseline
        else "failed_to_usable"
        if current
        else "failed_to_failed"
    )


def _paired_rollout_rows(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
) -> list[dict[str, Any]]:
    keys = ("evaluation_case_id", "seed")
    baseline_boundaries = _rows_by_key(baseline["rollout_boundaries"], keys)
    current_boundaries = _rows_by_key(current["rollout_boundaries"], keys)
    common = sorted(set(baseline_boundaries) & set(current_boundaries))
    baseline_metrics = _rows_by_key(baseline["rollout_metrics"], keys)
    current_metrics = _rows_by_key(current["rollout_metrics"], keys)
    rows: list[dict[str, Any]] = []
    for key in common:
        base_boundary = baseline_boundaries[key]
        current_boundary = current_boundaries[key]
        base_usable = bool(base_boundary["evaluation_usable"])
        current_usable = bool(current_boundary["evaluation_usable"])
        clinical_scoreable = bool(base_boundary.get("clinical_scoreable"))
        base_f1 = (
            _float(baseline_metrics.get(key, {}).get("f1"))
            if clinical_scoreable
            else None
        )
        current_f1 = (
            _float(current_metrics.get(key, {}).get("f1"))
            if clinical_scoreable
            else None
        )
        base_task_f1 = (
            None
            if not clinical_scoreable
            else base_f1
            if base_usable and base_f1 is not None
            else 0.0
        )
        current_task_f1 = (
            None
            if not clinical_scoreable
            else current_f1
            if current_usable and current_f1 is not None
            else 0.0
        )
        rows.append(
            {
                "comparison_label": current["label"],
                "evaluation_case_id": key[0],
                "seed": int(key[1]),
                "encounter_type": base_boundary.get("encounter_type"),
                "target_length_bin": base_boundary.get("target_length_bin"),
                "stratum": base_boundary.get("stratum"),
                "clinical_scoreable": clinical_scoreable,
                "baseline_usable": base_usable,
                "comparison_usable": current_usable,
                "usability_transition": _usability_transition(
                    base_usable, current_usable
                ),
                "baseline_stop_reason": base_boundary[
                    "evaluation_stop_reason"
                ],
                "comparison_stop_reason": current_boundary[
                    "evaluation_stop_reason"
                ],
                "baseline_f1": base_f1,
                "comparison_f1": current_f1,
                "f1_change": (
                    None
                    if base_f1 is None or current_f1 is None
                    else current_f1 - base_f1
                ),
                "baseline_task_f1": base_task_f1,
                "comparison_task_f1": current_task_f1,
                "task_f1_change": (
                    None
                    if base_task_f1 is None or current_task_f1 is None
                    else current_task_f1 - base_task_f1
                ),
            }
        )
    return rows


def _case_change_rows(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
) -> list[dict[str, Any]]:
    key = ("evaluation_case_id",)
    baseline_rows = _rows_by_key(baseline["case_metrics"], key)
    current_rows = _rows_by_key(current["case_metrics"], key)
    rows: list[dict[str, Any]] = []
    for case_key in sorted(set(baseline_rows) & set(current_rows)):
        base = baseline_rows[case_key]
        comp = current_rows[case_key]
        base_f1 = _float(base.get("micro_f1"))
        comp_f1 = _float(comp.get("micro_f1"))
        base_e2e = _float(base.get("end_to_end_case_f1"))
        comp_e2e = _float(comp.get("end_to_end_case_f1"))
        base_task = _float(base.get("task_score"))
        comp_task = _float(comp.get("task_score"))
        rows.append(
            {
                "comparison_label": current["label"],
                "evaluation_case_id": case_key[0],
                "encounter_type": base.get("encounter_type"),
                "target_length_bin": base.get("target_length_bin"),
                "stratum": base.get("stratum"),
                "clinical_scoreable": base.get("clinical_scoreable"),
                "baseline_usable_rollouts": base.get("usable_rollouts"),
                "comparison_usable_rollouts": comp.get("usable_rollouts"),
                "usable_rollout_change": int(comp.get("usable_rollouts", 0))
                - int(base.get("usable_rollouts", 0)),
                "baseline_micro_f1": base_f1,
                "comparison_micro_f1": comp_f1,
                "micro_f1_change": (
                    None
                    if base_f1 is None or comp_f1 is None
                    else comp_f1 - base_f1
                ),
                "baseline_end_to_end_case_f1": base_e2e,
                "comparison_end_to_end_case_f1": comp_e2e,
                "end_to_end_case_f1_change": (
                    None
                    if base_e2e is None or comp_e2e is None
                    else comp_e2e - base_e2e
                ),
                "baseline_task_score": base_task,
                "comparison_task_score": comp_task,
                "task_score_change": (
                    None
                    if base_task is None or comp_task is None
                    else comp_task - base_task
                ),
                "baseline_closure_accuracy": _float(
                    base.get("closure_accuracy")
                ),
                "comparison_closure_accuracy": _float(
                    comp.get("closure_accuracy")
                ),
            }
        )
    return rows


def _stratum_change_rows(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
) -> list[dict[str, Any]]:
    keys = ("group_type", "group_value")
    baseline_rows = _rows_by_key(baseline["stratum_metrics"], keys)
    current_rows = _rows_by_key(current["stratum_metrics"], keys)
    rows: list[dict[str, Any]] = []
    for key in sorted(set(baseline_rows) & set(current_rows)):
        base = baseline_rows[key]
        comp = current_rows[key]
        for metric in (
            "usable_fraction",
            "closure_accuracy",
            "micro_f1",
            "end_to_end_macro_case_f1",
            "macro_task_score",
            "conditional_macro_case_f1",
            "macro_scoreable_case_f1",
        ):
            base_value = _float(base.get(metric))
            comp_value = _float(comp.get(metric))
            rows.append(
                {
                    "comparison_label": current["label"],
                    "group_type": key[0],
                    "group_value": key[1],
                    "metric": metric,
                    "baseline_value": base_value,
                    "comparison_value": comp_value,
                    "absolute_change": (
                        None
                        if base_value is None or comp_value is None
                        else comp_value - base_value
                    ),
                }
            )
    return rows


def _coverage_change_rows(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
) -> list[dict[str, Any]]:
    keys = ("evaluation_case_id", "event_type", "code", "value")
    baseline_rows = _rows_by_key(baseline["observed_event_coverage"], keys)
    current_rows = _rows_by_key(current["observed_event_coverage"], keys)
    rows: list[dict[str, Any]] = []
    for key in sorted(set(baseline_rows) | set(current_rows), key=str):
        base = baseline_rows.get(key, {})
        comp = current_rows.get(key, {})
        base_probability = _float(base.get("rollout_probability")) or 0.0
        comp_probability = _float(comp.get("rollout_probability")) or 0.0
        exemplar = base or comp
        rows.append(
            {
                "comparison_label": current["label"],
                "evaluation_case_id": key[0],
                "encounter_type": exemplar.get("encounter_type"),
                "target_length_bin": exemplar.get("target_length_bin"),
                "event_type": key[1],
                "code": key[2],
                "value": key[3],
                "baseline_probability": base_probability,
                "comparison_probability": comp_probability,
                "probability_change": comp_probability - base_probability,
            }
        )
    rows.sort(
        key=lambda row: (
            -abs(float(row["probability_change"])),
            str(row["evaluation_case_id"]),
            str(row["event_type"]),
            str(row["code"]),
        )
    )
    return rows


def compare_cohort_evaluations(
    bundles: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compare two or more cohort evaluations with paired case-level inference."""

    _validate_bundles(bundles)
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be >= 0")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    checkpoint_rows = [
        _checkpoint_row(bundle, order=index)
        for index, bundle in enumerate(bundles)
    ]
    baseline = bundles[0]
    paired_rollouts: list[dict[str, Any]] = []
    case_changes: list[dict[str, Any]] = []
    stratum_changes: list[dict[str, Any]] = []
    coverage_changes: list[dict[str, Any]] = []
    stop_transitions: Counter[tuple[str, str, str]] = Counter()
    for current in bundles[1:]:
        paired = _paired_rollout_rows(baseline, current)
        paired_rollouts.extend(paired)
        case_changes.extend(_case_change_rows(baseline, current))
        stratum_changes.extend(_stratum_change_rows(baseline, current))
        coverage_changes.extend(_coverage_change_rows(baseline, current))
        for row in paired:
            stop_transitions[
                (
                    str(current["label"]),
                    str(row["baseline_stop_reason"]),
                    str(row["comparison_stop_reason"]),
                )
            ] += 1

    sequential_case_changes: list[dict[str, Any]] = []
    sequential_stop_transitions: Counter[tuple[str, str, str, str]] = Counter()
    for left, right in zip(bundles[:-1], bundles[1:], strict=True):
        pair_case_changes = _case_change_rows(left, right)
        for row in pair_case_changes:
            row["from_label"] = str(left["label"])
            row["to_label"] = str(right["label"])
            row["comparison_scope"] = "sequential"
        sequential_case_changes.extend(pair_case_changes)
        for row in _paired_rollout_rows(left, right):
            sequential_stop_transitions[
                (
                    str(left["label"]),
                    str(right["label"]),
                    str(row["baseline_stop_reason"]),
                    str(row["comparison_stop_reason"]),
                )
            ] += 1

    bootstrap_rows, bootstrap_distributions = _bootstrap_context(
        bundles, samples=bootstrap_samples, seed=bootstrap_seed
    )
    checkpoint_bootstrap = _bootstrap_checkpoint_rows(
        bundles,
        ordered_rows=bootstrap_rows,
        distributions=bootstrap_distributions,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    paired_checkpoint_deltas = _bootstrap_paired_delta_rows(
        bundles,
        ordered_rows=bootstrap_rows,
        distributions=bootstrap_distributions,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    hard_cases = _hard_case_rows(bundles)

    baseline_summary = baseline["summary"]
    summary = {
        "format_version": "0.4",
        "cohort_name": baseline_summary["cohort_name"],
        "cohort_identity": baseline_summary["cohort_identity"],
        "cohort_cases": baseline_summary["cohort_cases"],
        "boundary_policy": baseline_summary.get("boundary_policy"),
        "scored_event_types": baseline_summary.get("scored_event_types", []),
        "baseline_label": baseline["label"],
        "bootstrap": {
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "confidence_level": confidence_level,
            "resampling_unit": "case",
            "paired_deltas": True,
        },
        "inputs": [
            {
                "label": bundle["label"],
                "root": str(bundle["root"]),
                "run_name": bundle["summary"].get("run_name"),
                "artifact_name": bundle["summary"].get("artifact_name"),
                "artifact_step": bundle["summary"].get("artifact_step"),
            }
            for bundle in bundles
        ],
    }
    return {
        "summary": summary,
        "checkpoint_summary": checkpoint_rows,
        "checkpoint_bootstrap": checkpoint_bootstrap,
        "paired_checkpoint_deltas": paired_checkpoint_deltas,
        "metric_changes": _metric_change_rows(checkpoint_rows),
        "case_changes": case_changes,
        "sequential_case_changes": sequential_case_changes,
        "paired_rollouts": paired_rollouts,
        "stop_reason_transitions": [
            {
                "baseline_label": str(baseline["label"]),
                "comparison_label": label,
                "baseline_stop_reason": baseline_stop,
                "comparison_stop_reason": comparison_stop,
                "paired_rollouts": count,
            }
            for (label, baseline_stop, comparison_stop), count in sorted(
                stop_transitions.items()
            )
        ],
        "sequential_stop_reason_transitions": [
            {
                "from_label": from_label,
                "to_label": to_label,
                "from_stop_reason": from_stop,
                "to_stop_reason": to_stop,
                "paired_rollouts": count,
            }
            for (from_label, to_label, from_stop, to_stop), count in sorted(
                sequential_stop_transitions.items()
            )
        ],
        "stratum_metric_changes": stratum_changes,
        "observed_event_coverage_changes": coverage_changes,
        "hard_cases": hard_cases,
        "case_checkpoint_metrics": _case_checkpoint_metric_rows(bundles),
        "stratum_summary": _stratum_summary_rows(bundles),
    }


def _metric(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.3f}"


def _probability(value: Any) -> str:
    return "NA" if value is None else f"{100 * float(value):.1f}%"


def _ci_text(lower: Any, upper: Any) -> str:
    if lower is None or upper is None:
        return "NA"
    return f"[{float(lower):.3f}, {float(upper):.3f}]"


def render_cohort_comparison_markdown(result: Mapping[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        f"# SEEK cohort checkpoint comparison: {summary['cohort_name']}",
        "",
        f"- Cohort identity: `{summary['cohort_identity']}`",
        f"- Cases: {summary['cohort_cases']}",
        f"- Boundary policy: `{summary.get('boundary_policy')}`",
        f"- Baseline: `{summary['baseline_label']}`",
        "",
        "## Checkpoints",
        "",
        "| Label | Step | Usable | Closure accuracy | Micro F1 | E2E macro F1 | Task score | Conditional macro F1 | Zero-usable cases |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["checkpoint_summary"]:
        lines.append(
            f"| `{row['label']}` | {row.get('artifact_step')} | "
            f"{row['usable_rollouts']}/{row['requested_rollouts']} "
            f"({_probability(row['usable_fraction'])}) | "
            f"{_probability(row['closure_accuracy'])} | "
            f"{_metric(row['micro_f1'])} | "
            f"{_metric(row['end_to_end_macro_case_f1'])} | "
            f"{_metric(row['macro_task_score'])} | "
            f"{_metric(row['conditional_macro_case_f1'])} | "
            f"{row['cases_with_zero_usable_rollouts']} |"
        )
    lines.extend(
        [
            "",
            "## Visualizations",
            "",
            "![Checkpoint learning curve](plots/learning_curve.png)",
            "",
            "![Structural completion](plots/completion_curve.png)",
        ]
    )
    if any(
        str(row.get("group_type")) == "stratum"
        for row in result.get("stratum_summary", [])
    ):
        lines.extend(
            [
                "",
                "![Latest checkpoint task score by stratum](plots/latest_stratum_task_score.png)",
            ]
        )
    lines.extend(
        [
            "",
            "Open `explorer.html` for the interactive SEEK Explorer.",
        ]
    )

    bootstrap = result.get("checkpoint_bootstrap", [])
    if bootstrap:
        lines.extend(
            [
                "",
                "## Case-level bootstrap confidence intervals",
                "",
                "Bootstrap resampling treats the encounter/case as the independent unit, keeping all rollouts from a case clustered.",
                "",
                "| Checkpoint | Metric | Estimate | Confidence interval |",
                "|---|---|---:|---:|",
            ]
        )
        for row in bootstrap:
            lines.append(
                f"| `{row['label']}` | `{row['metric']}` | "
                f"{_metric(row['estimate'])} | "
                f"{_ci_text(row['ci_lower'], row['ci_upper'])} |"
            )

    paired_deltas = result.get("paired_checkpoint_deltas", [])
    if paired_deltas:
        lines.extend(
            [
                "",
                "## Paired checkpoint changes",
                "",
                "The same resampled cases are used on both sides of each checkpoint comparison.",
                "",
                "| Scope | From | To | Metric | Delta | Confidence interval |",
                "|---|---|---|---|---:|---:|",
            ]
        )
        for row in paired_deltas:
            lines.append(
                f"| `{row['comparison_scope']}` | `{row['from_label']}` | "
                f"`{row['to_label']}` | `{row['metric']}` | "
                f"{_metric(row['delta'])} | "
                f"{_ci_text(row['ci_lower'], row['ci_upper'])} |"
            )

    lines.extend(
        [
            "",
            "## Baseline stop-reason transitions",
            "",
            "| From | To | From stop | To stop | Rollouts |",
            "|---|---|---|---|---:|",
        ]
    )
    for row in result["stop_reason_transitions"]:
        lines.append(
            f"| `{row['baseline_label']}` | `{row['comparison_label']}` | "
            f"`{row['baseline_stop_reason']}` | "
            f"`{row['comparison_stop_reason']}` | {row['paired_rollouts']} |"
        )
    sequential_transitions = result.get("sequential_stop_reason_transitions", [])
    if sequential_transitions:
        lines.extend(
            [
                "",
                "## Sequential stop-reason transitions",
                "",
                "| From | To | From stop | To stop | Rollouts |",
                "|---|---|---|---|---:|",
            ]
        )
        for row in sequential_transitions:
            lines.append(
                f"| `{row['from_label']}` | `{row['to_label']}` | "
                f"`{row['from_stop_reason']}` | `{row['to_stop_reason']}` | "
                f"{row['paired_rollouts']} |"
            )

    lines.extend(
        [
            "",
            "## Largest case-level task-score changes",
            "",
            "| Comparison | Case | Stratum | Baseline E2E F1 | Comparison E2E F1 | Change | Baseline task | Comparison task | Task change |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    case_rows = sorted(
        result["case_changes"],
        key=lambda row: (
            row["task_score_change"] is None,
            -abs(float(row["task_score_change"] or 0.0)),
            str(row["evaluation_case_id"]),
        ),
    )
    for row in case_rows[:30]:
        lines.append(
            f"| `{row['comparison_label']}` | `{row['evaluation_case_id']}` | "
            f"`{row['stratum']}` | "
            f"{_metric(row['baseline_end_to_end_case_f1'])} | "
            f"{_metric(row['comparison_end_to_end_case_f1'])} | "
            f"{_metric(row['end_to_end_case_f1_change'])} | "
            f"{_metric(row['baseline_task_score'])} | "
            f"{_metric(row['comparison_task_score'])} | "
            f"{_metric(row['task_score_change'])} |"
        )

    hard_cases = result.get("hard_cases", [])
    if hard_cases:
        lines.extend(
            [
                "",
                "## Hardest cases at latest checkpoint",
                "",
                "Cases are ranked by latest task score and usable fraction, with zero-usable persistence used as a tie-breaker.",
                "",
                "| Rank | Case | Stratum | Zero-usable checkpoints | Latest usable | Latest E2E F1 | Latest task | Task change |",
                "|---:|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in hard_cases[:20]:
            lines.append(
                f"| {row['hardness_rank']} | `{row['evaluation_case_id']}` | "
                f"`{row['stratum']}` | {row['zero_usable_checkpoint_count']} | "
                f"{_probability(row['latest_usable_fraction'])} | "
                f"{_metric(row['latest_end_to_end_case_f1'])} | "
                f"{_metric(row['latest_task_score'])} | "
                f"{_metric(row['task_score_change'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_cohort_comparison(
    *,
    result: Mapping[str, Any],
    output_root: Path,
    token_loss_comparison: Mapping[str, Any] | None = None,
    history_ablation_comparison: Mapping[str, Any] | None = None,
    forecast_calibration_comparison: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    import polars as pl

    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps(result["summary"], indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    markdown_path = output_root / "summary.md"
    markdown_path.write_text(
        render_cohort_comparison_markdown(result), encoding="utf-8"
    )
    files = {"summary": str(summary_path), "markdown": str(markdown_path)}
    for name in (
        "checkpoint_summary",
        "checkpoint_bootstrap",
        "paired_checkpoint_deltas",
        "metric_changes",
        "case_changes",
        "sequential_case_changes",
        "paired_rollouts",
        "stop_reason_transitions",
        "sequential_stop_reason_transitions",
        "stratum_metric_changes",
        "observed_event_coverage_changes",
        "hard_cases",
        "case_checkpoint_metrics",
        "stratum_summary",
    ):
        rows = result[name]
        if not rows:
            continue
        path = output_root / f"{name}.parquet"
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(
            path, compression="zstd", statistics=True
        )
        files[name] = str(path)

    from seek.evaluation.cohort_explorer import write_cohort_explorer
    from seek.evaluation.cohort_visualization import write_cohort_comparison_plots

    files.update(
        write_cohort_comparison_plots(result=result, output_root=output_root)
    )
    files["explorer"] = str(
        write_cohort_explorer(
            result=result,
            output_root=output_root,
            token_loss_comparison=token_loss_comparison,
            history_ablation_comparison=history_ablation_comparison,
            forecast_calibration_comparison=forecast_calibration_comparison,
        )
    )
    return files
