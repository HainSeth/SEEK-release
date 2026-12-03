"""Checkpoint comparison for SEEK patient-history ablation evaluations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.history_ablation import (
    CLINICAL_FAMILIES,
    HISTORY_EFFECTS,
    history_effect_spec,
)


CLINICAL_GROUP = ("composite", "clinical_content")

def _effect_spec(
    evaluation: Mapping[str, Any], effect_name: str
) -> tuple[str, str, str]:
    """Backward-compatible alias for the shared history-effect contract."""

    return history_effect_spec(evaluation, effect_name)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _comparison_pairs(
    evaluations: Sequence[Mapping[str, Any]],
) -> list[tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    baseline = evaluations[0]
    pairs: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for current in evaluations[1:]:
        scope = "baseline_and_sequential" if current is evaluations[1] else "baseline"
        pairs.append((scope, baseline, current))
    for index, (previous, current) in enumerate(
        zip(evaluations[:-1], evaluations[1:], strict=True)
    ):
        if index == 0:
            continue
        pairs.append(("sequential", previous, current))
    return pairs


def load_history_ablation_evaluation(path: Path, *, label: str | None = None) -> dict[str, Any]:
    """Load one persisted history-ablation evaluation and its case-level tables."""

    import polars as pl

    root = Path(path)
    summary_path = root / "summary.json" if root.is_dir() else root
    root = summary_path.parent
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing history-ablation evaluation: {summary_path}")
    value = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("status") != "passed":
        raise ValueError(f"Invalid history-ablation evaluation: {summary_path}")
    for key in (
        "condition_summary",
        "paired_condition_deltas",
        "case_condition_deltas",
        "case_target_profiles",
        "history_depth_response",
        "history_depth_incremental",
        "effect_summary",
        "family_effect_summary",
        "context_audit",
        "wrong_history_donor_robustness",
    ):
        parquet = root / f"{key}.parquet"
        if parquet.exists():
            value[key] = pl.read_parquet(parquet).to_dicts()
    value["_source_path"] = str(root.resolve())
    value["_label"] = str(label or value.get("artifact", {}).get("name") or root.name)
    return value


def _sample_identity(evaluation: Mapping[str, Any]) -> str | None:
    sample = evaluation.get("history_ablation_sample") or {}
    return None if not sample else str(sample.get("identity") or "") or None


def _validate_comparable(evaluations: Sequence[Mapping[str, Any]]) -> None:
    if len(evaluations) < 2:
        raise ValueError("At least two history-ablation evaluations are required")
    baseline = evaluations[0]
    baseline_sample_identity = _sample_identity(baseline)
    if baseline_sample_identity is None:
        raise ValueError(
            "History-ablation checkpoint comparison requires a frozen sample"
        )
    baseline_cases = sorted(
        {
            str(row["evaluation_case_id"])
            for row in baseline.get("case_target_profiles", [])
        }
    )
    for current in evaluations[1:]:
        if str(current.get("run_name")) != str(baseline.get("run_name")):
            raise ValueError("History-ablation checkpoints must come from the same model run")
        if str(current.get("split")) != str(baseline.get("split")):
            raise ValueError("History-ablation checkpoints must use the same split")
        if (current.get("cohort") or {}).get("identity") != (baseline.get("cohort") or {}).get("identity"):
            raise ValueError("History-ablation checkpoints must use the same source cohort")
        if list(current.get("conditions", [])) != list(baseline.get("conditions", [])):
            raise ValueError("History-ablation checkpoints must use the same conditions")
        if str(current.get("context_identity")) != str(baseline.get("context_identity")):
            raise ValueError("History-ablation checkpoint contexts are not identical")
        if _sample_identity(current) != baseline_sample_identity:
            raise ValueError("History-ablation checkpoints must use the same frozen sample")
        current_cases = sorted(
            {
                str(row["evaluation_case_id"])
                for row in current.get("case_target_profiles", [])
            }
        )
        if current_cases != baseline_cases:
            raise ValueError("History-ablation checkpoints do not contain the same cases")


def _find_rows(
    evaluation: Mapping[str, Any],
    *,
    table: str,
    group_type: str,
    group_value: str,
    condition_key: str,
    condition: str,
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in evaluation.get(table, [])
        if str(row.get("group_type")) == group_type
        and str(row.get("group_value")) == group_value
        and str(row.get(condition_key)) == condition
    ]


def _point_delta_row(
    evaluation: Mapping[str, Any], *, group_type: str, group_value: str, condition: str
) -> Mapping[str, Any] | None:
    rows = _find_rows(
        evaluation,
        table="paired_condition_deltas",
        group_type=group_type,
        group_value=group_value,
        condition_key="ablated_condition",
        condition=condition,
    )
    return None if not rows else rows[0]


def _condition_row(
    evaluation: Mapping[str, Any], *, group_type: str, group_value: str, condition: str
) -> Mapping[str, Any] | None:
    rows = _find_rows(
        evaluation,
        table="condition_summary",
        group_type=group_type,
        group_value=group_value,
        condition_key="condition",
        condition=condition,
    )
    return None if not rows else rows[0]


def _case_delta_lookup(
    evaluation: Mapping[str, Any], *, group_type: str, group_value: str, condition: str
) -> dict[str, Mapping[str, Any]]:
    return {
        str(row["evaluation_case_id"]): row
        for row in _find_rows(
            evaluation,
            table="case_condition_deltas",
            group_type=group_type,
            group_value=group_value,
            condition_key="ablated_condition",
            condition=condition,
        )
    }


def _case_effect_lookup(
    evaluation: Mapping[str, Any],
    *,
    group_type: str,
    group_value: str,
    effect_name: str,
) -> dict[str, dict[str, Any]]:
    """Return paired case-level NLL contrasts for one explicit history effect."""

    minuend_condition, subtrahend_condition, _ = _effect_spec(evaluation, effect_name)
    minuend = _case_delta_lookup(
        evaluation,
        group_type=group_type,
        group_value=group_value,
        condition=minuend_condition,
    )
    if subtrahend_condition == "true_history":
        subtrahend: dict[str, Mapping[str, Any]] = {}
        case_ids = sorted(minuend)
    else:
        subtrahend = _case_delta_lookup(
            evaluation,
            group_type=group_type,
            group_value=group_value,
            condition=subtrahend_condition,
        )
        if set(minuend) != set(subtrahend):
            raise ValueError(
                f"History-effect case alignment changed for {group_type}/{group_value}/"
                f"{effect_name}"
            )
        case_ids = sorted(minuend)

    output: dict[str, dict[str, Any]] = {}
    for case_id in case_ids:
        left = minuend[case_id]
        left_penalty = left.get("nll_penalty")
        right_penalty = (
            0.0
            if subtrahend_condition == "true_history"
            else subtrahend[case_id].get("nll_penalty")
        )
        left_count = int(left.get("target_count") or 0)
        right_count = (
            left_count
            if subtrahend_condition == "true_history"
            else int(subtrahend[case_id].get("target_count") or 0)
        )
        if left_count != right_count:
            raise ValueError(
                f"History-effect target counts differ for {case_id}/{group_type}/"
                f"{group_value}/{effect_name}"
            )
        value = (
            None
            if left_penalty is None or right_penalty is None
            else float(left_penalty) - float(right_penalty)
        )
        output[case_id] = {
            "evaluation_case_id": case_id,
            "target_count": left_count,
            "effect_value": value,
            "minuend_condition": minuend_condition,
            "subtrahend_condition": subtrahend_condition,
        }
    return output


def _summarize_case_effects(
    case_lookup: Mapping[str, Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> dict[str, Any] | None:
    case_ids = sorted(case_lookup)
    if not case_ids:
        return None
    counts = np.asarray(
        [float(case_lookup[case_id].get("target_count") or 0) for case_id in case_ids],
        dtype=float,
    )
    values = np.asarray(
        [
            np.nan
            if case_lookup[case_id].get("effect_value") is None
            else float(case_lookup[case_id]["effect_value"])
            for case_id in case_ids
        ],
        dtype=float,
    )
    defined = np.isfinite(values) & (counts > 0)
    if not np.any(defined):
        return None
    point_counts = counts[defined]
    point_values = values[defined]
    weighted = float(np.sum(point_values * point_counts) / np.sum(point_counts))
    macro = float(np.mean(point_values))

    rng = np.random.default_rng(int(bootstrap_seed))
    resamples = rng.integers(0, len(case_ids), size=(bootstrap_samples, len(case_ids)))
    sampled_values = values[resamples]
    sampled_counts = counts[resamples]
    valid = np.isfinite(sampled_values) & (sampled_counts > 0)
    denominators = np.where(valid, sampled_counts, 0.0).sum(axis=1)
    weighted_dist = np.divide(
        np.where(valid, sampled_values * sampled_counts, 0.0).sum(axis=1),
        denominators,
        out=np.full(bootstrap_samples, np.nan),
        where=denominators > 0,
    )
    defined_counts = valid.sum(axis=1)
    macro_dist = np.divide(
        np.where(valid, sampled_values, 0.0).sum(axis=1),
        defined_counts,
        out=np.full(bootstrap_samples, np.nan),
        where=defined_counts > 0,
    )
    lower, upper = _bootstrap_quantiles(weighted_dist, confidence_level)
    macro_lower, macro_upper = _bootstrap_quantiles(macro_dist, confidence_level)
    return {
        "cases": len(case_ids),
        "defined_cases": int(np.sum(defined)),
        "target_count": int(np.sum(point_counts)),
        "effect": weighted,
        "ci_lower": lower,
        "ci_upper": upper,
        "macro_effect": macro,
        "macro_ci_lower": macro_lower,
        "macro_ci_upper": macro_upper,
        "fraction_cases_positive": float(np.mean(point_values > 0.0)),
    }


def _effect_summary_rows(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    group_type: str,
    group_value: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    available_conditions = set(str(value) for value in evaluations[0].get("conditions", []))
    for evaluation_index, evaluation in enumerate(evaluations):
        for effect_index, effect_name in enumerate(HISTORY_EFFECTS):
            minuend, subtrahend, description = _effect_spec(evaluation, effect_name)
            if minuend not in available_conditions or subtrahend not in available_conditions:
                continue
            case_lookup = _case_effect_lookup(
                evaluation,
                group_type=group_type,
                group_value=group_value,
                effect_name=effect_name,
            )
            summary = _summarize_case_effects(
                case_lookup,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=(
                    int(bootstrap_seed)
                    + evaluation_index * 10_007
                    + effect_index * 1_009
                ),
                confidence_level=confidence_level,
            )
            if summary is None:
                continue
            rows.append(
                {
                    "label": str(evaluation["_label"]),
                    "artifact_name": evaluation.get("artifact", {}).get("name"),
                    "artifact_step": evaluation.get("artifact", {}).get("step"),
                    "group_type": group_type,
                    "group_value": group_value,
                    "effect_name": effect_name,
                    "effect_description": description,
                    "minuend_condition": minuend,
                    "subtrahend_condition": subtrahend,
                    **summary,
                }
            )
    return rows


def _paired_effect_checkpoint_delta_rows(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    group_type: str,
    group_value: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    available_conditions = set(str(value) for value in evaluations[0].get("conditions", []))
    for pair_index, (scope, previous, current) in enumerate(_comparison_pairs(evaluations)):
        for effect_index, effect_name in enumerate(HISTORY_EFFECTS):
            minuend, subtrahend, description = _effect_spec(previous, effect_name)
            if minuend not in available_conditions or subtrahend not in available_conditions:
                continue
            previous_lookup = _case_effect_lookup(
                previous,
                group_type=group_type,
                group_value=group_value,
                effect_name=effect_name,
            )
            current_lookup = _case_effect_lookup(
                current,
                group_type=group_type,
                group_value=group_value,
                effect_name=effect_name,
            )
            if set(previous_lookup) != set(current_lookup):
                raise ValueError(
                    f"History-effect case alignment changed across checkpoints for "
                    f"{group_type}/{group_value}/{effect_name}"
                )
            case_ids = sorted(previous_lookup)
            if not case_ids:
                continue
            counts = np.asarray(
                [float(previous_lookup[case_id].get("target_count") or 0) for case_id in case_ids],
                dtype=float,
            )
            previous_values = np.asarray(
                [
                    np.nan
                    if previous_lookup[case_id].get("effect_value") is None
                    else float(previous_lookup[case_id]["effect_value"])
                    for case_id in case_ids
                ],
                dtype=float,
            )
            current_values = np.asarray(
                [
                    np.nan
                    if current_lookup[case_id].get("effect_value") is None
                    else float(current_lookup[case_id]["effect_value"])
                    for case_id in case_ids
                ],
                dtype=float,
            )
            if any(
                int(previous_lookup[case_id].get("target_count") or 0)
                != int(current_lookup[case_id].get("target_count") or 0)
                for case_id in case_ids
            ):
                raise ValueError("History-effect target counts changed across checkpoints")
            defined = np.isfinite(previous_values) & np.isfinite(current_values) & (counts > 0)
            if not np.any(defined):
                continue

            point_counts = counts[defined]
            previous_point = float(
                np.sum(previous_values[defined] * point_counts) / np.sum(point_counts)
            )
            current_point = float(
                np.sum(current_values[defined] * point_counts) / np.sum(point_counts)
            )
            previous_macro = float(np.mean(previous_values[defined]))
            current_macro = float(np.mean(current_values[defined]))

            rng = np.random.default_rng(
                int(bootstrap_seed) + pair_index * 100_003 + effect_index * 1_009
            )
            resamples = rng.integers(0, len(case_ids), size=(bootstrap_samples, len(case_ids)))
            previous_sample = previous_values[resamples]
            current_sample = current_values[resamples]
            count_sample = counts[resamples]
            valid = np.isfinite(previous_sample) & np.isfinite(current_sample) & (count_sample > 0)
            denominators = np.where(valid, count_sample, 0.0).sum(axis=1)
            previous_weighted = np.divide(
                np.where(valid, previous_sample * count_sample, 0.0).sum(axis=1),
                denominators,
                out=np.full(bootstrap_samples, np.nan),
                where=denominators > 0,
            )
            current_weighted = np.divide(
                np.where(valid, current_sample * count_sample, 0.0).sum(axis=1),
                denominators,
                out=np.full(bootstrap_samples, np.nan),
                where=denominators > 0,
            )
            defined_counts = valid.sum(axis=1)
            previous_macro_dist = np.divide(
                np.where(valid, previous_sample, 0.0).sum(axis=1),
                defined_counts,
                out=np.full(bootstrap_samples, np.nan),
                where=defined_counts > 0,
            )
            current_macro_dist = np.divide(
                np.where(valid, current_sample, 0.0).sum(axis=1),
                defined_counts,
                out=np.full(bootstrap_samples, np.nan),
                where=defined_counts > 0,
            )
            change_dist = current_weighted - previous_weighted
            macro_change_dist = current_macro_dist - previous_macro_dist
            lower, upper = _bootstrap_quantiles(change_dist, confidence_level)
            macro_lower, macro_upper = _bootstrap_quantiles(macro_change_dist, confidence_level)
            output.append(
                {
                    "comparison_scope": scope,
                    "from_label": str(previous["_label"]),
                    "to_label": str(current["_label"]),
                    "from_step": previous.get("artifact", {}).get("step"),
                    "to_step": current.get("artifact", {}).get("step"),
                    "group_type": group_type,
                    "group_value": group_value,
                    "effect_name": effect_name,
                    "effect_description": description,
                    "minuend_condition": minuend,
                    "subtrahend_condition": subtrahend,
                    "defined_cases": int(np.sum(defined)),
                    "from_effect": previous_point,
                    "to_effect": current_point,
                    "effect_change": current_point - previous_point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "from_macro_effect": previous_macro,
                    "to_macro_effect": current_macro,
                    "macro_effect_change": current_macro - previous_macro,
                    "macro_ci_lower": macro_lower,
                    "macro_ci_upper": macro_upper,
                    "bootstrap_samples": int(bootstrap_samples),
                    "bootstrap_seed": int(bootstrap_seed),
                    "confidence_level": float(confidence_level),
                    "resampling_unit": "paired_evaluation_case",
                }
            )
    return output


def _bootstrap_quantiles(values: np.ndarray, confidence_level: float) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    alpha = (1.0 - float(confidence_level)) / 2.0
    return (
        float(np.quantile(finite, alpha, method="linear")),
        float(np.quantile(finite, 1.0 - alpha, method="linear")),
    )


def _checkpoint_penalty_rows(evaluations: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        conditions = [
            str(value) for value in evaluation.get("conditions", []) if value != "true_history"
        ]
        for condition in conditions:
            row = _point_delta_row(
                evaluation,
                group_type="composite",
                group_value="clinical_content",
                condition=condition,
            )
            if row is None:
                continue
            case_rows = _case_delta_lookup(
                evaluation,
                group_type="composite",
                group_value="clinical_content",
                condition=condition,
            )
            defined = [
                item for item in case_rows.values() if item.get("nll_penalty") is not None
            ]
            positive = sum(float(item["nll_penalty"]) > 0.0 for item in defined)
            rows.append(
                {
                    "label": str(evaluation["_label"]),
                    "artifact_name": evaluation.get("artifact", {}).get("name"),
                    "artifact_step": evaluation.get("artifact", {}).get("step"),
                    "ablated_condition": condition,
                    "cases": int(row.get("cases") or len(case_rows)),
                    "defined_cases": int(row.get("defined_cases") or len(defined)),
                    "nll_penalty": row.get("nll_penalty"),
                    "ci_lower": row.get("ci_lower"),
                    "ci_upper": row.get("ci_upper"),
                    "macro_nll_penalty": row.get("macro_nll_penalty"),
                    "macro_ci_lower": row.get("macro_ci_lower"),
                    "macro_ci_upper": row.get("macro_ci_upper"),
                    "fraction_cases_positive": (
                        None if not defined else float(positive / len(defined))
                    ),
                }
            )
    return rows


def _condition_nll_rows(evaluations: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        for condition in evaluation.get("conditions", []):
            row = _condition_row(
                evaluation,
                group_type="composite",
                group_value="clinical_content",
                condition=str(condition),
            )
            if row is None:
                continue
            rows.append(
                {
                    "label": str(evaluation["_label"]),
                    "artifact_step": evaluation.get("artifact", {}).get("step"),
                    "condition": str(condition),
                    "target_count": row.get("target_count"),
                    "mean_nll": row.get("mean_nll"),
                    "ci_lower": row.get("ci_lower"),
                    "ci_upper": row.get("ci_upper"),
                    "macro_mean_nll": row.get("macro_mean_nll"),
                    "macro_ci_lower": row.get("macro_ci_lower"),
                    "macro_ci_upper": row.get("macro_ci_upper"),
                }
            )
    return rows


def _family_penalty_rows(evaluations: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        for family in CLINICAL_FAMILIES:
            for condition in evaluation.get("conditions", []):
                condition = str(condition)
                if condition == "true_history":
                    continue
                row = _point_delta_row(
                    evaluation,
                    group_type="family",
                    group_value=family,
                    condition=condition,
                )
                if row is None or row.get("nll_penalty") is None:
                    continue
                rows.append(
                    {
                        "label": str(evaluation["_label"]),
                        "artifact_step": evaluation.get("artifact", {}).get("step"),
                        "family": family,
                        "ablated_condition": condition,
                        "defined_cases": row.get("defined_cases"),
                        "nll_penalty": row.get("nll_penalty"),
                        "ci_lower": row.get("ci_lower"),
                        "ci_upper": row.get("ci_upper"),
                        "macro_nll_penalty": row.get("macro_nll_penalty"),
                        "macro_ci_lower": row.get("macro_ci_lower"),
                        "macro_ci_upper": row.get("macro_ci_upper"),
                    }
                )
    return rows


def _paired_checkpoint_delta_rows(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    group_type: str,
    group_value: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least one")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")
    output: list[dict[str, Any]] = []
    all_conditions = [
        str(value) for value in evaluations[0].get("conditions", []) if value != "true_history"
    ]
    for pair_index, (scope, previous, current) in enumerate(_comparison_pairs(evaluations)):
        for condition_index, condition in enumerate(all_conditions):
            previous_lookup = _case_delta_lookup(
                previous,
                group_type=group_type,
                group_value=group_value,
                condition=condition,
            )
            current_lookup = _case_delta_lookup(
                current,
                group_type=group_type,
                group_value=group_value,
                condition=condition,
            )
            case_ids = sorted(set(previous_lookup) | set(current_lookup))
            if set(previous_lookup) != set(current_lookup):
                raise ValueError(
                    f"History-ablation case alignment changed for {group_type}/{group_value}/{condition}"
                )
            counts = np.asarray(
                [float(previous_lookup[case_id].get("target_count") or 0) for case_id in case_ids],
                dtype=float,
            )
            previous_values = np.asarray(
                [
                    np.nan
                    if previous_lookup[case_id].get("nll_penalty") is None
                    else float(previous_lookup[case_id]["nll_penalty"])
                    for case_id in case_ids
                ],
                dtype=float,
            )
            current_values = np.asarray(
                [
                    np.nan
                    if current_lookup[case_id].get("nll_penalty") is None
                    else float(current_lookup[case_id]["nll_penalty"])
                    for case_id in case_ids
                ],
                dtype=float,
            )
            defined = np.isfinite(previous_values) & np.isfinite(current_values) & (counts > 0)
            if not np.any(defined):
                continue
            if any(
                int(previous_lookup[case_id].get("target_count") or 0)
                != int(current_lookup[case_id].get("target_count") or 0)
                for case_id in case_ids
            ):
                raise ValueError("History-ablation target counts changed across checkpoints")
            rng = np.random.default_rng(
                int(bootstrap_seed) + pair_index * 1009 + condition_index * 97
            )
            resamples = rng.integers(0, len(case_ids), size=(bootstrap_samples, len(case_ids)))
            previous_sample = previous_values[resamples]
            current_sample = current_values[resamples]
            count_sample = counts[resamples]
            valid = np.isfinite(previous_sample) & np.isfinite(current_sample) & (count_sample > 0)
            weighted_denominator = np.where(valid, count_sample, 0.0).sum(axis=1)
            previous_weighted = np.divide(
                np.where(valid, previous_sample * count_sample, 0.0).sum(axis=1),
                weighted_denominator,
                out=np.full(bootstrap_samples, np.nan),
                where=weighted_denominator > 0,
            )
            current_weighted = np.divide(
                np.where(valid, current_sample * count_sample, 0.0).sum(axis=1),
                weighted_denominator,
                out=np.full(bootstrap_samples, np.nan),
                where=weighted_denominator > 0,
            )
            defined_counts = valid.sum(axis=1)
            previous_macro = np.divide(
                np.where(valid, previous_sample, 0.0).sum(axis=1),
                defined_counts,
                out=np.full(bootstrap_samples, np.nan),
                where=defined_counts > 0,
            )
            current_macro = np.divide(
                np.where(valid, current_sample, 0.0).sum(axis=1),
                defined_counts,
                out=np.full(bootstrap_samples, np.nan),
                where=defined_counts > 0,
            )
            weighted_change_dist = current_weighted - previous_weighted
            macro_change_dist = current_macro - previous_macro
            weighted_lower, weighted_upper = _bootstrap_quantiles(
                weighted_change_dist, confidence_level
            )
            macro_lower, macro_upper = _bootstrap_quantiles(
                macro_change_dist, confidence_level
            )
            point_counts = counts[defined]
            previous_point = float(
                np.sum(previous_values[defined] * point_counts) / np.sum(point_counts)
            )
            current_point = float(
                np.sum(current_values[defined] * point_counts) / np.sum(point_counts)
            )
            previous_macro_point = float(np.mean(previous_values[defined]))
            current_macro_point = float(np.mean(current_values[defined]))
            output.append(
                {
                    "comparison_scope": scope,
                    "from_label": str(previous["_label"]),
                    "to_label": str(current["_label"]),
                    "from_step": previous.get("artifact", {}).get("step"),
                    "to_step": current.get("artifact", {}).get("step"),
                    "group_type": group_type,
                    "group_value": group_value,
                    "ablated_condition": condition,
                    "defined_cases": int(np.sum(defined)),
                    "from_nll_penalty": previous_point,
                    "to_nll_penalty": current_point,
                    "history_benefit_change": current_point - previous_point,
                    "ci_lower": weighted_lower,
                    "ci_upper": weighted_upper,
                    "from_macro_nll_penalty": previous_macro_point,
                    "to_macro_nll_penalty": current_macro_point,
                    "macro_history_benefit_change": current_macro_point - previous_macro_point,
                    "macro_ci_lower": macro_lower,
                    "macro_ci_upper": macro_upper,
                    "bootstrap_samples": int(bootstrap_samples),
                    "bootstrap_seed": int(bootstrap_seed),
                    "confidence_level": float(confidence_level),
                    "resampling_unit": "paired_evaluation_case",
                }
            )
    return output



def _history_depth_checkpoint_rows(
    evaluations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        for row in evaluation.get("history_depth_response", []):
            rows.append({
                "label": str(evaluation["_label"]),
                "artifact_name": evaluation.get("artifact", {}).get("name"),
                "artifact_step": evaluation.get("artifact", {}).get("step"),
                **dict(row),
            })
    return rows

def compare_history_ablation_evaluations(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compare patient-history utilization across matched model checkpoints."""

    _validate_comparable(evaluations)
    baseline = evaluations[0]
    latest = evaluations[-1]
    checkpoint_summary = _checkpoint_penalty_rows(evaluations)
    condition_nll_summary = _condition_nll_rows(evaluations)
    family_checkpoint_summary = _family_penalty_rows(evaluations)
    history_depth_checkpoint_summary = _history_depth_checkpoint_rows(evaluations)
    paired_checkpoint_deltas = _paired_checkpoint_delta_rows(
        evaluations,
        group_type="composite",
        group_value="clinical_content",
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    family_checkpoint_deltas: list[dict[str, Any]] = []
    for family_index, family in enumerate(CLINICAL_FAMILIES):
        family_checkpoint_deltas.extend(
            _paired_checkpoint_delta_rows(
                evaluations,
                group_type="family",
                group_value=family,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + (family_index + 1) * 100_003,
                confidence_level=confidence_level,
            )
        )

    effect_summary = _effect_summary_rows(
        evaluations,
        group_type="composite",
        group_value="clinical_content",
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed + 700_001,
        confidence_level=confidence_level,
    )
    effect_checkpoint_deltas = _paired_effect_checkpoint_delta_rows(
        evaluations,
        group_type="composite",
        group_value="clinical_content",
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed + 800_001,
        confidence_level=confidence_level,
    )
    family_effect_summary: list[dict[str, Any]] = []
    family_effect_checkpoint_deltas: list[dict[str, Any]] = []
    for family_index, family in enumerate(CLINICAL_FAMILIES):
        family_effect_summary.extend(
            _effect_summary_rows(
                evaluations,
                group_type="family",
                group_value=family,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 900_001 + family_index * 100_003,
                confidence_level=confidence_level,
            )
        )
        family_effect_checkpoint_deltas.extend(
            _paired_effect_checkpoint_delta_rows(
                evaluations,
                group_type="family",
                group_value=family,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 1_000_001 + family_index * 100_003,
                confidence_level=confidence_level,
            )
        )
    return {
        "status": "passed",
        "format_version": "0.2",
        "created_at_utc": _utc_now_iso(),
        "run_name": baseline.get("run_name"),
        "run_identity": baseline.get("run_identity"),
        "split": baseline.get("split"),
        "cohort": baseline.get("cohort"),
        "history_ablation_sample": baseline.get("history_ablation_sample"),
        "context_identity": baseline.get("context_identity"),
        "conditions": baseline.get("conditions"),
        "baseline_label": str(baseline["_label"]),
        "latest_label": str(latest["_label"]),
        "bootstrap": {
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "confidence_level": float(confidence_level),
            "resampling_unit": "paired_evaluation_case",
        },
        "inputs": [
            {
                "label": str(item["_label"]),
                "source_path": item.get("_source_path"),
                "artifact": item.get("artifact"),
            }
            for item in evaluations
        ],
        "checkpoint_summary": checkpoint_summary,
        "condition_nll_summary": condition_nll_summary,
        "family_checkpoint_summary": family_checkpoint_summary,
        "history_depth_checkpoint_summary": history_depth_checkpoint_summary,
        "paired_checkpoint_deltas": paired_checkpoint_deltas,
        "family_checkpoint_deltas": family_checkpoint_deltas,
        "history_effect_definitions": [
            {
                "effect_name": name,
                "minuend_condition": _effect_spec(evaluations[0], name)[0],
                "subtrahend_condition": _effect_spec(evaluations[0], name)[1],
                "description": _effect_spec(evaluations[0], name)[2],
            }
            for name in HISTORY_EFFECTS
        ],
        "effect_summary": effect_summary,
        "effect_checkpoint_deltas": effect_checkpoint_deltas,
        "family_effect_summary": family_effect_summary,
        "family_effect_checkpoint_deltas": family_effect_checkpoint_deltas,
    }


def render_history_ablation_comparison_markdown(result: Mapping[str, Any]) -> str:
    sample = result.get("history_ablation_sample") or {}
    lines = [
        "# SEEK patient-history utilization across checkpoints",
        "",
        f"- Run: `{result['run_name']}`",
        f"- Cohort: `{(result.get('cohort') or {}).get('name')}`",
        f"- Baseline: `{result['baseline_label']}`",
        f"- Latest: `{result['latest_label']}`",
    ]
    if sample.get("name"):
        lines.append(
            f"- Frozen history-ablation sample: `{sample['name']}` (`{sample.get('identity', 'NA')}`)"
        )
    lines.extend(
        [
            "",
            "Positive NLL penalties mean the identical clinical target was harder to predict after replacing or removing the true patient history.",
            "The explicit history-effect contrasts below separate useful correct-history gain, patient specificity, wrong-history interference, and long-range-history benefit.",
            "",
            "## Clinical history benefit",
            "",
            "| Checkpoint | Ablation | Token-weighted penalty | 95% CI | Case-macro penalty | Positive cases |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in result.get("checkpoint_summary", []):
        ci = (
            "NA"
            if row.get("ci_lower") is None or row.get("ci_upper") is None
            else f"[{float(row['ci_lower']):.4f}, {float(row['ci_upper']):.4f}]"
        )
        positive = row.get("fraction_cases_positive")
        lines.append(
            f"| `{row['label']}` | `{row['ablated_condition']}` | "
            f"{float(row['nll_penalty']):.4f} | {ci} | "
            f"{float(row['macro_nll_penalty']):.4f} | "
            f"{'NA' if positive is None else f'{100.0 * float(positive):.1f}%'} |"
        )
    lines.extend(
        [
            "",
            "## Explicit history effects",
            "",
            "| Checkpoint | Effect | Contrast | Token-weighted effect | 95% CI | Case-macro effect | Positive cases |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in result.get("effect_summary", []):
        ci = (
            "NA"
            if row.get("ci_lower") is None or row.get("ci_upper") is None
            else f"[{float(row['ci_lower']):.4f}, {float(row['ci_upper']):.4f}]"
        )
        positive = row.get("fraction_cases_positive")
        contrast = f"{row['minuend_condition']} − {row['subtrahend_condition']}"
        lines.append(
            f"| `{row['label']}` | `{row['effect_name']}` | `{contrast}` | "
            f"{float(row['effect']):.4f} | {ci} | {float(row['macro_effect']):.4f} | "
            f"{'NA' if positive is None else f'{100.0 * float(positive):.1f}%'} |"
        )
    lines.extend(
        [
            "",
            "## Change in explicit history effects across checkpoints",
            "",
            "| Scope | From | To | Effect | Δ effect | 95% CI |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in result.get("effect_checkpoint_deltas", []):
        ci = (
            "NA"
            if row.get("ci_lower") is None or row.get("ci_upper") is None
            else f"[{float(row['ci_lower']):.4f}, {float(row['ci_upper']):.4f}]"
        )
        lines.append(
            f"| {row['comparison_scope']} | `{row['from_label']}` | `{row['to_label']}` | "
            f"`{row['effect_name']}` | {float(row['effect_change']):.4f} | {ci} |"
        )
    depth_rows = result.get("history_depth_checkpoint_summary", [])
    if depth_rows:
        lines.extend([
            "",
            "## History-depth dose response",
            "",
            "| Checkpoint | Prior encounters | Clinical NLL | Penalty vs full |",
            "|---|---:|---:|---:|",
        ])
        for row in depth_rows:
            mean_nll = "NA" if row.get("mean_nll") is None else f"{float(row['mean_nll']):.4f}"
            penalty_value = row.get("nll_penalty_vs_full")
            penalty = "NA" if penalty_value is None else f"{float(penalty_value):.4f}"
            lines.append(
                f"| `{row['label']}` | {row['depth_label']} | {mean_nll} | {penalty} |"
            )

    lines.extend(
        [
            "",
            "## Legacy ablation-penalty changes across checkpoints",
            "",
            "| Scope | From | To | Ablation | Δ history benefit | 95% CI |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in result.get("paired_checkpoint_deltas", []):
        ci = (
            "NA"
            if row.get("ci_lower") is None or row.get("ci_upper") is None
            else f"[{float(row['ci_lower']):.4f}, {float(row['ci_upper']):.4f}]"
        )
        lines.append(
            f"| {row['comparison_scope']} | `{row['from_label']}` | `{row['to_label']}` | "
            f"`{row['ablated_condition']}` | {float(row['history_benefit_change']):.4f} | {ci} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_plots(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = Path(output_root) / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    labels = [str(item["label"]) for item in result.get("inputs", [])]
    steps = np.asarray(
        [
            index if item.get("artifact", {}).get("step") is None else int(item["artifact"]["step"])
            for index, item in enumerate(result.get("inputs", []))
        ],
        dtype=float,
    )

    benefit_path = plots / "history_benefit_curve.png"
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    markers = ("o", "s", "^", "D")
    for condition_index, condition in enumerate(
        [str(value) for value in result.get("conditions", []) if value != "true_history"]
    ):
        lookup = {
            str(row["label"]): row
            for row in result.get("checkpoint_summary", [])
            if str(row["ablated_condition"]) == condition
        }
        if not lookup:
            continue
        y = np.asarray([float(lookup[label]["nll_penalty"]) for label in labels], dtype=float)
        lower = np.asarray([y[i] - float(lookup[label]["ci_lower"]) for i, label in enumerate(labels)])
        upper = np.asarray([float(lookup[label]["ci_upper"]) - y[i] for i, label in enumerate(labels)])
        ax.errorbar(
            steps,
            y,
            yerr=np.asarray([np.maximum(lower, 0), np.maximum(upper, 0)]),
            marker=markers[condition_index % len(markers)],
            linewidth=2.0,
            markersize=6,
            capsize=4,
            label=condition.replace("_", " ").title(),
        )
    ax.axhline(0.0, linewidth=1.0)
    ax.set_xticks(steps, [f"{int(value):,}" for value in steps])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Clinical NLL penalty vs true history")
    ax.set_title("SEEK utilization of patient-specific longitudinal history", pad=12)
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(benefit_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    effects_path = plots / "history_effects_curve.png"
    fig, ax = plt.subplots(figsize=(9.4, 5.5))
    effect_labels = {
        "useful_history_gain": "Useful history gain",
        "patient_specificity": "Patient specificity",
        "wrong_history_interference": "Wrong-history interference",
        "long_range_history_benefit": "Long-range history benefit",
    }
    for effect_index, effect_name in enumerate(HISTORY_EFFECTS):
        lookup = {
            str(row["label"]): row
            for row in result.get("effect_summary", [])
            if str(row.get("effect_name")) == effect_name
        }
        if not lookup or any(label not in lookup for label in labels):
            continue
        y = np.asarray([float(lookup[label]["effect"]) for label in labels], dtype=float)
        lower = np.asarray(
            [
                0.0
                if lookup[label].get("ci_lower") is None
                else max(0.0, y[i] - float(lookup[label]["ci_lower"]))
                for i, label in enumerate(labels)
            ],
            dtype=float,
        )
        upper = np.asarray(
            [
                0.0
                if lookup[label].get("ci_upper") is None
                else max(0.0, float(lookup[label]["ci_upper"]) - y[i])
                for i, label in enumerate(labels)
            ],
            dtype=float,
        )
        ax.errorbar(
            steps,
            y,
            yerr=np.asarray([lower, upper]),
            marker=markers[effect_index % len(markers)],
            linewidth=2.0,
            markersize=6,
            capsize=4,
            label=effect_labels.get(effect_name, effect_name.replace("_", " ").title()),
        )
    ax.axhline(0.0, linewidth=1.0)
    ax.set_xticks(steps, [f"{int(value):,}" for value in steps])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Clinical NLL contrast")
    ax.set_title("Distinct effects of longitudinal history on clinical prediction", pad=12)
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(effects_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    condition_path = plots / "history_condition_nll_curve.png"
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for condition_index, condition in enumerate(result.get("conditions", [])):
        condition = str(condition)
        lookup = {
            str(row["label"]): row
            for row in result.get("condition_nll_summary", [])
            if str(row["condition"]) == condition
        }
        if not lookup:
            continue
        y = np.asarray([float(lookup[label]["mean_nll"]) for label in labels], dtype=float)
        ax.plot(
            steps,
            y,
            marker=markers[condition_index % len(markers)],
            linewidth=2.0,
            markersize=6,
            label=condition.replace("_", " ").title(),
        )
    ax.set_xticks(steps, [f"{int(value):,}" for value in steps])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Clinical-target NLL")
    ax.set_title("Clinical prediction under history-context ablations", pad=12)
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(condition_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    family_path = plots / "history_family_benefit.png"
    latest_label = str(result.get("latest_label"))
    latest_rows = [
        row
        for row in result.get("family_checkpoint_summary", [])
        if str(row["label"]) == latest_label
        and str(row["ablated_condition"]) == "wrong_patient_history"
    ]
    if not latest_rows:
        latest_rows = [
            row
            for row in result.get("family_checkpoint_summary", [])
            if str(row["label"]) == latest_label
        ]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    names = [str(row["family"]).replace("_", " ").title() for row in latest_rows]
    values = [float(row["nll_penalty"]) for row in latest_rows]
    ax.barh(names, values)
    ax.axvline(0.0, linewidth=1.0)
    ax.set_xlabel("Clinical-family NLL penalty vs true history")
    ax.set_title(f"History benefit by clinical family at {latest_label}", pad=12)
    ax.grid(axis="x", alpha=0.20)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(family_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    family_effects_path = plots / "history_family_effects.png"
    latest_effect_rows = [
        row
        for row in result.get("family_effect_summary", [])
        if str(row.get("label")) == latest_label
        and str(row.get("effect_name")) in HISTORY_EFFECTS
    ]
    represented_families = [
        family
        for family in CLINICAL_FAMILIES
        if any(str(row.get("group_value")) == family for row in latest_effect_rows)
    ]
    fig, ax = plt.subplots(figsize=(10.0, max(4.8, 0.8 * len(represented_families) + 2.4)))
    if represented_families:
        effect_names = list(HISTORY_EFFECTS)
        y_base = np.arange(len(represented_families), dtype=float)
        total_height = 0.76
        bar_height = total_height / max(1, len(effect_names))
        for effect_index, effect_name in enumerate(effect_names):
            lookup = {
                str(row["group_value"]): row
                for row in latest_effect_rows
                if str(row.get("effect_name")) == effect_name
            }
            values = [
                float(lookup[family]["effect"]) if family in lookup else 0.0
                for family in represented_families
            ]
            offsets = y_base - total_height / 2 + bar_height * (effect_index + 0.5)
            ax.barh(
                offsets,
                values,
                height=bar_height * 0.9,
                label=effect_labels.get(effect_name, effect_name.replace("_", " ").title()),
            )
        ax.set_yticks(
            y_base,
            [family.replace("_", " ").title() for family in represented_families],
        )
        ax.legend(frameon=False, fontsize=8)
    ax.axvline(0.0, linewidth=1.0)
    ax.set_xlabel("Clinical-family NLL contrast")
    ax.set_title(f"History effects by clinical family at {latest_label}", pad=12)
    ax.grid(axis="x", alpha=0.20)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(family_effects_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    depth_path = plots / "history_depth_response.png"
    depth_rows = list(result.get("history_depth_checkpoint_summary", []))
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    if depth_rows:
        ordered_depths: list[str] = []
        for row in depth_rows:
            value = str(row.get("depth_label"))
            if value not in ordered_depths:
                ordered_depths.append(value)
        ordered_depths.sort(
            key=lambda value: (10**9 if value == "full" else int(value))
        )
        x = np.arange(len(ordered_depths), dtype=float)
        for label_index, label in enumerate(labels):
            lookup = {
                str(row.get("depth_label")): row
                for row in depth_rows
                if str(row.get("label")) == label
            }
            if any(depth not in lookup for depth in ordered_depths):
                continue
            y = np.asarray([float(lookup[depth]["mean_nll"]) for depth in ordered_depths])
            ax.plot(
                x, y, marker=markers[label_index % len(markers)], linewidth=2.0,
                markersize=6, label=label,
            )
        ax.set_xticks(x, ["Full" if depth == "full" else depth for depth in ordered_depths])
        ax.legend(frameon=False)
    ax.set_xlabel("Prior encounters retained")
    ax.set_ylabel("Clinical-target NLL")
    ax.set_title("History-depth dose response", pad=12)
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(depth_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {
        "history_benefit_curve": benefit_path,
        "history_effects_curve": effects_path,
        "history_condition_nll_curve": condition_path,
        "history_family_benefit": family_path,
        "history_family_effects": family_effects_path,
        "history_depth_response": depth_path,
    }


def write_history_ablation_comparison(
    *, result: Mapping[str, Any], output_root: Path
) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    summary_json = root / "summary.json"
    summary_md = root / "summary.md"
    summary_json.write_text(
        json.dumps(dict(result), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    summary_md.write_text(
        render_history_ablation_comparison_markdown(result), encoding="utf-8"
    )
    files: dict[str, Path] = {
        "summary_json": summary_json,
        "summary_markdown": summary_md,
    }
    for name in (
        "checkpoint_summary",
        "condition_nll_summary",
        "family_checkpoint_summary",
        "paired_checkpoint_deltas",
        "family_checkpoint_deltas",
        "effect_summary",
        "effect_checkpoint_deltas",
        "family_effect_summary",
        "family_effect_checkpoint_deltas",
        "history_depth_checkpoint_summary",
    ):
        rows = list(result.get(name, []))
        if not rows:
            continue
        path = root / f"{name}.parquet"
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(
            path, compression="zstd", statistics=True
        )
        files[name] = path
    files.update(_write_plots(result, root))
    return files


def load_history_ablation_comparison(path: Path) -> dict[str, Any]:
    root = Path(path)
    summary_path = root / "summary.json" if root.is_dir() else root
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing history-ablation comparison: {summary_path}")
    value = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("status") != "passed":
        raise ValueError(f"Invalid history-ablation comparison: {summary_path}")
    value["_source_path"] = str(summary_path.resolve())
    return value
