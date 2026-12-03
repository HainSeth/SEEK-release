"""Evaluation of next-encounter, short-horizon, and long-term SEEK forecasts."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.contract import build_evaluation_contract, write_evaluation_contract
from seek.evaluation.future_cohort import (
    code_matches_outcome,
    load_future_forecast_cohort,
    normalize_clinical_code,
)
from seek.evaluation.progress import ProgressReporter

FUTURE_EVALUATION_FORMAT_VERSION = "seek-future-evaluation-v1"
PROBABILITY_MODES = ("end_to_end", "conditional_usable")
NEXT_TIME_BINS = (
    ("lt_1d", 0.0, 1.0),
    ("1d_7d", 1.0, 7.0),
    ("7d_30d", 7.0, 30.0),
    ("30d_90d", 30.0, 90.0),
    ("90d_365d", 90.0, 365.0),
    ("ge_365d", 365.0, math.inf),
)


def _event_key(row: Mapping[str, Any]) -> tuple[str, str, str | None]:
    normalized = normalize_clinical_code(str(row.get("code", "")))
    event_type = str(row.get("event_type") or (normalized[0] if normalized else "other"))
    code = str(row.get("code", "")) if normalized is None else normalized[1]
    # Fixed-horizon numeric-lab forecasting scores whether a lab is obtained.
    # Exact observed MEDS timestamps do not carry SEEK's tokenized quantile bin,
    # so including generated Q-values would create an asymmetric truth key.
    # Current-encounter completion continues to score lab+quantile jointly.
    value = None if event_type == "numeric_lab" else row.get("value")
    return event_type, code, None if value is None else str(value)


def _event_universe_identity(keys: Sequence[tuple[str, str, str | None]]) -> str:
    payload = json.dumps(list(keys), separators=(",", ":"), sort_keys=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _bootstrap_mean(values: np.ndarray, *, samples: int, seed: int, confidence_level: float) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, values.size, size=(int(samples), values.size))
    means = values[indices].mean(axis=1)
    alpha = (1.0 - float(confidence_level)) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _reliability(p: np.ndarray, y: np.ndarray, *, bins: int) -> tuple[list[dict[str, Any]], float]:
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    rows: list[dict[str, Any]] = []
    total = max(1, p.size)
    ece = 0.0
    for index in range(int(bins)):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)
        count = int(mask.sum())
        if count:
            mean_p = float(p[mask].mean())
            mean_y = float(y[mask].mean())
            ece += (count / total) * abs(mean_p - mean_y)
        else:
            mean_p = mean_y = None
        rows.append({
            "bin_index": index,
            "lower": lower,
            "upper": upper,
            "count": count,
            "mean_probability": mean_p,
            "observed_frequency": mean_y,
        })
    return rows, float(ece)


def _binary_metrics(
    *,
    probabilities: Sequence[float],
    labels: Sequence[int],
    case_ids: Sequence[str],
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
    reliability_bins: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.shape != y.shape or p.size != len(case_ids):
        raise ValueError("probabilities, labels, and case_ids must align")
    losses = (p - y) ** 2
    brier = float(losses.mean()) if losses.size else math.nan
    prevalence = float(y.mean()) if y.size else math.nan
    baseline_losses = (prevalence - y) ** 2
    baseline = float(baseline_losses.mean()) if y.size else math.nan
    skill = None if not y.size or baseline <= 0 else float(1.0 - brier / baseline)
    ci_lower, ci_upper = _bootstrap_mean(
        losses,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    reliability, ece = _reliability(p, y, bins=reliability_bins)
    has_both = len(set(int(value) for value in y.tolist())) > 1
    auroc = float(roc_auc_score(y, p)) if has_both else None
    auprc = float(average_precision_score(y, p)) if has_both else None
    case_rows = [
        {"evaluation_case_id": case_id, "label": int(label), "probability": float(prob), "brier_loss": float(loss)}
        for case_id, label, prob, loss in zip(case_ids, y, p, losses, strict=True)
    ]
    return (
        {
            "cases": int(y.size),
            "positives": int(y.sum()),
            "prevalence": prevalence,
            "brier_score": brier,
            "brier_ci_lower": ci_lower,
            "brier_ci_upper": ci_upper,
            "prevalence_baseline_brier": baseline,
            "brier_skill_score": skill,
            "expected_calibration_error": ece,
            "auroc": auroc,
            "auprc": auprc,
        },
        reliability,
        case_rows,
    )


def _rollouts_by_case(rollouts: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollouts:
        result[str(row["evaluation_case_id"])].append(dict(row))
    return dict(result)


def _events_by_case_rollout(events: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    result: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in events:
        result[(str(row["evaluation_case_id"]), int(row["rollout_id"]))].append(dict(row))
    return dict(result)


def _eligible_rollouts_for_horizon(rows: Sequence[Mapping[str, Any]], horizon_days: int) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if bool(row.get("death_before_requested_boundary"))
        or str(row.get("stop_reason")) == "outcome_reached"
        or float(row.get("covered_representative_days") or 0.0) >= float(horizon_days)
    ]


def _common_observed_universe(
    outcomes: Sequence[Mapping[str, Any]],
    *,
    horizon_days: int | None,
    minimum_event_cases: int,
) -> tuple[tuple[str, str, str | None], ...]:
    cases_by_key: dict[tuple[str, str, str | None], set[str]] = defaultdict(set)
    for row in outcomes:
        observed_horizon = row.get("horizon_days")
        if horizon_days is None:
            if observed_horizon is not None:
                continue
        elif observed_horizon is None or int(observed_horizon) != int(horizon_days):
            continue
        if int(row.get("label") or 0) != 1:
            continue
        key = _event_key(row)
        cases_by_key[key].add(str(row["evaluation_case_id"]))
    return tuple(sorted(
        (key for key, cases in cases_by_key.items() if len(cases) >= int(minimum_event_cases)),
        key=lambda value: (value[0], value[1], "" if value[2] is None else value[2]),
    ))


def _event_probability_analysis(
    *,
    cases: Sequence[Mapping[str, Any]],
    outcomes: Sequence[Mapping[str, Any]],
    rollouts_by_case: Mapping[str, Sequence[Mapping[str, Any]]],
    events_by_rollout: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]],
    horizon_days: int | None,
    minimum_event_cases: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
    reliability_bins: int,
) -> dict[str, Any]:
    universe = _common_observed_universe(
        outcomes, horizon_days=horizon_days, minimum_event_cases=minimum_event_cases
    )
    if not universe:
        return {
            "event_universe": [], "event_universe_identity": None,
            "event_universe_size": 0, "summary_rows": [], "case_scores": [],
            "reliability": [], "case_event_probabilities": [],
            "off_universe_generated_events": [],
        }
    universe_set = set(universe)
    observed: dict[str, set[tuple[str, str, str | None]]] = defaultdict(set)
    for row in outcomes:
        observed_horizon = row.get("horizon_days")
        if horizon_days is None:
            if observed_horizon is not None:
                continue
        elif observed_horizon is None or int(observed_horizon) != int(horizon_days):
            continue
        if int(row.get("label") or 0) == 1:
            observed[str(row["evaluation_case_id"])].add(_event_key(row))

    pair_rows: list[dict[str, Any]] = []
    off_universe_rollouts: dict[tuple[str, str, str | None], set[tuple[str, int]]] = defaultdict(set)
    off_universe_cases: dict[tuple[str, str, str | None], set[str]] = defaultdict(set)
    for case in cases:
        case_id = str(case["evaluation_case_id"])
        all_rollouts = list(rollouts_by_case.get(case_id, ()))
        conditional = (
            [row for row in all_rollouts if bool(row.get("reached_requested_stop"))]
            if horizon_days is None
            else _eligible_rollouts_for_horizon(all_rollouts, horizon_days)
        )
        denominators = {"end_to_end": len(all_rollouts), "conditional_usable": len(conditional)}
        allowed_ids = {
            "end_to_end": {int(row["rollout_id"]) for row in all_rollouts},
            "conditional_usable": {int(row["rollout_id"]) for row in conditional},
        }
        for rollout in all_rollouts:
            rollout_id = int(rollout["rollout_id"])
            seen_off: set[tuple[str, str, str | None]] = set()
            for event in events_by_rollout.get((case_id, rollout_id), ()):
                if not bool(event.get("is_valid", True)):
                    continue
                if horizon_days is not None and float(event.get("relative_elapsed_seconds") or 0.0) > horizon_days * 86400.0:
                    continue
                if normalize_clinical_code(str(event.get("code", ""))) is None:
                    continue
                key = _event_key(event)
                if key not in universe_set:
                    seen_off.add(key)
            for key in seen_off:
                off_universe_rollouts[key].add((case_id, rollout_id))
                off_universe_cases[key].add(case_id)

        for mode in PROBABILITY_MODES:
            denominator = denominators[mode]
            if denominator <= 0:
                continue
            for key in universe:
                count = 0
                for rollout_id in allowed_ids[mode]:
                    rows = events_by_rollout.get((case_id, rollout_id), ())
                    found = False
                    for event in rows:
                        if not bool(event.get("is_valid", True)):
                            continue
                        if horizon_days is not None and float(event.get("relative_elapsed_seconds") or 0.0) > horizon_days * 86400.0:
                            continue
                        if _event_key(event) == key:
                            found = True
                            break
                    count += int(found)
                pair_rows.append({
                    "evaluation_case_id": case_id,
                    "probability_mode": mode,
                    "event_type": key[0], "code": key[1], "value": key[2],
                    "observed": int(key in observed.get(case_id, set())),
                    "probability": count / denominator,
                })

    summary_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    case_scores: list[dict[str, Any]] = []
    families = sorted({key[0] for key in universe})
    groups: list[tuple[str, str, str | None]] = [("overall", "clinical_events", None)]
    groups.extend(("family", family, family) for family in families)
    for mode in PROBABILITY_MODES:
        mode_rows = [row for row in pair_rows if row["probability_mode"] == mode]
        for group_type, group_value, family in groups:
            selected = mode_rows if family is None else [row for row in mode_rows if row["event_type"] == family]
            if not selected:
                continue
            by_case: dict[str, list[float]] = defaultdict(list)
            for row in selected:
                by_case[str(row["evaluation_case_id"])].append(
                    (float(row["probability"]) - int(row["observed"])) ** 2
                )
            case_losses = np.asarray([float(np.mean(values)) for values in by_case.values()], dtype=np.float64)
            brier = float(np.mean([(float(row["probability"]) - int(row["observed"])) ** 2 for row in selected]))
            prevalence_by_event: dict[tuple[str, str, str | None], float] = {}
            selected_keys = sorted(
                {_event_key(row) for row in selected},
                key=lambda value: (value[0], value[1], "" if value[2] is None else value[2]),
            )
            for key in selected_keys:
                key_rows = [row for row in selected if _event_key(row) == key]
                prevalence_by_event[key] = float(np.mean([int(row["observed"]) for row in key_rows]))
            baseline = float(np.mean([
                (prevalence_by_event[_event_key(row)] - int(row["observed"])) ** 2
                for row in selected
            ]))
            ci_lower, ci_upper = _bootstrap_mean(
                case_losses, samples=bootstrap_samples, seed=bootstrap_seed, confidence_level=confidence_level
            )
            p = np.asarray([float(row["probability"]) for row in selected])
            y = np.asarray([int(row["observed"]) for row in selected])
            reliability, ece = _reliability(p, y, bins=reliability_bins)
            for row in reliability:
                reliability_rows.append({
                    "probability_mode": mode, "group_type": group_type,
                    "group_value": group_value, "horizon_days": horizon_days, **row,
                })
            summary_rows.append({
                "probability_mode": mode,
                "group_type": group_type,
                "group_value": group_value,
                "horizon_days": horizon_days,
                "cases": len(by_case),
                "event_universe_size": len(selected_keys),
                "brier_score": brier,
                "brier_ci_lower": ci_lower,
                "brier_ci_upper": ci_upper,
                "prevalence_baseline_brier": baseline,
                "brier_skill_score": None if baseline <= 0 else 1.0 - brier / baseline,
                "expected_calibration_error": ece,
            })
            for case_id, losses in by_case.items():
                case_scores.append({
                    "evaluation_case_id": case_id,
                    "probability_mode": mode,
                    "group_type": group_type,
                    "group_value": group_value,
                    "horizon_days": horizon_days,
                    "brier_score": float(np.mean(losses)),
                })

    off_universe_rows = [
        {
            "event_type": key[0], "code": key[1], "value": key[2],
            "generated_case_count": len(off_universe_cases[key]),
            "generated_rollout_occurrences": len(off_universe_rollouts[key]),
        }
        for key in sorted(off_universe_rollouts, key=lambda value: (value[0], value[1], "" if value[2] is None else value[2]))
    ]
    return {
        "event_universe": [list(key) for key in universe],
        "event_universe_identity": _event_universe_identity(universe),
        "event_universe_size": len(universe),
        "summary_rows": summary_rows,
        "case_scores": case_scores,
        "reliability": reliability_rows,
        "case_event_probabilities": pair_rows,
        "off_universe_generated_events": off_universe_rows,
    }


def _require_nonnegative_delay(days: float, *, label: str) -> float:
    value = float(days)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative delay in days; observed={value}")
    return value


def _time_bin(days: float) -> str:
    value = _require_nonnegative_delay(days, label="next-encounter delay")
    for name, lower, upper in NEXT_TIME_BINS:
        if lower <= value < upper:
            return name
    return NEXT_TIME_BINS[-1][0]


def _evaluate_next_encounter(
    *,
    cases: Sequence[Mapping[str, Any]],
    outcomes: Sequence[Mapping[str, Any]],
    rollouts_by_case: Mapping[str, Sequence[Mapping[str, Any]]],
    events_by_rollout: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]],
    minimum_event_cases: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
    reliability_bins: int,
) -> dict[str, Any]:
    encounter_types = sorted({str(case["next_encounter_type"]) for case in cases})
    type_pairs: list[dict[str, Any]] = []
    time_pairs: list[dict[str, Any]] = []
    delay_errors: list[dict[str, Any]] = []
    completion = []
    for case in cases:
        case_id = str(case["evaluation_case_id"])
        rows = list(rollouts_by_case.get(case_id, ()))
        usable = [row for row in rows if bool(row.get("reached_requested_stop"))]
        completion.append(len(usable) / len(rows) if rows else 0.0)
        for mode, selected in (("end_to_end", rows), ("conditional_usable", usable)):
            if not selected:
                continue
            denominator = len(selected)
            for encounter_type in encounter_types:
                p = sum(str(row.get("predicted_next_encounter_type")) == encounter_type for row in selected) / denominator
                type_pairs.append({
                    "evaluation_case_id": case_id, "probability_mode": mode,
                    "category": encounter_type,
                    "observed": int(str(case["next_encounter_type"]) == encounter_type),
                    "probability": p,
                })
            true_bin = _time_bin(float(case["next_delay_days"]))
            for bin_name, _, _ in NEXT_TIME_BINS:
                p = sum(
                    row.get("predicted_next_delay_days") is not None
                    and _time_bin(float(row["predicted_next_delay_days"])) == bin_name
                    for row in selected
                ) / denominator
                time_pairs.append({
                    "evaluation_case_id": case_id, "probability_mode": mode,
                    "category": bin_name, "observed": int(true_bin == bin_name), "probability": p,
                })
            predicted_delays = [float(row["predicted_next_delay_days"]) for row in selected if row.get("predicted_next_delay_days") is not None]
            if predicted_delays:
                median = _require_nonnegative_delay(
                    float(np.median(predicted_delays)),
                    label=f"median predicted next-encounter delay for {case_id}",
                )
                true = _require_nonnegative_delay(
                    float(case["next_delay_days"]),
                    label=f"observed next-encounter delay for {case_id}",
                )
                delay_errors.append({
                    "evaluation_case_id": case_id, "probability_mode": mode,
                    "true_delay_days": true, "median_predicted_delay_days": median,
                    "absolute_log1p_error": abs(math.log1p(median) - math.log1p(true)),
                })

    def multiclass_summary(rows: Sequence[Mapping[str, Any]], group: str) -> list[dict[str, Any]]:
        result = []
        categories = sorted({str(row["category"]) for row in rows})
        prevalence = {
            category: float(np.mean([int(row["observed"]) for row in rows if str(row["category"]) == category and row["probability_mode"] == "end_to_end"]))
            for category in categories
        }
        for mode in PROBABILITY_MODES:
            selected = [row for row in rows if row["probability_mode"] == mode]
            if not selected:
                continue
            losses_by_case: dict[str, list[float]] = defaultdict(list)
            baseline_by_case: dict[str, list[float]] = defaultdict(list)
            for row in selected:
                case_id = str(row["evaluation_case_id"])
                losses_by_case[case_id].append((float(row["probability"]) - int(row["observed"])) ** 2)
                baseline_by_case[case_id].append((prevalence[str(row["category"])] - int(row["observed"])) ** 2)
            case_losses = np.asarray([float(np.mean(value)) for value in losses_by_case.values()])
            baseline_losses = np.asarray([float(np.mean(baseline_by_case[case_id])) for case_id in losses_by_case])
            ci = _bootstrap_mean(case_losses, samples=bootstrap_samples, seed=bootstrap_seed, confidence_level=confidence_level)
            brier = float(np.mean(case_losses))
            baseline = float(np.mean(baseline_losses))
            result.append({
                "probability_mode": mode, "group_type": group, "horizon_days": None,
                "cases": len(losses_by_case), "brier_score": brier,
                "brier_ci_lower": ci[0], "brier_ci_upper": ci[1],
                "prevalence_baseline_brier": baseline,
                "brier_skill_score": None if baseline <= 0 else float(1.0 - brier / baseline),
            })
        return result

    event_analysis = _event_probability_analysis(
        cases=cases, outcomes=outcomes, rollouts_by_case=rollouts_by_case,
        events_by_rollout=events_by_rollout, horizon_days=None,
        minimum_event_cases=minimum_event_cases, bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed, confidence_level=confidence_level,
        reliability_bins=reliability_bins,
    )
    summaries = multiclass_summary(type_pairs, "next_encounter_type") + multiclass_summary(time_pairs, "next_encounter_time_bin") + event_analysis["summary_rows"]
    null_delay = float(np.median([float(case["next_delay_days"]) for case in cases])) if cases else None
    for mode in PROBABILITY_MODES:
        mode_rows = [row for row in delay_errors if row["probability_mode"] == mode]
        values = [row["absolute_log1p_error"] for row in mode_rows]
        if values:
            baseline_values = [
                abs(math.log1p(float(null_delay)) - math.log1p(float(row["true_delay_days"])))
                for row in mode_rows
            ] if null_delay is not None else []
            summaries.append({
                "probability_mode": mode, "group_type": "next_encounter_delay", "horizon_days": None,
                "cases": len(values), "median_absolute_log1p_error": float(np.median(values)),
                "mean_absolute_log1p_error": float(np.mean(values)),
                "null_median_delay_days": null_delay,
                "null_mean_absolute_log1p_error": None if not baseline_values else float(np.mean(baseline_values)),
            })
    return {
        "completion_fraction_mean": float(np.mean(completion)) if completion else 0.0,
        "summary_rows": summaries,
        "type_probabilities": type_pairs,
        "time_bin_probabilities": time_pairs,
        "delay_errors": delay_errors,
        **{f"event_{key}": value for key, value in event_analysis.items()},
    }


def _evaluate_short_horizon(
    *,
    cases: Sequence[Mapping[str, Any]], outcomes: Sequence[Mapping[str, Any]],
    rollouts_by_case: Mapping[str, Sequence[Mapping[str, Any]]],
    events_by_rollout: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]],
    horizons: Sequence[int], minimum_event_cases: int,
    bootstrap_samples: int, bootstrap_seed: int, confidence_level: float, reliability_bins: int,
) -> dict[str, Any]:
    per_horizon = []
    summary_rows: list[dict[str, Any]] = []
    case_scores: list[dict[str, Any]] = []
    reliability: list[dict[str, Any]] = []
    probabilities: list[dict[str, Any]] = []
    off_universe: list[dict[str, Any]] = []
    for horizon in horizons:
        result = _event_probability_analysis(
            cases=cases, outcomes=outcomes, rollouts_by_case=rollouts_by_case,
            events_by_rollout=events_by_rollout, horizon_days=int(horizon),
            minimum_event_cases=minimum_event_cases, bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + int(horizon), confidence_level=confidence_level,
            reliability_bins=reliability_bins,
        )
        per_horizon.append({
            "horizon_days": int(horizon),
            "event_universe_identity": result["event_universe_identity"],
            "event_universe_size": result["event_universe_size"],
            "event_universe": result["event_universe"],
        })
        summary_rows.extend(result["summary_rows"])
        case_scores.extend(result["case_scores"])
        reliability.extend({"horizon_days": int(horizon), **row} for row in result["reliability"])
        probabilities.extend({"horizon_days": int(horizon), **row} for row in result.get("case_event_probabilities", []))
        off_universe.extend({"horizon_days": int(horizon), **row} for row in result.get("off_universe_generated_events", []))
    return {
        "horizons": per_horizon,
        "summary_rows": summary_rows,
        "case_scores": case_scores,
        "reliability": reliability,
        "case_event_probabilities": probabilities,
        "off_universe_generated_events": off_universe,
    }


def _evaluate_disease_risk(
    *,
    cases: Sequence[Mapping[str, Any]], outcomes: Sequence[Mapping[str, Any]],
    rollouts_by_case: Mapping[str, Sequence[Mapping[str, Any]]],
    events_by_rollout: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]],
    horizons: Sequence[int], outcome_prefixes: Sequence[str], outcome_exact_codes: Sequence[str],
    bootstrap_samples: int, bootstrap_seed: int, confidence_level: float, reliability_bins: int,
) -> dict[str, Any]:
    labels = {(str(row["evaluation_case_id"]), int(row["horizon_days"])): row for row in outcomes if row.get("horizon_days") is not None}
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
                selected = all_rows if mode == "end_to_end" else _eligible_rollouts_for_horizon(all_rows, int(horizon))
                if not selected:
                    continue
                positives = 0
                for rollout in selected:
                    rollout_id = int(rollout["rollout_id"])
                    found = False
                    for event in events_by_rollout.get((case_id, rollout_id), ()):
                        if not bool(event.get("is_valid", True)):
                            continue
                        if float(event.get("relative_elapsed_seconds") or 0.0) > int(horizon) * 86400.0:
                            continue
                        if code_matches_outcome(
                            str(event.get("code", "")), prefixes=outcome_prefixes, exact_codes=outcome_exact_codes
                        ):
                            found = True
                            break
                    positives += int(found)
                p = positives / len(selected)
                probs.append(p); ys.append(int(truth["label"])); ids.append(case_id)
                by_case_horizon_mode[(case_id, int(horizon), mode)] = p
            metrics, rel, case_rows = _binary_metrics(
                probabilities=probs, labels=ys, case_ids=ids,
                bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed + int(horizon),
                confidence_level=confidence_level, reliability_bins=reliability_bins,
            )
            summary_rows.append({"probability_mode": mode, "group_type": "disease_risk", "horizon_days": int(horizon), **metrics})
            reliability_rows.extend({"probability_mode": mode, "horizon_days": int(horizon), **row} for row in rel)
            for row in case_rows:
                case_probability_rows.append({"probability_mode": mode, "horizon_days": int(horizon), **row})
                case_score_rows.append({
                    "evaluation_case_id": row["evaluation_case_id"], "probability_mode": mode,
                    "group_type": "disease_risk", "horizon_days": int(horizon), "brier_score": row["brier_loss"],
                })

    coherence_rows: list[dict[str, Any]] = []
    sorted_horizons = sorted(int(value) for value in horizons)
    for case in cases:
        case_id = str(case["evaluation_case_id"])
        for mode in PROBABILITY_MODES:
            values = [by_case_horizon_mode.get((case_id, horizon, mode)) for horizon in sorted_horizons]
            available = [value for value in values if value is not None]
            if len(available) < 2:
                continue
            violations = sum(float(right) + 1e-12 < float(left) for left, right in zip(available, available[1:]))
            coherence_rows.append({
                "evaluation_case_id": case_id, "probability_mode": mode,
                "horizons_days": sorted_horizons, "probabilities": available,
                "monotonicity_violations": violations,
            })
    coherence_summary = {
        mode: {
            "cases": len([row for row in coherence_rows if row["probability_mode"] == mode]),
            "violation_case_fraction": (
                float(np.mean([row["monotonicity_violations"] > 0 for row in coherence_rows if row["probability_mode"] == mode]))
                if any(row["probability_mode"] == mode for row in coherence_rows) else None
            ),
        }
        for mode in PROBABILITY_MODES
    }
    return {
        "summary_rows": summary_rows, "reliability": reliability_rows,
        "case_probabilities": case_probability_rows, "case_scores": case_score_rows,
        "temporal_coherence": coherence_rows, "temporal_coherence_summary": coherence_summary,
    }


def evaluate_future_forecast(
    *,
    cohort_root: Path,
    rollout_root: Path,
    minimum_event_cases: int = 5,
    reliability_bins: int = 10,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    progress: ProgressReporter | None = None,
    max_rollouts_per_case: int | None = None,
) -> dict[str, Any]:
    from seek.evaluation.future_rollout import load_future_forecast_rollouts

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    rollout_manifest, rollouts, events = load_future_forecast_rollouts(rollout_root)
    if cohort_manifest["cohort_identity"] != (rollout_manifest.get("cohort") or {}).get("identity"):
        raise ValueError("Future cohort and rollout cohort identities differ")
    if cohort_manifest["task"] != rollout_manifest.get("task"):
        raise ValueError("Future cohort and rollout task differ")
    if max_rollouts_per_case is not None:
        maximum = int(max_rollouts_per_case)
        if maximum < 1:
            raise ValueError("max_rollouts_per_case must be at least one")
        kept_ids: dict[str, set[int]] = {}
        grouped_ids: dict[str, list[int]] = defaultdict(list)
        for row in rollouts:
            grouped_ids[str(row["evaluation_case_id"])].append(int(row["rollout_id"]))
        for case_id, values in grouped_ids.items():
            kept_ids[case_id] = set(sorted(values)[:maximum])
        rollouts = [
            row for row in rollouts
            if int(row["rollout_id"]) in kept_ids.get(str(row["evaluation_case_id"]), set())
        ]
        events = [
            row for row in events
            if int(row["rollout_id"]) in kept_ids.get(str(row["evaluation_case_id"]), set())
        ]
    task = str(cohort_manifest["task"])
    if progress is not None:
        progress.heartbeat(message=f"scoring {task}: cases={len(cases):,}; rollouts={len(rollouts):,}", force=True)
    rollout_case_ids = {str(row["evaluation_case_id"]) for row in rollouts}
    if rollout_case_ids:
        cases = [row for row in cases if str(row["evaluation_case_id"]) in rollout_case_ids]
        outcomes = [row for row in outcomes if str(row["evaluation_case_id"]) in rollout_case_ids]
    by_case = _rollouts_by_case(rollouts)
    by_rollout = _events_by_case_rollout(events)
    parameters = cohort_manifest.get("parameters") or {}
    horizons = [int(value) for value in parameters.get("horizons_days", [])]
    stop_counts = Counter(str(row.get("stop_reason")) for row in rollouts)
    rollout_coverage: list[dict[str, Any]] = []
    if task == "next_encounter":
        rollout_coverage.append({
            "horizon_days": None,
            "rollouts": len(rollouts),
            "usable_rollouts": sum(bool(row.get("reached_requested_stop")) for row in rollouts),
            "usable_fraction": (
                sum(bool(row.get("reached_requested_stop")) for row in rollouts) / len(rollouts)
                if rollouts else 0.0
            ),
        })
    else:
        for horizon in horizons:
            eligible_count = sum(
                bool(row.get("death_before_requested_boundary"))
                or str(row.get("stop_reason")) == "outcome_reached"
                or float(row.get("covered_representative_days") or 0.0) >= float(horizon)
                for row in rollouts
            )
            rollout_coverage.append({
                "horizon_days": int(horizon),
                "rollouts": len(rollouts),
                "usable_rollouts": int(eligible_count),
                "usable_fraction": (eligible_count / len(rollouts) if rollouts else 0.0),
            })
    rollout_diagnostics = {
        "rollout_count": len(rollouts),
        "stop_reason_counts": dict(sorted(stop_counts.items())),
        "sliding_context_fraction": (
            float(np.mean([bool(row.get("used_sliding_window")) for row in rollouts]))
            if rollouts else 0.0
        ),
        "max_new_tokens_fraction": (
            float(np.mean([str(row.get("stop_reason")) == "max_new_tokens" for row in rollouts]))
            if rollouts else 0.0
        ),
    }
    if task == "next_encounter":
        analysis = _evaluate_next_encounter(
            cases=cases, outcomes=outcomes, rollouts_by_case=by_case, events_by_rollout=by_rollout,
            minimum_event_cases=minimum_event_cases, bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed, confidence_level=confidence_level, reliability_bins=reliability_bins,
        )
    elif task == "short_horizon":
        analysis = _evaluate_short_horizon(
            cases=cases, outcomes=outcomes, rollouts_by_case=by_case, events_by_rollout=by_rollout,
            horizons=horizons, minimum_event_cases=minimum_event_cases,
            bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level, reliability_bins=reliability_bins,
        )
    elif task == "disease_risk":
        analysis = _evaluate_disease_risk(
            cases=cases, outcomes=outcomes, rollouts_by_case=by_case, events_by_rollout=by_rollout,
            horizons=horizons,
            outcome_prefixes=parameters.get("outcome_code_prefixes") or (),
            outcome_exact_codes=parameters.get("outcome_exact_codes") or (),
            bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level, reliability_bins=reliability_bins,
        )
    else:
        raise ValueError(f"Unsupported future task: {task}")

    return {
        "format_version": FUTURE_EVALUATION_FORMAT_VERSION,
        "evaluation_type": f"future_{task}",
        "task": task,
        "run_name": rollout_manifest.get("run_name"),
        "run_identity": rollout_manifest.get("run_identity"),
        "artifact_name": rollout_manifest.get("artifact_name"),
        "artifact_step": rollout_manifest.get("artifact_step"),
        "cohort": {
            "name": cohort_manifest["name"], "identity": cohort_manifest["cohort_identity"],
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


def write_future_forecast_evaluation(result: Mapping[str, Any], output_root: Path, *, vocabulary_sha256: str | None = None) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    summary = {key: value for key, value in result.items() if not isinstance(value, list)}
    summary["summary_rows"] = result.get("summary_rows", [])
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    files["summary_json"] = summary_path
    for key in (
        "summary_rows", "case_scores", "reliability", "case_event_probabilities",
        "type_probabilities", "time_bin_probabilities", "delay_errors", "case_probabilities",
        "temporal_coherence", "off_universe_generated_events", "rollout_coverage",
    ):
        rows = result.get(key)
        if not rows:
            continue
        path = root / f"{key}.parquet"
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(path, compression="zstd", statistics=True)
        files[key] = path
    # Next-encounter event analysis uses event_-prefixed storage keys.
    for key in (
        "event_case_scores", "event_reliability", "event_case_event_probabilities",
        "event_off_universe_generated_events",
    ):
        rows = result.get(key)
        if not rows:
            continue
        path = root / f"{key}.parquet"
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(path, compression="zstd", statistics=True)
        files[key] = path

    comparison_rows = _future_case_brier_rows(result)
    if comparison_rows:
        comparison_path = root / "comparison_case_scores.parquet"
        pl.DataFrame(comparison_rows, infer_schema_length=None).write_parquet(
            comparison_path, compression="zstd", statistics=True
        )
        files["comparison_case_scores"] = comparison_path

    contract = build_evaluation_contract(
        evaluation_type=str(result["evaluation_type"]),
        run_name=result.get("run_name"), run_identity=result.get("run_identity"),
        artifact_name=result.get("artifact_name"), artifact_step=result.get("artifact_step"),
        vocabulary_sha256=vocabulary_sha256,
        cohort_name=(result.get("cohort") or {}).get("name"),
        cohort_identity=(result.get("cohort") or {}).get("identity"),
        bootstrap_samples=int(result["bootstrap_samples"]), bootstrap_seed=int(result["bootstrap_seed"]),
        confidence_level=float(result["confidence_level"]),
        extra={
            "task": result["task"],
            "sampling": result.get("sampling"),
            "minimum_event_cases": result.get("minimum_event_cases"),
            "reliability_bins": result.get("reliability_bins"),
            "cohort_parameters": result.get("cohort_parameters"),
            "next_time_bins": [
                [name, lower, None if math.isinf(upper) else upper]
                for name, lower, upper in NEXT_TIME_BINS
            ] if result.get("task") == "next_encounter" else None,
        },
    )
    files["evaluation_contract"] = write_evaluation_contract(contract, root)
    lines = [
        f"# SEEK future forecast: {result['task']}", "",
        f"- Run/artifact: `{result.get('run_name')}` / `{result.get('artifact_name')}`",
        f"- Cohort: `{(result.get('cohort') or {}).get('name')}`",
        f"- Cases: {(result.get('cohort') or {}).get('case_count')}",
        f"- Rollout stop reasons: `{(result.get('rollout_diagnostics') or {}).get('stop_reason_counts')}`",
        f"- Max-token-budget fraction: {(result.get('rollout_diagnostics') or {}).get('max_new_tokens_fraction')}",
        "", "## Headline metrics", "",
        "| Mode | Group | Horizon | Brier | Skill | AUROC | AUPRC | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result.get("summary_rows", []):
        lines.append(
            f"| {row.get('probability_mode')} | {row.get('group_type')} | {row.get('horizon_days') or ''} | "
            f"{row.get('brier_score', '')} | {row.get('brier_skill_score', '')} | {row.get('auroc', '')} | "
            f"{row.get('auprc', '')} | {row.get('expected_calibration_error', '')} |"
        )
    md = root / "summary.md"; md.write_text("\n".join(lines) + "\n", encoding="utf-8"); files["summary_markdown"] = md
    return files


def load_future_forecast_evaluation(path: Path, *, label: str | None = None) -> dict[str, Any]:
    import polars as pl

    root = Path(path).resolve()
    if root.is_file(): root = root.parent
    value = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    value["_source_path"] = str(root)
    value["_label"] = label or str(value.get("artifact_name") or root.name)
    case_path = root / "comparison_case_scores.parquet"
    if not case_path.exists():
        case_path = root / "case_scores.parquet"
    if not case_path.exists() and (root / "event_case_scores.parquet").exists():
        case_path = root / "event_case_scores.parquet"
    value["case_scores"] = pl.read_parquet(case_path).to_dicts() if case_path.exists() else []
    return value


def compare_future_forecasts(
    evaluations: Sequence[Mapping[str, Any]], *, bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729, confidence_level: float = 0.95,
) -> dict[str, Any]:
    if len(evaluations) < 2:
        raise ValueError("At least two future evaluations are required")
    first = evaluations[0]
    for other in evaluations[1:]:
        if other.get("evaluation_type") != first.get("evaluation_type") or other.get("task") != first.get("task"):
            raise ValueError("Future forecast tasks differ")
        if (other.get("cohort") or {}).get("identity") != (first.get("cohort") or {}).get("identity"):
            raise ValueError("Future forecast cohort identities differ")
        if other.get("sampling") != first.get("sampling"):
            raise ValueError("Future forecast sampling contracts differ")
        if int(other.get("minimum_event_cases") or 0) != int(first.get("minimum_event_cases") or 0):
            raise ValueError("Future forecast event-universe thresholds differ")
        if other.get("event_event_universe_identity") != first.get("event_event_universe_identity"):
            raise ValueError("Next-encounter clinical event universes differ")
        if other.get("horizons") != first.get("horizons"):
            raise ValueError("Future forecast horizon event universes differ")
    inputs = [{"label": row.get("_label"), "run_name": row.get("run_name"), "artifact_name": row.get("artifact_name"), "artifact_step": row.get("artifact_step")} for row in evaluations]
    deltas: list[dict[str, Any]] = []
    pairs = [(0, index, "baseline") for index in range(1, len(evaluations))]
    pairs.extend((index - 1, index, "sequential") for index in range(2, len(evaluations)))
    seen = set()
    for left_index, right_index, scope in pairs:
        keypair = (left_index, right_index)
        if keypair in seen:
            scope = "baseline_and_sequential"
        seen.add(keypair)
        left, right = evaluations[left_index], evaluations[right_index]
        left_rows = left.get("case_scores") or []
        right_rows = right.get("case_scores") or []
        common_groups = sorted({
            (row.get("probability_mode"), row.get("group_type"), row.get("horizon_days")) for row in left_rows
        } & {
            (row.get("probability_mode"), row.get("group_type"), row.get("horizon_days")) for row in right_rows
        }, key=str)
        for group in common_groups:
            mode, group_type, horizon = group
            lmap = {str(row["evaluation_case_id"]): float(row["brier_score"]) for row in left_rows if (row.get("probability_mode"), row.get("group_type"), row.get("horizon_days")) == group}
            rmap = {str(row["evaluation_case_id"]): float(row["brier_score"]) for row in right_rows if (row.get("probability_mode"), row.get("group_type"), row.get("horizon_days")) == group}
            ids = sorted(set(lmap) & set(rmap))
            if not ids:
                continue
            values = np.asarray([rmap[case_id] - lmap[case_id] for case_id in ids], dtype=np.float64)
            ci = _bootstrap_mean(values, samples=bootstrap_samples, seed=bootstrap_seed + left_index * 100 + right_index, confidence_level=confidence_level)
            deltas.append({
                "from_label": left.get("_label"), "to_label": right.get("_label"),
                "comparison_scope": scope, "probability_mode": mode, "group_type": group_type,
                "horizon_days": horizon, "cases": len(ids), "brier_change": float(values.mean()),
                "ci_lower": ci[0], "ci_upper": ci[1],
            })
    return {
        "format_version": "seek-future-comparison-v1", "task": first.get("task"),
        "cohort": first.get("cohort"), "inputs": inputs, "paired_brier_deltas": deltas,
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": bootstrap_seed,
        "confidence_level": confidence_level,
    }


def write_future_forecast_comparison(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    json_path = root / "summary.json"; json_path.write_text(json.dumps(dict(result), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    delta_path = root / "paired_brier_deltas.parquet"; pl.DataFrame(result["paired_brier_deltas"], infer_schema_length=None).write_parquet(delta_path, compression="zstd", statistics=True)
    return {"summary_json": json_path, "paired_brier_deltas": delta_path}


def _future_case_brier_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return case-level Brier rows for convergence comparisons."""

    rows: list[dict[str, Any]] = []
    for row in result.get("case_scores", []) or []:
        rows.append(dict(row))
    for row in result.get("event_case_scores", []) or []:
        rows.append(dict(row))

    # Next-encounter multiclass groups persist probabilities rather than case
    # scores. Collapse category-level squared errors within each case.
    for key, group_type in (
        ("type_probabilities", "next_encounter_type"),
        ("time_bin_probabilities", "next_encounter_time_bin"),
    ):
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in result.get(key, []) or []:
            grouped[(str(row["evaluation_case_id"]), str(row["probability_mode"]))].append(
                (float(row["probability"]) - int(row["observed"])) ** 2
            )
        for (case_id, mode), losses in grouped.items():
            rows.append({
                "evaluation_case_id": case_id,
                "probability_mode": mode,
                "group_type": group_type,
                "horizon_days": None,
                "brier_score": float(np.mean(np.asarray(losses, dtype=np.float64))),
            })
    return rows


def evaluate_future_rollout_convergence(
    *,
    cohort_root: Path,
    rollout_root: Path,
    rollout_counts: Sequence[int] = (1, 2, 4, 8, 16, 32),
    minimum_event_cases: int = 5,
    reliability_bins: int = 10,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Evaluate nested rollout-prefix convergence without new generation."""

    from seek.evaluation.future_rollout import load_future_forecast_rollouts

    _, raw_rollouts, _ = load_future_forecast_rollouts(rollout_root)
    by_case: dict[str, list[int]] = defaultdict(list)
    for row in raw_rollouts:
        by_case[str(row["evaluation_case_id"])].append(int(row["rollout_id"]))
    if not by_case:
        raise ValueError("No persisted future rollouts available for convergence")
    maximum_available = min(len(set(values)) for values in by_case.values())
    counts = tuple(sorted({int(value) for value in rollout_counts}))
    if not counts or counts[0] < 1:
        raise ValueError("rollout_counts must contain positive integers")
    invalid = [value for value in counts if value > maximum_available]
    if invalid:
        raise ValueError(f"Requested rollout counts {invalid} exceed minimum persisted count {maximum_available}")
    reference_n = max(counts)

    evaluations: dict[int, dict[str, Any]] = {}
    if progress is not None:
        progress.reset(label="future-rollout-convergence/prefixes")
    for index, n in enumerate(counts, start=1):
        evaluations[n] = evaluate_future_forecast(
            cohort_root=cohort_root,
            rollout_root=rollout_root,
            minimum_event_cases=minimum_event_cases,
            reliability_bins=reliability_bins,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level,
            progress=None,
            max_rollouts_per_case=n,
        )
        if progress is not None:
            progress.progress(index, len(counts), message=f"nested rollouts/case={n}")

    summary_rows: list[dict[str, Any]] = []
    for n, result in evaluations.items():
        for row in result.get("summary_rows", []) or []:
            if row.get("brier_score") is None:
                continue
            summary_rows.append({"rollouts_per_case": n, **dict(row)})

    case_maps: dict[int, dict[tuple[str, str, str, int | None], float]] = {}
    for n, result in evaluations.items():
        mapping: dict[tuple[str, str, str, int | None], float] = {}
        for row in _future_case_brier_rows(result):
            mapping[(
                str(row["evaluation_case_id"]),
                str(row.get("probability_mode")),
                str(row.get("group_type")),
                None if row.get("horizon_days") is None else int(row["horizon_days"]),
            )] = float(row["brier_score"])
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
        for (mode, group_type, horizon), values in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1], -1 if item[0][2] is None else item[0][2])):
            arr = np.asarray(values, dtype=np.float64)
            lower, upper = _bootstrap_mean(
                arr,
                samples=bootstrap_samples,
                seed=bootstrap_seed + n,
                confidence_level=confidence_level,
            )
            paired.append({
                "rollouts_per_case": n,
                "reference_rollouts_per_case": reference_n,
                "probability_mode": mode,
                "group_type": group_type,
                "horizon_days": horizon,
                "paired_cases": int(arr.size),
                "brier_delta_vs_reference": float(arr.mean()),
                "ci_lower": lower,
                "ci_upper": upper,
            })

    reference_result = evaluations[reference_n]
    return {
        "format_version": "seek-future-rollout-convergence-v1",
        "task": reference_result["task"],
        "run_name": reference_result.get("run_name"),
        "artifact_name": reference_result.get("artifact_name"),
        "cohort": reference_result.get("cohort"),
        "rollout_counts": list(counts),
        "reference_rollouts_per_case": reference_n,
        "summary_rows": summary_rows,
        "paired_brier_deltas": paired,
        "bootstrap": {"samples": bootstrap_samples, "seed": bootstrap_seed, "confidence_level": confidence_level},
    }


def write_future_rollout_convergence(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "summary": root / "summary.json",
        "summary_rows": root / "summary_rows.parquet",
        "paired_brier_deltas": root / "paired_brier_deltas.parquet",
    }
    files["summary"].write_text(json.dumps(dict(result), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    pl.DataFrame(result["summary_rows"], infer_schema_length=None).write_parquet(files["summary_rows"], compression="zstd", statistics=True)
    pl.DataFrame(result["paired_brier_deltas"], infer_schema_length=None).write_parquet(files["paired_brier_deltas"], compression="zstd", statistics=True)
    return files
