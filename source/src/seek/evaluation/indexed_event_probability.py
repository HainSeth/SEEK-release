"""Indexed implementation of canonical SEEK clinical-event probability scoring.

This module preserves ``future_evaluation._event_probability_analysis`` output
semantics while avoiding repeated scans of every generated event for every
candidate event in the frozen observed universe. Each rollout's valid generated
event keys are indexed once, after which event occurrence is a set-membership
lookup. Statistical calculations and persisted row ordering intentionally match
the canonical implementation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.future_cohort import normalize_clinical_code
from seek.evaluation.future_evaluation import (
    PROBABILITY_MODES,
    _bootstrap_mean,
    _common_observed_universe,
    _eligible_rollouts_for_horizon,
    _event_key,
    _event_universe_identity,
    _reliability,
)


def indexed_event_probability_analysis(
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
    """Return canonical event-probability artifacts using one event scan/rollout."""

    universe = _common_observed_universe(
        outcomes,
        horizon_days=horizon_days,
        minimum_event_cases=minimum_event_cases,
    )
    if not universe:
        return {
            "event_universe": [],
            "event_universe_identity": None,
            "event_universe_size": 0,
            "summary_rows": [],
            "case_scores": [],
            "reliability": [],
            "case_event_probabilities": [],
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

    # Only rollout identities that participate in the selected evaluation cases
    # are eligible for probability/off-universe accounting.
    valid_rollout_keys = {
        (str(case_id), int(row["rollout_id"]))
        for case_id, rows in rollouts_by_case.items()
        for row in rows
    }

    # One pass over each generated rollout replaces the previous nested
    # case x mode x event x rollout x generated-event search.
    generated_keys: dict[tuple[str, int], set[tuple[str, str, str | None]]] = {}
    off_universe_rollouts: dict[
        tuple[str, str, str | None], set[tuple[str, int]]
    ] = defaultdict(set)
    off_universe_cases: dict[tuple[str, str, str | None], set[str]] = defaultdict(set)
    max_seconds = None if horizon_days is None else float(horizon_days) * 86400.0

    for rollout_key, rows in events_by_rollout.items():
        normalized_rollout_key = (str(rollout_key[0]), int(rollout_key[1]))
        if normalized_rollout_key not in valid_rollout_keys:
            continue
        case_id, rollout_id = normalized_rollout_key
        seen: set[tuple[str, str, str | None]] = set()
        seen_off: set[tuple[str, str, str | None]] = set()
        for event in rows:
            if not bool(event.get("is_valid", True)):
                continue
            if (
                max_seconds is not None
                and float(event.get("relative_elapsed_seconds") or 0.0) > max_seconds
            ):
                continue
            key = _event_key(event)
            seen.add(key)
            if (
                normalize_clinical_code(str(event.get("code", ""))) is not None
                and key not in universe_set
            ):
                seen_off.add(key)
        generated_keys[normalized_rollout_key] = seen
        for key in seen_off:
            off_universe_rollouts[key].add((case_id, rollout_id))
            off_universe_cases[key].add(case_id)

    pair_rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case["evaluation_case_id"])
        all_rollouts = list(rollouts_by_case.get(case_id, ()))
        conditional = (
            [row for row in all_rollouts if bool(row.get("reached_requested_stop"))]
            if horizon_days is None
            else _eligible_rollouts_for_horizon(all_rollouts, int(horizon_days))
        )
        selected_by_mode = {
            "end_to_end": all_rollouts,
            "conditional_usable": conditional,
        }
        for mode in PROBABILITY_MODES:
            selected = selected_by_mode[mode]
            denominator = len(selected)
            if denominator <= 0:
                continue
            selected_sets = [
                generated_keys.get((case_id, int(row["rollout_id"])), set())
                for row in selected
            ]
            for key in universe:
                count = sum(key in seen for seen in selected_sets)
                pair_rows.append(
                    {
                        "evaluation_case_id": case_id,
                        "probability_mode": mode,
                        "event_type": key[0],
                        "code": key[1],
                        "value": key[2],
                        "observed": int(key in observed.get(case_id, set())),
                        "probability": count / denominator,
                    }
                )

    # Keep the canonical statistical code/order deliberately close to the
    # reference implementation. The performance win comes from eliminating the
    # repeated generated-event scans above, not from changing reductions.
    summary_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    case_scores: list[dict[str, Any]] = []
    families = sorted({key[0] for key in universe})
    groups: list[tuple[str, str, str | None]] = [
        ("overall", "clinical_events", None)
    ]
    groups.extend(("family", family, family) for family in families)

    for mode in PROBABILITY_MODES:
        mode_rows = [row for row in pair_rows if row["probability_mode"] == mode]
        for group_type, group_value, family in groups:
            selected = (
                mode_rows
                if family is None
                else [row for row in mode_rows if row["event_type"] == family]
            )
            if not selected:
                continue
            by_case: dict[str, list[float]] = defaultdict(list)
            for row in selected:
                by_case[str(row["evaluation_case_id"])].append(
                    (float(row["probability"]) - int(row["observed"])) ** 2
                )
            case_losses = np.asarray(
                [float(np.mean(values)) for values in by_case.values()],
                dtype=np.float64,
            )
            brier = float(
                np.mean(
                    [
                        (float(row["probability"]) - int(row["observed"])) ** 2
                        for row in selected
                    ]
                )
            )
            prevalence_by_event: dict[tuple[str, str, str | None], float] = {}
            selected_keys = sorted(
                {_event_key(row) for row in selected},
                key=lambda value: (
                    value[0],
                    value[1],
                    "" if value[2] is None else value[2],
                ),
            )
            for key in selected_keys:
                key_rows = [row for row in selected if _event_key(row) == key]
                prevalence_by_event[key] = float(
                    np.mean([int(row["observed"]) for row in key_rows])
                )
            baseline = float(
                np.mean(
                    [
                        (
                            prevalence_by_event[_event_key(row)]
                            - int(row["observed"])
                        )
                        ** 2
                        for row in selected
                    ]
                )
            )
            ci_lower, ci_upper = _bootstrap_mean(
                case_losses,
                samples=bootstrap_samples,
                seed=bootstrap_seed,
                confidence_level=confidence_level,
            )
            p = np.asarray([float(row["probability"]) for row in selected])
            y = np.asarray([int(row["observed"]) for row in selected])
            reliability, ece = _reliability(p, y, bins=reliability_bins)
            for row in reliability:
                reliability_rows.append(
                    {
                        "probability_mode": mode,
                        "group_type": group_type,
                        "group_value": group_value,
                        "horizon_days": horizon_days,
                        **row,
                    }
                )
            summary_rows.append(
                {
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
                    "brier_skill_score": (
                        None if baseline <= 0 else 1.0 - brier / baseline
                    ),
                    "expected_calibration_error": ece,
                }
            )
            for case_id, losses in by_case.items():
                case_scores.append(
                    {
                        "evaluation_case_id": case_id,
                        "probability_mode": mode,
                        "group_type": group_type,
                        "group_value": group_value,
                        "horizon_days": horizon_days,
                        "brier_score": float(np.mean(losses)),
                    }
                )

    off_universe_rows = [
        {
            "event_type": key[0],
            "code": key[1],
            "value": key[2],
            "generated_case_count": len(off_universe_cases[key]),
            "generated_rollout_occurrences": len(off_universe_rollouts[key]),
        }
        for key in sorted(
            off_universe_rollouts,
            key=lambda value: (
                value[0],
                value[1],
                "" if value[2] is None else value[2],
            ),
        )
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
