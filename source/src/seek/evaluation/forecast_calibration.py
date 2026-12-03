"""Probabilistic calibration of SEEK Monte Carlo encounter rollouts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.contract import build_evaluation_contract, write_evaluation_contract
from seek.evaluation.progress import ProgressReporter
from seek.evaluation.taxonomy import CLINICAL_FAMILIES, TAXONOMY_VERSION

PROBABILITY_MODES = ("end_to_end", "conditional_usable")


def _event_key(row: Mapping[str, Any]) -> tuple[str, str, str | None]:
    value = row.get("value")
    return str(row["event_type"]), str(row["code"]), None if value is None else str(value)


def _quantile_ci(values: np.ndarray, confidence_level: float) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    alpha = (1.0 - float(confidence_level)) / 2.0
    return float(np.quantile(finite, alpha)), float(np.quantile(finite, 1.0 - alpha))


def _bootstrap_case_mean(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, values.size, size=(int(samples), values.size))
    distribution = np.mean(values[indices], axis=1)
    return _quantile_ci(distribution, confidence_level)


def _reliability_rows(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    *,
    bins: int,
    mode: str,
    group_type: str,
    group_value: str,
) -> list[dict[str, Any]]:
    if bins < 2:
        raise ValueError("reliability bins must be at least two")
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    # Keep p=1.0 in the final bin.
    assignments = np.minimum(np.searchsorted(edges, probabilities, side="right") - 1, bins - 1)
    assignments = np.maximum(assignments, 0)
    rows: list[dict[str, Any]] = []
    for index in range(int(bins)):
        mask = assignments == index
        if not np.any(mask):
            continue
        p = probabilities[mask]
        y = outcomes[mask]
        rows.append(
            {
                "probability_mode": mode,
                "group_type": group_type,
                "group_value": group_value,
                "bin_index": index,
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "predictions": int(mask.sum()),
                "mean_probability": float(np.mean(p)),
                "observed_fraction": float(np.mean(y)),
                "absolute_calibration_error": float(abs(np.mean(p) - np.mean(y))),
            }
        )
    return rows


def _ece(rows: Sequence[Mapping[str, Any]]) -> float | None:
    total = sum(int(row["predictions"]) for row in rows)
    if total == 0:
        return None
    return float(
        sum(
            int(row["predictions"]) * float(row["absolute_calibration_error"])
            for row in rows
        )
        / total
    )


def evaluate_forecast_calibration(
    *,
    cohort_summary: Mapping[str, Any],
    case_metrics: Sequence[Mapping[str, Any]],
    event_prevalence: Sequence[Mapping[str, Any]],
    observed_event_coverage: Sequence[Mapping[str, Any]],
    reliability_bins: int = 8,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Score rollout frequencies as event probabilities over a finite event universe.

    The scored event universe is the model-independent union of scored clinical
    events observed anywhere in the frozen cohort. Outcomes are binary per
    case/event pair, which keeps the scoring denominator stable across checkpoints.
    Generated event keys that never occur in the observed cohort are retained
    separately as off-universe diagnostics.
    """

    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least one")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")
    if reliability_bins < 2:
        raise ValueError("reliability_bins must be at least two")

    case_rows = [dict(row) for row in case_metrics]
    case_rows.sort(key=lambda row: int(row.get("selection_order", 0)))
    case_ids = [str(row["evaluation_case_id"]) for row in case_rows]
    if not case_ids:
        raise ValueError("Forecast calibration requires at least one evaluated case")

    requested_by_case = {str(row["evaluation_case_id"]): int(row["requested_rollouts"]) for row in case_rows}
    usable_by_case = {str(row["evaluation_case_id"]): int(row["usable_rollouts"]) for row in case_rows}

    generated: dict[tuple[str, tuple[str, str, str | None]], int] = {}
    observed: dict[str, set[tuple[str, str, str | None]]] = {case_id: set() for case_id in case_ids}
    observed_universe: set[tuple[str, str, str | None]] = set()
    generated_universe: set[tuple[str, str, str | None]] = set()

    for row in event_prevalence:
        case_id = str(row["evaluation_case_id"])
        if case_id not in observed:
            continue
        key = _event_key(row)
        generated_universe.add(key)
        generated[(case_id, key)] = int(row.get("rollouts") or 0)
        if bool(row.get("observed")):
            observed[case_id].add(key)
    for row in observed_event_coverage:
        case_id = str(row["evaluation_case_id"])
        if case_id not in observed:
            continue
        key = _event_key(row)
        observed_universe.add(key)
        observed[case_id].add(key)
        generated[(case_id, key)] = max(
            generated.get((case_id, key), 0), int(row.get("rollouts") or 0)
        )
    event_keys = sorted(observed_universe, key=lambda key: (key[0], key[1], "" if key[2] is None else key[2]))
    if not event_keys:
        raise ValueError("No observed scored clinical events were available to define the frozen event universe")
    universe_payload = json.dumps(event_keys, sort_keys=False, separators=(",", ":"), default=str)
    event_universe_identity = hashlib.sha256(universe_payload.encode("utf-8")).hexdigest()
    off_universe_keys = generated_universe - observed_universe
    # The event ``value`` field is semantically part of the event key and is
    # normalized to text by ``_event_key``. Preserve that same representation
    # in the diagnostic table. Raw prevalence rows can otherwise mix numeric
    # lab values and categorical strings such as ``Q4``; Polars may infer a
    # numeric schema from early rows and then fail when a later categorical
    # value is encountered. This normalization changes storage only, not any
    # scored probability or event-universe membership.
    off_universe_rows: list[dict[str, Any]] = []
    for raw in event_prevalence:
        if _event_key(raw) not in off_universe_keys:
            continue
        row = dict(raw)
        if row.get("value") is not None:
            row["value"] = str(row["value"])
        off_universe_rows.append(row)

    pair_rows: list[dict[str, Any]] = []
    if progress is not None:
        progress.reset(label="forecast-calibration/case-event-matrix")
    for case_index, case in enumerate(case_rows, start=1):
        case_id = str(case["evaluation_case_id"])
        requested = requested_by_case[case_id]
        usable = usable_by_case[case_id]
        for key in event_keys:
            predicted = int(generated.get((case_id, key), 0))
            y = 1 if key in observed[case_id] else 0
            p_end = None if requested <= 0 else predicted / requested
            p_cond = None if usable <= 0 else predicted / usable
            event_type, code, value = key
            pair_rows.append(
                {
                    "selection_order": int(case.get("selection_order", 0)),
                    "evaluation_case_id": case_id,
                    "encounter_type": case.get("encounter_type"),
                    "target_length_bin": case.get("target_length_bin"),
                    "event_type": event_type,
                    "code": code,
                    "value": value,
                    "observed": y,
                    "predicted_rollouts": predicted,
                    "requested_rollouts": requested,
                    "usable_rollouts": usable,
                    "end_to_end_probability": p_end,
                    "conditional_usable_probability": p_cond,
                }
            )
        if progress is not None:
            progress.progress(
                case_index,
                len(case_rows),
                message=f"event universe={len(event_keys):,}; pairs={len(pair_rows):,}",
            )

    summary_rows: list[dict[str, Any]] = []
    reliability: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    case_score_rows: list[dict[str, Any]] = []

    groups: list[tuple[str, str, set[str] | None]] = [("overall", "clinical_events", None)]
    represented_families = sorted({key[0] for key in event_keys if key[0] in CLINICAL_FAMILIES})
    groups.extend(("family", family, {family}) for family in represented_families)

    score_operations_total = len(PROBABILITY_MODES) * (len(groups) + len(event_keys))
    score_operations_completed = 0
    if progress is not None:
        progress.reset(label="forecast-calibration/score-groups-events")
    for mode in PROBABILITY_MODES:
        probability_field = f"{mode}_probability"
        for group_type, group_value, event_types in groups:
            selected_pairs = [
                row for row in pair_rows
                if (event_types is None or str(row["event_type"]) in event_types)
                and row[probability_field] is not None
            ]
            if not selected_pairs:
                continue
            p = np.asarray([float(row[probability_field]) for row in selected_pairs], dtype=np.float64)
            y = np.asarray([float(row["observed"]) for row in selected_pairs], dtype=np.float64)
            brier = float(np.mean((p - y) ** 2))

            # Event-specific empirical prevalence baseline. The same frozen cohort
            # defines the finite task; this is a reference score, not a fitted model.
            prevalence_by_event: dict[tuple[str, str, str | None], float] = {}
            for key in event_keys:
                if event_types is not None and key[0] not in event_types:
                    continue
                ys = [1.0 if key in observed[case_id] else 0.0 for case_id in case_ids]
                prevalence_by_event[key] = float(np.mean(ys))
            baseline_losses = []
            for row in selected_pairs:
                key = _event_key(row)
                q = prevalence_by_event[key]
                baseline_losses.append((q - float(row["observed"])) ** 2)
            baseline_brier = float(np.mean(baseline_losses))
            skill = None if baseline_brier <= 0 else float(1.0 - brier / baseline_brier)

            rel_rows = _reliability_rows(
                p, y, bins=reliability_bins, mode=mode,
                group_type=group_type, group_value=group_value,
            )
            reliability.extend(rel_rows)

            by_case: dict[str, list[float]] = {case_id: [] for case_id in case_ids}
            for row in selected_pairs:
                prob = float(row[probability_field])
                by_case[str(row["evaluation_case_id"])].append((prob - float(row["observed"])) ** 2)
            case_briers = np.asarray(
                [float(np.mean(by_case[case_id])) for case_id in case_ids if by_case[case_id]],
                dtype=np.float64,
            )
            ci_lower, ci_upper = _bootstrap_case_mean(
                case_briers, samples=bootstrap_samples, seed=bootstrap_seed,
                confidence_level=confidence_level,
            )
            for case_id in case_ids:
                if by_case[case_id]:
                    case_score_rows.append(
                        {
                            "evaluation_case_id": case_id,
                            "probability_mode": mode,
                            "group_type": group_type,
                            "group_value": group_value,
                            "brier_score": float(np.mean(by_case[case_id])),
                        }
                    )
            summary_rows.append(
                {
                    "probability_mode": mode,
                    "group_type": group_type,
                    "group_value": group_value,
                    "cases": int(case_briers.size),
                    "event_universe_size": len(prevalence_by_event),
                    "case_event_predictions": len(selected_pairs),
                    "brier_score": brier,
                    "brier_ci_lower": ci_lower,
                    "brier_ci_upper": ci_upper,
                    "prevalence_baseline_brier": baseline_brier,
                    "brier_skill_score": skill,
                    "expected_calibration_error": _ece(rel_rows),
                }
            )
            score_operations_completed += 1
            if progress is not None:
                progress.progress(
                    score_operations_completed,
                    score_operations_total,
                    message=f"mode={mode}; group={group_type}:{group_value}",
                )

        for key in event_keys:
            rows = [row for row in pair_rows if _event_key(row) == key and row[probability_field] is not None]
            if not rows:
                continue
            p = np.asarray([float(row[probability_field]) for row in rows], dtype=np.float64)
            y = np.asarray([float(row["observed"]) for row in rows], dtype=np.float64)
            q = float(np.mean(y))
            baseline = float(np.mean((q - y) ** 2))
            brier = float(np.mean((p - y) ** 2))
            event_rows.append(
                {
                    "probability_mode": mode,
                    "event_type": key[0],
                    "code": key[1],
                    "value": key[2],
                    "cases": len(rows),
                    "observed_cases": int(np.sum(y)),
                    "observed_fraction": q,
                    "mean_probability": float(np.mean(p)),
                    "brier_score": brier,
                    "prevalence_baseline_brier": baseline,
                    "brier_skill_score": None if baseline <= 0 else float(1.0 - brier / baseline),
                }
            )
            score_operations_completed += 1
            if progress is not None:
                progress.progress(
                    score_operations_completed,
                    score_operations_total,
                    message=f"mode={mode}; event={key[0]}:{key[1]}",
                )

    return {
        "status": "passed",
        "format_version": "0.1",
        "taxonomy_version": TAXONOMY_VERSION,
        "scope": "model_independent_union_of_observed_scored_events_in_frozen_cohort",
        "conditional_probability_scope": "usable_rollouts_only",
        "end_to_end_probability_scope": "matching_usable_event_rollouts_divided_by_all_requested_rollouts",
        "cohort": {
            "name": cohort_summary.get("cohort_name"),
            "identity": cohort_summary.get("cohort_identity"),
            "evaluated_cases": len(case_ids),
        },
        "run_name": cohort_summary.get("run_name"),
        "run_identity": cohort_summary.get("run_identity"),
        "vocabulary_sha256": cohort_summary.get("vocabulary_sha256"),
        "artifact_name": cohort_summary.get("artifact_name"),
        "artifact_step": cohort_summary.get("artifact_step"),
        "reliability_bins": int(reliability_bins),
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "event_universe_size": len(event_keys),
        "event_universe_identity": event_universe_identity,
        "off_universe_generated_event_keys": len(off_universe_keys),
        "summary_rows": summary_rows,
        "case_scores": case_score_rows,
        "event_metrics": event_rows,
        "reliability": reliability,
        "case_event_probabilities": pair_rows,
        "off_universe_generated_events": off_universe_rows,
    }


def load_cohort_calibration_inputs(input_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    import polars as pl

    root = Path(input_root).resolve()
    summary_path = root / "summary.json"
    required = [root / "case_metrics.parquet", root / "event_prevalence.parquet", root / "observed_event_coverage.parquet"]
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing cohort evaluation summary: {summary_path}")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Forecast calibration requires cohort artifacts with per-case event prevalence; "
            f"missing: {missing}. Re-run summarize-cohort with the current evaluator."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    case_metrics = [dict(row) for row in pl.read_parquet(required[0]).iter_rows(named=True)]
    prevalence = [dict(row) for row in pl.read_parquet(required[1]).iter_rows(named=True)]
    coverage = [dict(row) for row in pl.read_parquet(required[2]).iter_rows(named=True)]
    return summary, case_metrics, prevalence, coverage


def render_forecast_calibration_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# SEEK rollout probability calibration",
        "",
        f"- Run: `{result.get('run_name')}`",
        f"- Artifact: `{result.get('artifact_name')}` (step {result.get('artifact_step')})",
        f"- Cohort: `{result['cohort'].get('name')}`",
        f"- Cases: {result['cohort'].get('evaluated_cases')}",
        f"- Frozen observed-event universe: {result.get('event_universe_size')} events",
        f"- Event-universe identity: `{result.get('event_universe_identity')}`",
        f"- Generated event keys outside universe: {result.get('off_universe_generated_event_keys')}",
        f"- Taxonomy: `{result.get('taxonomy_version')}`",
        "",
        "Probabilities are Monte Carlo rollout frequencies. The scoring universe is the model-independent union of scored clinical events observed at least once in the frozen cohort; generated event keys never observed in the cohort are reported separately.",
        "",
        "## Proper scoring and calibration",
        "",
        "| Probability mode | Group | Brier score | 95% CI | Prevalence baseline | Brier skill | ECE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["summary_rows"]:
        ci = (
            "NA" if row["brier_ci_lower"] is None else
            f"[{row['brier_ci_lower']:.4f}, {row['brier_ci_upper']:.4f}]"
        )
        skill = "NA" if row["brier_skill_score"] is None else f"{row['brier_skill_score']:.3f}"
        ece = "NA" if row["expected_calibration_error"] is None else f"{row['expected_calibration_error']:.3f}"
        lines.append(
            f"| `{row['probability_mode']}` | `{row['group_type']}:{row['group_value']}` | "
            f"{row['brier_score']:.4f} | {ci} | {row['prevalence_baseline_brier']:.4f} | {skill} | {ece} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_forecast_calibration(*, result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in result.items() if key not in {"summary_rows", "case_scores", "event_metrics", "reliability", "case_event_probabilities", "off_universe_generated_events"}}
    summary_json = root / "summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    summary_md = root / "summary.md"
    summary_md.write_text(render_forecast_calibration_markdown(result), encoding="utf-8")
    files: dict[str, Path] = {"summary_json": summary_json, "summary_markdown": summary_md}
    for name in ("summary_rows", "case_scores", "event_metrics", "reliability", "case_event_probabilities", "off_universe_generated_events"):
        path = root / f"{name}.parquet"
        rows = result[name]
        try:
            frame = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
            frame.write_parquet(path, compression="zstd", statistics=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to persist forecast-calibration table {name!r} to {path}: {exc}"
            ) from exc
        files[name] = path
    cohort = result.get("cohort") or {}
    contract = build_evaluation_contract(
        evaluation_type="forecast_calibration",
        run_name=result.get("run_name"), run_identity=result.get("run_identity"),
        artifact_name=result.get("artifact_name"), artifact_step=result.get("artifact_step"),
        vocabulary_sha256=result.get("vocabulary_sha256"),
        cohort_name=cohort.get("name"), cohort_identity=cohort.get("identity"),
        bootstrap_samples=result.get("bootstrap_samples"), bootstrap_seed=result.get("bootstrap_seed"),
        confidence_level=result.get("confidence_level"),
        extra={
            "event_universe_scope": result.get("scope"),
            "event_universe_identity": result.get("event_universe_identity"),
            "probability_modes": list(PROBABILITY_MODES),
            "reliability_bins": result.get("reliability_bins"),
        },
    )
    files["evaluation_contract"] = write_evaluation_contract(contract, root)
    return files


def load_forecast_calibration(path: Path, *, label: str | None = None) -> dict[str, Any]:
    import polars as pl

    root = Path(path).resolve()
    summary_path = root / "summary.json" if root.is_dir() else root
    root = summary_path.parent
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing forecast-calibration summary: {summary_path}")
    result = json.loads(summary_path.read_text(encoding="utf-8"))
    for name in ("summary_rows", "case_scores", "event_metrics", "reliability"):
        table_path = root / f"{name}.parquet"
        if not table_path.exists():
            raise FileNotFoundError(f"Missing forecast-calibration table: {table_path}")
        result[name] = [dict(row) for row in pl.read_parquet(table_path).iter_rows(named=True)]
    result["_source_path"] = str(summary_path)
    result["_label"] = label or str(result.get("artifact_name") or root.name)
    return result


def compare_forecast_calibrations(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Compare calibration on the same frozen cohort/event universe across checkpoints."""

    if len(evaluations) < 2:
        raise ValueError("At least two forecast-calibration evaluations are required")
    baseline = evaluations[0]
    signature = (
        (baseline.get("cohort") or {}).get("identity"),
        baseline.get("event_universe_identity"),
        baseline.get("taxonomy_version"),
        baseline.get("run_name"),
    )
    for current in evaluations[1:]:
        current_signature = (
            (current.get("cohort") or {}).get("identity"),
            current.get("event_universe_identity"),
            current.get("taxonomy_version"),
            current.get("run_name"),
        )
        if current_signature != signature:
            raise ValueError(
                "Forecast-calibration inputs are not comparable: cohort, event universe, taxonomy, or model run differs"
            )

    checkpoint_rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        for row in evaluation["summary_rows"]:
            checkpoint_rows.append(
                {
                    "label": str(evaluation["_label"]),
                    "artifact_name": evaluation.get("artifact_name"),
                    "artifact_step": evaluation.get("artifact_step"),
                    **dict(row),
                }
            )

    paired_rows: list[dict[str, Any]] = []
    group_keys = sorted(
        {
            (str(row["probability_mode"]), str(row["group_type"]), str(row["group_value"]))
            for row in checkpoint_rows
        }
    )
    pairs: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for index in range(1, len(evaluations)):
        pairs.append(("baseline", evaluations[0], evaluations[index]))
        if index > 1:
            pairs.append(("sequential", evaluations[index - 1], evaluations[index]))
        elif len(evaluations) == 2:
            # The sole pair is both baseline and sequential, matching the other comparators.
            pairs[-1] = ("baseline_and_sequential", evaluations[0], evaluations[index])

    comparison_total = len(pairs) * len(group_keys)
    comparison_completed = 0
    if progress is not None:
        progress.reset(label="compare-forecast-calibration/bootstrap")
    for pair_index, (scope, left, right) in enumerate(pairs):
        left_lookup = {
            (
                str(row["evaluation_case_id"]), str(row["probability_mode"]),
                str(row["group_type"]), str(row["group_value"]),
            ): float(row["brier_score"])
            for row in left["case_scores"]
        }
        right_lookup = {
            (
                str(row["evaluation_case_id"]), str(row["probability_mode"]),
                str(row["group_type"]), str(row["group_value"]),
            ): float(row["brier_score"])
            for row in right["case_scores"]
        }
        for group_index, (mode, group_type, group_value) in enumerate(group_keys):
            case_ids = sorted(
                {
                    key[0] for key in left_lookup
                    if key[1:] == (mode, group_type, group_value)
                }
                & {
                    key[0] for key in right_lookup
                    if key[1:] == (mode, group_type, group_value)
                }
            )
            if not case_ids:
                continue
            left_values = np.asarray(
                [left_lookup[(case_id, mode, group_type, group_value)] for case_id in case_ids],
                dtype=np.float64,
            )
            right_values = np.asarray(
                [right_lookup[(case_id, mode, group_type, group_value)] for case_id in case_ids],
                dtype=np.float64,
            )
            delta = right_values - left_values  # negative means calibration/proper score improved
            rng = np.random.default_rng(
                int(bootstrap_seed) + pair_index * 100_003 + group_index * 1_009
            )
            indices = rng.integers(0, len(case_ids), size=(int(bootstrap_samples), len(case_ids)))
            distribution = np.mean(delta[indices], axis=1)
            lower, upper = _quantile_ci(distribution, confidence_level)
            paired_rows.append(
                {
                    "comparison_scope": scope,
                    "from_label": str(left["_label"]),
                    "to_label": str(right["_label"]),
                    "from_step": left.get("artifact_step"),
                    "to_step": right.get("artifact_step"),
                    "probability_mode": mode,
                    "group_type": group_type,
                    "group_value": group_value,
                    "cases": len(case_ids),
                    "from_case_macro_brier": float(np.mean(left_values)),
                    "to_case_macro_brier": float(np.mean(right_values)),
                    "brier_change": float(np.mean(delta)),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_samples": int(bootstrap_samples),
                    "bootstrap_seed": int(bootstrap_seed),
                    "confidence_level": float(confidence_level),
                    "resampling_unit": "paired_evaluation_case",
                    "improvement_direction": "negative",
                }
            )
            comparison_completed += 1
            if progress is not None:
                progress.progress(
                    comparison_completed,
                    comparison_total,
                    message=(
                        f"{left['_label']}->{right['_label']}; "
                        f"{mode}; {group_type}:{group_value}"
                    ),
                )

    return {
        "status": "passed",
        "format_version": "0.1",
        "run_name": baseline.get("run_name"),
        "cohort": dict(baseline.get("cohort") or {}),
        "event_universe_identity": baseline.get("event_universe_identity"),
        "event_universe_size": baseline.get("event_universe_size"),
        "taxonomy_version": baseline.get("taxonomy_version"),
        "inputs": [
            {
                "label": str(evaluation["_label"]),
                "artifact_name": evaluation.get("artifact_name"),
                "artifact_step": evaluation.get("artifact_step"),
                "source_path": evaluation.get("_source_path"),
            }
            for evaluation in evaluations
        ],
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "checkpoint_summary": checkpoint_rows,
        "paired_checkpoint_deltas": paired_rows,
    }



def load_forecast_calibration_comparison(path: Path) -> dict[str, Any]:
    """Load a persisted matched-checkpoint forecast-calibration comparison."""

    import polars as pl

    root = Path(path).resolve()
    summary_path = root / "summary.json" if root.is_dir() else root
    root = summary_path.parent
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing forecast-calibration comparison: {summary_path}")
    result = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("status") != "passed":
        raise ValueError(f"Invalid forecast-calibration comparison: {summary_path}")
    for name in ("checkpoint_summary", "paired_checkpoint_deltas"):
        table = root / f"{name}.parquet"
        if not table.exists():
            raise FileNotFoundError(f"Missing forecast-calibration comparison table: {table}")
        result[name] = pl.read_parquet(table).to_dicts()
    result["_source_path"] = str(summary_path)
    return result

def write_forecast_calibration_comparison(
    *, result: Mapping[str, Any], output_root: Path
) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    summary_json = root / "summary.json"
    payload = {key: value for key, value in result.items() if key not in {"checkpoint_summary", "paired_checkpoint_deltas"}}
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    checkpoint_path = root / "checkpoint_summary.parquet"
    delta_path = root / "paired_checkpoint_deltas.parquet"
    pl.DataFrame(result["checkpoint_summary"]).write_parquet(checkpoint_path, compression="zstd", statistics=True)
    pl.DataFrame(result["paired_checkpoint_deltas"]).write_parquet(delta_path, compression="zstd", statistics=True)

    summary_md = root / "summary.md"
    lines = [
        "# SEEK forecast-calibration checkpoint comparison",
        "",
        f"- Run: `{result.get('run_name')}`",
        f"- Cohort: `{(result.get('cohort') or {}).get('name')}`",
        f"- Event-universe identity: `{result.get('event_universe_identity')}`",
        f"- Events: {result.get('event_universe_size')}",
        "",
        "Negative paired Brier-score changes indicate improvement.",
        "",
        "| From | To | Mode | Group | Δ Brier | 95% CI |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in result["paired_checkpoint_deltas"]:
        if row["group_type"] != "overall":
            continue
        lines.append(
            f"| `{row['from_label']}` | `{row['to_label']}` | `{row['probability_mode']}` | "
            f"`{row['group_value']}` | {row['brier_change']:.4f} | "
            f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}] |"
        )
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Static learning curve. Matplotlib is already part of the SEEK environment.
    import matplotlib.pyplot as plt

    overall = [row for row in result["checkpoint_summary"] if row["group_type"] == "overall"]
    curve_path = plots / "forecast_brier_curve.png"
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for mode in PROBABILITY_MODES:
        rows = sorted(
            [row for row in overall if row["probability_mode"] == mode],
            key=lambda row: (int(row.get("artifact_step") or 0), str(row["label"])),
        )
        if not rows:
            continue
        ax.plot(
            [int(row.get("artifact_step") or index) for index, row in enumerate(rows)],
            [float(row["brier_score"]) for row in rows],
            marker="o",
            label=mode.replace("_", " "),
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("SEEK rollout probability calibration")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(curve_path, dpi=160)
    plt.close(fig)

    return {
        "summary_json": summary_json,
        "summary_markdown": summary_md,
        "checkpoint_summary": checkpoint_path,
        "paired_checkpoint_deltas": delta_path,
        "forecast_brier_curve": curve_path,
    }
