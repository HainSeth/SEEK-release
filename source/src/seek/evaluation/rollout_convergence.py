"""Nested Monte Carlo rollout-count convergence diagnostics for SEEK."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.cohort import load_cohort_records
from seek.evaluation.encounter_completion import (
    DEFAULT_SCORED_EVENT_TYPES,
    event_key,
    evaluate_encounter_rollouts,
)
from seek.evaluation.progress import ProgressReporter
from seek.inference.vocabulary import SeekVocabulary

ROLLOUT_CONVERGENCE_FORMAT_VERSION = "seek-rollout-convergence-v1"
PROBABILITY_MODES = ("end_to_end", "conditional_usable")


def _bootstrap_paired_mean(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, values.size, size=(int(samples), values.size))
    means = values[idx].mean(axis=1)
    alpha = (1.0 - float(confidence_level)) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _clinical_keys(rows: Sequence[Mapping[str, Any]], scored_event_types: frozenset[str]) -> set[tuple[str, str, str | None]]:
    result: set[tuple[str, str, str | None]] = set()
    for row in rows:
        if not bool(row.get("is_valid", True)):
            continue
        if str(row.get("event_type")) not in scored_event_types:
            continue
        result.add(event_key(row))
    return result


def evaluate_encounter_rollout_convergence(
    *,
    cohort_root: Path,
    inference_root: Path,
    vocabulary: SeekVocabulary,
    rollout_counts: Sequence[int] = (1, 2, 4, 8, 16, 32),
    scored_event_types: frozenset[str] = DEFAULT_SCORED_EVENT_TYPES,
    boundary_policy: str = "strict_encounter",
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    progress: ProgressReporter | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Measure probability convergence using nested prefixes of persisted rollouts.

    Every case is parsed once at the maximum persisted rollout count. For each
    requested N, only rollout IDs in the first N deterministic rollout positions
    are retained. The event universe is fixed from observed events, so changing N
    cannot change the task denominator.
    """

    counts = tuple(sorted({int(value) for value in rollout_counts}))
    if not counts or counts[0] < 1:
        raise ValueError("rollout_counts must contain positive integers")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be >= 1")

    cohort_manifest, cohort_records = load_cohort_records(cohort_root)
    if limit is not None:
        if int(limit) < 1:
            raise ValueError("limit must be at least one")
        cohort_records = cohort_records[: int(limit)]
    case_results: list[dict[str, Any]] = []
    run_artifacts: set[tuple[str, str]] = set()
    if progress is not None:
        progress.reset(label="rollout-convergence/parse-cases")
    for index, record in enumerate(cohort_records, start=1):
        case_id = str(record["evaluation_case_id"])
        case_root = Path(inference_root) / case_id.replace(":", "_")
        if not (case_root / "rollout_manifest.json").exists():
            raise FileNotFoundError(f"Missing rollout artifact for convergence case: {case_id}")
        result = evaluate_encounter_rollouts(
            input_root=case_root,
            vocabulary=vocabulary,
            scored_event_types=scored_event_types,
            boundary_policy=boundary_policy,
        )
        run_artifacts.add((str(result["summary"]["run_name"]), str(result["summary"]["artifact_name"])))
        case_results.append(result)
        if progress is not None:
            progress.progress(index, len(cohort_records), message=f"case={case_id}")
    if len(run_artifacts) != 1:
        raise ValueError(f"Convergence input mixes model artifacts: {sorted(run_artifacts)}")
    run_name, artifact_name = next(iter(run_artifacts))

    observed_by_case: dict[str, set[tuple[str, str, str | None]]] = {}
    predicted_by_case_rollout: dict[tuple[str, int], set[tuple[str, str, str | None]]] = {}
    usable_by_case_rollout: dict[tuple[str, int], bool] = {}
    order_by_case: dict[str, tuple[int, ...]] = {}
    universe: set[tuple[str, str, str | None]] = set()

    for result in case_results:
        case_id = str(result["summary"]["evaluation_case_id"])
        observed = _clinical_keys(result["observed_events"], scored_event_types)
        observed_by_case[case_id] = observed
        universe.update(observed)
        boundaries = sorted(result["rollout_boundaries"], key=lambda row: int(row["rollout_id"]))
        order = tuple(int(row["rollout_id"]) for row in boundaries)
        order_by_case[case_id] = order
        for row in boundaries:
            usable_by_case_rollout[(case_id, int(row["rollout_id"]))] = bool(row["evaluation_usable"])
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in result["parsed_events"]:
            grouped[int(row["rollout_id"])].append(dict(row))
        for rollout_id in order:
            predicted_by_case_rollout[(case_id, rollout_id)] = _clinical_keys(grouped.get(rollout_id, []), scored_event_types)

    event_keys = tuple(sorted(universe, key=lambda value: (value[0], value[1], "" if value[2] is None else value[2])))
    if not event_keys:
        raise ValueError("No observed clinical events available for rollout convergence")

    maximum_available = min(len(order_by_case[str(result["summary"]["evaluation_case_id"])]) for result in case_results)
    invalid = [value for value in counts if value > maximum_available]
    if invalid:
        raise ValueError(f"Requested rollout counts {invalid} exceed minimum persisted count {maximum_available}")
    reference_n = max(counts)

    case_brier: dict[tuple[int, str, str], float] = {}
    probabilities: dict[tuple[int, str, str, tuple[str, str, str | None]], float] = {}
    rows: list[dict[str, Any]] = []

    if progress is not None:
        progress.reset(label="rollout-convergence/nested-prefixes")
    total_ops = len(counts) * len(PROBABILITY_MODES)
    completed = 0
    for n in counts:
        for mode in PROBABILITY_MODES:
            all_losses: list[float] = []
            per_case_losses: list[float] = []
            for result in case_results:
                case_id = str(result["summary"]["evaluation_case_id"])
                selected = order_by_case[case_id][:n]
                usable_ids = [rid for rid in selected if usable_by_case_rollout[(case_id, rid)]]
                denominator = n if mode == "end_to_end" else len(usable_ids)
                if denominator == 0:
                    continue
                event_losses: list[float] = []
                for key in event_keys:
                    count = sum(int(key in predicted_by_case_rollout[(case_id, rid)]) for rid in usable_ids)
                    probability = float(count) / float(denominator)
                    label = int(key in observed_by_case[case_id])
                    loss = (probability - label) ** 2
                    probabilities[(n, mode, case_id, key)] = probability
                    all_losses.append(loss)
                    event_losses.append(loss)
                if event_losses:
                    mean_case = float(np.mean(np.asarray(event_losses, dtype=np.float64)))
                    case_brier[(n, mode, case_id)] = mean_case
                    per_case_losses.append(mean_case)
            brier = float(np.mean(np.asarray(all_losses, dtype=np.float64))) if all_losses else None
            prevalence_losses: list[float] = []
            for key in event_keys:
                prevalence = float(np.mean([int(key in observed_by_case[str(result["summary"]["evaluation_case_id"])]) for result in case_results]))
                prevalence_losses.extend((prevalence - int(key in observed_by_case[str(result["summary"]["evaluation_case_id"])]) ) ** 2 for result in case_results)
            baseline = float(np.mean(np.asarray(prevalence_losses, dtype=np.float64))) if prevalence_losses else None
            rows.append({
                "rollouts_per_case": n,
                "probability_mode": mode,
                "cases": len(per_case_losses),
                "event_universe_size": len(event_keys),
                "brier_score": brier,
                "prevalence_baseline_brier": baseline,
                "brier_skill_score": None if brier is None or baseline is None or baseline <= 0 else float(1.0 - brier / baseline),
            })
            completed += 1
            if progress is not None:
                progress.progress(completed, total_ops, message=f"n={n}; mode={mode}")

    # Paired convergence against the largest prefix, clustered at patient/case.
    deltas: list[dict[str, Any]] = []
    probability_stability: list[dict[str, Any]] = []
    case_ids = [str(result["summary"]["evaluation_case_id"]) for result in case_results]
    for mode in PROBABILITY_MODES:
        for n in counts:
            if n == reference_n:
                continue
            paired = np.asarray([
                case_brier[(n, mode, case_id)] - case_brier[(reference_n, mode, case_id)]
                for case_id in case_ids
                if (n, mode, case_id) in case_brier and (reference_n, mode, case_id) in case_brier
            ], dtype=np.float64)
            lower, upper = _bootstrap_paired_mean(
                paired, samples=bootstrap_samples, seed=bootstrap_seed, confidence_level=confidence_level
            )
            deltas.append({
                "rollouts_per_case": n,
                "reference_rollouts_per_case": reference_n,
                "probability_mode": mode,
                "paired_cases": int(paired.size),
                "brier_delta_vs_reference": None if paired.size == 0 else float(paired.mean()),
                "ci_lower": lower,
                "ci_upper": upper,
            })
            diffs: list[float] = []
            for case_id in case_ids:
                for key in event_keys:
                    a = probabilities.get((n, mode, case_id, key))
                    b = probabilities.get((reference_n, mode, case_id, key))
                    if a is not None and b is not None:
                        diffs.append(abs(a - b))
            arr = np.asarray(diffs, dtype=np.float64)
            probability_stability.append({
                "rollouts_per_case": n,
                "reference_rollouts_per_case": reference_n,
                "probability_mode": mode,
                "case_event_pairs": int(arr.size),
                "mean_absolute_probability_change": None if arr.size == 0 else float(arr.mean()),
                "p90_absolute_probability_change": None if arr.size == 0 else float(np.quantile(arr, 0.9)),
                "maximum_absolute_probability_change": None if arr.size == 0 else float(arr.max()),
            })

    return {
        "format_version": ROLLOUT_CONVERGENCE_FORMAT_VERSION,
        "task": "current_encounter_clinical_event_probabilities",
        "run_name": run_name,
        "artifact_name": artifact_name,
        "cohort": {"name": cohort_manifest.get("name"), "identity": cohort_manifest.get("cohort_identity"), "case_count": len(case_results)},
        "rollout_counts": list(counts),
        "reference_rollouts_per_case": reference_n,
        "event_universe_size": len(event_keys),
        "summary_rows": rows,
        "paired_brier_deltas": deltas,
        "probability_stability": probability_stability,
        "bootstrap": {"samples": bootstrap_samples, "seed": bootstrap_seed, "confidence_level": confidence_level},
    }


def write_rollout_convergence(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "summary": root / "summary.json",
        "summary_rows": root / "summary_rows.parquet",
        "paired_brier_deltas": root / "paired_brier_deltas.parquet",
        "probability_stability": root / "probability_stability.parquet",
    }
    files["summary"].write_text(json.dumps(dict(result), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    pl.DataFrame(result["summary_rows"], infer_schema_length=None).write_parquet(files["summary_rows"], compression="zstd", statistics=True)
    pl.DataFrame(result["paired_brier_deltas"], infer_schema_length=None).write_parquet(files["paired_brier_deltas"], compression="zstd", statistics=True)
    pl.DataFrame(result["probability_stability"], infer_schema_length=None).write_parquet(files["probability_stability"], compression="zstd", statistics=True)
    return files
