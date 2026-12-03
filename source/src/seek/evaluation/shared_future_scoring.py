"""Compact multi-outcome scoring for SEEK Evaluation v1.1 shared trajectories.

The model generates one future trajectory per rollout panel member.  This module
streams each generated token sequence once and records only sufficient statistics:
terminal/coverage information plus the first predicted time for each prespecified
endpoint.  All endpoint/horizon probabilities and metrics are derived from those
compact rows without additional model inference or full event materialization.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from seek.evaluation.future_evaluation import _binary_metrics
from seek.evaluation.shared_future_panel import LONG_OUTCOMES, _panel_short_outcomes

SHORT_HORIZONS_DAYS = (30, 60, 90)
LONG_HORIZONS_DAYS = (730, 1825, 3650)
ROLLOUT_COUNTS = (1, 2, 4, 8, 16, 32)
PROBABILITY_MODES = ("end_to_end", "conditional_usable")
SCORING_FORMAT_VERSION = "seek-shared-future-scoring-v1"
COMPACT_ROLLOUT_FORMAT_VERSION = "seek-shared-future-rollout-sufficient-statistics-v1"


@dataclass(frozen=True, slots=True)
class _TokenMetadata:
    token_by_id: tuple[str, ...]
    category_by_id: tuple[str, ...]
    factor_meta_by_id: tuple[tuple[str, str, str] | None, ...]
    time_bounds_by_id: dict[int, tuple[float, float]]
    largest_time_id: int | None


def _factor_metadata(token: str) -> tuple[str, str, str] | None:
    parts = str(token).split("//")
    if len(parts) != 3:
        return None
    system, part, value = parts
    if system not in {"ICD10CM", "ATC"} or part not in {"1-3", "4-5", "6-7"}:
        return None
    return system, part, value


def build_token_metadata(
    *,
    vocabulary_entries: Sequence[Mapping[str, Any]],
    time_buckets: Sequence[Mapping[str, Any]],
) -> _TokenMetadata:
    entries = sorted((dict(row) for row in vocabulary_entries), key=lambda row: int(row["token_id"]))
    ids = [int(row["token_id"]) for row in entries]
    if ids != list(range(len(entries))):
        raise ValueError("Vocabulary IDs must be contiguous from zero")
    bounds = {
        int(row["token_id"]): (float(row["lower_seconds"]), float(row["upper_seconds"]))
        for row in time_buckets
    }
    largest = (
        int(max(time_buckets, key=lambda row: float(row["upper_seconds"]))["token_id"])
        if time_buckets
        else None
    )
    tokens = tuple(str(row["token"]) for row in entries)
    return _TokenMetadata(
        token_by_id=tokens,
        category_by_id=tuple(str(row.get("category") or "") for row in entries),
        factor_meta_by_id=tuple(_factor_metadata(token) for token in tokens),
        time_bounds_by_id=bounds,
        largest_time_id=largest,
    )


def _time_run_seconds(run: Sequence[int], metadata: _TokenMetadata) -> float:
    if not run or metadata.largest_time_id is None:
        return 0.0
    if all(int(value) == metadata.largest_time_id for value in run):
        width = metadata.time_bounds_by_id[metadata.largest_time_id][1]
        return 0.75 * width if len(run) == 1 else len(run) * width
    lower = sum(metadata.time_bounds_by_id[int(value)][0] for value in run)
    upper = sum(metadata.time_bounds_by_id[int(value)][1] for value in run)
    return (lower + upper) / 2.0


def _factorized_code_at(
    token_ids: Sequence[int], metadata: _TokenMetadata, start: int
) -> tuple[int, str, bool] | None:
    first = metadata.factor_meta_by_id[int(token_ids[start])]
    if first is None or first[1] != "1-3":
        return None
    system, _, first_value = first
    values = [first_value]
    index = start + 1
    valid = True
    for expected in ("4-5", "6-7"):
        if index >= len(token_ids):
            break
        observed = metadata.factor_meta_by_id[int(token_ids[index])]
        if observed is None or observed[0] != system:
            break
        if observed[1] == "1-3":
            break
        if observed[1] != expected:
            valid = False
            break
        values.append(observed[2])
        index += 1
    return index, f"{system}//{''.join(values)}", valid


def _matches_prefixes(code: str, prefixes: Sequence[str]) -> bool:
    return any(str(code).startswith(str(prefix)) for prefix in prefixes)


def extract_rollout_sufficient_statistics(
    *,
    panel: str,
    raw: Mapping[str, Any],
    metadata: _TokenMetadata,
) -> dict[str, Any]:
    """Scan one generated trajectory once and return endpoint first-event times."""

    token_ids = [int(value) for value in raw["generated_token_ids"]]
    elapsed_seconds = 0.0
    time_run: list[int] = []
    first_days: dict[str, float] = {}

    short_defs = () if panel == "long_term_shared" else _panel_short_outcomes(panel)
    short_by_type: dict[str, list[Any]] = defaultdict(list)
    for definition in short_defs:
        for event_type in definition.event_types:
            short_by_type[str(event_type).upper()].append(definition)

    def commit_time() -> None:
        nonlocal elapsed_seconds
        if time_run:
            elapsed_seconds += _time_run_seconds(time_run, metadata)
            time_run.clear()

    index = 0
    while index < len(token_ids):
        token_id = int(token_ids[index])
        if token_id in metadata.time_bounds_by_id:
            time_run.append(token_id)
            index += 1
            continue

        commit_time()
        category = metadata.category_by_id[token_id]
        token = metadata.token_by_id[token_id]

        if category == "encounter_start" and short_defs:
            encounter_type = token.removeprefix("ENCOUNTER_START//").upper()
            for definition in short_by_type.get(encounter_type, ()):
                # Observed labels require strictly after the boundary/grace time.
                grace_seconds = float(definition.grace_hours) * 3600.0
                if elapsed_seconds > grace_seconds:
                    first_days.setdefault(
                        str(definition.outcome_name), float(elapsed_seconds / 86400.0)
                    )

        if panel == "long_term_shared":
            parsed = _factorized_code_at(token_ids, metadata, index)
            if parsed is not None:
                end, code, valid = parsed
                if valid and elapsed_seconds > 0.0:
                    for outcome_name, prefixes in LONG_OUTCOMES.items():
                        if outcome_name not in first_days and _matches_prefixes(code, prefixes):
                            first_days[outcome_name] = float(elapsed_seconds / 86400.0)
                if end > index + 1:
                    index = end
                    continue

        index += 1

    commit_time()
    row: dict[str, Any] = {
        "format_version": COMPACT_ROLLOUT_FORMAT_VERSION,
        "panel": str(panel),
        "evaluation_case_id": str(raw["evaluation_case_id"]),
        "subject_id": int(raw["subject_id"]),
        "selection_order": int(raw["selection_order"]),
        "rollout_id": int(raw["rollout_id"]),
        "seed": int(raw["seed"]),
        "stop_reason": str(raw["stop_reason"]),
        "reached_requested_stop": bool(raw.get("reached_requested_stop")),
        "covered_representative_days": float(raw.get("covered_representative_days") or 0.0),
        "generated_token_count": int(raw.get("generated_token_count") or len(token_ids)),
        "model_generated_token_count": int(raw.get("model_generated_token_count") or len(token_ids)),
    }
    for outcome_name in (
        [definition.outcome_name for definition in short_defs]
        if short_defs
        else list(LONG_OUTCOMES)
    ):
        row[f"first_{outcome_name}_days"] = first_days.get(str(outcome_name))
    return row


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected JSON object row: {path}")
                yield value


def compact_panel_rollouts(
    *, panel_manifest: Mapping[str, Any], task_manifest: Mapping[str, Any]
) -> list[dict[str, Any]]:
    semantics = dict(task_manifest["semantics"])
    metadata = build_token_metadata(
        vocabulary_entries=semantics["vocabulary_entries"],
        time_buckets=semantics.get("time_buckets", ()),
    )
    panel = str(task_manifest.get("panel") or panel_manifest["panel"])
    rows: list[dict[str, Any]] = []
    for shard in task_manifest["workload"]["shards"]:
        path = Path(shard["raw_rollouts"])
        if not path.exists():
            raise FileNotFoundError(f"Missing generated rollout shard: {path}")
        for raw in _read_jsonl(path):
            rows.append(
                extract_rollout_sufficient_statistics(
                    panel=panel, raw=raw, metadata=metadata
                )
            )
    expected = int(task_manifest["workload"]["request_count"])
    if len(rows) != expected:
        raise ValueError(f"{panel}: compacted {len(rows)} rollouts, expected {expected}")
    rows.sort(key=lambda row: (int(row["selection_order"]), int(row["rollout_id"])))
    return rows


def _usable(row: Mapping[str, Any], horizon_days: int) -> bool:
    stop_reason = str(row.get("stop_reason") or "")
    if stop_reason.startswith("death_before_"):
        return True
    return float(row.get("covered_representative_days") or 0.0) >= float(horizon_days)


def _event_by_horizon(row: Mapping[str, Any], outcome_name: str, horizon_days: int) -> bool:
    value = row.get(f"first_{outcome_name}_days")
    return value is not None and float(value) <= float(horizon_days)


def _observed_map(outcomes: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    result: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in outcomes:
        key = (
            str(row["evaluation_case_id"]),
            str(row["outcome_name"]),
            int(row["horizon_days"]),
        )
        if key in result:
            raise ValueError(f"Duplicate observed outcome row: {key}")
        result[key] = dict(row)
    return result


def _group_rollouts(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[str(row["evaluation_case_id"])].append(dict(row))
    for values in result.values():
        values.sort(key=lambda row: int(row["rollout_id"]))
    return dict(result)


def score_panel_probabilities(
    *,
    panel: str,
    compact_rollouts: Sequence[Mapping[str, Any]],
    observed_outcomes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped = _group_rollouts(compact_rollouts)
    observed = _observed_map(observed_outcomes)
    generated_cases = set(grouped)
    definitions = (
        [definition.outcome_name for definition in _panel_short_outcomes(panel)]
        if panel != "long_term_shared"
        else list(LONG_OUTCOMES)
    )
    horizons = LONG_HORIZONS_DAYS if panel == "long_term_shared" else SHORT_HORIZONS_DAYS
    rows: list[dict[str, Any]] = []
    for case_id in sorted(generated_cases):
        rollouts = grouped[case_id]
        for outcome_name in definitions:
            for horizon in horizons:
                truth = observed.get((case_id, str(outcome_name), int(horizon)))
                if truth is None:
                    raise ValueError(
                        f"{panel}: missing frozen observed label for {case_id} {outcome_name}@{horizon}d"
                    )
                if not bool(truth.get("at_risk", True)) or truth.get("label") is None:
                    continue
                usable = [row for row in rollouts if _usable(row, int(horizon))]
                generated_deaths = sum(
                    1
                    for row in rollouts
                    if str(row.get("stop_reason") or "").startswith("death_before_")
                    and float(row.get("covered_representative_days") or 0.0) <= float(horizon)
                )
                for mode in PROBABILITY_MODES:
                    denominator_rows = rollouts if mode == "end_to_end" else usable
                    denominator = len(denominator_rows)
                    probability = (
                        None
                        if denominator == 0
                        else sum(
                            1
                            for row in denominator_rows
                            if _event_by_horizon(row, str(outcome_name), int(horizon))
                        )
                        / denominator
                    )
                    rows.append(
                        {
                            "panel": panel,
                            "evaluation_case_id": case_id,
                            "outcome_name": str(outcome_name),
                            "horizon_days": int(horizon),
                            "probability_mode": mode,
                            "label": int(truth["label"]),
                            "observed_status": str(truth["status"]),
                            "probability": probability,
                            "rollout_denominator": int(denominator),
                            "rollouts_total": len(rollouts),
                            "rollouts_usable": len(usable),
                            "generated_competing_deaths": int(generated_deaths),
                        }
                    )
    return rows


def summarize_metrics(
    *,
    probability_rows: Sequence[Mapping[str, Any]],
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    reliability_bins: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in probability_rows:
        if row.get("probability") is not None:
            key = (
                str(row["panel"]),
                str(row["outcome_name"]),
                int(row["horizon_days"]),
                str(row["probability_mode"]),
            )
            grouped[key].append(dict(row))

    metrics_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        panel, outcome_name, horizon, mode = key
        values = grouped[key]
        metrics, reliability, _ = _binary_metrics(
            probabilities=[float(row["probability"]) for row in values],
            labels=[int(row["label"]) for row in values],
            case_ids=[str(row["evaluation_case_id"]) for row in values],
            bootstrap_samples=int(bootstrap_samples),
            bootstrap_seed=int(bootstrap_seed) + int(horizon),
            confidence_level=float(confidence_level),
            reliability_bins=int(reliability_bins),
        )
        total_candidate = sum(
            1
            for row in probability_rows
            if str(row["panel"]) == panel
            and str(row["outcome_name"]) == outcome_name
            and int(row["horizon_days"]) == int(horizon)
            and str(row["probability_mode"]) == mode
        )
        metrics_rows.append(
            {
                "panel": panel,
                "outcome_name": outcome_name,
                "horizon_days": int(horizon),
                "probability_mode": mode,
                **metrics,
                "coverage_cases": len(values),
                "coverage_fraction": None if total_candidate == 0 else len(values) / total_candidate,
                "mean_usable_rollouts": float(
                    np.mean([int(row["rollouts_usable"]) for row in values])
                ),
                "generated_competing_deaths": int(
                    sum(int(row["generated_competing_deaths"]) for row in values)
                ),
            }
        )
        for row in reliability:
            reliability_rows.append(
                {
                    "panel": panel,
                    "outcome_name": outcome_name,
                    "horizon_days": int(horizon),
                    "probability_mode": mode,
                    **row,
                }
            )
    return metrics_rows, reliability_rows


def temporal_coherence(probability_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in probability_rows:
        if row.get("probability") is None:
            continue
        grouped[
            (
                str(row["panel"]),
                str(row["outcome_name"]),
                str(row["probability_mode"]),
                str(row["evaluation_case_id"]),
            )
        ].append(dict(row))
    summary: dict[tuple[str, str, str], dict[str, Any]] = {}
    for (panel, outcome, mode, _case_id), rows in grouped.items():
        ordered = sorted(rows, key=lambda row: int(row["horizon_days"]))
        probabilities = [float(row["probability"]) for row in ordered]
        violations = [
            probabilities[index] - probabilities[index + 1]
            for index in range(len(probabilities) - 1)
            if probabilities[index] > probabilities[index + 1] + 1e-12
        ]
        key = (panel, outcome, mode)
        bucket = summary.setdefault(
            key,
            {"cases": 0, "violating_cases": 0, "violation_magnitudes": []},
        )
        bucket["cases"] += 1
        if violations:
            bucket["violating_cases"] += 1
            bucket["violation_magnitudes"].extend(violations)
    rows: list[dict[str, Any]] = []
    for key in sorted(summary):
        panel, outcome, mode = key
        value = summary[key]
        magnitudes = value.pop("violation_magnitudes")
        rows.append(
            {
                "panel": panel,
                "outcome_name": outcome,
                "probability_mode": mode,
                "cases": int(value["cases"]),
                "violating_cases": int(value["violating_cases"]),
                "violation_fraction": (
                    float(value["violating_cases"] / value["cases"])
                    if value["cases"]
                    else None
                ),
                "max_probability_drop": max(magnitudes) if magnitudes else 0.0,
            }
        )
    return rows


def rollout_convergence(
    *,
    compact_rollouts: Sequence[Mapping[str, Any]],
    observed_outcomes: Sequence[Mapping[str, Any]],
    panel: str,
) -> list[dict[str, Any]]:
    """Nested 1/2/4/8/16/32 rollout stability using the frozen rollout order."""

    grouped = _group_rollouts(compact_rollouts)
    observed = _observed_map(observed_outcomes)
    definitions = (
        [definition.outcome_name for definition in _panel_short_outcomes(panel)]
        if panel != "long_term_shared"
        else list(LONG_OUTCOMES)
    )
    horizons = LONG_HORIZONS_DAYS if panel == "long_term_shared" else SHORT_HORIZONS_DAYS
    rows: list[dict[str, Any]] = []
    for outcome in definitions:
        for horizon in horizons:
            for mode in PROBABILITY_MODES:
                full_probabilities: dict[str, float] = {}
                labels: dict[str, int] = {}
                for case_id, values in grouped.items():
                    truth = observed.get((case_id, str(outcome), int(horizon)))
                    if truth is None or truth.get("label") is None or not bool(truth.get("at_risk", True)):
                        continue
                    allowed = values if mode == "end_to_end" else [row for row in values if _usable(row, horizon)]
                    if not allowed:
                        continue
                    full_probabilities[case_id] = sum(
                        _event_by_horizon(row, str(outcome), int(horizon)) for row in allowed
                    ) / len(allowed)
                    labels[case_id] = int(truth["label"])

                for n in ROLLOUT_COUNTS:
                    probabilities: list[float] = []
                    truths: list[int] = []
                    deltas: list[float] = []
                    for case_id, values in grouped.items():
                        if case_id not in full_probabilities:
                            continue
                        subset = [row for row in values if int(row["rollout_id"]) < int(n)]
                        allowed = subset if mode == "end_to_end" else [row for row in subset if _usable(row, horizon)]
                        if not allowed:
                            continue
                        probability = sum(
                            _event_by_horizon(row, str(outcome), int(horizon)) for row in allowed
                        ) / len(allowed)
                        probabilities.append(float(probability))
                        truths.append(labels[case_id])
                        deltas.append(abs(float(probability) - full_probabilities[case_id]))
                    brier = (
                        float(np.mean((np.asarray(probabilities) - np.asarray(truths)) ** 2))
                        if probabilities
                        else None
                    )
                    rows.append(
                        {
                            "panel": panel,
                            "outcome_name": str(outcome),
                            "horizon_days": int(horizon),
                            "probability_mode": mode,
                            "rollout_count": int(n),
                            "cases": len(probabilities),
                            "brier_score": brier,
                            "mean_absolute_probability_delta_vs_32": (
                                float(np.mean(deltas)) if deltas else None
                            ),
                            "max_absolute_probability_delta_vs_32": (
                                max(deltas) if deltas else None
                            ),
                        }
                    )
    return rows


def load_observed_outcomes(panel_root: Path, case_ids: set[str] | None = None) -> list[dict[str, Any]]:
    import polars as pl

    manifest = json.loads((Path(panel_root) / "future_panel_manifest.json").read_text(encoding="utf-8"))
    files = dict(manifest.get("files") or {})
    frame = pl.read_parquet(Path(panel_root) / str(files.get("outcomes", "future_outcomes.parquet")))
    if case_ids is not None:
        frame = frame.filter(pl.col("evaluation_case_id").is_in(sorted(case_ids)))
    return frame.to_dicts()


def write_scoring_outputs(
    *,
    output_root: Path,
    compact_rows: Sequence[Mapping[str, Any]],
    probability_rows: Sequence[Mapping[str, Any]],
    metrics_rows: Sequence[Mapping[str, Any]],
    reliability_rows: Sequence[Mapping[str, Any]],
    coherence_rows: Sequence[Mapping[str, Any]],
    convergence_rows: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any],
) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    outputs = {
        "compact_rollouts": root / "compact_rollouts.parquet",
        "case_probabilities": root / "case_probabilities.parquet",
        "metrics": root / "metrics.parquet",
        "reliability": root / "reliability.parquet",
        "temporal_coherence": root / "temporal_coherence.parquet",
        "rollout_convergence": root / "rollout_convergence.parquet",
        "summary": root / "summary.json",
    }
    for key, rows in (
        ("compact_rollouts", compact_rows),
        ("case_probabilities", probability_rows),
        ("metrics", metrics_rows),
        ("reliability", reliability_rows),
        ("temporal_coherence", coherence_rows),
        ("rollout_convergence", convergence_rows),
    ):
        pl.DataFrame(list(rows), infer_schema_length=None).write_parquet(
            outputs[key], compression="zstd", statistics=True
        )
    payload = {
        "format_version": SCORING_FORMAT_VERSION,
        "provenance": dict(provenance),
        "rows": {
            "compact_rollouts": len(compact_rows),
            "case_probabilities": len(probability_rows),
            "metrics": len(metrics_rows),
            "reliability": len(reliability_rows),
            "temporal_coherence": len(coherence_rows),
            "rollout_convergence": len(convergence_rows),
        },
        "outputs": {key: str(path) for key, path in outputs.items() if key != "summary"},
    }
    outputs["summary"].write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return outputs
