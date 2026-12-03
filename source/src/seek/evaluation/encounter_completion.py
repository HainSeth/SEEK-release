"""Encounter-completion evaluation over saved SEEK rollout artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from seek.inference.parsing import generated_events, parse_timeline
from seek.inference.vocabulary import SeekVocabulary
from seek.evaluation.taxonomy import ROLLOUT_CLINICAL_EVENT_TYPES

DEFAULT_SCORED_EVENT_TYPES = ROLLOUT_CLINICAL_EVENT_TYPES

EventKey = tuple[str, str, str | None]


@dataclass(frozen=True, slots=True)
class EventSetScore:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    exact_set_match: bool

    def to_record(self) -> dict[str, Any]:
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "exact_set_match": self.exact_set_match,
        }


def event_key(event: Mapping[str, Any] | Any) -> EventKey:
    """Return the exact event identity used by encounter-completion metrics."""

    if isinstance(event, Mapping):
        event_type = str(event["event_type"])
        code = str(event["code"])
        value = event.get("value")
    else:
        event_type = str(event.event_type)
        code = str(event.code)
        value = event.value
    return event_type, code, None if value is None else str(value)


def score_event_sets(
    observed: Iterable[EventKey],
    predicted: Iterable[EventKey],
) -> EventSetScore:
    """Score one generated encounter against the observed event set."""

    observed_set = set(observed)
    predicted_set = set(predicted)
    true_positives = len(observed_set & predicted_set)
    false_positives = len(predicted_set - observed_set)
    false_negatives = len(observed_set - predicted_set)

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = (
        true_positives / precision_denominator
        if precision_denominator
        else float(not observed_set)
    )
    recall = (
        true_positives / recall_denominator
        if recall_denominator
        else float(not predicted_set)
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return EventSetScore(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_set_match=observed_set == predicted_set,
    )


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _single_row(frame: Any, *, path: Path) -> dict[str, Any]:
    if frame.height != 1:
        raise ValueError(f"Expected one row in {path}, found {frame.height}")
    return dict(frame.row(0, named=True))


def _observed_events(
    case: Mapping[str, Any],
    *,
    vocabulary: SeekVocabulary,
) -> tuple[Any, ...]:
    prompt = tuple(int(value) for value in case["prompt_token_ids"])
    target = tuple(int(value) for value in case["observed_target_token_ids"])
    parsed = parse_timeline(
        (*prompt, *target),
        vocabulary=vocabulary,
        mode="continuation",
        continuation_token_start=len(prompt),
    )
    return generated_events(parsed, prompt_token_count=len(prompt))


def _event_rows_from_objects(events: Sequence[Any]) -> list[dict[str, Any]]:
    return [event.to_record() for event in events]




def _records_dataframe(pl: Any, records: Sequence[Mapping[str, Any]]):
    """Build a Polars DataFrame after inspecting all record rows.

    Reparsed event records are sparse: most clinical events have ``value=None``
    while a later numeric-lab event can introduce a string quantile such as
    ``Q9``. Polars' default bounded schema inference can therefore infer a Null
    column and fail on the later value. Evaluation tables are small enough that
    full-record inference is the safer contract.
    """

    return pl.DataFrame(records, infer_schema_length=None)


def _clinical_event_keys(
    rows: Iterable[Mapping[str, Any]],
    *,
    scored_event_types: frozenset[str],
) -> set[EventKey]:
    result: set[EventKey] = set()
    for row in rows:
        if not bool(row.get("is_valid", True)):
            continue
        if str(row["event_type"]) not in scored_event_types:
            continue
        result.add(event_key(row))
    return result


def _numeric_distribution(values: Sequence[int]) -> dict[str, float | int | None]:
    ordered = sorted(int(value) for value in values)
    if not ordered:
        return {"minimum": None, "median": None, "mean": None, "maximum": None}
    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = float(ordered[middle])
    else:
        median = (ordered[middle - 1] + ordered[middle]) / 2.0
    return {
        "minimum": ordered[0],
        "median": median,
        "mean": sum(ordered) / len(ordered),
        "maximum": ordered[-1],
    }


def evaluate_encounter_rollouts(
    *,
    input_root: Path,
    vocabulary: SeekVocabulary,
    scored_event_types: frozenset[str] = DEFAULT_SCORED_EVENT_TYPES,
    boundary_policy: str = "strict_encounter",
) -> dict[str, Any]:
    """Calculate task-bounded encounter metrics from saved rollout artifacts.

    Saved v0.1 rollouts are retrospectively cropped at the first strict
    encounter boundary. This prevents later future-trajectory events from
    contributing to encounter-completion validity or clinical metrics.
    """

    import polars as pl

    from seek.inference.sampling import (
        encounter_completion_stopping_rule_for_type,
    )

    input_root = Path(input_root).resolve()
    manifest_path = input_root / "rollout_manifest.json"
    case_path = input_root / "case.parquet"
    rollouts_path = input_root / "rollouts.parquet"
    tokens_path = input_root / "rollout_tokens.parquet"
    required = [manifest_path, case_path, rollouts_path, tokens_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing rollout artifacts: {missing}")

    manifest = _read_json(manifest_path)
    case = _single_row(pl.read_parquet(case_path), path=case_path)
    rollouts = pl.read_parquet(rollouts_path)
    tokens = pl.read_parquet(tokens_path)

    observed_objects = _observed_events(case, vocabulary=vocabulary)
    observed_rows = _event_rows_from_objects(observed_objects)
    observed_keys = _clinical_event_keys(
        observed_rows,
        scored_event_types=scored_event_types,
    )

    prompt_ids = tuple(int(value) for value in case["prompt_token_ids"])
    prompt_count = len(prompt_ids)
    stopping_rule = encounter_completion_stopping_rule_for_type(
        str(case["encounter_type"]),
        vocabulary=vocabulary,
        policy=boundary_policy,
    )

    original_status = {
        int(row["rollout_id"]): dict(row)
        for row in rollouts.iter_rows(named=True)
    }
    reparsed_event_rows: list[dict[str, Any]] = []
    reparsed_issue_rows: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    evaluated_token_rows: list[dict[str, Any]] = []

    for rollout_id in sorted(original_status):
        token_frame = tokens.filter(pl.col("rollout_id") == rollout_id).sort(
            "generated_token_index"
        )
        raw_token_rows = [dict(row) for row in token_frame.iter_rows(named=True)]
        raw_generated_ids = tuple(int(row["token_id"]) for row in raw_token_rows)
        match = stopping_rule.first_match(raw_generated_ids)
        if match is None:
            evaluated_ids = raw_generated_ids
            evaluation_stop_reason = str(
                original_status[rollout_id].get("stop_reason") or "max_new_tokens"
            )
            evaluation_stop_token_id = original_status[rollout_id].get(
                "stop_token_id"
            )
            evaluation_usable = False
            boundary_index = None
        else:
            (
                boundary_index,
                evaluation_stop_reason,
                evaluation_stop_token_id,
                evaluation_usable,
            ) = match
            evaluated_ids = raw_generated_ids[: boundary_index + 1]

        for row in raw_token_rows[: len(evaluated_ids)]:
            evaluated_token_rows.append(row)

        boundary_rows.append(
            {
                "rollout_id": rollout_id,
                "seed": int(original_status[rollout_id]["seed"]),
                "boundary_policy": boundary_policy,
                "original_generated_token_count": len(raw_generated_ids),
                "evaluated_token_count": len(evaluated_ids),
                "tokens_discarded_after_boundary": (
                    len(raw_generated_ids) - len(evaluated_ids)
                ),
                "boundary_generated_token_index": boundary_index,
                "evaluation_stop_reason": evaluation_stop_reason,
                "evaluation_stop_token_id": evaluation_stop_token_id,
                "evaluation_usable": bool(evaluation_usable),
                "original_stop_reason": original_status[rollout_id].get(
                    "stop_reason"
                ),
                "original_reached_requested_stop": bool(
                    original_status[rollout_id].get("reached_requested_stop")
                ),
                "elapsed_seconds": float(
                    original_status[rollout_id]["elapsed_seconds"]
                ),
            }
        )

        parsed = parse_timeline(
            (*prompt_ids, *evaluated_ids),
            vocabulary=vocabulary,
            mode="continuation",
            continuation_token_start=prompt_count,
        )
        for event in generated_events(parsed, prompt_token_count=prompt_count):
            reparsed_event_rows.append(
                {"rollout_id": rollout_id, **event.to_record()}
            )
        for issue in parsed.issues:
            if issue.token_end_exclusive <= prompt_count:
                continue
            reparsed_issue_rows.append(
                {
                    "rollout_id": rollout_id,
                    "code": issue.code,
                    "message": issue.message,
                    "token_start": issue.token_start,
                    "token_end_exclusive": issue.token_end_exclusive,
                    "sequence_token_start": issue.token_start,
                    "sequence_token_end_exclusive": issue.token_end_exclusive,
                    "generated_token_start": max(
                        0, issue.token_start - prompt_count
                    ),
                    "generated_token_end_exclusive": max(
                        0, issue.token_end_exclusive - prompt_count
                    ),
                    "severity": issue.severity,
                }
            )
        if not evaluation_usable:
            sequence_end = prompt_count + len(evaluated_ids)
            reparsed_issue_rows.append(
                {
                    "rollout_id": rollout_id,
                    "code": "requested_stop_not_reached",
                    "message": (
                        "Encounter completion ended with stop reason "
                        f"{evaluation_stop_reason!r} before the requested end"
                    ),
                    "token_start": sequence_end,
                    "token_end_exclusive": sequence_end,
                    "sequence_token_start": sequence_end,
                    "sequence_token_end_exclusive": sequence_end,
                    "generated_token_start": len(evaluated_ids),
                    "generated_token_end_exclusive": len(evaluated_ids),
                    "severity": "error",
                }
            )

    events = _records_dataframe(pl, reparsed_event_rows)
    issues = (
        _records_dataframe(pl, reparsed_issue_rows)
        if reparsed_issue_rows
        else None
    )
    boundaries = _records_dataframe(pl, boundary_rows)
    evaluated_tokens = _records_dataframe(pl, evaluated_token_rows)
    usable_ids = set(
        int(value)
        for value in boundaries.filter(pl.col("evaluation_usable"))
        .get_column("rollout_id")
        .to_list()
    )
    usable_events = events.filter(pl.col("rollout_id").is_in(sorted(usable_ids)))

    rollout_metric_rows: list[dict[str, Any]] = []
    predicted_by_rollout: dict[int, set[EventKey]] = {}
    for rollout_id in sorted(usable_ids):
        rows = [
            dict(row)
            for row in usable_events.filter(pl.col("rollout_id") == rollout_id)
            .iter_rows(named=True)
        ]
        predicted = _clinical_event_keys(
            rows,
            scored_event_types=scored_event_types,
        )
        predicted_by_rollout[rollout_id] = predicted
        score = score_event_sets(observed_keys, predicted)
        rollout_metric_rows.append(
            {
                "rollout_id": rollout_id,
                "observed_events": len(observed_keys),
                "predicted_events": len(predicted),
                **score.to_record(),
            }
        )

    prevalence_counts: dict[EventKey, set[int]] = {}
    for rollout_id, predicted in predicted_by_rollout.items():
        for key in predicted:
            prevalence_counts.setdefault(key, set()).add(rollout_id)

    event_prevalence_rows: list[dict[str, Any]] = []
    for key, matching_ids in prevalence_counts.items():
        event_type, code, value = key
        event_prevalence_rows.append(
            {
                "event_type": event_type,
                "code": code,
                "value": value,
                "rollouts": len(matching_ids),
                "rollout_probability": (
                    len(matching_ids) / len(usable_ids) if usable_ids else None
                ),
                "observed": key in observed_keys,
            }
        )
    event_prevalence_rows.sort(
        key=lambda row: (
            -int(row["rollouts"]),
            str(row["event_type"]),
            str(row["code"]),
            "" if row["value"] is None else str(row["value"]),
        )
    )

    observed_coverage_rows: list[dict[str, Any]] = []
    for key in observed_keys:
        event_type, code, value = key
        matching_ids = prevalence_counts.get(key, set())
        observed_coverage_rows.append(
            {
                "event_type": event_type,
                "code": code,
                "value": value,
                "rollouts": len(matching_ids),
                "rollout_probability": (
                    len(matching_ids) / len(usable_ids) if usable_ids else None
                ),
            }
        )
    observed_coverage_rows.sort(
        key=lambda row: (
            -int(row["rollouts"]),
            str(row["event_type"]),
            str(row["code"]),
        )
    )

    issue_summary_rows: list[dict[str, Any]] = []
    if issues is not None and issues.height:
        issue_summary_rows = [
            dict(row)
            for row in (
                issues.group_by("severity", "code")
                .agg(
                    pl.len().alias("count"),
                    pl.col("rollout_id").n_unique().alias("affected_rollouts"),
                )
                .sort(
                    ["severity", "count", "code"],
                    descending=[False, True, False],
                )
                .iter_rows(named=True)
            )
        ]

    total_events = events.height
    valid_events = events.filter(pl.col("is_valid")).height
    usable_event_count = usable_events.height
    usable_valid_events = usable_events.filter(pl.col("is_valid")).height
    rollout_errors = (
        0
        if issues is None or not issues.height
        else issues.filter(pl.col("severity") == "error")
        .get_column("rollout_id")
        .n_unique()
    )

    tp = sum(int(row["true_positives"]) for row in rollout_metric_rows)
    fp = sum(int(row["false_positives"]) for row in rollout_metric_rows)
    fn = sum(int(row["false_negatives"]) for row in rollout_metric_rows)
    if rollout_metric_rows:
        precision = tp / (tp + fp) if tp + fp else float(tp + fn == 0)
        recall = tp / (tp + fn) if tp + fn else float(tp + fp == 0)
        micro_f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        exact_set_match: bool | None = all(
            bool(row["exact_set_match"]) for row in rollout_metric_rows
        )
    else:
        precision = None
        recall = None
        micro_f1 = None
        exact_set_match = None
    micro_record = {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": micro_f1,
        "exact_set_match": exact_set_match,
    }

    all_counts = [int(row["evaluated_token_count"]) for row in boundary_rows]
    usable_counts = [
        int(row["evaluated_token_count"])
        for row in boundary_rows
        if bool(row["evaluation_usable"])
    ]
    failed_counts = [
        int(row["evaluated_token_count"])
        for row in boundary_rows
        if not bool(row["evaluation_usable"])
    ]
    stop_reasons = {
        reason: sum(row["evaluation_stop_reason"] == reason for row in boundary_rows)
        for reason in sorted(
            {str(row["evaluation_stop_reason"]) for row in boundary_rows}
        )
    }
    elapsed_values = [float(row["elapsed_seconds"]) for row in boundary_rows]

    summary = {
        "format_version": "0.2",
        "input_root": str(input_root),
        "parser_source": "reparsed_from_task_bounded_raw_rollout_tokens",
        "boundary_policy": boundary_policy,
        "run_name": manifest.get("run_name"),
        "run_identity": manifest.get("run_identity"),
        "artifact_name": manifest.get("artifact_name"),
        "artifact_step": manifest.get("artifact_step"),
        "sampling": manifest.get("sampling"),
        "evaluation_case_id": case["evaluation_case_id"],
        "case": {
            "subject_id": case["subject_id"],
            "split": case["split"],
            "encounter_index": case["encounter_index"],
            "encounter_id": case.get("encounter_id"),
            "encounter_type": case["encounter_type"],
            "cutoff_time": case.get("cutoff_time"),
            "target_end_time": case.get("target_end_time"),
            "logical_prompt_tokens": prompt_count,
            "observed_target_tokens": len(case["observed_target_token_ids"]),
            "observed_scored_events": len(observed_keys),
        },
        "rollouts": {
            "requested": len(boundary_rows),
            "usable": len(usable_ids),
            "usable_fraction": (
                len(usable_ids) / len(boundary_rows) if boundary_rows else 0.0
            ),
            "evaluated_token_count": _numeric_distribution(all_counts),
            "usable_token_count": _numeric_distribution(usable_counts),
            "failed_token_count": _numeric_distribution(failed_counts),
            # Backward-compatible alias now explicitly task-bounded.
            "generated_token_count": _numeric_distribution(all_counts),
            "total_elapsed_seconds": sum(elapsed_values),
            "stop_reasons": stop_reasons,
            "tokens_discarded_after_boundary": sum(
                int(row["tokens_discarded_after_boundary"])
                for row in boundary_rows
            ),
        },
        "structural_validity": {
            "scope": "all_task_bounded_rollout_prefixes",
            "events": total_events,
            "valid_events": valid_events,
            "valid_event_fraction": (
                valid_events / total_events if total_events else None
            ),
            "rollouts_with_errors": int(rollout_errors),
            "rollout_error_fraction": (
                int(rollout_errors) / len(boundary_rows)
                if boundary_rows
                else None
            ),
            "usable_events": usable_event_count,
            "usable_valid_events": usable_valid_events,
            "usable_valid_event_fraction": (
                usable_valid_events / usable_event_count
                if usable_event_count
                else None
            ),
        },
        "exact_event_metrics": {
            "scope": "usable_rollouts_only",
            "scored_event_types": sorted(scored_event_types),
            "micro": micro_record,
            "mean_rollout_precision": (
                sum(float(row["precision"]) for row in rollout_metric_rows)
                / len(rollout_metric_rows)
                if rollout_metric_rows
                else None
            ),
            "mean_rollout_recall": (
                sum(float(row["recall"]) for row in rollout_metric_rows)
                / len(rollout_metric_rows)
                if rollout_metric_rows
                else None
            ),
            "mean_rollout_f1": (
                sum(float(row["f1"]) for row in rollout_metric_rows)
                / len(rollout_metric_rows)
                if rollout_metric_rows
                else None
            ),
            "exact_set_matches": sum(
                bool(row["exact_set_match"]) for row in rollout_metric_rows
            ),
        },
    }

    return {
        "summary": summary,
        "case": case,
        "observed_tokens": [
            vocabulary.token(int(token_id))
            for token_id in case["observed_target_token_ids"]
        ],
        "observed_events": observed_rows,
        "rollout_metrics": rollout_metric_rows,
        "rollout_boundaries": boundary_rows,
        "event_prevalence": event_prevalence_rows,
        "observed_event_coverage": observed_coverage_rows,
        "issue_summary": issue_summary_rows,
        "parsed_events": reparsed_event_rows,
        "parse_issues": reparsed_issue_rows,
        "rollouts_frame": rollouts,
        "tokens_frame": evaluated_tokens,
    }

def _format_probability(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * float(value):.1f}%"


def _format_metric(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def render_encounter_summary_markdown(result: Mapping[str, Any]) -> str:
    """Render a compact human-readable report for one encounter case."""

    summary = result["summary"]
    case = summary["case"]
    rollouts = summary["rollouts"]
    validity = summary["structural_validity"]
    metrics = summary["exact_event_metrics"]
    micro = metrics["micro"]

    lines = [
        f"# Encounter completion: {summary['evaluation_case_id']}",
        "",
        "## Case",
        "",
        f"- Model run: `{summary['run_name']}`",
        f"- Artifact: `{summary['artifact_name']}` (step {summary['artifact_step']})",
        f"- Subject: `{case['subject_id']}`",
        f"- Encounter: index {case['encounter_index']}, ID `{case['encounter_id']}`",
        f"- Type: `{case['encounter_type']}`",
        f"- Cutoff: {case['cutoff_time']}",
        f"- Observed end: {case['target_end_time']}",
        f"- Prompt tokens: {case['logical_prompt_tokens']}",
        f"- Hidden target tokens: {case['observed_target_tokens']}",
        f"- Boundary policy: `{summary['boundary_policy']}`",
        "",
        "## Rollouts",
        "",
        f"- Usable: {rollouts['usable']} / {rollouts['requested']} "
        f"({_format_probability(rollouts['usable_fraction'])})",
        f"- Task-bounded tokens, min / median / mean / max: "
        f"{rollouts['evaluated_token_count']['minimum']} / "
        f"{rollouts['evaluated_token_count']['median']} / "
        f"{_format_metric(rollouts['evaluated_token_count']['mean'], 1)} / "
        f"{rollouts['evaluated_token_count']['maximum']}",
        f"- Usable-rollout tokens, min / median / mean / max: "
        f"{rollouts['usable_token_count']['minimum']} / "
        f"{rollouts['usable_token_count']['median']} / "
        f"{_format_metric(rollouts['usable_token_count']['mean'], 1)} / "
        f"{rollouts['usable_token_count']['maximum']}",
        f"- Tokens discarded after retrospective boundaries: "
        f"{rollouts['tokens_discarded_after_boundary']}",
        f"- Stop reasons: {rollouts['stop_reasons']}",
        f"- Total generation time: {rollouts['total_elapsed_seconds']:.2f} seconds",
        "",
        "## Structural validity",
        "",
        f"- Valid parsed events: {validity['valid_events']} / {validity['events']} "
        f"({_format_probability(validity['valid_event_fraction'])})",
        f"- Rollouts with parser errors: {validity['rollouts_with_errors']} / "
        f"{rollouts['requested']} "
        f"({_format_probability(validity['rollout_error_fraction'])})",
        "",
        "## Exact clinical-event metrics",
        "",
        f"- Micro precision: {_format_metric(micro['precision'])}",
        f"- Micro recall: {_format_metric(micro['recall'])}",
        f"- Micro F1: {_format_metric(micro['f1'])}",
        f"- Mean rollout precision: {_format_metric(metrics['mean_rollout_precision'])}",
        f"- Mean rollout recall: {_format_metric(metrics['mean_rollout_recall'])}",
        f"- Mean rollout F1: {_format_metric(metrics['mean_rollout_f1'])}",
        "",
        "## Observed event coverage",
        "",
        "| Event type | Code | Value | Rollouts | Probability |",
        "|---|---|---:|---:|---:|",
    ]
    for row in result["observed_event_coverage"]:
        lines.append(
            f"| {row['event_type']} | `{row['code']}` | "
            f"{row['value'] or ''} | {row['rollouts']} | "
            f"{_format_probability(row['rollout_probability'])} |"
        )

    lines.extend(
        [
            "",
            "## Most common generated clinical events",
            "",
            "| Event type | Code | Value | Rollouts | Probability | Observed |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in result["event_prevalence"][:40]:
        lines.append(
            f"| {row['event_type']} | `{row['code']}` | "
            f"{row['value'] or ''} | {row['rollouts']} | "
            f"{_format_probability(row['rollout_probability'])} | "
            f"{'yes' if row['observed'] else 'no'} |"
        )

    if result["issue_summary"]:
        lines.extend(
            [
                "",
                "## Parse issues",
                "",
                "| Severity | Code | Count | Affected rollouts |",
                "|---|---|---:|---:|",
            ]
        )
        for row in result["issue_summary"]:
            lines.append(
                f"| {row['severity']} | `{row['code']}` | "
                f"{row['count']} | {row['affected_rollouts']} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_encounter_evaluation(
    *,
    result: Mapping[str, Any],
    output_root: Path,
) -> dict[str, str]:
    """Persist the encounter evaluation as versioned JSON, Markdown, and Parquet."""

    import polars as pl

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    summary_path = output_root / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result["summary"], handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")

    markdown_path = output_root / "summary.md"
    markdown_path.write_text(
        render_encounter_summary_markdown(result),
        encoding="utf-8",
    )

    table_specs = {
        "rollout_metrics": result["rollout_metrics"],
        "rollout_boundaries": result["rollout_boundaries"],
        "event_prevalence": result["event_prevalence"],
        "observed_event_coverage": result["observed_event_coverage"],
        "issue_summary": result["issue_summary"],
        "observed_events": result["observed_events"],
        "parsed_events": result["parsed_events"],
        "parse_issues": result["parse_issues"],
    }
    files = {
        "summary": str(summary_path),
        "markdown": str(markdown_path),
    }
    for name, rows in table_specs.items():
        if not rows:
            continue
        path = output_root / f"{name}.parquet"
        _records_dataframe(pl, rows).write_parquet(
            path,
            compression="zstd",
            statistics=True,
        )
        files[name] = str(path)
    return files
