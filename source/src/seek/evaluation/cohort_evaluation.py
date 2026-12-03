"""Aggregate encounter-completion metrics across frozen SEEK cohorts."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


from seek.evaluation.contract import build_evaluation_contract, write_evaluation_contract

def _safe_divide(numerator: int | float, denominator: int | float) -> float | None:
    return None if denominator == 0 else float(numerator) / float(denominator)


def _micro_metrics(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = (
        None
        if precision is None or recall is None
        else (
            0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
    )
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def failure_class(stop_reason: str) -> str:
    """Map detailed strict stop reasons into interpretable failure classes."""

    if stop_reason == "matching_encounter_end":
        return "correct_typed_closure"
    if stop_reason == "mismatched_encounter_end":
        return "wrong_typed_closure"
    if stop_reason == "nested_encounter_start":
        return "nested_encounter_start"
    if stop_reason == "max_new_tokens":
        return "token_limit"
    if stop_reason in {
        "timeline_end_before_encounter_end",
        "death_before_encounter_end",
        "patient_boundary_before_encounter_end",
    }:
        return "other_terminal_boundary"
    return "other_failure"


def _case_row(
    result: Mapping[str, Any],
    *,
    cohort_row: Mapping[str, Any],
) -> dict[str, Any]:
    summary = result["summary"]
    rollouts = summary["rollouts"]
    validity = summary["structural_validity"]
    metrics = summary["exact_event_metrics"]
    micro = metrics["micro"]
    requested = int(rollouts["requested"])
    usable = int(rollouts["usable"])
    observed_value = summary["case"].get("observed_scored_events")
    if observed_value is None:
        observed_value = cohort_row.get("target_unique_clinical_event_count")
    if observed_value is None:
        # Legacy cohort/evaluation fixtures may not persist the target profile.
        # A positive TP+FN total still proves that the observed target was
        # clinically scoreable.
        observed_value = int(int(micro.get("true_positives", 0)) + int(micro.get("false_negatives", 0)) > 0)
    observed_scored_events = int(observed_value)
    persisted_scoreable = cohort_row.get("clinical_scoreable")
    clinical_scoreable = (
        observed_scored_events > 0
        if persisted_scoreable is None
        else bool(persisted_scoreable)
    )
    defined_clinical_f1 = (
        clinical_scoreable and usable > 0 and micro.get("f1") is not None
    )
    conditional_case_f1 = (
        float(micro["f1"]) if defined_clinical_f1 else None
    )
    end_to_end_case_f1 = (
        None
        if not clinical_scoreable
        else conditional_case_f1
        if conditional_case_f1 is not None
        else 0.0
    )
    conditional_mean_rollout_f1 = (
        float(metrics["mean_rollout_f1"])
        if defined_clinical_f1 and metrics.get("mean_rollout_f1") is not None
        else None
    )
    task_score = (
        None
        if not clinical_scoreable
        else (
            (conditional_mean_rollout_f1 or 0.0) * usable / requested
            if requested
            else 0.0
        )
    )
    stop_reasons = {
        str(reason): int(count)
        for reason, count in rollouts.get("stop_reasons", {}).items()
    }
    matching = stop_reasons.get("matching_encounter_end", 0)
    mismatched = stop_reasons.get("mismatched_encounter_end", 0)
    closure_predictions = matching + mismatched
    return {
        "selection_order": int(cohort_row["selection_order"]),
        "evaluation_case_id": summary["evaluation_case_id"],
        "subject_id": int(summary["case"]["subject_id"]),
        "encounter_id": summary["case"].get("encounter_id"),
        "encounter_type": summary["case"]["encounter_type"],
        "target_length_bin": cohort_row.get("target_length_bin"),
        "stratum": cohort_row.get("stratum"),
        "prompt_token_count": int(cohort_row["prompt_token_count"]),
        "target_token_count": int(cohort_row["target_token_count"]),
        "target_clinical_event_count": cohort_row.get(
            "target_clinical_event_count"
        ),
        "target_unique_clinical_event_count": cohort_row.get(
            "target_unique_clinical_event_count", observed_scored_events
        ),
        "target_clinical_event_type_count": cohort_row.get(
            "target_clinical_event_type_count"
        ),
        "target_clinical_event_types": cohort_row.get(
            "target_clinical_event_types"
        ),
        "observed_scored_events": observed_scored_events,
        "clinical_scoreable": clinical_scoreable,
        "defined_clinical_f1": defined_clinical_f1,
        "zero_usable_rollouts": usable == 0,
        "requested_rollouts": requested,
        "usable_rollouts": usable,
        "usable_fraction": rollouts.get("usable_fraction"),
        "scoreable_requested_rollouts": requested if clinical_scoreable else 0,
        "scoreable_usable_rollouts": usable if clinical_scoreable else 0,
        "matching_encounter_end_rollouts": matching,
        "mismatched_encounter_end_rollouts": mismatched,
        "nested_encounter_start_rollouts": stop_reasons.get(
            "nested_encounter_start", 0
        ),
        "other_failure_rollouts": requested
        - matching
        - mismatched
        - stop_reasons.get("nested_encounter_start", 0),
        "closure_prediction_rollouts": closure_predictions,
        "closure_accuracy": _safe_divide(matching, closure_predictions),
        "valid_events": int(validity["valid_events"]),
        "events": int(validity["events"]),
        "valid_event_fraction": validity.get("valid_event_fraction"),
        "rollouts_with_errors": int(validity["rollouts_with_errors"]),
        "true_positives": int(micro["true_positives"]),
        "false_positives": int(micro["false_positives"]),
        "false_negatives": int(micro["false_negatives"]),
        "micro_precision": micro.get("precision") if defined_clinical_f1 else None,
        "micro_recall": micro.get("recall") if defined_clinical_f1 else None,
        # Conditional metrics describe clinical accuracy among usable rollouts.
        "micro_f1": conditional_case_f1,
        "conditional_case_f1": conditional_case_f1,
        # End-to-end case F1 keeps every clinically scoreable case in the
        # denominator; a case with no usable completion contributes zero.
        "end_to_end_case_f1": end_to_end_case_f1,
        "mean_rollout_f1": conditional_mean_rollout_f1,
        "conditional_mean_rollout_f1": conditional_mean_rollout_f1,
        # Mean rollout F1 over all requested rollouts, assigning zero to each
        # structural failure. This penalizes partially completed cases too.
        "task_score": task_score,
        "usable_median_tokens": rollouts["usable_token_count"].get("median"),
        "total_elapsed_seconds": rollouts.get("total_elapsed_seconds"),
    }


def _aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    requested = sum(int(row["requested_rollouts"]) for row in rows)
    usable = sum(int(row["usable_rollouts"]) for row in rows)
    events = sum(int(row["events"]) for row in rows)
    valid_events = sum(int(row["valid_events"]) for row in rows)
    scoreable_rows = [row for row in rows if bool(row["clinical_scoreable"])]
    defined_rows = [row for row in rows if bool(row["defined_clinical_f1"])]
    tp = sum(int(row["true_positives"]) for row in scoreable_rows)
    fp = sum(int(row["false_positives"]) for row in scoreable_rows)
    fn = sum(int(row["false_negatives"]) for row in scoreable_rows)
    conditional_case_f1_values = [
        float(row["conditional_case_f1"]) for row in defined_rows
    ]
    end_to_end_case_f1_values = [
        float(row["end_to_end_case_f1"])
        for row in scoreable_rows
        if row.get("end_to_end_case_f1") is not None
    ]
    task_score_values = [
        float(row["task_score"])
        for row in scoreable_rows
        if row.get("task_score") is not None
    ]
    rollout_f1_values = [
        float(row["conditional_mean_rollout_f1"])
        for row in defined_rows
        if row.get("conditional_mean_rollout_f1") is not None
    ]
    matching = sum(int(row["matching_encounter_end_rollouts"]) for row in rows)
    mismatched = sum(
        int(row["mismatched_encounter_end_rollouts"]) for row in rows
    )
    scoreable_requested = sum(
        int(row["scoreable_requested_rollouts"]) for row in rows
    )
    scoreable_usable = sum(int(row["scoreable_usable_rollouts"]) for row in rows)
    return {
        "cases": len(rows),
        "scoreable_cases": len(scoreable_rows),
        "unscoreable_cases": len(rows) - len(scoreable_rows),
        "cases_with_defined_f1": len(defined_rows),
        "cases_with_undefined_f1": len(rows) - len(defined_rows),
        "cases_with_zero_usable_rollouts": sum(
            bool(row["zero_usable_rollouts"]) for row in rows
        ),
        "scoreable_cases_with_zero_usable_rollouts": sum(
            bool(row["clinical_scoreable"]) and bool(row["zero_usable_rollouts"])
            for row in rows
        ),
        "requested_rollouts": requested,
        "usable_rollouts": usable,
        "usable_fraction": _safe_divide(usable, requested),
        "scoreable_requested_rollouts": scoreable_requested,
        "scoreable_usable_rollouts": scoreable_usable,
        "scoreable_usable_fraction": _safe_divide(
            scoreable_usable, scoreable_requested
        ),
        "matching_encounter_end_rollouts": matching,
        "mismatched_encounter_end_rollouts": mismatched,
        "closure_prediction_rollouts": matching + mismatched,
        "closure_accuracy": _safe_divide(matching, matching + mismatched),
        "valid_events": valid_events,
        "events": events,
        "valid_event_fraction": _safe_divide(valid_events, events),
        "micro": _micro_metrics(tp, fp, fn),
        "conditional_macro_case_f1": (
            sum(conditional_case_f1_values) / len(conditional_case_f1_values)
            if conditional_case_f1_values
            else None
        ),
        "end_to_end_macro_case_f1": (
            sum(end_to_end_case_f1_values) / len(end_to_end_case_f1_values)
            if end_to_end_case_f1_values
            else None
        ),
        "macro_task_score": (
            sum(task_score_values) / len(task_score_values)
            if task_score_values
            else None
        ),
        # Backward-compatible alias for the historical conditional macro.
        "macro_scoreable_case_f1": (
            sum(conditional_case_f1_values) / len(conditional_case_f1_values)
            if conditional_case_f1_values
            else None
        ),
        "mean_case_micro_f1": (
            sum(conditional_case_f1_values) / len(conditional_case_f1_values)
            if conditional_case_f1_values
            else None
        ),
        "mean_case_rollout_f1": (
            sum(rollout_f1_values) / len(rollout_f1_values)
            if rollout_f1_values
            else None
        ),
        "total_elapsed_seconds": sum(
            float(row.get("total_elapsed_seconds") or 0.0) for row in rows
        ),
    }


def _enriched_rollout_rows(
    encounter_results: Sequence[Mapping[str, Any]],
    case_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    case_by_id = {str(row["evaluation_case_id"]): row for row in case_rows}
    boundary_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    prevalence_rows: list[dict[str, Any]] = []
    for result in encounter_results:
        case_id = str(result["summary"]["evaluation_case_id"])
        case = case_by_id[case_id]
        boundary_by_rollout: dict[int, dict[str, Any]] = {}
        for raw in result.get("rollout_boundaries", []):
            row = dict(raw)
            rollout_id = int(row["rollout_id"])
            stop_reason = str(row["evaluation_stop_reason"])
            enriched = {
                "selection_order": case["selection_order"],
                "evaluation_case_id": case_id,
                "encounter_type": case["encounter_type"],
                "target_length_bin": case["target_length_bin"],
                "stratum": case["stratum"],
                "clinical_scoreable": case["clinical_scoreable"],
                **row,
                "failure_class": failure_class(stop_reason),
            }
            boundary_rows.append(enriched)
            boundary_by_rollout[rollout_id] = enriched
        for raw in result.get("rollout_metrics", []):
            row = dict(raw)
            rollout_id = int(row["rollout_id"])
            boundary = boundary_by_rollout.get(rollout_id, {})
            metric_rows.append(
                {
                    "selection_order": case["selection_order"],
                    "evaluation_case_id": case_id,
                    "encounter_type": case["encounter_type"],
                    "target_length_bin": case["target_length_bin"],
                    "stratum": case["stratum"],
                    "clinical_scoreable": case["clinical_scoreable"],
                    "seed": boundary.get("seed"),
                    "evaluation_stop_reason": boundary.get(
                        "evaluation_stop_reason"
                    ),
                    **row,
                }
            )
        for raw in result.get("observed_event_coverage", []):
            coverage_rows.append(
                {
                    "selection_order": case["selection_order"],
                    "evaluation_case_id": case_id,
                    "encounter_type": case["encounter_type"],
                    "target_length_bin": case["target_length_bin"],
                    "stratum": case["stratum"],
                    "clinical_scoreable": case["clinical_scoreable"],
                    **dict(raw),
                }
            )
        for raw in result.get("event_prevalence", []):
            prevalence_rows.append(
                {
                    "selection_order": case["selection_order"],
                    "evaluation_case_id": case_id,
                    "encounter_type": case["encounter_type"],
                    "target_length_bin": case["target_length_bin"],
                    "stratum": case["stratum"],
                    "clinical_scoreable": case["clinical_scoreable"],
                    "requested_rollouts": case["requested_rollouts"],
                    "usable_rollouts": case["usable_rollouts"],
                    **dict(raw),
                }
            )
    boundary_rows.sort(
        key=lambda row: (int(row["selection_order"]), int(row["rollout_id"]))
    )
    metric_rows.sort(
        key=lambda row: (int(row["selection_order"]), int(row["rollout_id"]))
    )
    coverage_rows.sort(
        key=lambda row: (
            int(row["selection_order"]),
            str(row["event_type"]),
            str(row["code"]),
            "" if row.get("value") is None else str(row["value"]),
        )
    )
    prevalence_rows.sort(
        key=lambda row: (
            int(row["selection_order"]),
            str(row["event_type"]),
            str(row["code"]),
            "" if row.get("value") is None else str(row["value"]),
        )
    )
    return boundary_rows, metric_rows, coverage_rows, prevalence_rows


def aggregate_cohort_results(
    *,
    cohort_manifest: Mapping[str, Any],
    cohort_records: Sequence[Mapping[str, Any]],
    encounter_results: Sequence[Mapping[str, Any]],
    missing_case_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Aggregate already-evaluated encounter results into cohort metrics."""

    by_case = {str(row["evaluation_case_id"]): row for row in cohort_records}
    case_rows = [
        _case_row(
            result,
            cohort_row=by_case[str(result["summary"]["evaluation_case_id"])],
        )
        for result in encounter_results
    ]
    case_rows.sort(key=lambda row: int(row["selection_order"]))

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in case_rows:
        grouped[("encounter_type", str(row["encounter_type"]))].append(row)
        grouped[("target_length_bin", str(row["target_length_bin"]))].append(row)
        grouped[("stratum", str(row["stratum"]))].append(row)

    stratum_rows: list[dict[str, Any]] = []
    for (group_type, group_value), values in sorted(grouped.items()):
        aggregate = _aggregate_rows(values)
        stratum_rows.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                **aggregate,
                "micro_precision": aggregate["micro"]["precision"],
                "micro_recall": aggregate["micro"]["recall"],
                "micro_f1": aggregate["micro"]["f1"],
            }
        )

    boundary_rows, rollout_metric_rows, coverage_rows, prevalence_rows = _enriched_rollout_rows(
        encounter_results, case_rows
    )
    stop_reasons: Counter[str] = Counter(
        str(row["evaluation_stop_reason"]) for row in boundary_rows
    )
    if not stop_reasons:
        for result in encounter_results:
            stop_reasons.update(
                {
                    str(reason): int(count)
                    for reason, count in result["summary"]["rollouts"]
                    .get("stop_reasons", {})
                    .items()
                }
            )
    failure_classes: Counter[str] = Counter()
    for reason, count in stop_reasons.items():
        failure_classes[failure_class(reason)] += count
    requested_rollouts = sum(
        int(row["requested_rollouts"]) for row in case_rows
    )
    failed_rollouts = requested_rollouts - stop_reasons.get(
        "matching_encounter_end", 0
    )
    stop_reason_summary = [
        {
            "stop_reason": reason,
            "failure_class": failure_class(reason),
            "rollouts": count,
            "fraction_of_all_rollouts": _safe_divide(count, requested_rollouts),
            "fraction_of_failed_rollouts": (
                None
                if reason == "matching_encounter_end"
                else _safe_divide(count, failed_rollouts)
            ),
        }
        for reason, count in sorted(stop_reasons.items())
    ]
    failure_class_summary = [
        {
            "failure_class": name,
            "rollouts": count,
            "fraction_of_all_rollouts": _safe_divide(count, requested_rollouts),
            "fraction_of_failed_rollouts": (
                None
                if name == "correct_typed_closure"
                else _safe_divide(count, failed_rollouts)
            ),
        }
        for name, count in sorted(failure_classes.items())
    ]

    overall = _aggregate_rows(case_rows)
    first_summary = encounter_results[0]["summary"] if encounter_results else {}
    summary = {
        "format_version": "0.3",
        "cohort_name": cohort_manifest["name"],
        "cohort_identity": cohort_manifest["cohort_identity"],
        "cohort_cases": int(cohort_manifest["case_count"]),
        "cohort_scoreable_cases": int(
            cohort_manifest.get(
                "scoreable_case_count",
                sum(bool(row["clinical_scoreable"]) for row in case_rows),
            )
        ),
        "evaluated_cases": len(case_rows),
        "missing_cases": len(missing_case_ids),
        "missing_case_ids": list(missing_case_ids),
        "run_name": first_summary.get("run_name"),
        "run_identity": first_summary.get("run_identity"),
        "artifact_name": first_summary.get("artifact_name"),
        "artifact_step": first_summary.get("artifact_step"),
        "boundary_policy": first_summary.get("boundary_policy"),
        "sampling": first_summary.get("sampling"),
        "conditional_metric_scope": "usable_rollouts_only",
        "end_to_end_metric_scope": (
            "all_clinically_scoreable_cases_and_requested_rollouts"
        ),
        "scored_event_types": first_summary.get("exact_event_metrics", {}).get(
            "scored_event_types", cohort_manifest.get("scored_event_types", [])
        ),
        "vocabulary_sha256": (cohort_manifest.get("vocabulary") or {}).get("sha256"),
        "overall": overall,
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "failure_classes": dict(sorted(failure_classes.items())),
    }
    return {
        "summary": summary,
        "case_metrics": case_rows,
        "stratum_metrics": stratum_rows,
        "stop_reason_summary": stop_reason_summary,
        "failure_class_summary": failure_class_summary,
        "rollout_boundaries": boundary_rows,
        "rollout_metrics": rollout_metric_rows,
        "observed_event_coverage": coverage_rows,
        "event_prevalence": prevalence_rows,
    }


def render_cohort_summary_markdown(result: Mapping[str, Any]) -> str:
    summary = result["summary"]
    overall = summary["overall"]
    micro = overall["micro"]

    def metric(value: Any) -> str:
        return "NA" if value is None else f"{float(value):.3f}"

    def probability(value: Any) -> str:
        return "NA" if value is None else f"{100 * float(value):.1f}%"

    lines = [
        f"# SEEK cohort evaluation: {summary['cohort_name']}",
        "",
        f"- Cohort identity: `{summary['cohort_identity']}`",
        f"- Model run: `{summary.get('run_name')}`",
        f"- Artifact: `{summary.get('artifact_name')}` (step {summary.get('artifact_step')})",
        f"- Cases evaluated: {summary['evaluated_cases']} / {summary['cohort_cases']}",
        f"- Clinically scoreable cases: {overall['scoreable_cases']} / {overall['cases']}",
        f"- Boundary policy: `{summary.get('boundary_policy')}`",
        "",
        "## Overall",
        "",
        f"- Usable rollouts: {overall['usable_rollouts']} / {overall['requested_rollouts']} ({probability(overall['usable_fraction'])})",
        f"- Scoreable usable rollouts: {overall['scoreable_usable_rollouts']} / {overall['scoreable_requested_rollouts']} ({probability(overall['scoreable_usable_fraction'])})",
        f"- Cases with zero usable rollouts: {overall['cases_with_zero_usable_rollouts']}",
        f"- Cases with defined clinical F1: {overall['cases_with_defined_f1']} / {overall['cases']}",
        f"- Valid parsed events: {overall['valid_events']} / {overall['events']} ({probability(overall['valid_event_fraction'])})",
        f"- Typed encounter-closure accuracy: {probability(overall['closure_accuracy'])}",
        f"- Conditional micro precision / recall / F1: {metric(micro['precision'])} / {metric(micro['recall'])} / {metric(micro['f1'])}",
        f"- End-to-end macro case F1: {metric(overall['end_to_end_macro_case_f1'])}",
        f"- Conditional macro case F1: {metric(overall['conditional_macro_case_f1'])}",
        f"- End-to-end rollout task score: {metric(overall['macro_task_score'])}",
        f"- Conditional mean case rollout F1: {metric(overall['mean_case_rollout_f1'])}",
        f"- Total generation time: {overall['total_elapsed_seconds']:.2f} seconds",
        "",
        "## Stratified metrics",
        "",
        "| Group | Value | Cases | Scoreable | Defined F1 | Zero usable | Usable | Closure accuracy | Valid | Micro F1 | E2E macro F1 | Task score |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["stratum_metrics"]:
        lines.append(
            f"| {row['group_type']} | `{row['group_value']}` | {row['cases']} | "
            f"{row['scoreable_cases']} | {row['cases_with_defined_f1']} | "
            f"{row['cases_with_zero_usable_rollouts']} | "
            f"{probability(row['usable_fraction'])} | "
            f"{probability(row['closure_accuracy'])} | "
            f"{probability(row['valid_event_fraction'])} | "
            f"{metric(row['micro_f1'])} | "
            f"{metric(row['end_to_end_macro_case_f1'])} | "
            f"{metric(row['macro_task_score'])} |"
        )
    lines.extend(
        [
            "",
            "## Stop reasons",
            "",
            "| Stop reason | Class | Rollouts | All rollouts | Failed rollouts |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in result["stop_reason_summary"]:
        lines.append(
            f"| `{row['stop_reason']}` | `{row['failure_class']}` | "
            f"{row['rollouts']} | {probability(row['fraction_of_all_rollouts'])} | "
            f"{probability(row['fraction_of_failed_rollouts'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_cohort_evaluation(
    *,
    result: Mapping[str, Any],
    output_root: Path,
) -> dict[str, str]:
    import polars as pl

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps(result["summary"], indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    markdown_path = output_root / "summary.md"
    markdown_path.write_text(render_cohort_summary_markdown(result), encoding="utf-8")
    files = {"summary": str(summary_path), "markdown": str(markdown_path)}
    for name in (
        "case_metrics",
        "stratum_metrics",
        "stop_reason_summary",
        "failure_class_summary",
        "rollout_boundaries",
        "rollout_metrics",
        "observed_event_coverage",
        "event_prevalence",
    ):
        path = output_root / f"{name}.parquet"
        rows = result[name]
        if rows:
            pl.DataFrame(rows).write_parquet(path, compression="zstd", statistics=True)
        else:
            pl.DataFrame().write_parquet(path, compression="zstd", statistics=True)
        files[name] = str(path)
    summary = result["summary"]
    contract = build_evaluation_contract(
        evaluation_type="encounter_completion",
        run_name=summary.get("run_name"), run_identity=summary.get("run_identity"),
        artifact_name=summary.get("artifact_name"), artifact_step=summary.get("artifact_step"),
        vocabulary_sha256=summary.get("vocabulary_sha256"),
        cohort_name=summary.get("cohort_name"), cohort_identity=summary.get("cohort_identity"),
        extra={"boundary_policy": summary.get("boundary_policy"), "scored_event_types": summary.get("scored_event_types"), "sampling": summary.get("sampling")},
    )
    files["evaluation_contract"] = str(write_evaluation_contract(contract, output_root))
    return files
