"""Paired checkpoint comparison for SEEK encounter-completion evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

EventKey = tuple[str, str, str | None]

DEFAULT_COMPARISON_METRICS = (
    "usable_fraction",
    "valid_event_fraction",
    "usable_valid_event_fraction",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "mean_rollout_f1",
    "task_bounded_median_tokens",
    "usable_median_tokens",
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def resolve_evaluation_root(path: Path) -> Path:
    """Resolve an encounter-completion evaluation directory.

    Accept either the directory containing ``summary.json`` directly or its
    parent case directory containing an ``encounter_completion`` subdirectory.
    """

    path = Path(path).resolve()
    if (path / "summary.json").exists():
        return path
    nested = path / "encounter_completion"
    if (nested / "summary.json").exists():
        return nested
    raise FileNotFoundError(
        "Expected summary.json in the supplied directory or its "
        f"encounter_completion subdirectory: {path}"
    )


def _read_optional_parquet(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    import polars as pl

    return [dict(row) for row in pl.read_parquet(path).iter_rows(named=True)]


def load_encounter_evaluation(path: Path, *, label: str | None = None) -> dict[str, Any]:
    """Load one persisted encounter-completion evaluation."""

    root = resolve_evaluation_root(path)
    summary = _read_json(root / "summary.json")
    derived_label = label or str(summary.get("artifact_name") or root.parent.name)
    return {
        "root": str(root),
        "label": derived_label,
        "summary": summary,
        "rollout_boundaries": _read_optional_parquet(root / "rollout_boundaries.parquet"),
        "rollout_metrics": _read_optional_parquet(root / "rollout_metrics.parquet"),
        "observed_event_coverage": _read_optional_parquet(
            root / "observed_event_coverage.parquet"
        ),
        "event_prevalence": _read_optional_parquet(root / "event_prevalence.parquet"),
    }


def _event_key(row: Mapping[str, Any]) -> EventKey:
    value = row.get("value")
    return (
        str(row["event_type"]),
        str(row["code"]),
        None if value is None else str(value),
    )


def _case_signature(summary: Mapping[str, Any]) -> tuple[Any, ...]:
    case = summary["case"]
    return (
        summary.get("evaluation_case_id"),
        case.get("subject_id"),
        case.get("split"),
        case.get("encounter_index"),
        case.get("encounter_id"),
        case.get("encounter_type"),
        case.get("logical_prompt_tokens"),
        case.get("observed_target_tokens"),
    )


def _validate_bundles(bundles: Sequence[Mapping[str, Any]]) -> None:
    if len(bundles) < 2:
        raise ValueError("At least two encounter evaluations are required")
    labels = [str(bundle["label"]) for bundle in bundles]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Comparison labels must be unique: {labels}")

    baseline = bundles[0]["summary"]
    baseline_signature = _case_signature(baseline)
    baseline_policy = baseline.get("boundary_policy")
    baseline_types = tuple(
        baseline.get("exact_event_metrics", {}).get("scored_event_types", [])
    )
    for bundle in bundles[1:]:
        summary = bundle["summary"]
        if _case_signature(summary) != baseline_signature:
            raise ValueError(
                "Encounter evaluations do not describe the same frozen case: "
                f"{bundles[0]['label']} vs {bundle['label']}"
            )
        if summary.get("boundary_policy") != baseline_policy:
            raise ValueError(
                "Boundary policies differ across evaluations: "
                f"{baseline_policy!r} vs {summary.get('boundary_policy')!r}"
            )
        scored_types = tuple(
            summary.get("exact_event_metrics", {}).get("scored_event_types", [])
        )
        if scored_types != baseline_types:
            raise ValueError(
                "Scored event types differ across evaluations: "
                f"{baseline_types!r} vs {scored_types!r}"
            )


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def _checkpoint_row(bundle: Mapping[str, Any], *, order: int) -> dict[str, Any]:
    summary = bundle["summary"]
    rollouts = summary["rollouts"]
    validity = summary["structural_validity"]
    metrics = summary["exact_event_metrics"]
    micro = metrics["micro"]
    return {
        "comparison_order": order,
        "label": str(bundle["label"]),
        "input_root": str(bundle["root"]),
        "run_name": summary.get("run_name"),
        "artifact_name": summary.get("artifact_name"),
        "artifact_step": summary.get("artifact_step"),
        "requested_rollouts": int(rollouts["requested"]),
        "usable_rollouts": int(rollouts["usable"]),
        "usable_fraction": _float(rollouts.get("usable_fraction")),
        "task_bounded_median_tokens": _float(
            rollouts["evaluated_token_count"].get("median")
        ),
        "usable_median_tokens": _float(
            rollouts["usable_token_count"].get("median")
        ),
        "tokens_discarded_after_boundary": int(
            rollouts.get("tokens_discarded_after_boundary", 0)
        ),
        "total_elapsed_seconds": _float(rollouts.get("total_elapsed_seconds")),
        "valid_event_fraction": _float(validity.get("valid_event_fraction")),
        "usable_valid_event_fraction": _float(
            validity.get("usable_valid_event_fraction")
        ),
        "rollouts_with_errors": int(validity.get("rollouts_with_errors", 0)),
        "micro_precision": _float(micro.get("precision")),
        "micro_recall": _float(micro.get("recall")),
        "micro_f1": _float(micro.get("f1")),
        "mean_rollout_precision": _float(metrics.get("mean_rollout_precision")),
        "mean_rollout_recall": _float(metrics.get("mean_rollout_recall")),
        "mean_rollout_f1": _float(metrics.get("mean_rollout_f1")),
        "exact_set_matches": int(metrics.get("exact_set_matches", 0)),
    }


def _metric_change_rows(
    checkpoint_rows: Sequence[Mapping[str, Any]],
    *,
    metrics: Iterable[str] = DEFAULT_COMPARISON_METRICS,
) -> list[dict[str, Any]]:
    baseline = checkpoint_rows[0]
    rows: list[dict[str, Any]] = []
    for current in checkpoint_rows[1:]:
        for metric in metrics:
            baseline_value = _float(baseline.get(metric))
            current_value = _float(current.get(metric))
            if baseline_value is None or current_value is None:
                absolute_change = None
                relative_change = None
            else:
                absolute_change = current_value - baseline_value
                relative_change = (
                    absolute_change / abs(baseline_value)
                    if baseline_value != 0
                    else None
                )
            rows.append(
                {
                    "baseline_label": baseline["label"],
                    "comparison_label": current["label"],
                    "metric": metric,
                    "baseline_value": baseline_value,
                    "comparison_value": current_value,
                    "absolute_change": absolute_change,
                    "relative_change": relative_change,
                }
            )
    return rows


def _by_seed(rows: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        seed = int(row["seed"])
        if seed in result:
            raise ValueError(f"Duplicate seed in rollout boundaries: {seed}")
        result[seed] = dict(row)
    return result


def _metric_by_rollout(rows: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["rollout_id"]): dict(row) for row in rows}


def _usability_transition(baseline: bool, current: bool) -> str:
    if baseline and current:
        return "usable_to_usable"
    if baseline and not current:
        return "usable_to_failed"
    if not baseline and current:
        return "failed_to_usable"
    return "failed_to_failed"


def _paired_rollout_rows(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
) -> list[dict[str, Any]]:
    baseline_boundaries = _by_seed(baseline["rollout_boundaries"])
    current_boundaries = _by_seed(current["rollout_boundaries"])
    baseline_metrics = _metric_by_rollout(baseline["rollout_metrics"])
    current_metrics = _metric_by_rollout(current["rollout_metrics"])
    shared_seeds = sorted(set(baseline_boundaries) & set(current_boundaries))
    rows: list[dict[str, Any]] = []
    for seed in shared_seeds:
        before = baseline_boundaries[seed]
        after = current_boundaries[seed]
        before_rollout_id = int(before["rollout_id"])
        after_rollout_id = int(after["rollout_id"])
        before_metric = baseline_metrics.get(before_rollout_id, {})
        after_metric = current_metrics.get(after_rollout_id, {})
        before_usable = bool(before["evaluation_usable"])
        after_usable = bool(after["evaluation_usable"])
        before_f1 = _float(before_metric.get("f1"))
        after_f1 = _float(after_metric.get("f1"))
        rows.append(
            {
                "baseline_label": baseline["label"],
                "comparison_label": current["label"],
                "seed": seed,
                "baseline_rollout_id": before_rollout_id,
                "comparison_rollout_id": after_rollout_id,
                "baseline_usable": before_usable,
                "comparison_usable": after_usable,
                "usability_transition": _usability_transition(
                    before_usable, after_usable
                ),
                "baseline_stop_reason": before["evaluation_stop_reason"],
                "comparison_stop_reason": after["evaluation_stop_reason"],
                "baseline_evaluated_tokens": int(before["evaluated_token_count"]),
                "comparison_evaluated_tokens": int(after["evaluated_token_count"]),
                "evaluated_token_change": int(after["evaluated_token_count"])
                - int(before["evaluated_token_count"]),
                "baseline_precision": _float(before_metric.get("precision")),
                "comparison_precision": _float(after_metric.get("precision")),
                "baseline_recall": _float(before_metric.get("recall")),
                "comparison_recall": _float(after_metric.get("recall")),
                "baseline_f1": before_f1,
                "comparison_f1": after_f1,
                "f1_change": (
                    None
                    if before_f1 is None or after_f1 is None
                    else after_f1 - before_f1
                ),
            }
        )
    return rows


def _stop_transition_rows(paired_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, str], int] = {}
    for row in paired_rows:
        key = (
            str(row["comparison_label"]),
            str(row["baseline_stop_reason"]),
            str(row["comparison_stop_reason"]),
        )
        counts[key] = counts.get(key, 0) + 1
    return [
        {
            "comparison_label": comparison_label,
            "baseline_stop_reason": baseline_reason,
            "comparison_stop_reason": comparison_reason,
            "paired_rollouts": count,
        }
        for (comparison_label, baseline_reason, comparison_reason), count in sorted(
            counts.items(), key=lambda item: (item[0][0], -item[1], item[0][1], item[0][2])
        )
    ]


def _coverage_map(rows: Sequence[Mapping[str, Any]]) -> dict[EventKey, dict[str, Any]]:
    return {_event_key(row): dict(row) for row in rows}


def _event_comparison_rows(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    table_name: str,
) -> list[dict[str, Any]]:
    baseline_map = _coverage_map(baseline[table_name])
    current_map = _coverage_map(current[table_name])
    rows: list[dict[str, Any]] = []
    for key in sorted(
        set(baseline_map) | set(current_map),
        key=lambda item: (item[0], item[1], "" if item[2] is None else item[2]),
    ):
        before = baseline_map.get(key, {})
        after = current_map.get(key, {})
        before_probability = _float(before.get("rollout_probability")) or 0.0
        after_probability = _float(after.get("rollout_probability")) or 0.0
        delta = after_probability - before_probability
        if before_probability == 0.0 and after_probability > 0.0:
            direction = "new"
        elif before_probability > 0.0 and after_probability == 0.0:
            direction = "lost"
        elif delta > 0:
            direction = "increased"
        elif delta < 0:
            direction = "decreased"
        else:
            direction = "unchanged"
        event_type, code, value = key
        rows.append(
            {
                "baseline_label": baseline["label"],
                "comparison_label": current["label"],
                "event_type": event_type,
                "code": code,
                "value": value,
                "observed": bool(before.get("observed") or after.get("observed")),
                "baseline_rollouts": int(before.get("rollouts", 0)),
                "comparison_rollouts": int(after.get("rollouts", 0)),
                "baseline_probability": before_probability,
                "comparison_probability": after_probability,
                "probability_change": delta,
                "absolute_probability_change": abs(delta),
                "direction": direction,
            }
        )
    rows.sort(
        key=lambda row: (
            -float(row["absolute_probability_change"]),
            str(row["event_type"]),
            str(row["code"]),
        )
    )
    return rows


def compare_encounter_evaluations(
    bundles: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare two or more frozen-case encounter evaluations.

    The first bundle is the baseline. Rollouts are paired by seed, which remains
    stable even when rollout IDs differ or failed rollouts are absent from the
    clinical metric table.
    """

    _validate_bundles(bundles)
    checkpoint_rows = [
        _checkpoint_row(bundle, order=index) for index, bundle in enumerate(bundles)
    ]
    baseline = bundles[0]
    paired_rows: list[dict[str, Any]] = []
    observed_coverage_rows: list[dict[str, Any]] = []
    generated_event_rows: list[dict[str, Any]] = []
    for current in bundles[1:]:
        paired_rows.extend(_paired_rollout_rows(baseline, current))
        observed_coverage_rows.extend(
            _event_comparison_rows(
                baseline,
                current,
                table_name="observed_event_coverage",
            )
        )
        generated_event_rows.extend(
            _event_comparison_rows(
                baseline,
                current,
                table_name="event_prevalence",
            )
        )

    baseline_summary = baseline["summary"]
    case = dict(baseline_summary["case"])
    summary = {
        "format_version": "0.1",
        "evaluation_case_id": baseline_summary["evaluation_case_id"],
        "boundary_policy": baseline_summary.get("boundary_policy"),
        "scored_event_types": baseline_summary.get("exact_event_metrics", {}).get(
            "scored_event_types", []
        ),
        "baseline_label": baseline["label"],
        "checkpoint_count": len(bundles),
        "comparison_labels": [bundle["label"] for bundle in bundles[1:]],
        "case": case,
        "inputs": [
            {
                "label": bundle["label"],
                "root": bundle["root"],
                "run_name": bundle["summary"].get("run_name"),
                "artifact_name": bundle["summary"].get("artifact_name"),
                "artifact_step": bundle["summary"].get("artifact_step"),
            }
            for bundle in bundles
        ],
        "paired_seed_counts": {
            label: sum(row["comparison_label"] == label for row in paired_rows)
            for label in [bundle["label"] for bundle in bundles[1:]]
        },
    }
    return {
        "summary": summary,
        "checkpoint_summary": checkpoint_rows,
        "metric_changes": _metric_change_rows(checkpoint_rows),
        "paired_rollouts": paired_rows,
        "stop_reason_transitions": _stop_transition_rows(paired_rows),
        "observed_event_coverage_changes": observed_coverage_rows,
        "generated_event_changes": generated_event_rows,
    }


def _format_metric(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def _format_probability(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * float(value):.1f}%"


def render_checkpoint_comparison_markdown(result: Mapping[str, Any]) -> str:
    """Render one paired checkpoint-comparison report."""

    summary = result["summary"]
    case = summary["case"]
    checkpoints = result["checkpoint_summary"]
    lines = [
        f"# Encounter checkpoint comparison: {summary['evaluation_case_id']}",
        "",
        "## Case",
        "",
        f"- Subject: `{case.get('subject_id')}`",
        f"- Encounter: index {case.get('encounter_index')}, ID `{case.get('encounter_id')}`",
        f"- Type: `{case.get('encounter_type')}`",
        f"- Prompt tokens: {case.get('logical_prompt_tokens')}",
        f"- Hidden target tokens: {case.get('observed_target_tokens')}",
        f"- Boundary policy: `{summary.get('boundary_policy')}`",
        f"- Baseline: `{summary['baseline_label']}`",
        "",
        "## Checkpoints",
        "",
        "| Label | Step | Usable | Valid events | Micro P | Micro R | Micro F1 | Mean F1 | Usable median tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in checkpoints:
        lines.append(
            f"| `{row['label']}` | {row['artifact_step']} | "
            f"{row['usable_rollouts']}/{row['requested_rollouts']} "
            f"({_format_probability(row['usable_fraction'])}) | "
            f"{_format_probability(row['valid_event_fraction'])} | "
            f"{_format_metric(row['micro_precision'])} | "
            f"{_format_metric(row['micro_recall'])} | "
            f"{_format_metric(row['micro_f1'])} | "
            f"{_format_metric(row['mean_rollout_f1'])} | "
            f"{_format_metric(row['usable_median_tokens'], 1)} |"
        )

    lines.extend(
        [
            "",
            "## Paired stop-reason transitions",
            "",
            "| Comparison | Baseline stop | Comparison stop | Paired rollouts |",
            "|---|---|---|---:|",
        ]
    )
    for row in result["stop_reason_transitions"]:
        lines.append(
            f"| `{row['comparison_label']}` | `{row['baseline_stop_reason']}` | "
            f"`{row['comparison_stop_reason']}` | {row['paired_rollouts']} |"
        )

    lines.extend(
        [
            "",
            "## Observed-event coverage changes",
            "",
            "| Comparison | Event | Baseline | Comparison | Change |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in result["observed_event_coverage_changes"]:
        lines.append(
            f"| `{row['comparison_label']}` | {row['event_type']} `{row['code']}` | "
            f"{_format_probability(row['baseline_probability'])} | "
            f"{_format_probability(row['comparison_probability'])} | "
            f"{_format_probability(row['probability_change'])} |"
        )

    lines.extend(
        [
            "",
            "## Largest generated-event probability changes",
            "",
            "| Comparison | Event | Baseline | Comparison | Change | Direction | Observed |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    for row in result["generated_event_changes"][:30]:
        lines.append(
            f"| `{row['comparison_label']}` | {row['event_type']} `{row['code']}` | "
            f"{_format_probability(row['baseline_probability'])} | "
            f"{_format_probability(row['comparison_probability'])} | "
            f"{_format_probability(row['probability_change'])} | "
            f"{row['direction']} | {'yes' if row['observed'] else 'no'} |"
        )

    lines.extend(
        [
            "",
            "## Paired rollout changes",
            "",
            "| Comparison | Seed | Usability | Stop transition | Baseline F1 | Comparison F1 | F1 change |",
            "|---|---:|---|---|---:|---:|---:|",
        ]
    )
    paired = sorted(
        result["paired_rollouts"],
        key=lambda row: (
            str(row["comparison_label"]),
            row["f1_change"] is None,
            -abs(float(row["f1_change"] or 0.0)),
            int(row["seed"]),
        ),
    )
    for row in paired[:40]:
        lines.append(
            f"| `{row['comparison_label']}` | {row['seed']} | "
            f"{row['usability_transition']} | "
            f"`{row['baseline_stop_reason']}` → `{row['comparison_stop_reason']}` | "
            f"{_format_metric(row['baseline_f1'])} | "
            f"{_format_metric(row['comparison_f1'])} | "
            f"{_format_metric(row['f1_change'])} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_checkpoint_comparison(
    *,
    result: Mapping[str, Any],
    output_root: Path,
) -> dict[str, str]:
    """Write JSON, Markdown, and Parquet checkpoint-comparison artifacts."""

    import polars as pl

    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result["summary"], handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    markdown_path = output_root / "summary.md"
    markdown_path.write_text(
        render_checkpoint_comparison_markdown(result), encoding="utf-8"
    )
    files = {"summary": str(summary_path), "markdown": str(markdown_path)}
    for name in (
        "checkpoint_summary",
        "metric_changes",
        "paired_rollouts",
        "stop_reason_transitions",
        "observed_event_coverage_changes",
        "generated_event_changes",
    ):
        rows = result[name]
        if not rows:
            continue
        path = output_root / f"{name}.parquet"
        pl.DataFrame(rows).write_parquet(path, compression="zstd", statistics=True)
        files[name] = str(path)
    return files
