"""Cross-task compatibility audit and headline summary for SEEK evaluation artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.evaluation.contract import compatibility_issues, load_evaluation_contract


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summary_json(root: Path) -> dict[str, Any]:
    path = root / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation summary: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _headline(evaluation_type: str, root: Path, summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a compact task-specific headline without changing task semantics."""

    if evaluation_type == "token_loss":
        return {
            "overall_nll": summary.get("overall_mean_nll") or summary.get("overall_nll"),
            "overall_perplexity": summary.get("overall_perplexity"),
            "structural_nll": (summary.get("headline_groups") or {}).get("structural_scaffolding", {}).get("mean_nll")
            if isinstance(summary.get("headline_groups"), dict) else None,
            "clinical_nll": (summary.get("headline_groups") or {}).get("clinical_content", {}).get("mean_nll")
            if isinstance(summary.get("headline_groups"), dict) else None,
        }
    if evaluation_type == "encounter_completion":
        overall = summary.get("overall") or summary
        return {
            "usable_fraction": overall.get("usable_fraction"),
            "closure_accuracy": overall.get("closure_accuracy"),
            "micro_f1": (overall.get("micro") or {}).get("f1"),
            "end_to_end_macro_case_f1": overall.get("end_to_end_macro_case_f1"),
            "macro_task_score": overall.get("macro_task_score"),
        }
    if evaluation_type == "history_utilization":
        # Keep only primary clinical-content effects here. Detailed tables remain in
        # the task artifact and are not flattened into a universal metric.
        path = root / "paired_condition_deltas.parquet"
        values: dict[str, Any] = {}
        if path.exists():
            import polars as pl

            rows = pl.read_parquet(path).filter(
                (pl.col("group_type") == "composite")
                & (pl.col("group_value") == "clinical_content")
            ).to_dicts()
            for row in rows:
                values[str(row["ablated_condition"])] = row.get("nll_penalty")
        return {
            "true_vs_no_prior_penalty": values.get("no_prior_history"),
            "true_vs_wrong_history_penalty": values.get("wrong_patient_history"),
            "true_vs_recent_history_penalty": values.get("recent_history"),
            "context_contract": summary.get("context_contract"),
        }
    if evaluation_type == "forecast_calibration":
        path = root / "summary_rows.parquet"
        headline: dict[str, Any] = {
            "event_universe_identity": summary.get("event_universe_identity"),
            "event_universe_size": summary.get("event_universe_size"),
        }
        if path.exists():
            import polars as pl

            rows = pl.read_parquet(path).filter(
                (pl.col("group_type") == "overall")
                & (pl.col("group_value") == "clinical_events")
            ).to_dicts()
            for row in rows:
                mode = str(row["probability_mode"])
                headline[f"{mode}_brier"] = row.get("brier_score")
                headline[f"{mode}_brier_skill"] = row.get("brier_skill_score")
                headline[f"{mode}_ece"] = row.get("expected_calibration_error")
        return headline
    return {}


def summarize_evaluation_suite(
    inputs: Sequence[Path], *, labels: Sequence[str | None] | None = None
) -> dict[str, Any]:
    """Validate shared evaluation semantics and collect task-specific headlines.

    Different tasks may and often should use different frozen cohorts/samples. The
    compatibility audit therefore requires only the shared scientific contract:
    contract version, taxonomy version, model run, and vocabulary identity.
    """

    if not inputs:
        raise ValueError("At least one evaluation artifact is required")
    roots = [Path(value).resolve() for value in inputs]
    labels = list(labels or [None] * len(roots))
    if len(labels) != len(roots):
        raise ValueError("labels must align one-to-one with inputs")

    entries: list[dict[str, Any]] = []
    contracts: list[dict[str, Any]] = []
    for root, label in zip(roots, labels, strict=True):
        if root.is_file():
            root = root.parent
        contract = load_evaluation_contract(root)
        summary = _summary_json(root)
        evaluation_type = str(contract.get("evaluation_type") or "unknown")
        contracts.append(contract)
        entries.append(
            {
                "label": str(label or evaluation_type),
                "evaluation_type": evaluation_type,
                "source_path": str(root),
                "model": contract.get("model"),
                "data": contract.get("data"),
                "headline": _headline(evaluation_type, root, summary),
            }
        )

    baseline = contracts[0]
    incompatibilities: list[dict[str, Any]] = []
    for index, contract in enumerate(contracts[1:], start=1):
        issues = compatibility_issues(baseline, contract)
        if issues:
            incompatibilities.append(
                {
                    "left_label": entries[0]["label"],
                    "right_label": entries[index]["label"],
                    "issues": list(issues),
                }
            )
    if incompatibilities:
        text = "; ".join(
            f"{row['left_label']} vs {row['right_label']}: {', '.join(row['issues'])}"
            for row in incompatibilities
        )
        raise ValueError(f"Evaluation-suite compatibility check failed: {text}")

    evaluation_types = [str(entry["evaluation_type"]) for entry in entries]
    return {
        "status": "passed",
        "format_version": "0.1",
        "created_at_utc": _utc_now_iso(),
        "contract_version": baseline.get("contract_version"),
        "taxonomy_version": baseline.get("taxonomy_version"),
        "run_name": (baseline.get("model") or {}).get("run_name"),
        "run_identity": (baseline.get("model") or {}).get("run_identity"),
        "vocabulary_sha256": (baseline.get("data") or {}).get("vocabulary_sha256"),
        "evaluation_types": evaluation_types,
        "entries": entries,
        "compatibility": {
            "status": "passed",
            "note": (
                "Tasks share model/vocabulary/taxonomy semantics. Cohort and sample "
                "identities are task-specific and are intentionally not required to match."
            ),
        },
    }


def render_evaluation_suite_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# SEEK evaluation suite",
        "",
        f"- Run: `{result.get('run_name')}`",
        f"- Taxonomy: `{result.get('taxonomy_version')}`",
        f"- Contract: `{result.get('contract_version')}`",
        f"- Compatibility: `{(result.get('compatibility') or {}).get('status')}`",
        "",
        "Different evaluation tasks retain their scientifically appropriate sampling units. Shared model, vocabulary, and clinical-taxonomy semantics are validated before aggregation.",
        "",
        "## Included evaluations",
        "",
        "| Label | Type | Artifact | Cohort/sample |",
        "|---|---|---|---|",
    ]
    for entry in result.get("entries", []):
        model = entry.get("model") or {}
        data = entry.get("data") or {}
        sample = data.get("sample_name") or data.get("cohort_name") or "NA"
        lines.append(
            f"| `{entry['label']}` | `{entry['evaluation_type']}` | "
            f"`{model.get('artifact_name') or 'NA'}` | `{sample}` |"
        )
    lines.extend(["", "## Headline metrics", ""])
    for entry in result.get("entries", []):
        lines.append(f"### {entry['label']} ({entry['evaluation_type']})")
        lines.append("")
        headline = entry.get("headline") or {}
        if not headline:
            lines.append("No compact headline extractor is defined for this artifact type.")
        else:
            for key, value in headline.items():
                lines.append(f"- `{key}`: {value}")
        lines.append("")
    return "\n".join(lines)


def write_evaluation_suite_summary(*, result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "evaluation_suite_summary.json"
    md_path = root / "evaluation_suite_summary.md"
    json_path.write_text(json.dumps(dict(result), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    md_path.write_text(render_evaluation_suite_markdown(result), encoding="utf-8")
    return {"summary_json": json_path, "summary_markdown": md_path}
