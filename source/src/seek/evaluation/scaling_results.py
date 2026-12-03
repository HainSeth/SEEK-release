"""Incremental result-cube collection for the SEEK scaling experiment.

This module is intentionally read-only with respect to model/evaluation artifacts.
It discovers published scaling milestones, consumes already-persisted evaluation
summaries, and writes a tidy long-form table suitable for plotting and manuscript
analysis while evaluation jobs are still in progress.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

CORE_BENCHMARK = "seek-foundation-v1.0.2"
FUTURE_BENCHMARK = "seek-foundation-v1.1.0"
RESULT_FORMAT_VERSION = "seek-scaling-result-cube-v1"


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    import polars as pl

    return [dict(row) for row in pl.read_parquet(path).iter_rows(named=True)]


def _first(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _model_profile_from_run(run_name: str) -> str | None:
    for profile in ("seek-t", "seek-s", "seek-m", "seek-l"):
        if str(run_name).startswith(profile + "-"):
            return profile
    return None


def _run_metadata(run_root: Path) -> dict[str, Any]:
    manifest_path = run_root / "run_manifest.json"
    manifest = _json(manifest_path) if manifest_path.exists() else {}
    return {
        "run_name": run_root.name,
        "run_identity": manifest.get("run_identity"),
        "model_profile": manifest.get("model_name") or _model_profile_from_run(run_root.name),
        "model_label": manifest.get("model_display_name")
        or (_model_profile_from_run(run_root.name) or run_root.name).upper(),
        "parameter_count": manifest.get("parameter_count"),
        "runtime_profile": manifest.get("runtime_profile"),
    }


def discover_scaling_runs(
    *, project_root: Path, run_names: Sequence[str] | None = None
) -> list[Path]:
    model_root = Path(project_root).resolve() / "models/foundation"
    if run_names:
        roots = [model_root / str(name) for name in run_names]
    else:
        roots = (
            sorted(
                path
                for path in model_root.iterdir()
                if path.is_dir() and (path / "scaling_plan.json").exists()
            )
            if model_root.exists()
            else []
        )
    return [path.resolve() for path in roots if (path / "scaling_plan.json").exists()]


def _milestones(run_root: Path) -> list[dict[str, Any]]:
    root = run_root / "milestones"
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for marker in sorted(root.glob("*/scaling_checkpoint.json")):
        row = _json(marker)
        row["_marker"] = str(marker.resolve())
        rows.append(row)
    rows.sort(key=lambda row: int(row.get("target_index") or 0))
    return rows


def _base_row(
    *, run_meta: Mapping[str, Any], milestone: Mapping[str, Any], source_path: Path
) -> dict[str, Any]:
    step = int(milestone.get("optimizer_step") or milestone.get("target_step") or 0)
    return {
        "format_version": RESULT_FORMAT_VERSION,
        "model_label": run_meta.get("model_label"),
        "model_profile": run_meta.get("model_profile"),
        "run_name": run_meta.get("run_name"),
        "run_identity": milestone.get("run_identity") or run_meta.get("run_identity"),
        "parameter_count": run_meta.get("parameter_count"),
        "runtime_profile": run_meta.get("runtime_profile"),
        "artifact_name": milestone.get("artifact"),
        "artifact_step": step,
        "milestone_index": int(milestone.get("target_index") or 0),
        "milestone_count": int(milestone.get("target_count") or 0),
        "target_fraction": milestone.get("target_fraction"),
        "tokens_seen": milestone.get("tokens_seen"),
        "planned_total_tokens": milestone.get("planned_total_tokens"),
        "exposure_fraction": milestone.get("exposure_fraction_actual")
        or milestone.get("target_fraction"),
        "evaluation_tier": milestone.get("evaluation_tier"),
        "benchmark": None,
        "evaluation_type": None,
        "task": None,
        "panel": None,
        "outcome_name": None,
        "horizon_days": None,
        "probability_mode": None,
        "group_type": None,
        "group_value": None,
        "metric": None,
        "estimate": None,
        "ci_lower": None,
        "ci_upper": None,
        "source_path": str(Path(source_path).resolve()),
    }


def _emit(
    base: Mapping[str, Any],
    *,
    metric: str,
    estimate: Any,
    ci_lower: Any = None,
    ci_upper: Any = None,
    **dimensions: Any,
) -> dict[str, Any] | None:
    if estimate is None:
        return None
    row = dict(base)
    row.update(dimensions)
    row.update(
        {
            "metric": str(metric),
            "estimate": estimate,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        }
    )
    return row


def _token_loss_rows(root: Path, base: Mapping[str, Any]) -> list[dict[str, Any]]:
    summary_path = root / "summary.json"
    if not summary_path.exists():
        return []
    summary = _json(summary_path)
    overall = summary.get("overall") or {}
    nll = _first(
        summary.get("overall_mean_nll"),
        summary.get("overall_nll"),
        overall.get("mean_nll"),
        overall.get("nll"),
    )
    rows: list[dict[str, Any]] = []
    row = _emit(base, task="overall", metric="overall_nll", estimate=nll)
    if row:
        rows.append(row)
    for role in _read_parquet(root / "role_metrics.parquet"):
        role_name = role.get("evaluation_role") or role.get("role")
        for metric, value in (
            ("mean_nll", role.get("mean_nll")),
            ("target_fraction", role.get("target_fraction")),
            ("overall_nll_contribution", role.get("overall_nll_contribution")),
        ):
            row = _emit(
                base,
                task="token_role",
                group_type="evaluation_role",
                group_value=role_name,
                metric=metric,
                estimate=value,
            )
            if row:
                rows.append(row)
    return rows


def _history_rows(root: Path, base: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for effect in _read_parquet(root / "effect_summary.parquet"):
        effect_name = effect.get("effect_name")
        for metric in ("effect", "macro_effect", "fraction_cases_positive"):
            row = _emit(
                base,
                task="history_utilization",
                group_type="effect",
                group_value=effect_name,
                metric=metric,
                estimate=effect.get(metric),
                ci_lower=effect.get(f"{metric}_ci_lower"),
                ci_upper=effect.get(f"{metric}_ci_upper"),
            )
            if row:
                rows.append(row)
    return rows


def _encounter_rows(root: Path, base: Mapping[str, Any]) -> list[dict[str, Any]]:
    summary_path = root / "summary.json"
    if not summary_path.exists():
        return []
    summary = _json(summary_path)
    overall = summary.get("overall") or summary
    rows: list[dict[str, Any]] = []
    for metric in (
        "end_to_end_macro_case_f1",
        "conditional_macro_case_f1",
        "macro_task_score",
        "usable_fraction",
        "typed_closure_accuracy",
        "micro_f1",
    ):
        value = overall.get(metric)
        if value is None and isinstance(overall.get("exact_event_metrics"), dict):
            micro = (overall.get("exact_event_metrics") or {}).get("micro") or {}
            if metric == "micro_f1":
                value = micro.get("f1")
        row = _emit(base, task="encounter_completion", metric=metric, estimate=value)
        if row:
            rows.append(row)
    return rows


def _forecast_rows(root: Path, base: Mapping[str, Any]) -> list[dict[str, Any]]:
    summary_rows = _read_parquet(root / "summary_rows.parquet")
    if not summary_rows and (root / "summary.json").exists():
        summary_rows = list(_json(root / "summary.json").get("summary_rows") or [])
    rows: list[dict[str, Any]] = []
    for value in summary_rows:
        dims = {
            "task": "forecast",
            "panel": value.get("panel"),
            "outcome_name": value.get("outcome_name"),
            "horizon_days": value.get("horizon_days"),
            "probability_mode": value.get("probability_mode"),
            "group_type": value.get("group_type"),
            "group_value": value.get("group_value"),
        }
        for metric in (
            "brier_score",
            "brier_skill_score",
            "expected_calibration_error",
            "auroc",
            "auprc",
            "coverage_fraction",
        ):
            row = _emit(
                base,
                metric=metric,
                estimate=value.get(metric),
                ci_lower=value.get("brier_ci_lower")
                if metric == "brier_score"
                else value.get(f"{metric}_ci_lower"),
                ci_upper=value.get("brier_ci_upper")
                if metric == "brier_score"
                else value.get(f"{metric}_ci_upper"),
                **dims,
            )
            if row:
                rows.append(row)
    return rows


def _contract_rows(
    contract_path: Path, milestone_base: Mapping[str, Any]
) -> list[dict[str, Any]]:
    root = contract_path.parent
    contract = _json(contract_path)
    evaluation_type = str(contract.get("evaluation_type") or "unknown")
    base = dict(milestone_base)
    base.update(
        {
            "benchmark": CORE_BENCHMARK,
            "evaluation_type": evaluation_type,
            "source_path": str(root.resolve()),
        }
    )
    if evaluation_type == "token_loss":
        return _token_loss_rows(root, base)
    if evaluation_type == "history_utilization":
        return _history_rows(root, base)
    if evaluation_type == "encounter_completion":
        return _encounter_rows(root, base)
    if evaluation_type == "forecast_calibration" or evaluation_type.startswith("future_"):
        return _forecast_rows(root, base)
    return []


def _v11_rows(root: Path, milestone_base: Mapping[str, Any]) -> list[dict[str, Any]]:
    metrics_path = root / "metrics.parquet"
    if not metrics_path.exists():
        return []
    base = dict(milestone_base)
    base.update(
        {
            "benchmark": FUTURE_BENCHMARK,
            "evaluation_type": "shared_future_forecast",
            "task": "future_v1_1",
            "source_path": str(root.resolve()),
        }
    )
    rows: list[dict[str, Any]] = []
    for value in _read_parquet(metrics_path):
        dims = {
            "panel": value.get("panel"),
            "outcome_name": value.get("outcome_name"),
            "horizon_days": value.get("horizon_days"),
            "probability_mode": value.get("probability_mode"),
        }
        for metric in (
            "prevalence",
            "brier_score",
            "prevalence_baseline_brier",
            "brier_skill_score",
            "expected_calibration_error",
            "auroc",
            "auprc",
            "coverage_fraction",
            "mean_usable_rollouts",
        ):
            row = _emit(
                base,
                metric=metric,
                estimate=value.get(metric),
                ci_lower=value.get("brier_ci_lower")
                if metric == "brier_score"
                else value.get(f"{metric}_ci_lower"),
                ci_upper=value.get("brier_ci_upper")
                if metric == "brier_score"
                else value.get(f"{metric}_ci_upper"),
                **dims,
            )
            if row:
                rows.append(row)
    return rows


def _telemetry_rows(
    state_path: Path, milestone_base: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if not state_path.exists():
        return []
    state = _json(state_path)
    rows: list[dict[str, Any]] = []
    for stage, value in (state.get("stages") or {}).items():
        telemetry = value.get("telemetry") or {}
        energy = telemetry.get("energy") or {}
        base = dict(milestone_base)
        base.update(
            {
                "benchmark": "runtime",
                "evaluation_type": "evaluation_telemetry",
                "task": "evaluation_stage",
                "group_type": "stage",
                "group_value": str(stage),
                "source_path": str(state_path.resolve()),
            }
        )
        row = _emit(base, metric="wall_seconds", estimate=telemetry.get("wall_seconds"))
        if row:
            rows.append(row)
        for device in ("gpu", "cpu"):
            joules = ((energy.get(device) or {}).get("energy_joules"))
            row = _emit(
                base,
                metric=f"{device}_energy_kwh",
                estimate=None if joules is None else float(joules) / 3_600_000.0,
            )
            if row:
                rows.append(row)
    return rows


def collect_scaling_results(
    *, project_root: Path, run_names: Sequence[str] | None = None
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    rows: list[dict[str, Any]] = []
    milestones_summary: list[dict[str, Any]] = []
    runs = discover_scaling_runs(project_root=project_root, run_names=run_names)
    for run_root in runs:
        run_meta = _run_metadata(run_root)
        for milestone in _milestones(run_root):
            step = int(milestone.get("optimizer_step") or milestone.get("target_step") or 0)
            label = f"step_{step:08d}"
            base = _base_row(
                run_meta=run_meta,
                milestone=milestone,
                source_path=Path(milestone["_marker"]),
            )
            state_path = (
                project_root
                / "reports/scaling"
                / run_root.name
                / label
                / "evaluation_job_state.json"
            )
            state = _json(state_path) if state_path.exists() else {}
            milestones_summary.append(
                {
                    **{
                        key: base.get(key)
                        for key in (
                            "model_label",
                            "model_profile",
                            "run_name",
                            "parameter_count",
                            "artifact_name",
                            "artifact_step",
                            "milestone_index",
                            "milestone_count",
                            "target_fraction",
                            "tokens_seen",
                            "exposure_fraction",
                            "evaluation_tier",
                        )
                    },
                    "evaluation_status": state.get("status") or "NOT_STARTED",
                    "completed_stages": list(state.get("completed_stages") or []),
                }
            )

            core_root = (
                project_root
                / "reports/evaluation"
                / CORE_BENCHMARK
                / "runs"
                / run_root.name
                / label
            )
            if core_root.exists():
                for contract_path in sorted(core_root.rglob("evaluation_contract.json")):
                    rows.extend(_contract_rows(contract_path, base))

            v11_root = (
                project_root
                / "reports/evaluation"
                / FUTURE_BENCHMARK
                / run_root.name
                / label
                / "vllm_shared_panel_lane"
                / "scoring"
            )
            rows.extend(_v11_rows(v11_root, base))
            rows.extend(_telemetry_rows(state_path, base))

    counts = Counter(str(row.get("evaluation_type")) for row in rows)
    return {
        "format_version": RESULT_FORMAT_VERSION,
        "project_root": str(project_root),
        "run_count": len(runs),
        "milestone_count": len(milestones_summary),
        "result_rows": len(rows),
        "rows_by_evaluation_type": dict(sorted(counts.items())),
        "milestones": milestones_summary,
        "rows": rows,
    }


def write_scaling_results(
    result: Mapping[str, Any], output_root: Path
) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    outputs = {
        "results_parquet": root / "results.parquet",
        "results_csv": root / "results.csv",
        "milestones_parquet": root / "milestones.parquet",
        "manifest_json": root / "result_manifest.json",
        "summary_md": root / "summary.md",
    }
    rows = list(result.get("rows") or [])
    milestones = list(result.get("milestones") or [])
    if rows:
        frame = pl.DataFrame(rows, infer_schema_length=None)
        frame.write_parquet(
            outputs["results_parquet"], compression="zstd", statistics=True
        )
        frame.write_csv(outputs["results_csv"])
    else:
        outputs["results_parquet"].unlink(missing_ok=True)
        outputs["results_csv"].unlink(missing_ok=True)
    if milestones:
        pl.DataFrame(milestones, infer_schema_length=None).write_parquet(
            outputs["milestones_parquet"], compression="zstd", statistics=True
        )
    else:
        outputs["milestones_parquet"].unlink(missing_ok=True)

    manifest = {
        key: value for key, value in result.items() if key not in {"rows", "milestones"}
    }
    manifest["outputs"] = {key: str(path) for key, path in outputs.items()}
    outputs["manifest_json"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# SEEK scaling results",
        "",
        f"Runs discovered: **{int(result.get('run_count') or 0)}**  ",
        f"Milestones discovered: **{int(result.get('milestone_count') or 0)}**  ",
        f"Metric rows available: **{int(result.get('result_rows') or 0)}**",
        "",
        "## Evaluation progress",
        "",
        "| Model | Milestone | Exposure | Tier | Status |",
        "|---|---:|---:|---|---|",
    ]
    for row in sorted(
        milestones,
        key=lambda value: (
            str(value.get("model_label")), int(value.get("milestone_index") or 0)
        ),
    ):
        exposure = row.get("exposure_fraction")
        exposure_text = "NA" if exposure is None else f"{100.0 * float(exposure):.1f}%"
        lines.append(
            f"| {row.get('model_label')} | {row.get('milestone_index')}/{row.get('milestone_count')} "
            f"| {exposure_text} | {str(row.get('evaluation_tier') or '').upper()} "
            f"| {row.get('evaluation_status')} |"
        )
    lines.extend(["", "## Rows by evaluation type", ""])
    for key, value in sorted((result.get("rows_by_evaluation_type") or {}).items()):
        lines.append(f"- `{key}`: {int(value):,}")
    outputs["summary_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return outputs
