"""Plots and audit assets for locked SEEK evaluation experiments not covered by v4.

The v1.0.2 core benchmark includes calibration and rollout-count convergence for
both the current encounter and next encounter.  The primary v1.1 figures do not
replace those experiments, so this module makes them explicit in the manuscript
asset battery using only persisted evaluation artifacts.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    apply_training_exposure_axis,
    plot_with_ci,
    save_figure,
    style_axes,
)

CORE_BENCHMARK = "seek-foundation-v1.0.2"


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any) -> dict[str, str]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note}


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _series(frame: Any, *, model: str, metric: str) -> list[dict[str, Any]]:
    import polars as pl

    q = frame.filter((pl.col("model_label") == model) & (pl.col("metric") == metric)).sort("exposure_fraction")
    return q.to_dicts()


def _plot_metric_series(ax: Any, frame: Any, *, metric: str, ylabel: str) -> bool:
    any_rows = False
    for model in MODEL_ORDER:
        rows = _series(frame, model=model, metric=metric)
        if not rows:
            continue
        x: list[float] = []
        y: list[float] = []
        lo: list[float | None] = []
        hi: list[float | None] = []
        for row in rows:
            estimate = _finite(row.get("estimate"))
            exposure = _finite(row.get("exposure_fraction"))
            if estimate is None or exposure is None:
                continue
            x.append(100.0 * exposure)
            y.append(estimate)
            lo.append(_finite(row.get("ci_lower")))
            hi.append(_finite(row.get("ci_upper")))
        if not x:
            continue
        any_rows = True
        plot_with_ci(
            ax,
            x=x,
            y=y,
            lower=lo,
            upper=hi,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            label=model,
            capsize=3.5,
        )
    ax.set_ylabel(ylabel)
    apply_training_exposure_axis(ax)
    style_axes(ax)
    return any_rows


def current_calibration_figure(frame: Any, root: Path) -> dict[str, str] | None:
    """Show the locked current-encounter probability calibration experiment."""
    import matplotlib.pyplot as plt
    import polars as pl

    q = frame.filter(
        (pl.col("evaluation_type") == "forecast_calibration")
        & (pl.col("probability_mode") == "end_to_end")
        & (pl.col("group_type") == "overall")
        & (pl.col("group_value") == "clinical_events")
    )
    if q.height == 0:
        return None
    panels = (
        ("brier_score", "Brier score", "↓ lower is better"),
        ("brier_skill_score", "Brier skill", "↑ higher is better"),
        ("expected_calibration_error", "ECE", "↓ lower is better"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), sharex=True)
    any_rows = False
    for ax, (metric, ylabel, direction) in zip(axes, panels, strict=True):
        present = _plot_metric_series(ax, q, metric=metric, ylabel=ylabel)
        any_rows = any_rows or present
        ax.set_title(direction, fontsize=9.5)
    if not any_rows:
        plt.close(fig)
        return None
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Current-encounter probability calibration", y=.99, fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, .10, 1, .93])
    return _record(
        root,
        "core/19_current_probability_calibration",
        "Current-encounter probability calibration",
        "End-to-end rollout probabilities on the frozen current-encounter event universe. Brier-score intervals are the native case bootstrap; Brier-skill and ECE intervals are recoverable from retained case_event_probabilities.parquet and are audited separately.",
        fig,
    )


def next_encounter_figure(frame: Any, root: Path) -> dict[str, str] | None:
    """Represent next-encounter type, timing, and clinical-content forecasting."""
    import matplotlib.pyplot as plt
    import polars as pl

    q = frame.filter(
        (pl.col("evaluation_type") == "future_next_encounter")
        & (pl.col("probability_mode") == "end_to_end")
        & (pl.col("metric") == "brier_score")
    )
    if q.height == 0:
        return None
    definitions = (
        ("next_encounter_type", None, "Encounter type"),
        ("next_encounter_time_bin", None, "Time to next encounter"),
        ("overall", "clinical_events", "Clinical event content"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.2), sharex=True)
    any_rows = False
    for ax, (group_type, group_value, title) in zip(axes, definitions, strict=True):
        panel = q.filter(pl.col("group_type") == group_type)
        if group_value is not None:
            panel = panel.filter(pl.col("group_value") == group_value)
        present = _plot_metric_series(ax, panel, metric="brier_score", ylabel="Brier score")
        any_rows = any_rows or present
        ax.set_title(f"{title}\n↓ lower is better", fontsize=9.5)
    if not any_rows:
        plt.close(fig)
        return None
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Next-encounter forecasting", y=.99, fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, .10, 1, .92])
    return _record(
        root,
        "future/20_next_encounter_forecast",
        "Next-encounter forecasting",
        "The three locked next-encounter tasks are shown separately: encounter type, time-to-next-encounter bin, and clinical-event content. Error bars are native case-bootstrap 95% Brier-score intervals from persisted evaluation outputs.",
        fig,
    )


def _matched_checkpoints(frame: Any, matched_exposure: float) -> list[dict[str, Any]]:
    import polars as pl

    columns = [
        "model_label", "run_name", "artifact_step", "exposure_fraction", "evaluation_tier"
    ]
    q = frame.select(columns).drop_nulls(["model_label", "run_name", "artifact_step", "exposure_fraction"]).unique()
    output: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        rows = q.filter(pl.col("model_label") == model).to_dicts()
        if not rows:
            continue
        rows.sort(
            key=lambda row: (
                abs(float(row["exposure_fraction"]) - float(matched_exposure)),
                0 if str(row.get("evaluation_tier") or "").upper() == "FULL" else 1,
                int(row["artifact_step"]),
            )
        )
        output.append(rows[0])
    return output


def _convergence_candidates(project_root: Path, run_name: str, step: int) -> list[Path]:
    root = (
        project_root
        / "reports/evaluation"
        / CORE_BENCHMARK
        / "runs"
        / str(run_name)
        / f"step_{int(step):08d}"
    )
    if not root.exists():
        return []
    return sorted(root.rglob("paired_brier_deltas.parquet"))


def _load_convergence(
    project_root: Path,
    *,
    run_name: str,
    step: int,
    task: str,
) -> list[dict[str, Any]]:
    import polars as pl

    for table in _convergence_candidates(project_root, run_name, step):
        summary = table.parent / "summary.json"
        if not summary.exists():
            continue
        try:
            payload = json.loads(summary.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(payload.get("task")) != task:
            continue
        return pl.read_parquet(table).to_dicts()
    return []


def current_rollout_convergence_figure(
    project_root: Path,
    frame: Any,
    root: Path,
    matched_exposure: float,
) -> dict[str, str] | None:
    """Plot the locked current-encounter N=1..32 convergence experiment."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    any_rows = False
    for checkpoint in _matched_checkpoints(frame, matched_exposure):
        model = str(checkpoint["model_label"])
        rows = _load_convergence(
            project_root,
            run_name=str(checkpoint["run_name"]),
            step=int(checkpoint["artifact_step"]),
            task="current_encounter_clinical_event_probabilities",
        )
        rows = [row for row in rows if str(row.get("probability_mode")) == "end_to_end"]
        rows.sort(key=lambda row: int(row["rollouts_per_case"]))
        if not rows:
            continue
        any_rows = True
        x = [int(row["rollouts_per_case"]) for row in rows]
        y = [float(row["brier_delta_vs_reference"]) for row in rows]
        lo = [_finite(row.get("ci_lower")) for row in rows]
        hi = [_finite(row.get("ci_upper")) for row in rows]
        plot_with_ci(
            ax,
            x=x,
            y=y,
            lower=lo,
            upper=hi,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            label=model,
            capsize=3.5,
        )
    if not any_rows:
        plt.close(fig)
        return None
    ax.axhline(0.0, linewidth=1.0, color="0.35")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("Simulated trajectories per case")
    ax.set_ylabel("Brier score difference vs N=32")
    ax.set_title("Current-encounter rollout convergence")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        "core/20_current_rollout_convergence",
        "Current-encounter rollout convergence",
        "Nested N=1,2,4,8,16 prefixes are compared with N=32 on the frozen current-encounter event universe. Error bars are the evaluator's native paired case-bootstrap 95% confidence intervals for Brier-score difference versus N=32.",
        fig,
    )


def next_rollout_convergence_figure(
    project_root: Path,
    frame: Any,
    root: Path,
    matched_exposure: float,
) -> dict[str, str] | None:
    """Plot convergence for next-encounter type, timing, and event content."""
    import matplotlib.pyplot as plt

    definitions = (
        ("next_encounter_type", "Encounter type"),
        ("next_encounter_time_bin", "Time to next encounter"),
        ("overall", "Clinical event content"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), sharex=True)
    any_rows = False
    for checkpoint in _matched_checkpoints(frame, matched_exposure):
        model = str(checkpoint["model_label"])
        rows = _load_convergence(
            project_root,
            run_name=str(checkpoint["run_name"]),
            step=int(checkpoint["artifact_step"]),
            task="next_encounter",
        )
        for ax, (group_type, _) in zip(axes, definitions, strict=True):
            current = [
                row for row in rows
                if str(row.get("probability_mode")) == "end_to_end"
                and str(row.get("group_type")) == group_type
            ]
            current.sort(key=lambda row: int(row["rollouts_per_case"]))
            if not current:
                continue
            any_rows = True
            plot_with_ci(
                ax,
                x=[int(row["rollouts_per_case"]) for row in current],
                y=[float(row["brier_delta_vs_reference"]) for row in current],
                lower=[_finite(row.get("ci_lower")) for row in current],
                upper=[_finite(row.get("ci_upper")) for row in current],
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                label=model,
                capsize=3.5,
            )
    if not any_rows:
        plt.close(fig)
        return None
    for ax, (_, title) in zip(axes, definitions, strict=True):
        ax.axhline(0.0, linewidth=1.0, color="0.35")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.set_xlabel("Trajectories / case")
        ax.set_title(title, fontsize=9.5)
        style_axes(ax)
    axes[0].set_ylabel("Brier score difference vs N=32")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Next-encounter rollout convergence", y=.99, fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, .10, 1, .92])
    return _record(
        root,
        "future/21_next_encounter_rollout_convergence",
        "Next-encounter rollout convergence",
        "Nested rollout prefixes are compared with N=32 separately for encounter type, timing, and clinical-event content. Error bars are native paired case-bootstrap 95% confidence intervals for Brier-score difference versus N=32.",
        fig,
    )


def _table_paths(root: Path, key: str) -> dict[str, Path]:
    base = root / key
    base.parent.mkdir(parents=True, exist_ok=True)
    return {
        "png": base.with_suffix(".png"),
        "pdf": base.with_suffix(".pdf"),
        "csv": base.with_suffix(".csv"),
        "md": base.with_suffix(".md"),
    }


def experiment_coverage_table(
    project_root: Path,
    frame: Any,
    root: Path,
) -> dict[str, Any]:
    """Audit the locked scientific experiment contract against manuscript assets."""
    import matplotlib.pyplot as plt
    import polars as pl

    present_types = set(frame.get_column("evaluation_type").drop_nulls().unique().to_list())
    rows = [
        {"Experiment": "Held-out token loss", "Contract": "v1.0.2 core", "Representation": "Figures 2, 6, 7", "Artifact evidence": "token_loss" if "token_loss" in present_types else "MISSING"},
        {"Experiment": "Current encounter completion", "Contract": "v1.0.2 core", "Representation": "Figure 4", "Artifact evidence": "encounter_completion" if "encounter_completion" in present_types else "MISSING"},
        {"Experiment": "Current probability calibration", "Contract": "v1.0.2 core", "Representation": "Figure 24", "Artifact evidence": "forecast_calibration" if "forecast_calibration" in present_types else "MISSING"},
        {"Experiment": "Current rollout-count convergence", "Contract": "v1.0.2 core", "Representation": "Figure 25", "Artifact evidence": "paired convergence tables retained"},
        {"Experiment": "Longitudinal history ablations/depth", "Contract": "v1.0.2 core", "Representation": "Figures 8–11", "Artifact evidence": "history_utilization" if "history_utilization" in present_types else "MISSING"},
        {"Experiment": "Next encounter: type, timing, content", "Contract": "v1.0.2 core", "Representation": "Figure 26", "Artifact evidence": "future_next_encounter" if "future_next_encounter" in present_types else "MISSING"},
        {"Experiment": "Next-encounter rollout convergence", "Contract": "v1.0.2 core", "Representation": "Figure 27", "Artifact evidence": "paired convergence tables retained"},
        {"Experiment": "Short-horizon utilization/readmission", "Contract": "v1.1 frozen panels", "Representation": "Figure 13", "Artifact evidence": "shared_future_forecast" if "shared_future_forecast" in present_types else "MISSING"},
        {"Experiment": "Long-horizon incident disease", "Contract": "v1.1 frozen shared future", "Representation": "Figure 12", "Artifact evidence": "shared_future_forecast" if "shared_future_forecast" in present_types else "MISSING"},
        {"Experiment": "v1.1 Monte Carlo convergence", "Contract": "v1.1 N=1…32", "Representation": "Figure 14", "Artifact evidence": "rollout_convergence + compact_rollouts retained"},
        {"Experiment": "Training/evaluation systems telemetry", "Contract": "systems measurement", "Representation": "Figures 15–22", "Artifact evidence": "evaluation_telemetry" if "evaluation_telemetry" in present_types else "partial"},
        {"Experiment": "Legacy v1.0.2 short/disease lanes", "Contract": "superseded", "Representation": "Not shown separately; replaced scientifically by v1.1", "Artifact evidence": "documented as superseded"},
    ]
    key = "tables/table4_experiment_coverage"
    paths = _table_paths(root, key)
    columns = ("Experiment", "Contract", "Representation", "Artifact evidence")
    with paths["csv"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    md = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    md.extend("| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows)
    paths["md"].write_text("\n".join(md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(14.5, 7.5))
    ax.axis("off")
    table = ax.table(
        cellText=[[row[column] for column in columns] for row in rows],
        colLabels=columns,
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[.27, .17, .31, .25],
    )
    table.auto_set_font_size(False); table.set_fontsize(8.2); table.scale(1.0, 1.35)
    for (r, _c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold"); cell.set_facecolor("#F1F3F5")
        cell.set_edgecolor("#D7DCE1")
    ax.set_title("Scientific experiment coverage audit", fontsize=14, weight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(paths["png"], dpi=220, bbox_inches="tight")
    fig.savefig(paths["pdf"], bbox_inches="tight")
    plt.close(fig)
    return {
        "table_number": 4,
        "key": key,
        "title": "Scientific experiment coverage audit",
        "caption": "Traceability from the locked SEEK v1.0.2/v1.1 scientific evaluation contracts to manuscript figures and retained artifact evidence. Legacy v1.0.2 short-horizon/disease lanes are explicitly marked as superseded by the frozen v1.1 panels rather than double-counted as separate primary experiments.",
        **{name: str(path.relative_to(root)) for name, path in paths.items()},
    }
