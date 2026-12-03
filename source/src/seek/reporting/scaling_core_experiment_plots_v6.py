"""v6 presentation for retained v1.0.2 current/next encounter experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from seek.reporting.scaling_core_experiment_plots import (
    _finite,
    _load_convergence,
    _matched_checkpoints,
    experiment_coverage_table,
)
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    anchor_y_at_zero,
    apply_training_exposure_axis,
    model_offset_x,
    plot_with_ci,
    save_figure,
    style_axes,
    zero_on_horizontal_axis,
)

# Display-only offset on the log2 rollout-count axis. This plays the same role as
# MODEL_X_OFFSETS on training-exposure plots while preserving the scientific N.
_ROLLOUT_LOG2_OFFSETS = {
    "SEEK-T": -0.09,
    "SEEK-S": -0.03,
    "SEEK-M": 0.03,
    "SEEK-L": 0.09,
}


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any) -> dict[str, str]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note}


def _plot_metric_series(ax: Any, frame: Any, *, metric: str, ylabel: str) -> bool:
    import polars as pl

    any_rows = False
    for model in MODEL_ORDER:
        rows = (
            frame.filter((pl.col("model_label") == model) & (pl.col("metric") == metric))
            .sort("exposure_fraction")
            .to_dicts()
        )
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
            x=model_offset_x(x, model),
            y=y,
            lower=lo,
            upper=hi,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            label=model,
            capsize=0,
        )
    ax.set_ylabel(ylabel)
    apply_training_exposure_axis(ax)
    style_axes(ax)
    return any_rows


def current_calibration_figure(frame: Any, root: Path) -> dict[str, str] | None:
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
        ("brier_score", "Brier score", "lower is better"),
        ("brier_skill_score", "Brier skill", "higher is better"),
        ("expected_calibration_error", "ECE", "lower is better"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), sharex=True)
    any_rows = False
    for ax, (metric, ylabel, direction) in zip(axes, panels, strict=True):
        any_rows = _plot_metric_series(ax, q, metric=metric, ylabel=ylabel) or any_rows
        if metric in {"brier_score", "expected_calibration_error"}:
            anchor_y_at_zero(ax, force=True)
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
        "End-to-end rollout probabilities on the frozen current-encounter event universe. Multi-model exposure series use the shared display-only model offsets and capless CI lines. Non-negative Brier/ECE panels are anchored at zero.",
        fig,
    )


def next_encounter_figure(frame: Any, root: Path) -> dict[str, str] | None:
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
        any_rows = _plot_metric_series(ax, panel, metric="brier_score", ylabel="Brier score") or any_rows
        anchor_y_at_zero(ax, force=True)
        ax.set_title(f"{title}\nlower is better", fontsize=9.5)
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
        "The three locked next-encounter tasks are shown separately. Error bars are native case-bootstrap 95% Brier-score intervals; model-specific x offsets and capless CI lines match the other multi-model training-exposure figures. Brier-score axes begin at zero.",
        fig,
    )


def _rollout_offset(values: list[int], model: str) -> list[float]:
    factor = 2.0 ** float(_ROLLOUT_LOG2_OFFSETS.get(model, 0.0))
    return [float(value) * factor for value in values]


def current_rollout_convergence_figure(project_root: Path, frame: Any, root: Path, matched_exposure: float) -> dict[str, str] | None:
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
        counts = [int(row["rollouts_per_case"]) for row in rows]
        plot_with_ci(
            ax,
            x=_rollout_offset(counts, model),
            y=[float(row["brier_delta_vs_reference"]) for row in rows],
            lower=[_finite(row.get("ci_lower")) for row in rows],
            upper=[_finite(row.get("ci_upper")) for row in rows],
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            label=model,
            capsize=0,
        )
    if not any_rows:
        plt.close(fig)
        return None
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("Simulated trajectories per case")
    ax.set_ylabel("Brier score difference vs N=32")
    ax.set_title("Current-encounter rollout convergence")
    # Zero is the scientific reference. If a paired CI genuinely crosses below
    # zero, retain that information and move the horizontal spine to y=0 rather
    # than clipping the interval.
    zero_on_horizontal_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        "core/20_current_rollout_convergence",
        "Current-encounter rollout convergence",
        "Nested N=1,2,4,8,16 prefixes are compared with the N=32 reference. Model-specific display offsets are applied in log2 rollout-count space and native paired 95% CI lines are capless. Zero coincides with the horizontal axis while any genuinely negative paired uncertainty remains visible.",
        fig,
    )


def next_rollout_convergence_figure(project_root: Path, frame: Any, root: Path, matched_exposure: float) -> dict[str, str] | None:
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
            counts = [int(row["rollouts_per_case"]) for row in current]
            plot_with_ci(
                ax,
                x=_rollout_offset(counts, model),
                y=[float(row["brier_delta_vs_reference"]) for row in current],
                lower=[_finite(row.get("ci_lower")) for row in current],
                upper=[_finite(row.get("ci_upper")) for row in current],
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                label=model,
                capsize=0,
            )
    if not any_rows:
        plt.close(fig)
        return None
    for ax, (_, title) in zip(axes, definitions, strict=True):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.set_xlabel("Trajectories / case")
        ax.set_title(title, fontsize=9.5)
        zero_on_horizontal_axis(ax, xlabel_y=-0.16)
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
        "Nested rollout prefixes are compared with N=32 separately for encounter type, timing, and clinical-event content. Model-specific log2 x offsets and capless paired-bootstrap CI lines match the shared multi-model line style. Zero coincides with each horizontal axis without clipping genuinely negative paired uncertainty.",
        fig,
    )