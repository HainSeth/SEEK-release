"""v8 manuscript presentation refinements from the August review pass.

This module changes reporting only.  It consumes the same frozen evaluation
artifacts and bootstrap tables used by earlier reporting versions and performs no
new model inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_evaluation_systems_v6 import evaluation_systems as _v6_evaluation_systems
from seek.reporting.scaling_plots_revision import (
    HISTORY_EFFECTS,
    LONG_OUTCOMES,
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    SHORT_OUTCOMES,
    WITHIN_MODEL_STYLES,
    _completed_evaluation_records,
)
from seek.reporting.scaling_plots_v6 import history_figures as _v6_history_figures
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    DEFAULT_LINEWIDTH,
    DEFAULT_MARKERSIZE,
    apply_training_exposure_axis,
    anchor_x_at_zero,
    anchor_y_at_zero,
    black_style_handles,
    model_offset_x,
    plot_with_ci,
    save_figure,
    style_axes,
    zero_on_horizontal_axis,
)

CHECKPOINT_EXPOSURES = (12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5, 100.0)
CHECKPOINT_MARKERS = ("o", "s", "^", "D", "P", "X", "v", "*")
EXPOSURE_MARKER = dict(zip(CHECKPOINT_EXPOSURES, CHECKPOINT_MARKERS, strict=True))


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any, **extra: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note, **extra}


def _nearest_exposure(value: float) -> float:
    return min(CHECKPOINT_EXPOSURES, key=lambda target: abs(float(value) - target))


def _model_color_handles() -> list[Any]:
    from matplotlib.lines import Line2D

    return [
        Line2D([0], [0], color=MODEL_COLORS[model], lw=DEFAULT_LINEWIDTH + .2, label=model)
        for model in MODEL_ORDER
    ]


def _checkpoint_handles(exposures: Sequence[float]) -> list[Any]:
    from matplotlib.lines import Line2D

    unique = sorted({_nearest_exposure(float(value)) for value in exposures})
    return [
        Line2D(
            [0], [0], color="black", marker=EXPOSURE_MARKER[value], linestyle="None",
            markersize=DEFAULT_MARKERSIZE + .3, label=f"{value:g}%",
        )
        for value in unique
    ]


# ---------------------------------------------------------------------------
# Figure 3: training loss
# ---------------------------------------------------------------------------

def _training_loss_plot(
    rows: list[dict[str, Any]],
    root: Path,
    *,
    models: Sequence[str],
    key: str,
    title: str,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    any_rows = False
    for model in models:
        current = sorted(
            [row for row in rows if row["model_label"] == model],
            key=lambda row: row["step"],
        )
        if not current:
            continue
        any_rows = True
        x = np.asarray(
            model_offset_x([float(row["exposure_percent"]) for row in current], model),
            dtype=float,
        )
        y = np.asarray([float(row["train_loss"]) for row in current], dtype=float)
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.15, linewidth=.65)
        window = min(5, len(y))
        if window > 1:
            smooth = np.convolve(y, np.ones(window) / window, mode="valid")
            smooth_x = x[window - 1 :]
        else:
            smooth, smooth_x = y, x
        ax.plot(
            smooth_x,
            smooth,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            markevery=max(1, len(smooth) // 8),
            linewidth=DEFAULT_LINEWIDTH,
            markersize=DEFAULT_MARKERSIZE,
            label=model,
            alpha=.86,
        )
    if not any_rows:
        plt.close(fig)
        return None
    ax.set_ylabel("Training NLL")
    ax.set_title(title)
    ax.set_ylim(.5, 1.5)
    apply_training_exposure_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        key,
        title,
        "Trainer metrics.jsonl values are plotted directly. Faint traces are raw logged optimization windows and the emphasized trace is a five-log moving average. The displayed 0.5-1.5 NLL range resolves the common training regime; model-specific x offsets are display-only. Training minibatch logs are not assigned pseudo-confidence intervals.",
        fig,
    )


def training_loss_figure(rows: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    primary = _training_loss_plot(
        rows, root, models=MODEL_ORDER,
        key="core/01b_training_nll_learning",
        title="Training loss vs training exposure",
    )
    alternate = _training_loss_plot(
        rows, root, models=MODEL_ORDER[1:],
        key="core/01b_training_nll_learning_no_t",
        title="Training loss vs training exposure (SEEK-S/M/L)",
    )
    if primary is not None and alternate is not None:
        primary["alternates"] = [
            {"label": "without SEEK-T", "png": alternate["png"], "pdf": alternate["pdf"]}
        ]
    return primary


# ---------------------------------------------------------------------------
# Figure 4: current encounter completion
# ---------------------------------------------------------------------------

def encounter_learning(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    specs = (
        ("usable_fraction", "Usable rollout fraction"),
        ("macro_task_score", "Macro task score"),
        ("end_to_end_macro_case_f1", "End-to-end macro case F1"),
        ("conditional_macro_case_f1", "Conditional-usable macro case F1"),
    )
    current = frame.filter(pl.col("evaluation_type") == "encounter_completion")
    if current.height == 0:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.35), sharex=True)
    for panel_index, (ax, (metric, ylabel)) in enumerate(zip(axes.flat, specs, strict=True)):
        q = current.filter(pl.col("metric") == metric)
        for model in MODEL_ORDER:
            rows = q.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
            if not rows:
                continue
            cis = [
                ci_map.get((str(row["run_name"]), int(row["artifact_step"]), metric))
                for row in rows
            ]
            exposure = [100.0 * float(row["exposure_fraction"]) for row in rows]
            plot_with_ci(
                ax,
                x=model_offset_x(exposure, model),
                y=[float(row["estimate"]) for row in rows],
                lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
                upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
                color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model,
                capsize=0,
            )
        ax.set_ylabel(ylabel)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        anchor_y_at_zero(ax, force=True)
        style_axes(ax)
        ax.text(
            .955, .055, f"({chr(65 + panel_index)})", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=11, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .62, "pad": 1.8},
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Current-encounter completion", y=.985)
    fig.subplots_adjust(wspace=.18, hspace=.14, bottom=.11, top=.93)
    return _record(
        root,
        "core/02_current_encounter_learning",
        "Current-encounter completion",
        "The frozen current-encounter cohort requests 32 continuations per case. Usable rollout fraction is the fraction of requested continuations that reach a scoreable current-encounter completion rather than a structural/terminal failure. Macro task score averages per-case mean rollout F1 after multiplying by usable/requested, so structural failures contribute zero. Conditional-usable macro case F1 scores only clinically scoreable cases with at least one usable rollout; end-to-end macro case F1 retains every clinically scoreable case and assigns zero when no usable completion exists. Supported intervals are the prespecified case-clustered bootstrap; multi-model exposure series use display-only x offsets and capless CI lines.",
        fig,
    )


# ---------------------------------------------------------------------------
# Figure 5: downstream performance vs training NLL
# ---------------------------------------------------------------------------

def _training_loss_at_step(training: Sequence[Mapping[str, Any]], run: str, step: int) -> float | None:
    rows = [row for row in training if str(row["run_name"]) == str(run)]
    if not rows:
        return None
    nearest = min(rows, key=lambda row: abs(int(row["step"]) - int(step)))
    return float(nearest["train_loss"])


def _downstream_rows(frame: Any) -> list[tuple[str, str, list[dict[str, Any]]]]:
    import polars as pl

    panels: list[tuple[str, str, list[dict[str, Any]]]] = []
    future = frame.filter(
        (pl.col("evaluation_type") == "shared_future_forecast")
        & (pl.col("metric") == "auroc")
        & (pl.col("probability_mode") == "end_to_end")
    )
    for long_horizon, title in ((False, "Short-horizon AUROC"), (True, "Long-horizon AUROC")):
        q = future.filter(
            pl.col("panel") == "long_term_shared"
            if long_horizon else pl.col("panel") != "long_term_shared"
        )
        grouped: list[dict[str, Any]] = []
        if q.height:
            for key, group in q.group_by(["model_label", "run_name", "artifact_step", "exposure_fraction"]):
                model, run, step, exposure = key
                values = [float(value) for value in group.get_column("estimate").drop_nulls().to_list()]
                if values:
                    grouped.append(
                        {
                            "model_label": model, "run_name": run,
                            "artifact_step": step, "exposure_fraction": exposure,
                            "estimate": float(np.mean(values)),
                        }
                    )
        panels.append((title, "AUROC", grouped))

    encounter = frame.filter(
        (pl.col("evaluation_type") == "encounter_completion")
        & (pl.col("metric") == "end_to_end_macro_case_f1")
    ).to_dicts()
    panels.append(("Current-encounter F1", "F1 / Brier skill", encounter))

    next_skill = frame.filter(
        (pl.col("evaluation_type") == "future_next_encounter")
        & (pl.col("metric") == "brier_skill_score")
        & (pl.col("probability_mode") == "end_to_end")
    )
    if "group_type" in next_skill.columns:
        preferred = next_skill.filter(
            (pl.col("group_type") == "overall") & (pl.col("group_value") == "clinical_events")
        )
        if preferred.height:
            next_skill = preferred
    panels.append(("Next-encounter Brier skill", "F1 / Brier skill", next_skill.to_dicts()))
    return panels


def performance_vs_training_loss(frame: Any, training: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not training:
        return None
    panels = _downstream_rows(frame)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.05), sharex=True)
    all_exposures: list[float] = []
    any_point = False
    row_values: dict[int, list[float]] = {0: [], 1: []}
    for panel_index, (ax, (title, ylabel, rows)) in enumerate(zip(axes.flat, panels, strict=True)):
        row_index = panel_index // 2
        for model in MODEL_ORDER:
            current = sorted(
                [row for row in rows if str(row.get("model_label")) == model],
                key=lambda row: float(row.get("exposure_fraction") or 0),
            )
            xx: list[float] = []
            yy: list[float] = []
            exposures: list[float] = []
            for row in current:
                loss = _training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
                estimate = finite(row.get("estimate"))
                exposure = finite(row.get("exposure_fraction"))
                if loss is None or estimate is None or exposure is None:
                    continue
                xx.append(float(loss)); yy.append(float(estimate)); exposures.append(100.0 * exposure)
            if not xx:
                continue
            any_point = True
            all_exposures.extend(exposures)
            row_values[row_index].extend(yy)
            ax.plot(xx, yy, color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, alpha=.82)
            for x, y, exposure in zip(xx, yy, exposures, strict=True):
                ax.plot(
                    [x], [y], linestyle="None", color=MODEL_COLORS[model],
                    marker=EXPOSURE_MARKER[_nearest_exposure(exposure)],
                    markersize=DEFAULT_MARKERSIZE + .15,
                )
        if panel_index % 2 == 0:
            ax.set_ylabel(ylabel)
        ax.text(
            .96, .055, f"({chr(65 + panel_index)}) {title}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.0, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .68, "pad": 2.0},
        )
        style_axes(ax)
    if not any_point:
        plt.close(fig)
        return None

    # Match scales within scientifically comparable rows.
    for row_index, row_axes in enumerate((axes[0, :], axes[1, :])):
        values = np.asarray(row_values[row_index], dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            lo, hi = float(values.min()), float(values.max())
            pad = max(.03, .10 * max(hi - lo, .05))
            if row_index == 0:
                lo = max(.0, min(.5, lo - pad))
                hi = min(1.0, hi + pad)
            else:
                lo, hi = lo - pad, hi + pad
            for ax in row_axes:
                ax.set_ylim(lo, hi)

    # A decreasing NLL axis makes improvement with training progress move right.
    finite_losses = [
        _training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
        for _title, _ylabel, rows in panels for row in rows
    ]
    finite_losses = [float(value) for value in finite_losses if value is not None and np.isfinite(value)]
    if finite_losses:
        left, right = max(finite_losses) + .02, min(finite_losses) - .02
        for ax in axes.flat:
            ax.set_xlim(left, right)
    for ax in axes[1, :]:
        ax.set_xlabel("Training NLL")

    model_handles = _model_color_handles()
    checkpoint_handles = _checkpoint_handles(all_exposures)
    legend_models = fig.legend(
        handles=model_handles, loc="lower left", bbox_to_anchor=(.08, .005),
        ncol=4, frameon=False, title="Model (color)",
    )
    fig.add_artist(legend_models)
    fig.legend(
        handles=checkpoint_handles, loc="lower right", bbox_to_anchor=(.97, .005),
        ncol=4, frameon=False, title="Nearest evaluation checkpoint (marker)",
    )
    fig.suptitle("Downstream performance vs training NLL", y=.99)
    fig.subplots_adjust(wspace=.08, hspace=.08, bottom=.18, top=.94)
    return _record(
        root,
        "core/02b_downstream_vs_training_loss",
        "Downstream performance vs training loss",
        "Each frozen downstream evaluation checkpoint is joined to the nearest persisted trainer-loss log from the same training run. The x-axis is intentionally reversed so lower (better) training NLL lies to the right. Model identity is encoded by color; marker shape identifies the nearest scientific training-exposure checkpoint and is therefore shown in black in the shared marker legend. Short- and long-horizon AUROC values are descriptive means over their frozen endpoint sets, so no pseudo-CI is assigned to the across-task mean.",
        fig,
    )


# ---------------------------------------------------------------------------
# Figure 6: token decomposition
# ---------------------------------------------------------------------------

def token_decomposition(
    frame: Any,
    token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter(pl.col("evaluation_type") == "token_loss")
    if current.height == 0 or not token_ci:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.05), sharex=True, sharey=True)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        mf = current.filter(pl.col("model_label") == model)
        runs = mf.get_column("run_name").drop_nulls().unique().to_list()
        if not runs:
            continue
        run = str(runs[0])
        steps = sorted(int(value) for value in mf.get_column("artifact_step").drop_nulls().unique().to_list())
        for metric, (label, linestyle, marker) in WITHIN_MODEL_STYLES.items():
            values = []
            for step in steps:
                ci = token_ci.get((run, step, metric))
                exp = mf.filter(pl.col("artifact_step") == step).get_column("exposure_fraction").drop_nulls().to_list()
                if ci is not None and exp:
                    values.append((100.0 * float(exp[0]), ci))
            if values:
                plot_with_ci(
                    ax,
                    x=[value[0] for value in values],
                    y=[float(value[1]["estimate"]) for value in values],
                    lower=[finite(value[1].get("ci_lower")) for value in values],
                    upper=[finite(value[1].get("ci_upper")) for value in values],
                    color=MODEL_COLORS[model], marker=marker, linestyle=linestyle,
                    label=label, capsize=0,
                )
        ax.text(
            .94, .90, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes,
            va="top", ha="right", color=MODEL_COLORS[model], fontsize=9.8, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .55, "pad": 1.5},
        )
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
        style_axes(ax)
        # Complete the darker outer border while leaving interior gutters absent.
        if panel_index < 2:
            ax.spines["top"].set_visible(True); ax.spines["top"].set_linewidth(.8)
        if panel_index % 2 == 1:
            ax.spines["right"].set_visible(True); ax.spines["right"].set_linewidth(.8)
    handles = black_style_handles(
        [(label, linestyle, marker) for label, linestyle, marker in WITHIN_MODEL_STYLES.values()]
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .01))
    fig.suptitle("Clinical vs structural token-loss decomposition", y=.99)
    fig.subplots_adjust(wspace=0, hspace=0, bottom=.13, top=.93)
    return _record(
        root,
        "token/03_decomposition_by_model",
        "Clinical vs structural token-loss decomposition",
        "The same frozen packed-window sample is decomposed by token role. Overall NLL is the target-frequency-weighted loss over all target tokens; clinical content, structural scaffolding, and encounter context are conditional subgroup means rather than additive components. Native paired packed-window bootstrap 95% intervals are shown with capless CI lines. Line style and marker shape distinguish roles within a model; all four panels share axes.",
        fig,
    )


# ---------------------------------------------------------------------------
# Figures 8-11: history
# ---------------------------------------------------------------------------

def _history_effect_variant(
    effects: list[dict[str, Any]],
    root: Path,
    *,
    key: str,
    order: Sequence[str],
    flip_wrong_vs_none: bool,
    title: str,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not effects:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.65, 7.55), sharex=True)
    for panel_index, (ax, effect) in enumerate(zip(axes.flat, order, strict=True)):
        base_title, base_equation = HISTORY_EFFECTS[effect]
        flipped = effect == "wrong_history_interference" and flip_wrong_vs_none
        panel_title = "No-history vs wrong-history" if flipped else base_title
        equation = "NLL(no prior history) − NLL(wrong-patient history)" if flipped else base_equation.replace(" - ", " − ")
        for model in MODEL_ORDER:
            rows = sorted(
                [row for row in effects if row.get("model_label") == model and row.get("effect_name") == effect],
                key=lambda row: float(row.get("exposure_fraction") or 0),
            )
            if not rows:
                continue
            estimates = [float(row["effect"]) for row in rows]
            lower = [finite(row.get("ci_lower")) for row in rows]
            upper = [finite(row.get("ci_upper")) for row in rows]
            if flipped:
                estimates = [-value for value in estimates]
                old_lower, old_upper = lower, upper
                lower = [None if value is None else -value for value in old_upper]
                upper = [None if value is None else -value for value in old_lower]
            exposure = [100.0 * float(row["exposure_fraction"]) for row in rows]
            plot_with_ci(
                ax, x=model_offset_x(exposure, model), y=estimates,
                lower=lower, upper=upper, color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model], label=model, capsize=0,
            )
        ax.set_ylabel("Clinical-token ΔNLL")
        ax.text(.04, .94, f"({chr(65 + panel_index)}) {panel_title}", transform=ax.transAxes, ha="left", va="top", fontsize=9.2, weight="bold")
        ax.text(.04, .865, equation, transform=ax.transAxes, ha="left", va="top", fontsize=8.0)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        style_axes(ax)
        zero_on_horizontal_axis(ax, xlabel_y=-.17 if panel_index >= 2 else -.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title, y=.99)
    fig.subplots_adjust(wspace=.16, hspace=.18, bottom=.12, top=.93)
    return _record(
        root, key, title,
        "Controlled history ablations preserve the patient header and temporal bridge while changing only prior longitudinal context. Each plotted contrast is a paired clinical-token NLL difference on the frozen history cohort; positive values therefore favor the condition named second in the displayed equation. Error bars are native paired-case 95% bootstrap intervals. Zero is the scientific null reference and is drawn as the visible horizontal axis.",
        fig,
    )


def _history_depth_figure(depth: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not depth:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    full_means: list[tuple[str, float]] = []
    any_rows = False
    offsets = {"SEEK-T": -.18, "SEEK-S": -.06, "SEEK-M": .06, "SEEK-L": .18}
    for model in MODEL_ORDER:
        rows = [row for row in depth if row.get("model_label") == model]
        if not rows:
            continue
        exposures = sorted({float(row["exposure_fraction"]) for row in rows})
        nearest = min(exposures, key=lambda exposure: abs(exposure - .25))
        rows = [row for row in rows if abs(float(row["exposure_fraction"]) - nearest) < 1e-9]
        full = [row for row in rows if str(row.get("condition")) in {"true_history", "full_history"}]
        if full:
            value = finite(full[0].get("mean_prior_encounters_included"))
            if value is not None:
                full_means.append((model, value))
        prepared = []
        for row in rows:
            x = finite(row.get("requested_prior_encounters"))
            if x is None:
                x = finite(row.get("mean_prior_encounters_included"))
            if x is None or x > 10.5 or row.get("nll_penalty_vs_full") is None:
                continue
            prepared.append((float(x), row))
        prepared.sort(key=lambda item: item[0])
        if not prepared:
            continue
        any_rows = True
        plot_with_ci(
            ax,
            x=[x + offsets[model] for x, _row in prepared],
            y=[float(row["nll_penalty_vs_full"]) for _x, row in prepared],
            lower=[finite(row.get("penalty_ci_lower")) for _x, row in prepared],
            upper=[finite(row.get("penalty_ci_upper")) for _x, row in prepared],
            color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model, capsize=0,
        )
    if not any_rows:
        plt.close(fig)
        return None
    ax.set_xlim(-.7, 10.7); ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_xlabel("Prior encounters retained")
    ax.set_ylabel("NLL(condition) − NLL(full history)")
    ax.set_title("History-depth response at matched ~25% exposure")
    style_axes(ax); zero_on_horizontal_axis(ax); ax.legend(frameon=False)
    fig.tight_layout()
    full_text = "; ".join(f"{model} {value:.1f}" for model, value in full_means)
    return _record(
        root,
        "history/06_history_depth_response",
        "History-depth response",
        "At the checkpoint nearest 25% training exposure, the evaluator truncates prior history to 0, 1, 3, 5, or 10 encounters while holding the current encounter target fixed; each point is the paired clinical-token NLL penalty relative to the same case with full history. Native paired-case 95% bootstrap intervals are shown. Full history is intentionally not placed on the x-axis; the measured mean prior-encounter counts are: " + (full_text or "unavailable") + ". Zero coincides with the horizontal axis.",
        fig,
    )


def _history_incremental_figure(
    incremental: list[dict[str, Any]],
    root: Path,
    *,
    normalized: bool,
    key: str,
    title: str,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not incremental:
        return None
    transition_order: list[str] = []
    for row in incremental:
        transition = f"{row.get('from_depth_label')}→{row.get('to_depth_label')}"
        if transition not in transition_order:
            transition_order.append(transition)
    colors = plt.get_cmap("viridis")(np.linspace(.15, .85, max(1, len(transition_order))))
    fig, axes = plt.subplots(2, 2, figsize=(10.35, 7.2), sharex=True, sharey=normalized)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        rows = [row for row in incremental if row.get("model_label") == model]
        exposures = sorted({float(row["exposure_fraction"]) for row in rows})
        x = np.arange(len(exposures), dtype=float)
        matrix = np.zeros((len(transition_order), len(exposures)), dtype=float)
        for exposure_index, exposure in enumerate(exposures):
            lookup = {
                f"{row.get('from_depth_label')}→{row.get('to_depth_label')}": row
                for row in rows if abs(float(row["exposure_fraction"]) - exposure) < 1e-9
            }
            for transition_index, transition in enumerate(transition_order):
                row = lookup.get(transition)
                if row is not None and row.get("nll_improvement") is not None:
                    matrix[transition_index, exposure_index] = float(row["nll_improvement"])
        if normalized:
            totals = matrix.sum(axis=0)
            valid = np.abs(totals) > 1e-12
            matrix[:, valid] = matrix[:, valid] / totals[valid]
            matrix[:, ~valid] = 0.0
        positive = np.zeros(len(exposures)); negative = np.zeros(len(exposures))
        for transition_index, transition in enumerate(transition_order):
            values = matrix[transition_index]
            bottoms = np.where(values >= 0, positive, negative)
            ax.bar(x, values, bottom=bottoms, width=.70, color=colors[transition_index], label=transition, linewidth=.35)
            positive += np.where(values >= 0, values, 0); negative += np.where(values < 0, values, 0)
        ax.set_xticks(x, [f"{100 * exposure:.0f}%" for exposure in exposures])
        if panel_index >= 2:
            ax.set_xlabel("Training exposure")
        if panel_index % 2 == 0:
            ax.set_ylabel("Share of 0→full gain" if normalized else "Incremental ΔNLL")
        style_axes(ax)
        zero_on_horizontal_axis(ax, xlabel_y=-.16 if panel_index >= 2 else -.12)
        if normalized:
            ax.text(
                .92, .08, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes,
                ha="right", va="bottom", color=MODEL_COLORS[model], fontsize=9.2, weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .72, "pad": 2.0},
            )
        elif panel_index == 0:
            ax.text(.055, .91, f"(A) {model}", transform=ax.transAxes, ha="left", va="top", color=MODEL_COLORS[model], fontsize=9.2, weight="bold")
        else:
            ax.text(.92, .90, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes, ha="right", va="top", color=MODEL_COLORS[model], fontsize=9.2, weight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)), frameon=False, fontsize=8)
    fig.suptitle(title, y=.99)
    fig.subplots_adjust(wspace=.04, hspace=.11, bottom=.14, top=.93)
    note = (
        "For each model/checkpoint, stacked segments are paired NLL(before)−NLL(after) increments for 0→1, 1→3, 3→5, 5→10, and 10→full prior encounters. Segment-level paired bootstrap intervals remain in the retained table but are not overlaid because stacked confidence bars would not represent uncertainty of the stack total."
        if not normalized else
        "Each paired incremental NLL improvement is divided by the sum of the successive 0→full increments for the same model/checkpoint; the figure therefore shows the relative contribution of early versus more distant history rather than an additional evaluation run."
    )
    return _record(root, key, title, note, fig)


def history_figures(
    effects: list[dict[str, Any]],
    depth: list[dict[str, Any]],
    incremental: list[dict[str, Any]],
    root: Path,
) -> list[dict[str, Any]]:
    # Render the inherited records for untouched compatibility, then replace the
    # four reviewed history figures in a single presentation layer.
    inherited = _v6_history_figures(effects, depth, incremental, root)
    primary = _history_effect_variant(
        effects, root, key="history/05_history_effects",
        order=("useful_history_gain", "long_range_history_benefit", "wrong_history_interference", "patient_specificity"),
        flip_wrong_vs_none=True,
        title="Patient-history ablation effects",
    )
    alternate = _history_effect_variant(
        effects, root, key="history/05_history_effects_original_order",
        order=("useful_history_gain", "patient_specificity", "wrong_history_interference", "long_range_history_benefit"),
        flip_wrong_vs_none=False,
        title="Patient-history ablation effects (original contrast order)",
    )
    if primary is not None and alternate is not None:
        primary["alternates"] = [{"label": "original contrast order/sign", "png": alternate["png"], "pdf": alternate["pdf"]}]
    replacements = {
        "history/05_history_effects": primary,
        "history/06_history_depth_response": _history_depth_figure(depth, root),
        "history/07_history_depth_incremental": _history_incremental_figure(
            incremental, root, normalized=False,
            key="history/07_history_depth_incremental",
            title="Incremental benefit of additional prior encounters",
        ),
        "history/07b_history_depth_incremental_normalized": _history_incremental_figure(
            incremental, root, normalized=True,
            key="history/07b_history_depth_incremental_normalized",
            title="Normalized incremental history benefit",
        ),
    }
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in inherited:
        key = str(record["key"])
        replacement = replacements.get(key)
        if replacement is not None:
            output.append(replacement); seen.add(key)
        else:
            output.append(record)
    for key, replacement in replacements.items():
        if replacement is not None and key not in seen:
            output.append(replacement)
    return output


# ---------------------------------------------------------------------------
# Figure 20: checkpoint-tier time/energy, marker = training exposure
# ---------------------------------------------------------------------------

def _tier_checkpoint_time_energy(records: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not records:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.85), sharex=False, sharey=False)
    exposures_seen: list[float] = []
    for ax, tier in zip(axes, ("fast", "full"), strict=True):
        for model in MODEL_ORDER:
            rows = [
                row for row in records
                if row["model_label"] == model and str(row.get("evaluation_tier") or "").lower() == tier
            ]
            for row in rows:
                exposure = 100.0 * float(row["exposure_fraction"])
                exposures_seen.append(exposure)
                marker = EXPOSURE_MARKER[_nearest_exposure(exposure)]
                ax.scatter(
                    float(row["wall_seconds"]) / 3600.0,
                    float(row["gpu_energy_kwh"]),
                    color=MODEL_COLORS[model], marker=marker,
                    s=30, alpha=.82, linewidths=.35,
                )
        ax.set_title(f"{tier.upper()} evaluations")
        ax.set_xlabel("Wall time / checkpoint (h)")
        ax.set_ylabel("GPU energy / checkpoint (kWh)")
        anchor_x_at_zero(ax, force=True); anchor_y_at_zero(ax, force=True); style_axes(ax)
    model_legend = fig.legend(
        handles=_model_color_handles(), loc="lower left", bbox_to_anchor=(.07, -.005),
        ncol=4, frameon=False, title="Model (color)",
    )
    fig.add_artist(model_legend)
    fig.legend(
        handles=_checkpoint_handles(exposures_seen), loc="lower right", bbox_to_anchor=(.98, -.005),
        ncol=4, frameon=False, title="Training exposure (marker)",
    )
    fig.suptitle("Evaluation time-energy relationship by checkpoint tier", y=.99)
    fig.tight_layout(rect=[0, .16, 1, .95])
    return _record(
        root,
        "systems/14_evaluation_time_energy",
        "Evaluation time-energy relationship by checkpoint tier",
        "Each point is one completed checkpoint evaluation. FAST and FULL are separated because they execute different prespecified scientific workloads. Model identity is encoded by color and the training-exposure checkpoint is encoded by marker shape, replacing redundant percent text labels. Wall time and GPU energy are direct durable telemetry measurements; no inferential CI is implied by checkpoint-to-checkpoint variation.",
        fig,
    )


def evaluation_systems(frame: Any, complete: set[tuple[str, int]], root: Path) -> list[dict[str, Any]]:
    records = _v6_evaluation_systems(frame, complete, root)
    completed = _completed_evaluation_records(frame, complete)
    replacement = _tier_checkpoint_time_energy(completed, root)
    if replacement is None:
        return records
    output: list[dict[str, Any]] = []
    found = False
    for record in records:
        if str(record["key"]) == "systems/14_evaluation_time_energy":
            output.append(replacement); found = True
        else:
            output.append(record)
    if not found:
        output.append(replacement)
    return output
