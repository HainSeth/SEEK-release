"""v11 core/history presentation cleanup before manuscript consolidation.

Reporting only: no model inference or scientific evaluation semantics change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import seek.reporting.scaling_plots_v10 as _v10
import seek.reporting.scaling_plots_v8 as _v8
from seek.reporting.scaling_plots_revision import HISTORY_EFFECTS, MODEL_COLORS, MODEL_ORDER
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    DEFAULT_LINEWIDTH,
    apply_training_exposure_axis,
    model_offset_x,
    plot_with_ci,
    save_figure,
    style_axes,
    zero_on_horizontal_axis,
)


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any, **extra: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note, **extra}


# ---------------------------------------------------------------------------
# Figure 3: lines only; compact two-column line-style legend table.
# ---------------------------------------------------------------------------
def _training_style_table(ax: Any, models: Sequence[str]) -> None:
    inset = ax.inset_axes([.61, .65, .36, .29])
    inset.set_xlim(0, 1); inset.set_ylim(0, 1); inset.axis("off")
    inset.text(.05, .91, "Model", fontsize=7.6, weight="bold", va="center")
    inset.text(.48, .91, "Step loss", fontsize=7.2, weight="bold", ha="center", va="center")
    inset.text(.82, .91, "5-step avg", fontsize=7.2, weight="bold", ha="center", va="center")
    inset.plot([.03, .97], [.82, .82], color="0.80", lw=.55)
    y_positions = np.linspace(.68, .14, len(models))
    for model, ypos in zip(models, y_positions, strict=True):
        color = MODEL_COLORS[model]
        inset.text(.05, ypos, model, fontsize=7.2, color=color, weight="bold", va="center")
        inset.plot([.38, .58], [ypos, ypos], color=color, lw=.70, alpha=.20, solid_capstyle="round")
        inset.plot([.71, .93], [ypos, ypos], color=color, lw=DEFAULT_LINEWIDTH, alpha=.90, solid_capstyle="round")


def _training_loss_plot(
    rows: list[dict[str, Any]], root: Path, *, models: Sequence[str], key: str, title: str
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    plotted: list[str] = []
    for model in models:
        current = sorted(
            [row for row in rows if row["model_label"] == model],
            key=lambda row: row["step"],
        )
        if not current:
            continue
        x = np.asarray(
            model_offset_x([float(row["exposure_percent"]) for row in current], model),
            dtype=float,
        )
        y = np.asarray([float(row["train_loss"]) for row in current], dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        if not x.size:
            continue
        plotted.append(model)
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.18, linewidth=.62)
        window = min(5, len(y))
        if window > 1:
            smooth = np.convolve(y, np.ones(window) / window, mode="valid")
            smooth_x = x[window - 1:]
        else:
            smooth, smooth_x = y, x
        ax.plot(smooth_x, smooth, color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, alpha=.90)
    if not plotted:
        plt.close(fig); return None
    ax.set_ylabel("Training NLL")
    ax.set_title(title)
    ax.set_ylim(.5, 1.5)
    apply_training_exposure_axis(ax)
    style_axes(ax)
    _training_style_table(ax, plotted)
    fig.tight_layout()
    return _record(
        root, key, title,
        "Persisted trainer-loss logs are shown as faint step-level traces with a five-log moving average overlaid in the same model color. Markers are intentionally omitted; the in-panel legend table distinguishes raw step loss from the moving average by opacity/line weight. The display range is 0.5-1.5 NLL and no pseudo-confidence interval is assigned to optimization logs.",
        fig,
    )


def training_loss_figure(rows: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    primary = _training_loss_plot(
        rows, root, models=MODEL_ORDER,
        key="core/01b_training_nll_learning", title="Training loss vs training exposure",
    )
    alternate = _training_loss_plot(
        rows, root, models=MODEL_ORDER[1:],
        key="core/01b_training_nll_learning_no_t", title="Training loss vs training exposure (SEEK-S/M/L)",
    )
    if primary is not None and alternate is not None:
        primary["alternates"] = [{"label": "without SEEK-T", "png": alternate["png"], "pdf": alternate["pdf"]}]
    return primary


# ---------------------------------------------------------------------------
# Figure 4: split structural/task scores from the two F1 definitions.
# ---------------------------------------------------------------------------
def _encounter_series(ax: Any, current: Any, ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]], metric: str) -> None:
    import polars as pl

    q = current.filter(pl.col("metric") == metric)
    for model in MODEL_ORDER:
        rows = q.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
        if not rows:
            continue
        cis = [ci_map.get((str(row["run_name"]), int(row["artifact_step"]), metric)) for row in rows]
        exposure = [100.0 * float(row["exposure_fraction"]) for row in rows]
        plot_with_ci(
            ax,
            x=model_offset_x(exposure, model),
            y=[float(row["estimate"]) for row in rows],
            lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
            upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
            color=MODEL_COLORS[model], marker=None, label=model, capsize=0,
        )


def encounter_learning(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter(pl.col("evaluation_type") == "encounter_completion")
    if current.height == 0:
        return None

    # 4a: structural usability + macro task score.
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.45), sharex=True)
    specs = (
        ("usable_fraction", "Usable rollout fraction", (.75, .95)),
        ("macro_task_score", "Macro task score", (.25, .60)),
    )
    for index, (ax, (metric, title, ylim)) in enumerate(zip(axes, specs, strict=True)):
        _encounter_series(ax, current, ci_map, metric)
        ax.set_ylim(*ylim); ax.set_ylabel(title)
        apply_training_exposure_axis(ax)
        style_axes(ax)
        ax.text(.955, .055, f"({chr(65 + index)})", transform=ax.transAxes, ha="right", va="bottom", fontsize=10.2, weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Current-encounter rollout usability and task score", y=.985)
    fig.subplots_adjust(wspace=.18, bottom=.18, top=.90)
    primary = _record(
        root, "core/02_current_encounter_learning", "Current-encounter rollout usability and task score",
        "Panel A is usable/requested rollout fraction on the reviewed 0.75-0.95 display range. Panel B is macro task score on 0.25-0.60. Supported intervals are the prespecified case-clustered bootstrap; display limits do not alter estimates.", fig,
    )

    # 4b: the two related F1 estimands deserve one shared, zero-gutter panel.
    f1fig, f1axes = plt.subplots(1, 2, figsize=(10.3, 4.15), sharex=True, sharey=True)
    f1specs = (
        ("end_to_end_macro_case_f1", "End-to-end"),
        ("conditional_macro_case_f1", "Conditional usable"),
    )
    for index, (ax, (metric, title)) in enumerate(zip(f1axes, f1specs, strict=True)):
        _encounter_series(ax, current, ci_map, metric)
        ax.set_ylim(.30, .65)
        apply_training_exposure_axis(ax)
        if index == 0:
            ax.set_ylabel("F1")
        else:
            ax.tick_params(axis="y", labelleft=False)
        style_axes(ax)
        if index == 0:
            ax.spines["right"].set_visible(False)
        else:
            ax.spines["left"].set_visible(False)
            ax.spines["right"].set_visible(True); ax.spines["right"].set_linewidth(.8)
        ax.spines["top"].set_visible(True); ax.spines["top"].set_linewidth(.8)
        ax.text(
            .94, .065, f"({chr(65 + index)}) {title}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.0, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .68, "pad": 1.5},
        )
    f1handles, f1labels = f1axes[0].get_legend_handles_labels()
    f1fig.legend(f1handles, f1labels, loc="lower center", ncol=4, frameon=False)
    f1fig.suptitle("Current-encounter clinical-content F1", y=.985)
    f1fig.subplots_adjust(wspace=0, bottom=.19, top=.89)
    f1png, f1pdf = save_figure(f1fig, root, "core/02_current_encounter_f1")
    primary["alternates"] = [{"label": "clinical-content F1 definitions", "png": f1png, "pdf": f1pdf}]
    primary["ci_note"] += " The separately lettered companion view places end-to-end and conditional-usable macro case F1 on a shared 0.30-0.65 y-axis with no inter-panel gutter."
    return primary


# ---------------------------------------------------------------------------
# Figure 5: the same zero-gutter outer-frame grammar as Figures 6/7.
# ---------------------------------------------------------------------------
def performance_vs_training_loss(frame: Any, training: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not training:
        return None
    panels = _v8._downstream_rows(frame)
    fig, axes = plt.subplots(2, 2, figsize=(10.35, 7.0), sharex=True)
    any_point = False; all_exposures: list[float] = []; bottom_values: list[float] = []
    for panel_index, (ax, (title, ylabel, rows)) in enumerate(zip(axes.flat, panels, strict=True)):
        for model in MODEL_ORDER:
            current = sorted(
                [row for row in rows if str(row.get("model_label")) == model],
                key=lambda row: float(row.get("exposure_fraction") or 0),
            )
            xx: list[float] = []; yy: list[float] = []; exposures: list[float] = []
            for row in current:
                loss = _v8._training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
                estimate = finite(row.get("estimate")); exposure = finite(row.get("exposure_fraction"))
                if loss is None or estimate is None or exposure is None:
                    continue
                xx.append(float(loss)); yy.append(float(estimate)); exposures.append(100.0 * exposure)
            if not xx:
                continue
            any_point = True; all_exposures.extend(exposures)
            if panel_index >= 2: bottom_values.extend(yy)
            ax.plot(xx, yy, color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, alpha=.84)
            for x, y, exposure in zip(xx, yy, exposures, strict=True):
                ax.plot([x], [y], linestyle="None", color=MODEL_COLORS[model], marker=_v8.EXPOSURE_MARKER[_v8._nearest_exposure(exposure)], markersize=4.2)
        if panel_index % 2 == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.text(
            .94, .065, f"({chr(65 + panel_index)}) {title}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.8, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .68, "pad": 1.5},
        )
        style_axes(ax)
        if panel_index < 2:
            ax.spines["top"].set_visible(True); ax.spines["top"].set_linewidth(.8)
        if panel_index % 2 == 1:
            ax.spines["right"].set_visible(True); ax.spines["right"].set_linewidth(.8)
    if not any_point:
        plt.close(fig); return None
    for ax in axes[0, :]: ax.set_ylim(.60, .90)
    finite_bottom = np.asarray(bottom_values, dtype=float); finite_bottom = finite_bottom[np.isfinite(finite_bottom)]
    if finite_bottom.size:
        lo, hi = float(finite_bottom.min()), float(finite_bottom.max()); pad = max(.03, .10 * max(hi - lo, .05))
        for ax in axes[1, :]: ax.set_ylim(lo - pad, hi + pad)
    finite_losses = [
        _v8._training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
        for _title, _ylabel, rows in panels for row in rows
    ]
    finite_losses = [float(v) for v in finite_losses if v is not None and np.isfinite(v)]
    if finite_losses:
        left, right = max(finite_losses) + .02, min(finite_losses) - .02
        for ax in axes.flat: ax.set_xlim(left, right)
    for ax in axes[1, :]: ax.set_xlabel("Training NLL")
    model_legend = fig.legend(handles=_v8._model_color_handles(), loc="lower left", bbox_to_anchor=(.07, .005), ncol=4, frameon=False, title="Model")
    fig.add_artist(model_legend)
    fig.legend(handles=_v8._checkpoint_handles(all_exposures), loc="lower right", bbox_to_anchor=(.98, .005), ncol=4, frameon=False, title="Checkpoint marker")
    fig.suptitle("Downstream performance vs training NLL", y=.99)
    fig.subplots_adjust(wspace=0, hspace=0, bottom=.18, top=.94)
    return _record(
        root, "core/02b_downstream_vs_training_loss", "Downstream performance vs training loss",
        "Frozen downstream checkpoints are joined to persisted training-loss logs from the same run. Lower training NLL is to the right. Model is color and nearest scientific exposure checkpoint is marker shape. Top-row AUROCs share 0.60-0.90; bottom-row F1/Brier skill share one data-driven y scale. The four panels use the same zero-gutter, suppressed-right-y-label, completed top/right outer-frame convention as Figures 6/7.", fig,
    )


# ---------------------------------------------------------------------------
# Figures 8/9/11 refinements.
# ---------------------------------------------------------------------------
def _outline_axes(ax: Any) -> None:
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor="0.20", linewidth=.72, zorder=10, clip_on=False))


def _history_effect_variant(
    effects: list[dict[str, Any]], root: Path, *, key: str,
    order: Sequence[str], flip_wrong_vs_none: bool,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not effects:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.65, 7.55), sharex=True)
    for panel_index, (ax, effect) in enumerate(zip(axes.flat, order, strict=True)):
        panel_title, equation = HISTORY_EFFECTS[effect]
        flipped = effect == "wrong_history_interference" and flip_wrong_vs_none
        if flipped:
            equation = "NLL(no prior history) − NLL(wrong-patient history)"
        else:
            equation = str(equation).replace(" - ", " − ")
        for model in MODEL_ORDER:
            rows = sorted(
                [row for row in effects if row.get("model_label") == model and row.get("effect_name") == effect],
                key=lambda row: float(row.get("exposure_fraction") or 0),
            )
            if not rows: continue
            estimates = [float(row["effect"]) for row in rows]
            lower = [finite(row.get("ci_lower")) for row in rows]; upper = [finite(row.get("ci_upper")) for row in rows]
            if flipped:
                estimates = [-value for value in estimates]
                old_lower, old_upper = lower, upper
                lower = [None if value is None else -value for value in old_upper]
                upper = [None if value is None else -value for value in old_lower]
            exposure = [100.0 * float(row["exposure_fraction"]) for row in rows]
            plot_with_ci(ax, x=model_offset_x(exposure, model), y=estimates, lower=lower, upper=upper, color=MODEL_COLORS[model], marker=None, label=model, capsize=0)
        ax.set_ylabel("Clinical-token ΔNLL")
        ax.set_title(f"({chr(65 + panel_index)}) {panel_title}\n{equation}", loc="center", fontsize=9.2, weight="bold", pad=8)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        style_axes(ax); zero_on_horizontal_axis(ax, xlabel_y=-.17 if panel_index >= 2 else -.12); _outline_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Patient-history ablation effects", y=.995)
    fig.subplots_adjust(wspace=.16, hspace=.28, bottom=.12, top=.88)
    return _record(root, key, "Patient-history ablation effects", "Controlled history ablations preserve patient header, temporal bridge, and target encounter while changing prior context. Effect names/equations are centered above each panel. Native paired-case 95% bootstrap intervals are shown, y=0 remains the scientific reference axis, and a thin complete panel outline preserves the top/right/bottom frame even when the x-axis spine is moved to y=0.", fig)


def _normalized_history_depth(depth: list[dict[str, Any]], root: Path, target_exposure: float = 1.0) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not depth: return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2)); any_rows = False
    offsets = {"SEEK-T": -.18, "SEEK-S": -.06, "SEEK-M": .06, "SEEK-L": .18}
    for model in MODEL_ORDER:
        rows = [row for row in depth if row.get("model_label") == model]
        if not rows: continue
        exposures = sorted({float(row["exposure_fraction"]) for row in rows})
        nearest = min(exposures, key=lambda exposure: abs(exposure - float(target_exposure)))
        if abs(nearest - float(target_exposure)) > .03: continue
        rows = [row for row in rows if abs(float(row["exposure_fraction"]) - nearest) < 1e-9]
        full_rows = [row for row in rows if str(row.get("condition")) in {"true_history", "full_history"} and finite(row.get("mean_nll")) is not None]
        if not full_rows: continue
        full_nll = float(full_rows[0]["mean_nll"])
        if not np.isfinite(full_nll) or full_nll <= 0: continue
        prepared: list[tuple[float, float]] = []
        for row in rows:
            x = finite(row.get("requested_prior_encounters"))
            if x is None: x = finite(row.get("mean_prior_encounters_included"))
            mean_nll = finite(row.get("mean_nll"))
            if x is None or x > 10.5 or mean_nll is None: continue
            prepared.append((float(x), 100.0 * (float(mean_nll) - full_nll) / full_nll))
        prepared.sort(key=lambda item: item[0])
        if not prepared: continue
        any_rows = True
        ax.plot([x + offsets[model] for x, _ in prepared], [y for _, y in prepared], color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, label=model)
    if not any_rows:
        plt.close(fig); return None
    ax.set_xlim(-.7, 10.7); ax.set_xticks([0, 1, 3, 5, 10]); ax.set_xlabel("Prior encounters retained")
    ax.set_ylabel("NLL excess vs full history (%)"); ax.set_title("Normalized history-depth response at matched 100% exposure")
    style_axes(ax); zero_on_horizontal_axis(ax); ax.legend(frameon=False, loc="upper right"); fig.tight_layout()
    return _record(root, "history/06_history_depth_response_normalized", "Normalized history-depth response", "For each model at its checkpoint nearest 100% exposure, the plotted quantity is 100 × [NLL(condition) − NLL(full history)] / NLL(full history). This is a deterministic point-estimate normalization. A ratio confidence interval is intentionally not fabricated from the existing penalty interval because the denominator is jointly estimated on the same cases.", fig)


def _normalized_incremental(incremental: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not incremental: return None
    transition_order: list[str] = []
    for row in incremental:
        transition = f"{row.get('from_depth_label')}→{row.get('to_depth_label')}"
        if transition not in transition_order: transition_order.append(transition)
    colors = plt.get_cmap("viridis")(np.linspace(.15, .85, max(1, len(transition_order))))
    fig, axes = plt.subplots(2, 2, figsize=(10.35, 7.2), sharex=True, sharey=True)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        rows = [row for row in incremental if row.get("model_label") == model]
        exposures = sorted({float(row["exposure_fraction"]) for row in rows}); x = np.arange(len(exposures), dtype=float)
        matrix = np.zeros((len(transition_order), len(exposures)), dtype=float)
        for exposure_index, exposure in enumerate(exposures):
            lookup = {f"{row.get('from_depth_label')}→{row.get('to_depth_label')}": row for row in rows if abs(float(row["exposure_fraction"]) - exposure) < 1e-9}
            for transition_index, transition in enumerate(transition_order):
                row = lookup.get(transition)
                if row is not None and row.get("nll_improvement") is not None: matrix[transition_index, exposure_index] = float(row["nll_improvement"])
        totals = matrix.sum(axis=0); valid = np.abs(totals) > 1e-12
        matrix[:, valid] = matrix[:, valid] / totals[valid]; matrix[:, ~valid] = 0.0
        positive = np.zeros(len(exposures)); negative = np.zeros(len(exposures))
        for transition_index, transition in enumerate(transition_order):
            values = matrix[transition_index]; bottoms = np.where(values >= 0, positive, negative)
            ax.bar(x, values, bottom=bottoms, width=.70, color=colors[transition_index], label=transition, linewidth=.35)
            positive += np.where(values >= 0, values, 0); negative += np.where(values < 0, values, 0)
        ax.set_xticks(x, [f"{100 * exposure:.0f}%" for exposure in exposures])
        if panel_index >= 2: ax.set_xlabel("Training exposure")
        if panel_index % 2 == 0: ax.set_ylabel("Share of 0→full gain")
        else: ax.tick_params(axis="y", labelleft=False)
        style_axes(ax); zero_on_horizontal_axis(ax, xlabel_y=-.16 if panel_index >= 2 else -.12)
        ax.text(.90, .08, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes, ha="center", va="bottom", color=MODEL_COLORS[model], fontsize=9.2, weight="bold", bbox={"facecolor": "white", "edgecolor": "none", "alpha": .72, "pad": 2.0})
    handles, labels = axes[0, 0].get_legend_handles_labels(); fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)), frameon=False, fontsize=8)
    fig.suptitle("Normalized incremental history benefit", y=.99); fig.subplots_adjust(wspace=.04, hspace=.11, bottom=.14, top=.93)
    return _record(root, "history/07b_history_depth_incremental_normalized", "Normalized incremental history benefit", "Each paired incremental NLL improvement is divided by the summed successive 0→full improvement for that model/checkpoint. Model labels retain their bottom-right vertical position and are horizontally centered at 90% of axes width.", fig)


def history_figures(effects: list[dict[str, Any]], depth: list[dict[str, Any]], incremental: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    inherited = _v10.history_figures(effects, depth, incremental, root)
    primary = _history_effect_variant(effects, root, key="history/05_history_effects", order=("useful_history_gain", "long_range_history_benefit", "wrong_history_interference", "patient_specificity"), flip_wrong_vs_none=True)
    alternate = _history_effect_variant(effects, root, key="history/05_history_effects_original_order", order=("useful_history_gain", "patient_specificity", "wrong_history_interference", "long_range_history_benefit"), flip_wrong_vs_none=False)
    if primary is not None and alternate is not None:
        primary["alternates"] = [{"label": "original contrast order/sign", "png": alternate["png"], "pdf": alternate["pdf"]}]
    depth_primary = _v10._history_depth_figure(depth, root, 1.0)
    depth_normalized = _normalized_history_depth(depth, root, 1.0)
    if depth_primary is not None and depth_normalized is not None:
        depth_primary["alternates"] = [{"label": "normalized NLL percent error", "png": depth_normalized["png"], "pdf": depth_normalized["pdf"]}]
        depth_primary["ci_note"] += " A separately lettered alternate reports NLL excess as a percent of full-history NLL."
    replacements = {
        "history/05_history_effects": primary,
        "history/06_history_depth_response": depth_primary,
        "history/07b_history_depth_incremental_normalized": _normalized_incremental(incremental, root),
    }
    output: list[dict[str, Any]] = []; seen: set[str] = set()
    for record in inherited:
        key = str(record["key"]); replacement = replacements.get(key)
        if replacement is not None: output.append(replacement); seen.add(key)
        else: output.append(record)
    for key, replacement in replacements.items():
        if replacement is not None and key not in seen: output.append(replacement)
    return output


# Figures 6/7 and systems retain the accepted v10 implementations.
token_decomposition = _v10.token_decomposition
token_families = _v10.token_families
evaluation_systems = _v10.evaluation_systems
