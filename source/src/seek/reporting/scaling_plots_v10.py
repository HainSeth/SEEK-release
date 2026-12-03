"""v10 core/history presentation refinements from manuscript visual review."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import seek.reporting.scaling_plots_v8 as _v8
import seek.reporting.scaling_plots_v9 as _v9
from seek.reporting.scaling_plots_revision import (
    FAMILY_STYLES,
    HISTORY_EFFECTS,
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    WITHIN_MODEL_STYLES,
)
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    DEFAULT_LINEWIDTH,
    DEFAULT_MARKERSIZE,
    apply_training_exposure_axis,
    black_style_handles,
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
# Figure 3: keep 0.5-1.5, put legend inside upper-right plot area.
# ---------------------------------------------------------------------------
def _training_loss_plot(
    rows: list[dict[str, Any]], root: Path, *, models: Sequence[str], key: str, title: str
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
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.13, linewidth=.60)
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
    ax.legend(frameon=False, loc="upper right", ncol=1)
    fig.tight_layout()
    return _record(
        root,
        key,
        title,
        "Trainer metrics.jsonl values are plotted directly. Faint traces are raw logged optimization windows and the emphasized trace is a five-log moving average. The displayed 0.5-1.5 NLL range resolves the common training regime. Training minibatch logs are not assigned pseudo-confidence intervals.",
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
        primary["alternates"] = [
            {"label": "without SEEK-T", "png": alternate["png"], "pdf": alternate["pdf"]}
        ]
    return primary


# Figure 5 remains the reviewed v9 implementation.
performance_vs_training_loss = _v9.performance_vs_training_loss


# ---------------------------------------------------------------------------
# Figure 4: widen A to 0.75-1.00 so upper CIs/points cannot clip.
# ---------------------------------------------------------------------------
def encounter_learning(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    specs = (
        ("usable_fraction", "Usable rollout fraction", (.75, 1.00)),
        ("macro_task_score", "Macro task score", (.25, .60)),
        ("end_to_end_macro_case_f1", "End-to-end macro case F1", (.30, .65)),
        ("conditional_macro_case_f1", "Conditional-usable macro case F1", (.30, .65)),
    )
    current = frame.filter(pl.col("evaluation_type") == "encounter_completion")
    if current.height == 0:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.35), sharex=True)
    for panel_index, (ax, (metric, ylabel, ylim)) in enumerate(zip(axes.flat, specs, strict=True)):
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
                color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model, capsize=0,
            )
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        style_axes(ax)
        ax.text(
            .955, .055, f"({chr(65 + panel_index)})", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=10.5, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .62, "pad": 1.6},
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Current-encounter completion", y=.985)
    fig.subplots_adjust(wspace=.18, hspace=.14, bottom=.11, top=.93)
    return _record(
        root, "core/02_current_encounter_learning", "Current-encounter completion",
        "The frozen current-encounter cohort requests 32 continuations per case. Usable rollout fraction is usable/requested continuations that reach a scoreable completion. Macro task score combines conditional clinical-content accuracy with usable/requested coverage; end-to-end macro case F1 retains clinically scoreable cases with no usable completion as zero, whereas conditional-usable macro F1 includes only cases with defined usable output. Supported intervals are the prespecified case-clustered bootstrap. Reviewed display ranges are A 0.75-1.00, B 0.25-0.60, and C/D 0.30-0.65.",
        fig,
    )


# ---------------------------------------------------------------------------
# Figures 6/7: one frameless-interior 2x2 convention, no right-column y labels.
# ---------------------------------------------------------------------------
def _token_panel(
    *, frame: Any, ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    styles: Mapping[str, tuple[str, Any, str]], root: Path, key: str, title: str,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter(pl.col("evaluation_type") == "token_loss")
    if current.height == 0 or not ci_map:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.05), sharex=True, sharey=True)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        mf = current.filter(pl.col("model_label") == model)
        runs = mf.get_column("run_name").drop_nulls().unique().to_list()
        if not runs:
            continue
        run = str(runs[0])
        steps = sorted(int(value) for value in mf.get_column("artifact_step").drop_nulls().unique().to_list())
        for metric, (label, linestyle, marker) in styles.items():
            values = []
            for step in steps:
                ci = ci_map.get((run, step, metric))
                exposure = mf.filter(pl.col("artifact_step") == step).get_column("exposure_fraction").drop_nulls().to_list()
                if ci is not None and exposure:
                    values.append((100.0 * float(exposure[0]), ci))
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
            .895, .90, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes,
            va="top", ha="right", color=MODEL_COLORS[model], fontsize=9.6, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .58, "pad": 1.5},
        )
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
        else:
            ax.tick_params(axis="y", labelleft=False)
        style_axes(ax)
        if panel_index < 2:
            ax.spines["top"].set_visible(True); ax.spines["top"].set_linewidth(.8)
        if panel_index % 2 == 1:
            ax.spines["right"].set_visible(True); ax.spines["right"].set_linewidth(.8)
    legend_styles = [(label, linestyle, marker) for label, linestyle, marker in styles.values()]
    fig.legend(
        handles=black_style_handles(legend_styles), loc="lower center",
        ncol=min(5, len(legend_styles)), frameon=False, bbox_to_anchor=(.5, .01),
    )
    fig.suptitle(title, y=.99)
    fig.subplots_adjust(wspace=0, hspace=0, bottom=.13, top=.93)
    return _record(
        root, key, title,
        "All four model panels share x/y scales, have no interior gutter, suppress redundant right-column y tick labels, and complete the darker top/right outer border. Within-model series use shared black-legend line/marker encodings; confidence intervals are native packed-window bootstrap 95% intervals.",
        fig,
    )


def token_decomposition(frame: Any, token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], root: Path) -> dict[str, Any] | None:
    return _token_panel(
        frame=frame, ci_map=token_ci, styles=WITHIN_MODEL_STYLES, root=root,
        key="token/03_decomposition_by_model", title="Clinical vs structural token-loss decomposition",
    )


def token_families(frame: Any, family_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], root: Path) -> dict[str, Any] | None:
    return _token_panel(
        frame=frame, ci_map=family_ci, styles=FAMILY_STYLES, root=root,
        key="token/04_family_nll_by_model", title="Clinical token-family sequence modeling",
    )


# ---------------------------------------------------------------------------
# Figure 8: standard above-plot titles/equations, preserving primary/alternate math.
# ---------------------------------------------------------------------------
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
        ax.set_title(f"({chr(65 + panel_index)}) {panel_title}", loc="left", fontsize=9.8, weight="bold", pad=18)
        ax.text(0.0, 1.015, equation, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.9)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        style_axes(ax)
        zero_on_horizontal_axis(ax, xlabel_y=-.17 if panel_index >= 2 else -.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Patient-history ablation effects", y=.995)
    fig.subplots_adjust(wspace=.16, hspace=.30, bottom=.12, top=.88)
    return _record(
        root, key, "Patient-history ablation effects",
        "Controlled history ablations preserve the patient header and temporal bridge while changing only prior context. Panel titles and their exact equations are restored to the conventional area above each plotting field. Native paired-case 95% bootstrap intervals are shown and y=0 is the visible null reference.", fig,
    )


def _history_depth_figure(depth: list[dict[str, Any]], root: Path, target_exposure: float = 1.0) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not depth:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    full_means: list[tuple[str, float]] = []
    any_rows = False
    offsets = {"SEEK-T": -.18, "SEEK-S": -.06, "SEEK-M": .06, "SEEK-L": .18}
    used_exposures: list[float] = []
    for model in MODEL_ORDER:
        rows = [row for row in depth if row.get("model_label") == model]
        if not rows:
            continue
        exposures = sorted({float(row["exposure_fraction"]) for row in rows})
        nearest = min(exposures, key=lambda exposure: abs(exposure - float(target_exposure)))
        if abs(nearest - float(target_exposure)) > .03:
            continue
        used_exposures.append(nearest)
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
    ax.set_title("History-depth response at matched 100% exposure")
    style_axes(ax); zero_on_horizontal_axis(ax); ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    full_text = "; ".join(f"{model} {value:.1f}" for model, value in full_means)
    actual = sorted({round(100 * value, 1) for value in used_exposures})
    return _record(
        root, "history/06_history_depth_response", "History-depth response",
        "At the checkpoint nearest 100% training exposure for each model, the evaluator truncates prior history to 0, 1, 3, 5, or 10 encounters while holding the current target fixed. Each point is paired clinical-token NLL penalty relative to full history. Native paired-case 95% bootstrap intervals are shown. Actual matched exposures used: " + ", ".join(f"{value:g}%" for value in actual) + ". Mean full-history prior-encounter depths: " + (full_text or "unavailable") + ".",
        fig,
    )


def _normalized_incremental(
    incremental: list[dict[str, Any]], root: Path,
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
    fig, axes = plt.subplots(2, 2, figsize=(10.35, 7.2), sharex=True, sharey=True)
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
            ax.set_ylabel("Share of 0→full gain")
        else:
            ax.tick_params(axis="y", labelleft=False)
        style_axes(ax); zero_on_horizontal_axis(ax, xlabel_y=-.16 if panel_index >= 2 else -.12)
        ax.text(
            .94, .08, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes,
            ha="center", va="bottom", color=MODEL_COLORS[model], fontsize=9.2, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .72, "pad": 2.0},
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)), frameon=False, fontsize=8)
    fig.suptitle("Normalized incremental history benefit", y=.99)
    fig.subplots_adjust(wspace=.04, hspace=.11, bottom=.14, top=.93)
    return _record(
        root, "history/07b_history_depth_incremental_normalized", "Normalized incremental history benefit",
        "Each paired incremental NLL improvement is divided by the sum of successive 0→full increments for the same model/checkpoint. Model labels remain in the bottom-right plotting field and are centered horizontally at 94% of the axes width.", fig,
    )


def history_figures(
    effects: list[dict[str, Any]], depth: list[dict[str, Any]],
    incremental: list[dict[str, Any]], root: Path,
) -> list[dict[str, Any]]:
    inherited = _v9.history_figures(effects, depth, incremental, root)
    primary = _history_effect_variant(
        effects, root, key="history/05_history_effects",
        order=("useful_history_gain", "long_range_history_benefit", "wrong_history_interference", "patient_specificity"),
        flip_wrong_vs_none=True,
    )
    alternate = _history_effect_variant(
        effects, root, key="history/05_history_effects_original_order",
        order=("useful_history_gain", "patient_specificity", "wrong_history_interference", "long_range_history_benefit"),
        flip_wrong_vs_none=False,
    )
    if primary is not None and alternate is not None:
        primary["alternates"] = [
            {"label": "original contrast order/sign", "png": alternate["png"], "pdf": alternate["pdf"]}
        ]
    replacements = {
        "history/05_history_effects": primary,
        "history/06_history_depth_response": _history_depth_figure(depth, root, 1.0),
        "history/07b_history_depth_incremental_normalized": _normalized_incremental(incremental, root),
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


# Evaluation systems retains the reviewed v9 marker-shape implementation.
evaluation_systems = _v9.evaluation_systems
