"""v9 presentation refinements from the next manuscript review pass.

This module changes reporting only.  It deliberately reuses the frozen
statistics/artifacts from v8 and tightens panel limits, panel labels, and outer
frame conventions requested during visual review.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import seek.reporting.scaling_plots_v8 as _v8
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


# Figure 3 is already on the requested 0.5-1.5 range in v8.
training_loss_figure = _v8.training_loss_figure


# ---------------------------------------------------------------------------
# Figure 4: current encounter, reviewed fixed panel limits.
# ---------------------------------------------------------------------------
def encounter_learning(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    specs = (
        ("usable_fraction", "Usable rollout fraction", (.75, .90)),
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
                color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model,
                capsize=0,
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
        root,
        "core/02_current_encounter_learning",
        "Current-encounter completion",
        "The frozen current-encounter cohort requests 32 continuations per case. Usable rollout fraction is usable/requested continuations that reach a scoreable current-encounter completion. Macro task score combines conditional clinical-content accuracy with usable/requested coverage, so structural failures contribute zero. End-to-end macro case F1 retains every clinically scoreable case and assigns zero when no usable completion exists; conditional-usable macro F1 includes only cases with a defined usable completion. Supported intervals are the prespecified case-clustered bootstrap. Reviewed display limits are 0.75-0.90 for usable fraction, 0.25-0.60 for macro task score, and 0.30-0.65 for both F1 panels; these limits change presentation only.",
        fig,
    )


# ---------------------------------------------------------------------------
# Figure 5: fixed AUROC range, shared bottom-row scale retained.
# ---------------------------------------------------------------------------
def performance_vs_training_loss(frame: Any, training: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not training:
        return None
    panels = _v8._downstream_rows(frame)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.05), sharex=True)
    all_exposures: list[float] = []
    any_point = False
    bottom_values: list[float] = []
    for panel_index, (ax, (title, ylabel, rows)) in enumerate(zip(axes.flat, panels, strict=True)):
        for model in MODEL_ORDER:
            current = sorted(
                [row for row in rows if str(row.get("model_label")) == model],
                key=lambda row: float(row.get("exposure_fraction") or 0),
            )
            xx: list[float] = []
            yy: list[float] = []
            exposures: list[float] = []
            for row in current:
                loss = _v8._training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
                estimate = finite(row.get("estimate")); exposure = finite(row.get("exposure_fraction"))
                if loss is None or estimate is None or exposure is None:
                    continue
                xx.append(float(loss)); yy.append(float(estimate)); exposures.append(100.0 * exposure)
            if not xx:
                continue
            any_point = True
            all_exposures.extend(exposures)
            if panel_index >= 2:
                bottom_values.extend(yy)
            ax.plot(xx, yy, color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, alpha=.82)
            for x, y, exposure in zip(xx, yy, exposures, strict=True):
                ax.plot(
                    [x], [y], linestyle="None", color=MODEL_COLORS[model],
                    marker=_v8.EXPOSURE_MARKER[_v8._nearest_exposure(exposure)],
                    markersize=DEFAULT_MARKERSIZE + .1,
                )
        if panel_index % 2 == 0:
            ax.set_ylabel(ylabel)
        ax.text(
            .955, .055, f"({chr(65 + panel_index)}) {title}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.9, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .68, "pad": 1.8},
        )
        style_axes(ax)
    if not any_point:
        plt.close(fig)
        return None

    # Reviewed AUROC range for both top-row panels.
    for ax in axes[0, :]:
        ax.set_ylim(.60, .90)

    # F1 and Brier skill are on comparable ranges; keep one common data-driven scale.
    finite_bottom = np.asarray(bottom_values, dtype=float)
    finite_bottom = finite_bottom[np.isfinite(finite_bottom)]
    if finite_bottom.size:
        lo, hi = float(finite_bottom.min()), float(finite_bottom.max())
        pad = max(.03, .10 * max(hi - lo, .05))
        for ax in axes[1, :]:
            ax.set_ylim(lo - pad, hi + pad)

    finite_losses = [
        _v8._training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
        for _title, _ylabel, rows in panels for row in rows
    ]
    finite_losses = [float(value) for value in finite_losses if value is not None and np.isfinite(value)]
    if finite_losses:
        left, right = max(finite_losses) + .02, min(finite_losses) - .02
        for ax in axes.flat:
            ax.set_xlim(left, right)
    for ax in axes[1, :]:
        ax.set_xlabel("Training NLL")

    legend_models = fig.legend(
        handles=_v8._model_color_handles(), loc="lower left", bbox_to_anchor=(.08, .005),
        ncol=4, frameon=False, title="Model (color)",
    )
    fig.add_artist(legend_models)
    fig.legend(
        handles=_v8._checkpoint_handles(all_exposures), loc="lower right", bbox_to_anchor=(.97, .005),
        ncol=4, frameon=False, title="Nearest evaluation checkpoint (marker)",
    )
    fig.suptitle("Downstream performance vs training NLL", y=.99)
    fig.subplots_adjust(wspace=.08, hspace=.08, bottom=.18, top=.94)
    return _record(
        root,
        "core/02b_downstream_vs_training_loss",
        "Downstream performance vs training loss",
        "Each frozen downstream evaluation checkpoint is joined to the nearest persisted trainer-loss log from the same run. Training NLL decreases to the right. Model identity is color and nearest scientific exposure checkpoint is marker shape, with checkpoint markers shown in black in the shared legend. The short- and long-horizon AUROC panels share the reviewed 0.60-0.90 y-axis; current-encounter F1 and next-encounter Brier skill share a common data-driven y-axis. Across-task mean AUROCs are descriptive summaries and therefore do not receive pseudo-confidence intervals.",
        fig,
    )


# ---------------------------------------------------------------------------
# Figures 6/7: one common 2x2 token-panel style.
# ---------------------------------------------------------------------------
def _token_panel(
    *,
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    styles: Mapping[str, tuple[str, Any, str]],
    root: Path,
    key: str,
    title: str,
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
        run = str(runs[0]); steps = sorted(int(v) for v in mf.get_column("artifact_step").drop_nulls().unique().to_list())
        for metric, (label, linestyle, marker) in styles.items():
            values = []
            for step in steps:
                ci = ci_map.get((run, step, metric))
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
        # Equal top/right inset in every panel; this also moves A left from v8.
        ax.text(
            .90, .90, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes,
            va="top", ha="right", color=MODEL_COLORS[model], fontsize=9.6, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .58, "pad": 1.5},
        )
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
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
        "All four model panels share x/y scales and the same outer-frame/label-inset convention. Within-model series are encoded redundantly by black-legend line style and marker shape. Error bars are native packed-window bootstrap 95% intervals and are capless.",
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
# Figure 8: retain v8 order/sign variants but restore the original panel titles.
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
            equation = "NLL(no prior history) - NLL(wrong-patient history)"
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
                estimates = [-v for v in estimates]
                old_lower, old_upper = lower, upper
                lower = [None if v is None else -v for v in old_upper]
                upper = [None if v is None else -v for v in old_lower]
            exposure = [100.0 * float(row["exposure_fraction"]) for row in rows]
            plot_with_ci(
                ax, x=model_offset_x(exposure, model), y=estimates,
                lower=lower, upper=upper, color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model], label=model, capsize=0,
            )
        ax.set_ylabel("Clinical-token delta NLL")
        # Restore the original semantic title even when C's sign is flipped.
        ax.text(.04, .94, f"({chr(65 + panel_index)}) {panel_title}", transform=ax.transAxes, ha="left", va="top", fontsize=9.2, weight="bold")
        ax.text(.04, .865, equation, transform=ax.transAxes, ha="left", va="top", fontsize=8.0)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        style_axes(ax); zero_on_horizontal_axis(ax, xlabel_y=-.17 if panel_index >= 2 else -.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Patient-history ablation effects", y=.99)
    fig.subplots_adjust(wspace=.16, hspace=.18, bottom=.12, top=.93)
    return _record(
        root, key, "Patient-history ablation effects",
        "Controlled history ablations preserve the patient header and temporal bridge while changing only prior longitudinal context. Panel titles retain the original effect names. Every panel prints its exact NLL contrast; in the primary alternate ordering, wrong-history interference is displayed with the requested reversed sign while retaining its semantic title. Error bars are native paired-case 95% bootstrap intervals and zero is the visible null-reference axis.",
        fig,
    )


def history_figures(
    effects: list[dict[str, Any]], depth: list[dict[str, Any]],
    incremental: list[dict[str, Any]], root: Path,
) -> list[dict[str, Any]]:
    # Let v8 render depth/incremental figures, then replace only Figure 8.
    inherited = _v8.history_figures(effects, depth, incremental, root)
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
        primary["alternates"] = [{"label": "original contrast order/sign", "png": alternate["png"], "pdf": alternate["pdf"]}]
    output: list[dict[str, Any]] = []
    replaced = False
    for record in inherited:
        if str(record["key"]) == "history/05_history_effects" and primary is not None:
            output.append(primary); replaced = True
        else:
            output.append(record)
    if primary is not None and not replaced:
        output.append(primary)
    return output


# Unchanged reviewed v8 systems figure.
evaluation_systems = _v8.evaluation_systems
