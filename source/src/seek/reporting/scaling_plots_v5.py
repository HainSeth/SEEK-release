"""Presentation revisions driven by the annotated v4 SEEK review packet.

This module intentionally overrides plotting functions without changing any
frozen evaluation semantics.  It also reconstructs a distributional v1.1
rollout-convergence view from retained compact rollout artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_plots_revision import (
    EVALUATION_STAGE_STYLES,
    FAMILY_STYLES,
    HISTORY_EFFECTS,
    LONG_OUTCOMES,
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    SHORT_OUTCOMES,
    WITHIN_MODEL_STYLES,
    _completed_evaluation_records,
    _matched,
    _metric_ylim,
)
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    apply_training_exposure_axis,
    black_style_handles,
    plot_with_ci,
    save_figure,
    style_axes,
)


FUTURE_METRICS_V5 = (
    ("auroc", "AUROC", "higher", .5, 1.0),
    ("auprc", "AUPRC", "higher", 0.0, 1.0),
    ("brier_skill_score", "Brier skill", "higher", None, None),
    ("brier_score", "Brier score", "lower", 0.0, None),
    ("expected_calibration_error", "ECE", "lower", 0.0, None),
    ("coverage_fraction", "Coverage", "higher", 0.0, 1.0),
)


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any) -> dict[str, str]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note}


def _panel_label_right(ax: Any, index: int, model: str) -> None:
    ax.text(
        .98,
        .97,
        f"({chr(65 + index)}) {model}",
        transform=ax.transAxes,
        va="top",
        ha="right",
        color=MODEL_COLORS[model],
        fontsize=10.5,
        fontweight="bold",
    )


def _plot_nll_models(frame: Any, token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], ax: Any, models: Sequence[str]) -> bool:
    import polars as pl

    current = frame.filter(
        (pl.col("evaluation_type") == "token_loss")
        & (pl.col("metric") == "overall_nll")
    )
    any_rows = False
    for model in models:
        rows = current.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
        if not rows:
            continue
        any_rows = True
        cis = [
            token_ci.get((str(row["run_name"]), int(row["artifact_step"]), "overall_nll"))
            for row in rows
        ]
        exposure = [100 * float(row["exposure_fraction"]) for row in rows]
        plot_with_ci(
            ax,
            x=exposure,
            y=[float(row["estimate"]) for row in rows],
            lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
            upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            label=model,
            capsize=4.5,
        )
    return any_rows


def nll_learning(frame: Any, token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], root: Path) -> dict[str, str] | None:
    """Primary held-out loss view plus an S/M/L-only alternate for close scaling."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    if not _plot_nll_models(frame, token_ci, ax, MODEL_ORDER):
        plt.close(fig)
        return None
    ax.set_ylabel("Held-out NLL")
    ax.set_title("Held-out token loss vs training exposure")
    apply_training_exposure_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    record = _record(
        root,
        "core/01_heldout_nll_learning",
        "Held-out token loss vs training exposure",
        "95% packed-window bootstrap CIs where available. Models are plotted at their exact scientific exposure values (no x jitter); visible caps make the common exposure checkpoints explicit.",
        fig,
    )

    alt, alt_ax = plt.subplots(figsize=(8.2, 5.2))
    if _plot_nll_models(frame, token_ci, alt_ax, ("SEEK-S", "SEEK-M", "SEEK-L")):
        alt_ax.set_ylabel("Held-out NLL")
        alt_ax.set_title("Held-out token loss - SEEK-S/M/L only")
        apply_training_exposure_axis(alt_ax)
        style_axes(alt_ax)
        alt_ax.legend(frameon=False)
        alt.tight_layout()
        save_figure(alt, root, "alternatives/02_heldout_nll_sml_only")
    else:
        plt.close(alt)
    return record


def _training_trace(ax: Any, rows: list[dict[str, Any]], models: Sequence[str], *, ylim: tuple[float, float] | None, log_x: bool) -> bool:
    any_rows = False
    for model in models:
        current = sorted([row for row in rows if row["model_label"] == model], key=lambda row: row["step"])
        if not current:
            continue
        x = np.asarray([float(row["exposure_percent"]) for row in current], dtype=float)
        y = np.asarray([float(row["train_loss"]) for row in current], dtype=float)
        valid = np.isfinite(x) & np.isfinite(y) & ((x > 0) if log_x else True)
        x, y = x[valid], y[valid]
        if not x.size:
            continue
        any_rows = True
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.16, linewidth=.8)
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
            linewidth=2,
            markersize=4,
            label=model,
        )
    if ylim is not None:
        ax.set_ylim(*ylim)
    if log_x:
        ax.set_xscale("log")
        ax.set_xlabel("Training exposure (%) - log scale")
    else:
        apply_training_exposure_axis(ax)
    ax.set_ylabel("Training NLL")
    style_axes(ax)
    ax.legend(frameon=False)
    return any_rows


def training_loss_figure(rows: list[dict[str, Any]], root: Path) -> dict[str, str] | None:
    import matplotlib.pyplot as plt

    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    if not _training_trace(ax, rows, MODEL_ORDER, ylim=(.45, 2.05), log_x=False):
        plt.close(fig)
        return None
    ax.set_title("Training loss vs training exposure")
    fig.tight_layout()
    record = _record(
        root,
        "core/01b_training_nll_learning",
        "Training loss vs training exposure",
        "Trainer metrics.jsonl values; raw log windows are faint and a five-log moving average is emphasized. The primary y-axis is intentionally restricted to 0.45-2.05 NLL to resolve the scientifically relevant training regime; full-range and S/M/L/log-x alternatives are saved alongside the manuscript battery. No inferential CI is attached to stochastic optimization minibatches.",
        fig,
    )

    variants = (
        ("alternatives/03_training_nll_full_range", MODEL_ORDER, None, False, "Training loss - full range"),
        ("alternatives/03_training_nll_sml_only", ("SEEK-S", "SEEK-M", "SEEK-L"), (.45, 1.35), False, "Training loss - SEEK-S/M/L only"),
        ("alternatives/03_training_nll_log_exposure", MODEL_ORDER, (.45, 2.05), True, "Training loss vs log training exposure"),
    )
    for key, models, ylim, log_x, title in variants:
        alt, alt_ax = plt.subplots(figsize=(8.2, 5.2))
        if _training_trace(alt_ax, rows, models, ylim=ylim, log_x=log_x):
            alt_ax.set_title(title)
            alt.tight_layout()
            save_figure(alt, root, key)
        else:
            plt.close(alt)
    return record


def _training_loss_at_step(training: Sequence[Mapping[str, Any]], run: str, step: int) -> float | None:
    rows = [row for row in training if str(row["run_name"]) == str(run)]
    if not rows:
        return None
    nearest = min(rows, key=lambda row: abs(int(row["step"]) - int(step)))
    return float(nearest["train_loss"])


def performance_vs_training_loss(frame: Any, training: list[dict[str, Any]], root: Path) -> dict[str, str] | None:
    """Curiosity-inspired downstream-vs-loss plot with uncluttered labels."""
    import matplotlib.pyplot as plt
    import polars as pl

    if not training:
        return None
    panels: list[tuple[str, list[dict[str, Any]]]] = []
    encounter = frame.filter(
        (pl.col("evaluation_type") == "encounter_completion")
        & (pl.col("metric") == "end_to_end_macro_case_f1")
    ).to_dicts()
    panels.append(("Current-encounter F1", encounter))

    next_skill = frame.filter(
        (pl.col("evaluation_type") == "future_next_encounter")
        & (pl.col("metric") == "brier_skill_score")
        & (pl.col("probability_mode") == "end_to_end")
    )
    if "group_type" in next_skill.columns:
        preferred = next_skill.filter(
            (pl.col("group_type") == "overall")
            & (pl.col("group_value") == "clinical_events")
        )
        if preferred.height:
            next_skill = preferred
    panels.append(("Next-encounter Brier skill", next_skill.to_dicts()))

    future = frame.filter(
        (pl.col("evaluation_type") == "shared_future_forecast")
        & (pl.col("metric") == "auroc")
        & (pl.col("probability_mode") == "end_to_end")
    )
    for long_horizon, title in ((False, "Short-horizon mean AUROC"), (True, "Long-horizon mean AUROC")):
        q = future.filter(
            pl.col("panel") == "long_term_shared"
            if long_horizon
            else pl.col("panel") != "long_term_shared"
        )
        grouped: list[dict[str, Any]] = []
        if q.height:
            for key, group in q.group_by(["model_label", "run_name", "artifact_step", "exposure_fraction"]):
                model, run, step, exposure = key
                values = [float(value) for value in group.get_column("estimate").drop_nulls().to_list()]
                if values:
                    grouped.append(
                        {
                            "model_label": model,
                            "run_name": run,
                            "artifact_step": step,
                            "exposure_fraction": exposure,
                            "estimate": float(np.mean(values)),
                        }
                    )
        panels.append((title, grouped))

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), sharex=False)
    any_point = False
    for panel_index, (ax, (title, rows)) in enumerate(zip(axes.flat, panels, strict=True)):
        for model in MODEL_ORDER:
            current = [row for row in rows if str(row.get("model_label")) == model]
            xx: list[float] = []
            yy: list[float] = []
            for row in current:
                loss = _training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
                estimate = finite(row.get("estimate"))
                if loss is None or estimate is None:
                    continue
                xx.append(loss); yy.append(estimate)
            if xx:
                any_point = True
                order = np.argsort(xx)[::-1]
                ax.plot(
                    np.asarray(xx)[order],
                    np.asarray(yy)[order],
                    color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model],
                    linewidth=1.5,
                    alpha=.82,
                    label=model,
                )
        ax.set_title(f"({chr(65 + panel_index)}) {title}\n↑ higher is better", fontsize=10)
        if panel_index >= 2:
            ax.set_xlabel("Logged training NLL near checkpoint")
        ax.set_ylabel(title)
        style_axes(ax)
    if not any_point:
        plt.close(fig)
        return None
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(wspace=.25, hspace=.30, bottom=.11, top=.96)
    return _record(
        root,
        "core/02b_downstream_vs_training_loss",
        "Downstream performance vs training loss",
        "Curiosity-inspired analysis using persisted trainer logs and frozen evaluations. Short-horizon AUROC now averages all five frozen short-horizon outcome families rather than only the ambulatory panel. Derived across-task mean AUROCs are descriptive summaries and do not receive pseudo-CIs.",
        fig,
    )


def _token_panel(
    *,
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    styles: Mapping[str, tuple[str, Any, str]],
    root: Path,
    key: str,
    title: str,
) -> dict[str, str] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter(pl.col("evaluation_type") == "token_loss")
    if current.height == 0 or not ci_map:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.1), sharex=True, sharey=True)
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
                exp = mf.filter(pl.col("artifact_step") == step).get_column("exposure_fraction").drop_nulls().to_list()
                if ci is not None and exp:
                    values.append((100 * float(exp[0]), ci))
            if values:
                plot_with_ci(
                    ax,
                    x=[value[0] for value in values],
                    y=[float(value[1]["estimate"]) for value in values],
                    lower=[finite(value[1].get("ci_lower")) for value in values],
                    upper=[finite(value[1].get("ci_upper")) for value in values],
                    color=MODEL_COLORS[model],
                    marker=marker,
                    linestyle=linestyle,
                    label=label,
                    markersize=4.0,
                    capsize=3.0,
                )
        _panel_label_right(ax, panel_index, model)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
        else:
            ax.set_ylabel("")
        style_axes(ax)
    legend_styles = [(label, linestyle, marker) for label, linestyle, marker in styles.values()]
    fig.legend(
        handles=black_style_handles(legend_styles),
        loc="lower center",
        ncol=min(5, len(legend_styles)),
        frameon=False,
        bbox_to_anchor=(.5, .012),
    )
    fig.suptitle(title, y=.99)
    fig.subplots_adjust(wspace=0.0, hspace=0.0, bottom=.13, top=.93)
    return _record(
        root,
        key,
        title,
        "95% packed-window bootstrap CIs. Panels share axes, model labels sit at upper right, and inter-panel whitespace is removed so the four model scales read as one comparison.",
        fig,
    )


def token_decomposition(frame: Any, token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], root: Path) -> dict[str, str] | None:
    return _token_panel(
        frame=frame,
        ci_map=token_ci,
        styles=WITHIN_MODEL_STYLES,
        root=root,
        key="token/03_decomposition_by_model",
        title="Clinical vs structural token-loss decomposition",
    )


def token_families(frame: Any, family_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], root: Path) -> dict[str, str] | None:
    return _token_panel(
        frame=frame,
        ci_map=family_ci,
        styles=FAMILY_STYLES,
        root=root,
        key="token/04_family_nll_by_model",
        title="Clinical token-family sequence modeling",
    )


def _depth_x(row: Mapping[str, Any]) -> float | None:
    value = finite(row.get("mean_prior_encounters_included"))
    return value if value is not None else finite(row.get("requested_prior_encounters"))


def history_figures(
    effects: list[dict[str, Any]],
    depth: list[dict[str, Any]],
    incremental: list[dict[str, Any]],
    root: Path,
) -> list[dict[str, str]]:
    import matplotlib.pyplot as plt

    output: list[dict[str, str]] = []
    if effects:
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), sharex=True)
        for panel_index, (ax, effect) in enumerate(zip(axes.flat, HISTORY_EFFECTS, strict=True)):
            title, equation = HISTORY_EFFECTS[effect]
            for model in MODEL_ORDER:
                rows = sorted(
                    [row for row in effects if row.get("model_label") == model and row.get("effect_name") == effect],
                    key=lambda row: float(row.get("exposure_fraction") or 0),
                )
                if rows:
                    exposure = [100 * float(row["exposure_fraction"]) for row in rows]
                    plot_with_ci(
                        ax,
                        x=exposure,
                        y=[float(row["effect"]) for row in rows],
                        lower=[finite(row.get("ci_lower")) for row in rows],
                        upper=[finite(row.get("ci_upper")) for row in rows],
                        color=MODEL_COLORS[model],
                        marker=MODEL_MARKERS[model],
                        label=model,
                        capsize=3.5,
                    )
            ax.axhline(0, color="black", lw=.8)
            ax.set_title(f"({chr(65 + panel_index)}) {title}\n{equation}", fontsize=9.5)
            if panel_index % 2 == 0:
                ax.set_ylabel("Clinical-token ΔNLL")
            apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
            style_axes(ax)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
        fig.suptitle("Patient-history ablation effects", y=.985)
        fig.subplots_adjust(wspace=.18, hspace=.24, bottom=.11, top=.89)
        output.append(_record(root, "history/05_history_effects", "Patient-history ablation effects", "Native paired-case 95% bootstrap CIs; models are plotted at exact common exposure values.", fig))

    if depth:
        fig, (left, right) = plt.subplots(
            1,
            2,
            figsize=(9.4, 5.2),
            sharey=True,
            gridspec_kw={"width_ratios": [4.5, 1.35], "wspace": .04},
        )
        all_full_x: list[float] = []
        prepared_by_model: dict[str, list[tuple[float, dict[str, Any]]]] = {}
        for model in MODEL_ORDER:
            rows = [row for row in depth if row.get("model_label") == model]
            if not rows:
                continue
            exposures = sorted({float(row["exposure_fraction"]) for row in rows})
            nearest = min(exposures, key=lambda exposure: abs(exposure - .25))
            rows = [row for row in rows if abs(float(row["exposure_fraction"]) - nearest) < 1e-9]
            prepared = []
            for row in rows:
                xpos = _depth_x(row)
                if xpos is None or row.get("nll_penalty_vs_full") is None:
                    continue
                prepared.append((xpos, row))
                if str(row.get("condition")) in {"true_history", "full_history"}:
                    all_full_x.append(float(xpos))
            prepared.sort(key=lambda item: item[0])
            prepared_by_model[model] = prepared
        if prepared_by_model:
            full_min = min(all_full_x) if all_full_x else 60.0
            full_max = max(all_full_x) if all_full_x else 70.0
            for model, prepared in prepared_by_model.items():
                xx = [item[0] for item in prepared]
                yy = [float(item[1]["nll_penalty_vs_full"]) for item in prepared]
                lo = [finite(item[1].get("penalty_ci_lower")) for item in prepared]
                hi = [finite(item[1].get("penalty_ci_upper")) for item in prepared]
                for ax in (left, right):
                    plot_with_ci(
                        ax,
                        x=xx,
                        y=yy,
                        lower=lo,
                        upper=hi,
                        color=MODEL_COLORS[model],
                        marker=MODEL_MARKERS[model],
                        label=model if ax is left else None,
                        capsize=3.5,
                    )
                for xpos, row in prepared:
                    if str(row.get("condition")) in {"true_history", "full_history"}:
                        right.annotate("full", (xpos, float(row["nll_penalty_vs_full"])), xytext=(2, -12), textcoords="offset points", fontsize=7, color=MODEL_COLORS[model])
            left.set_xlim(-.5, 23.0)
            right.set_xlim(full_min - 2.0, full_max + 2.0)
            left.spines["right"].set_visible(False)
            right.spines["left"].set_visible(False)
            right.tick_params(labelleft=False, left=False)
            d = .012
            kwargs = dict(transform=left.transAxes, color="k", clip_on=False, lw=1)
            left.plot((1-d, 1+d), (-d, +d), **kwargs); left.plot((1-d, 1+d), (1-d, 1+d), **kwargs)
            kwargs.update(transform=right.transAxes)
            right.plot((-d, +d), (-d, +d), **kwargs); right.plot((-d, +d), (1-d, 1+d), **kwargs)
            for ax in (left, right):
                ax.axhline(0, color="black", lw=.8)
                style_axes(ax)
            left.set_ylabel("NLL(condition) - NLL(full history)")
            left.legend(frameon=False)
            fig.supxlabel("Mean prior encounters retained")
            fig.suptitle("History-depth response at matched ~25% exposure", y=.98)
            fig.subplots_adjust(bottom=.14, top=.90)
            output.append(_record(root, "history/06_history_depth_response", "History-depth response", "Native paired-case 95% bootstrap CIs. A broken x-axis separates the measured 0-10 encounter-depth conditions from full history (~60-70 prior encounters) rather than visually compressing the early-history response.", fig))
        else:
            plt.close(fig)

    if incremental:
        transition_order: list[str] = []
        for row in incremental:
            transition = f"{row.get('from_depth_label')}→{row.get('to_depth_label')}"
            if transition not in transition_order:
                transition_order.append(transition)
        transition_colors = plt.get_cmap("viridis")(np.linspace(.15, .85, max(1, len(transition_order))))

        def stacked(normalized: bool, key: str, title: str) -> dict[str, str]:
            fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.3), sharex=True, sharey=normalized)
            for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
                rows = [row for row in incremental if row.get("model_label") == model]
                exposures = sorted({float(row["exposure_fraction"]) for row in rows})
                x = np.arange(len(exposures), dtype=float)
                matrix = np.zeros((len(transition_order), len(exposures)), dtype=float)
                for exposure_index, exposure in enumerate(exposures):
                    lookup = {
                        f"{row.get('from_depth_label')}→{row.get('to_depth_label')}": row
                        for row in rows
                        if abs(float(row["exposure_fraction"]) - exposure) < 1e-9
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
                    ax.bar(x, values, bottom=bottoms, width=.72, color=transition_colors[transition_index], label=transition)
                    positive += np.where(values >= 0, values, 0); negative += np.where(values < 0, values, 0)
                ax.axhline(0, color="black", lw=.8)
                _panel_label_right(ax, panel_index, model)
                ax.set_xticks(x, [f"{100 * exposure:.0f}%" for exposure in exposures])
                if panel_index >= 2:
                    ax.set_xlabel("Training exposure")
                if panel_index % 2 == 0:
                    ax.set_ylabel("Share of 0→full gain" if normalized else "Incremental ΔNLL")
                else:
                    ax.set_ylabel("")
                style_axes(ax)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)), frameon=False, fontsize=8)
            fig.suptitle(title, y=.985)
            fig.subplots_adjust(wspace=.04, hspace=.12, bottom=.14, top=.92)
            note = "Bars show NLL(before)-NLL(after) for successive history-depth transitions. Native segment-level paired-case CIs remain in the source table but are not overlaid on stacked segments." if not normalized else "Each segment is divided by the summed successive NLL improvements for that model/checkpoint, showing its share of the total 0→full history benefit."
            return _record(root, key, title, note, fig)

        output.append(stacked(False, "history/07_history_depth_incremental", "Incremental benefit of additional prior encounters"))
        output.append(stacked(True, "history/07b_history_depth_incremental_normalized", "Normalized incremental history benefit"))
    return output


def future_matrix(frame: Any, root: Path, matched_exposure: float, long_horizon: bool) -> dict[str, str] | None:
    import matplotlib.pyplot as plt
    import polars as pl
    from matplotlib.lines import Line2D

    future = _matched(
        frame.filter(
            (pl.col("evaluation_type") == "shared_future_forecast")
            & (pl.col("probability_mode") == "end_to_end")
        ),
        matched_exposure,
    )
    if future.height == 0:
        return None
    outcomes = LONG_OUTCOMES if long_horizon else SHORT_OUTCOMES
    ylimits = {
        metric: _metric_ylim(future, metric, ymin, ymax)
        for metric, _, _, ymin, ymax in FUTURE_METRICS_V5
    }
    fig, axes = plt.subplots(
        len(outcomes),
        len(FUTURE_METRICS_V5),
        figsize=(22, 3.15 * len(outcomes)),
        squeeze=False,
    )
    for row_index, definition in enumerate(outcomes):
        if long_horizon:
            outcome, row_label = definition
            panel = "long_term_shared"
        else:
            panel, outcome, row_label = definition
        endpoint = future.filter((pl.col("panel") == panel) & (pl.col("outcome_name") == outcome))
        horizons = sorted(int(value) for value in endpoint.get_column("horizon_days").drop_nulls().unique())
        x = np.arange(len(horizons), dtype=float)
        for col_index, (metric, label, direction, _, _) in enumerate(FUTURE_METRICS_V5):
            ax = axes[row_index, col_index]
            metric_frame = endpoint.filter(pl.col("metric") == metric)
            available = [model for model in MODEL_ORDER if metric_frame.filter(pl.col("model_label") == model).height]
            width = .82 / max(1, len(available))
            for model_index, model in enumerate(available):
                values: list[float] = []
                lower: list[float | None] = []
                upper: list[float | None] = []
                for horizon in horizons:
                    q = metric_frame.filter((pl.col("model_label") == model) & (pl.col("horizon_days") == horizon))
                    values.append(float(q.get_column("estimate")[0]) if q.height else np.nan)
                    lower.append(finite(q.get_column("ci_lower")[0]) if q.height else None)
                    upper.append(finite(q.get_column("ci_upper")[0]) if q.height else None)
                yy = np.asarray(values, dtype=float)
                lo = np.asarray([np.nan if value is None else value for value in lower])
                hi = np.asarray([np.nan if value is None else value for value in upper])
                valid = np.isfinite(yy) & np.isfinite(lo) & np.isfinite(hi)
                kwargs: dict[str, Any] = {"error_kw": {"elinewidth": 1.2, "capsize": 3.0, "capthick": 1.1}}
                if bool(valid.any()):
                    kwargs["yerr"] = np.vstack([
                        np.where(valid, yy - lo, 0),
                        np.where(valid, hi - yy, 0),
                    ])
                ax.bar(
                    x - .41 + width / 2 + model_index * width,
                    yy,
                    width=width,
                    color=MODEL_COLORS[model],
                    alpha=.88,
                    **kwargs,
                )
            if row_index == 0:
                arrow = "↑" if direction == "higher" else "↓"
                ax.set_title(f"{label} {arrow}", fontsize=10.5, weight="bold", pad=9)
            if col_index == 0:
                ax.set_ylabel(row_label, fontsize=9.5, weight="bold")
            ax.set_xticks(x, [f"{horizon // 365}y" if long_horizon else f"{horizon}d" for horizon in horizons], fontsize=8)
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[model]) for model in MODEL_ORDER]
    fig.legend(handles, MODEL_ORDER, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .012))
    title = "Long-horizon forecasting at matched training exposure" if long_horizon else "Short-horizon forecasting at matched training exposure"
    fig.suptitle(title, y=.995, fontsize=15, weight="bold")
    fig.tight_layout(rect=[.025, .09, 1, .965], w_pad=1.25, h_pad=1.4)

    # Visual grouping requested in v4 review: discrimination, probability
    # quality/calibration, and coverage. Separators stop above axis labels.
    for col_after in (1, 4):
        right = axes[0, col_after].get_position().x1
        left = axes[0, col_after + 1].get_position().x0
        xpos = (right + left) / 2
        fig.add_artist(Line2D([xpos, xpos], [.12, .93], transform=fig.transFigure, color="#B8B8B8", linewidth=1.0))
    discr_center = (axes[-1, 0].get_position().x0 + axes[-1, 1].get_position().x1) / 2
    error_center = (axes[-1, 3].get_position().x0 + axes[-1, 4].get_position().x1) / 2
    fig.text(discr_center, .067, "↑ better", ha="center", va="center", fontsize=9, weight="bold")
    fig.text(error_center, .067, "↓ better", ha="center", va="center", fontsize=9, weight="bold")

    key = "future/08_long_horizon_metric_matrix" if long_horizon else "future/09_short_horizon_metric_matrix"
    return _record(
        root,
        key,
        title,
        "Metric order follows the v4 review: AUROC, AUPRC, Brier skill, Brier score, ECE, coverage. Recovered per-case bootstrap CIs are drawn for AUROC, AUPRC, Brier skill, Brier score, and ECE when retained case-probability artifacts are available.",
        fig,
    )


def _convergence_distributions(frame: Any, matched_exposure: float) -> dict[str, dict[int, np.ndarray]]:
    """Reconstruct per-case/end-point |p_N-p_32| from retained compact rollouts."""
    import polars as pl

    future = _matched(
        frame.filter(
            (pl.col("evaluation_type") == "shared_future_forecast")
            & (pl.col("probability_mode") == "end_to_end")
        ),
        matched_exposure,
    )
    source_rows = future.select(["model_label", "source_path"]).drop_nulls().unique().to_dicts()
    output: dict[str, dict[int, list[float]]] = {
        model: {count: [] for count in (1, 2, 4, 8, 16, 32)} for model in MODEL_ORDER
    }
    for source in source_rows:
        model = str(source["model_label"])
        if model not in output:
            continue
        scoring = Path(str(source["source_path"]))
        compact_path = scoring / "compact_rollouts.parquet"
        probability_path = scoring / "case_probabilities.parquet"
        if not compact_path.exists() or not probability_path.exists():
            continue
        try:
            compact = pl.read_parquet(compact_path)
            probability = pl.read_parquet(probability_path).filter(pl.col("probability_mode") == "end_to_end")
        except Exception:
            continue
        allowed: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for row in probability.select(["panel", "evaluation_case_id", "outcome_name", "horizon_days"]).unique().to_dicts():
            allowed.setdefault((str(row["panel"]), str(row["evaluation_case_id"])), []).append((str(row["outcome_name"]), int(row["horizon_days"])))
        for panel in compact.get_column("panel").drop_nulls().unique().to_list():
            panel_frame = compact.filter(pl.col("panel") == panel).sort(["evaluation_case_id", "rollout_id"])
            for case_key, case in panel_frame.partition_by("evaluation_case_id", as_dict=True).items():
                case_id = str(case_key[0] if isinstance(case_key, tuple) else case_key)
                endpoints = allowed.get((str(panel), case_id), ())
                if not endpoints:
                    continue
                for outcome_name, horizon in endpoints:
                    column = f"first_{outcome_name}_days"
                    if column not in case.columns:
                        continue
                    first_days = case.get_column(column).to_list()
                    events = np.asarray([
                        1.0 if value is not None and float(value) <= float(horizon) else 0.0
                        for value in first_days
                    ], dtype=np.float64)
                    if events.size == 0:
                        continue
                    reference = float(np.mean(events[:32]))
                    for count in (1, 2, 4, 8, 16, 32):
                        if events.size < count:
                            continue
                        output[model][count].append(abs(float(np.mean(events[:count])) - reference))
    return {
        model: {count: np.asarray(values, dtype=np.float64) for count, values in by_count.items() if values}
        for model, by_count in output.items()
        if any(by_count.values())
    }


def rollout_convergence_figure(frame: Any, root: Path, matched_exposure: float) -> dict[str, str] | None:
    """Distributional v1.1 convergence view requested in the v4 review."""
    import matplotlib.pyplot as plt

    distributions = _convergence_distributions(frame, matched_exposure)
    if not distributions:
        return None
    counts = [1, 2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    offsets = {"SEEK-T": -.27, "SEEK-S": -.09, "SEEK-M": .09, "SEEK-L": .27}
    width = .15
    for model in MODEL_ORDER:
        by_count = distributions.get(model)
        if not by_count:
            continue
        mean_x: list[float] = []
        mean_y: list[float] = []
        for index, count in enumerate(counts):
            values = by_count.get(count)
            if values is None or values.size == 0:
                continue
            position = index + offsets[model]
            bp = ax.boxplot(
                [values],
                positions=[position],
                widths=width,
                whis=(5, 95),
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
            )
            for box in bp["boxes"]:
                box.set_facecolor(MODEL_COLORS[model]); box.set_alpha(.42); box.set_edgecolor(MODEL_COLORS[model])
            for artist in (*bp["whiskers"], *bp["caps"]):
                artist.set_color(MODEL_COLORS[model]); artist.set_linewidth(1.0)
            for median in bp["medians"]:
                median.set_color("black"); median.set_linewidth(1.2)
            mean_x.append(position); mean_y.append(float(np.mean(values)))
        ax.plot(mean_x, mean_y, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], linewidth=1.4, markersize=4, label=f"{model} mean")
    ax.set_xticks(np.arange(len(counts)), [str(count) for count in counts])
    ax.set_xlabel("Simulated trajectories per case")
    ax.set_ylabel("Per-case/outcome |p(N) - p(32)|")
    ax.set_title("Monte Carlo rollout convergence at matched training exposure")
    style_axes(ax)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    return _record(
        root,
        "future/09b_rollout_convergence",
        "Monte Carlo rollout convergence",
        "Box-and-whisker distributions are reconstructed from retained compact_rollouts.parquet for the exact scored case/outcome/horizon set; boxes show the interquartile range, whiskers the 5th-95th percentiles, and overlaid lines the mean absolute end-to-end probability deviation from N=32. No new model inference is performed.",
        fig,
    )


def evaluation_systems(frame: Any, complete: set[tuple[str, int]], root: Path) -> list[dict[str, str]]:
    """Systems figures with log checkpoint energy and descriptive spread bars."""
    import matplotlib.pyplot as plt

    records = _completed_evaluation_records(frame, complete)
    if not records:
        return []
    output: list[dict[str, str]] = []

    for metric, ylabel, key, title, scale in (
        ("wall_seconds", "Cumulative evaluation wall time (h)", "systems/12_evaluation_cumulative_wall", "Cumulative evaluation wall time", 1 / 3600),
        ("gpu_energy_kwh", "Cumulative evaluation GPU energy (kWh)", "systems/13_evaluation_cumulative_energy", "Cumulative evaluation GPU energy", 1),
    ):
        fig, ax = plt.subplots(figsize=(8, 5.2))
        for model in MODEL_ORDER:
            rows = sorted([row for row in records if row["model_label"] == model], key=lambda row: row["exposure_fraction"])
            if rows:
                ax.plot(
                    [100 * float(row["exposure_fraction"]) for row in rows],
                    np.cumsum([float(row[metric]) * scale for row in rows]),
                    marker=MODEL_MARKERS[model], color=MODEL_COLORS[model], lw=2, label=model, alpha=.86,
                )
        ax.set_ylabel(ylabel); ax.set_title(title); apply_training_exposure_axis(ax); style_axes(ax); ax.legend(frameon=False); fig.tight_layout()
        output.append(_record(root, key, title, "Completed checkpoints only; direct systems measurements. X-axis is actual training exposure.", fig))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    for ax, tier in zip(axes, ("fast", "full"), strict=True):
        for model in MODEL_ORDER:
            rows = [row for row in records if row["model_label"] == model and row["evaluation_tier"] == tier]
            if not rows:
                continue
            xx = [float(row["wall_seconds"]) / 3600 for row in rows]
            yy = [float(row["gpu_energy_kwh"]) for row in rows]
            ax.scatter(xx, yy, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], s=58, label=model, alpha=.78)
            for xval, yval, row in zip(xx, yy, rows, strict=True):
                ax.annotate(f"{100 * float(row['exposure_fraction']):.0f}%", (xval, yval), xytext=(4, 3), textcoords="offset points", fontsize=6.5, alpha=.7)
        ax.set_yscale("log")
        ax.set_title(f"{tier.upper()} checkpoints")
        ax.set_xlabel("Evaluation wall time / checkpoint (h)")
        ax.set_ylabel("Evaluation GPU energy / checkpoint (kWh; log scale)")
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Evaluation time-energy relationship by checkpoint tier", y=.98)
    fig.tight_layout(rect=[0, .07, 1, .95])
    output.append(_record(root, "systems/14_evaluation_time_energy", "Evaluation time-energy relationship by checkpoint tier", "Each point is one completed checkpoint; labels show training exposure. GPU energy uses a log scale so FAST and FULL checkpoint variation is simultaneously visible.", fig))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    for ax, tier in zip(axes, (None, "full"), strict=True):
        for model in MODEL_ORDER:
            rows = [row for row in records if row["model_label"] == model and (tier is None or row["evaluation_tier"] == tier)]
            if not rows:
                continue
            x = np.asarray([float(row["wall_seconds"]) / 3600 for row in rows], dtype=float)
            y = np.asarray([float(row["gpu_energy_kwh"]) for row in rows], dtype=float)
            xmean, ymean = float(np.mean(x)), float(np.mean(y))
            xsd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
            ysd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
            ax.scatter(x, y, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], s=34, alpha=.20)
            ax.errorbar(
                xmean, ymean, xerr=xsd, yerr=ysd,
                fmt=MODEL_MARKERS[model], color=MODEL_COLORS[model], markersize=8,
                capsize=4, elinewidth=1.3,
            )
            ax.annotate(f"{model} (n={len(rows)})", (xmean, ymean), xytext=(6, 5), textcoords="offset points", fontsize=8)
        ax.set_title("All completed evaluations" if tier is None else "FULL evaluations only")
        ax.set_xlabel("Wall time / checkpoint (h)")
        ax.set_ylabel("GPU energy / checkpoint (kWh)")
        style_axes(ax)
    fig.suptitle("Evaluation time-energy tradeoff by model", y=.98)
    fig.tight_layout(rect=[0, 0, 1, .94])
    output.append(_record(root, "systems/15_evaluation_model_time_energy", "Evaluation time-energy tradeoff by model", "Faint points show individual completed checkpoints. Large points show the arithmetic mean and horizontal/vertical bars show ±1 SD across checkpoints. These bars are descriptive checkpoint-to-checkpoint spread, not inferential run-to-run confidence intervals.", fig))

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    for model in MODEL_ORDER:
        full = [row for row in records if row["model_label"] == model and row["evaluation_tier"] == "full"]
        for stage, (stage_label, marker) in EVALUATION_STAGE_STYLES.items():
            values = [row["stages"].get(stage) for row in full if row["stages"].get(stage) is not None]
            if not values:
                continue
            xval = float(np.mean([float(value["wall_seconds"]) for value in values])) / 3600
            yval = float(np.mean([float(value["gpu_energy_kwh"]) for value in values]))
            if yval <= 0:
                continue
            ax.scatter(xval, yval, color=MODEL_COLORS[model], marker=marker, s=72, alpha=.82)
            ax.annotate(model.removeprefix("SEEK-"), (xval, yval), xytext=(4, 3), textcoords="offset points", fontsize=7, color=MODEL_COLORS[model])
    ax.set_yscale("log")
    ax.set_xlabel("Mean stage wall time (h)")
    ax.set_ylabel("Mean stage GPU energy (kWh; log scale)")
    ax.set_title("FULL evaluation stage time-energy profile")
    style_axes(ax)
    from matplotlib.lines import Line2D
    model_handles = [Line2D([0], [0], marker=MODEL_MARKERS[m], color="none", markerfacecolor=MODEL_COLORS[m], markeredgecolor=MODEL_COLORS[m], label=m, linestyle="None") for m in MODEL_ORDER]
    stage_handles = [Line2D([0], [0], marker=marker, color="black", label=label, linestyle="None") for label, marker in EVALUATION_STAGE_STYLES.values()]
    first = ax.legend(handles=model_handles, title="Model color", loc="upper left", frameon=False, fontsize=8)
    ax.add_artist(first)
    ax.legend(handles=stage_handles, title="Evaluation stage marker", loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    output.append(_record(root, "systems/16_evaluation_stage_time_energy", "FULL evaluation stage time-energy profile", "Each point is the mean wall time and GPU energy for one model-stage across completed FULL checkpoints. GPU energy uses a logarithmic y-axis; administrative marker stages are omitted.", fig))
    return output
