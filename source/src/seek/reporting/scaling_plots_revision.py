"""Revised manuscript-scale plots driven by the v3 review annotations.

This module intentionally sits on top of the existing evaluation statistics.  It
changes presentation and adds cheap analyses from persisted logs; it does not
change the frozen scientific evaluation contract.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    FAMILY_STYLES,
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    WITHIN_MODEL_STYLES,
    apply_training_exposure_axis,
    black_style_handles,
    model_offset_x,
    plot_with_ci,
    save_figure,
    style_axes,
)

HISTORY_EFFECTS = {
    "useful_history_gain": (
        "Useful history gain",
        "NLL(no prior history) - NLL(true history)",
    ),
    "patient_specificity": (
        "Patient specificity",
        "NLL(wrong-patient history) - NLL(true history)",
    ),
    "wrong_history_interference": (
        "Wrong-history interference",
        "NLL(wrong-patient history) - NLL(no prior history)",
    ),
    "long_range_history_benefit": (
        "Long-range history benefit",
        "NLL(recent 3 encounters) - NLL(full history)",
    ),
}

LONG_OUTCOMES = (
    ("ckd_stage3_plus", "CKD stage 3+"),
    ("heart_failure", "Heart failure"),
    ("major_ascvd_event", "Major ASCVD event"),
    ("type_2_diabetes", "Type 2 diabetes"),
)
SHORT_OUTCOMES = (
    ("ambulatory", "acute_care_utilization", "Ambulatory → acute care"),
    ("ed_discharge", "ed_revisit", "ED discharge → ED revisit"),
    ("ed_discharge", "post_ed_hospitalization", "ED discharge → hospitalization"),
    ("inpatient_discharge", "inpatient_readmission", "Inpatient discharge → readmission"),
    ("inpatient_discharge", "post_inpatient_acute_care_reutilization", "Inpatient discharge → acute care"),
)
FUTURE_METRICS = (
    ("auroc", "AUROC", "higher is better", .5, 1.0),
    ("auprc", "AUPRC", "higher is better", 0.0, 1.0),
    ("brier_score", "Brier score", "lower is better", 0.0, None),
    ("brier_skill_score", "Brier skill", "higher is better", None, None),
    ("expected_calibration_error", "ECE", "lower is better", 0.0, None),
    ("coverage_fraction", "Coverage", "higher is better", 0.0, 1.0),
)

EVALUATION_STAGE_STYLES = {
    "CORE_HF_COMPLETE": ("Core held-out", "o"),
    "CORE_NEXT_GENERATION_COMPLETE": ("Next-encounter generation", "s"),
    "CORE_SCORING_COMPLETE": ("Core scoring", "^"),
    "FUTURE_GENERATION_COMPLETE": ("Future generation", "D"),
    "SCORING_COMPLETE": ("Future scoring", "P"),
}


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any) -> dict[str, str]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note}


def _panel_label(ax: Any, index: int, model: str) -> None:
    letter = chr(ord("A") + index)
    ax.text(
        .02,
        .97,
        f"({letter}) {model}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        color=MODEL_COLORS[model],
        fontsize=10.5,
        fontweight="bold",
    )


def nll_learning(
    frame: Any,
    token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, str] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter(
        (pl.col("evaluation_type") == "token_loss")
        & (pl.col("metric") == "overall_nll")
    )
    if current.height == 0:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for model in MODEL_ORDER:
        rows = current.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
        if not rows:
            continue
        cis = [
            token_ci.get((str(row["run_name"]), int(row["artifact_step"]), "overall_nll"))
            for row in rows
        ]
        exposure = [100 * float(row["exposure_fraction"]) for row in rows]
        plot_with_ci(
            ax,
            x=model_offset_x(exposure, model),
            y=[float(row["estimate"]) for row in rows],
            lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
            upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            label=model,
        )
    ax.set_ylabel("Held-out NLL")
    ax.set_title("Held-out token loss vs training exposure")
    apply_training_exposure_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        "core/01_heldout_nll_learning",
        "Held-out token loss vs training exposure",
        "95% packed-window bootstrap CIs where available; display-only x jitter is ±1.5 percentage points at most and capless vertical CI lines emphasize common exposure checkpoints.",
        fig,
    )


def encounter_learning(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, str] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    specs = (
        ("end_to_end_macro_case_f1", "End-to-end macro case F1"),
        ("conditional_macro_case_f1", "Conditional-usable macro case F1"),
        ("usable_fraction", "Usable rollout fraction"),
        ("macro_task_score", "Macro task score"),
    )
    current = frame.filter(pl.col("evaluation_type") == "encounter_completion")
    if current.height == 0:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.8), sharex=True)
    for panel_index, (ax, (metric, label)) in enumerate(zip(axes.flat, specs, strict=True)):
        q = current.filter(pl.col("metric") == metric)
        for model in MODEL_ORDER:
            rows = q.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
            if not rows:
                continue
            cis = [ci_map.get((str(row["run_name"]), int(row["artifact_step"]), metric)) for row in rows]
            exposure = [100 * float(row["exposure_fraction"]) for row in rows]
            plot_with_ci(
                ax,
                x=model_offset_x(exposure, model),
                y=[float(row["estimate"]) for row in rows],
                lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
                upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                label=model,
            )
        ax.set_title(f"({chr(65 + panel_index)}) {label}", fontsize=10.5)
        ax.set_ylabel(label)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        style_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Current-encounter completion", y=.985)
    fig.subplots_adjust(wspace=.18, hspace=.22, bottom=.11, top=.91)
    return _record(
        root,
        "core/02_current_encounter_learning",
        "Current-encounter completion",
        "95% case-clustered bootstrap CIs for supported metrics; capless vertical CI lines and small display-only x jitter preserve common scientific exposure checkpoints.",
        fig,
    )


def token_decomposition(
    frame: Any,
    token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, str] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter(pl.col("evaluation_type") == "token_loss")
    if current.height == 0 or not token_ci:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4), sharex=True, sharey=True)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        mf = current.filter(pl.col("model_label") == model)
        runs = mf.get_column("run_name").drop_nulls().unique().to_list()
        if not runs:
            continue
        run = str(runs[0])
        steps = sorted(int(v) for v in mf.get_column("artifact_step").drop_nulls().unique().to_list())
        for metric, (label, linestyle, marker) in WITHIN_MODEL_STYLES.items():
            values = []
            for step in steps:
                ci = token_ci.get((run, step, metric))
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
                )
        _panel_label(ax, panel_index, model)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
        style_axes(ax)
    legend_styles = [(label, linestyle, marker) for label, linestyle, marker in WITHIN_MODEL_STYLES.values()]
    fig.legend(
        handles=black_style_handles(legend_styles),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(.5, .015),
    )
    fig.suptitle("Clinical vs structural token-loss decomposition", y=.985)
    fig.subplots_adjust(wspace=.04, hspace=.12, bottom=.13, top=.92)
    return _record(
        root,
        "token/03_decomposition_by_model",
        "Clinical vs structural token-loss decomposition",
        "95% packed-window bootstrap CIs. All four model panels share x/y scales; A-D model labels are colored by model while the black legend encodes role line style and marker shape.",
        fig,
    )


def token_families(
    frame: Any,
    family_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    root: Path,
) -> dict[str, str] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter(pl.col("evaluation_type") == "token_loss")
    if current.height == 0 or not family_ci:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4), sharex=True, sharey=True)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        mf = current.filter(pl.col("model_label") == model)
        runs = mf.get_column("run_name").drop_nulls().unique().to_list()
        if not runs:
            continue
        run = str(runs[0])
        steps = sorted(int(v) for v in mf.get_column("artifact_step").drop_nulls().unique().to_list())
        for family, (label, linestyle, marker) in FAMILY_STYLES.items():
            values = []
            for step in steps:
                ci = family_ci.get((run, step, family))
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
                )
        _panel_label(ax, panel_index, model)
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
        style_axes(ax)
    legend_styles = [(label, linestyle, marker) for label, linestyle, marker in FAMILY_STYLES.values()]
    fig.legend(
        handles=black_style_handles(legend_styles),
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(.5, .015),
    )
    fig.suptitle("Clinical token-family sequence modeling", y=.985)
    fig.subplots_adjust(wspace=.04, hspace=.12, bottom=.13, top=.92)
    return _record(
        root,
        "token/04_family_nll_by_model",
        "Clinical token-family sequence modeling",
        "95% packed-window bootstrap CIs. All four model panels share x/y scales; within-model family identity is encoded redundantly by line style and marker shape.",
        fig,
    )


def _depth_x(row: Mapping[str, Any]) -> float | None:
    value = finite(row.get("mean_prior_encounters_included"))
    if value is not None:
        return value
    value = finite(row.get("requested_prior_encounters"))
    return value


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
                        x=model_offset_x(exposure, model),
                        y=[float(row["effect"]) for row in rows],
                        lower=[finite(row.get("ci_lower")) for row in rows],
                        upper=[finite(row.get("ci_upper")) for row in rows],
                        color=MODEL_COLORS[model],
                        marker=MODEL_MARKERS[model],
                        label=model,
                    )
            ax.axhline(0, color="black", lw=.8)
            ax.set_title(f"({chr(65 + panel_index)}) {title}\n{equation}", fontsize=9.5)
            ax.set_ylabel("Clinical-token ΔNLL")
            apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
            style_axes(ax)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
        fig.suptitle("Patient-history ablation effects", y=.985)
        fig.subplots_adjust(wspace=.18, hspace=.24, bottom=.11, top=.89)
        output.append(
            _record(
                root,
                "history/05_history_effects",
                "Patient-history ablation effects",
                "Native paired-case 95% bootstrap CIs; every difference is defined by the equation printed in the panel subtitle.",
                fig,
            )
        )

    if depth:
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        full_points: list[tuple[float, float, str]] = []
        for model in MODEL_ORDER:
            rows = [row for row in depth if row.get("model_label") == model]
            if not rows:
                continue
            exposures = sorted({float(row["exposure_fraction"]) for row in rows})
            nearest = min(exposures, key=lambda exposure: abs(exposure - .25))
            rows = [row for row in rows if abs(float(row["exposure_fraction"]) - nearest) < 1e-9]
            prepared: list[tuple[float, dict[str, Any]]] = []
            for row in rows:
                xpos = _depth_x(row)
                if xpos is None or row.get("nll_penalty_vs_full") is None:
                    continue
                prepared.append((xpos, row))
            prepared.sort(key=lambda item: item[0])
            if not prepared:
                continue
            xx = [item[0] for item in prepared]
            yy = [float(item[1]["nll_penalty_vs_full"]) for item in prepared]
            lo = [finite(item[1].get("penalty_ci_lower")) for item in prepared]
            hi = [finite(item[1].get("penalty_ci_upper")) for item in prepared]
            plot_with_ci(
                ax,
                x=xx,
                y=yy,
                lower=lo,
                upper=hi,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                label=model,
            )
            for xpos, row in prepared:
                if str(row.get("condition")) in {"true_history", "full_history"}:
                    full_points.append((xpos, float(row["nll_penalty_vs_full"]), model))
        for xpos, ypos, model in full_points:
            ax.annotate("full", (xpos, ypos), xytext=(2, -12), textcoords="offset points", fontsize=7, color=MODEL_COLORS[model])
        ax.axhline(0, color="black", lw=.8)
        ax.set_xlabel("Mean prior encounters retained")
        ax.set_ylabel("NLL(condition) - NLL(full history)")
        ax.set_title("History-depth response at matched ~25% exposure")
        style_axes(ax)
        ax.legend(frameon=False)
        fig.tight_layout()
        output.append(
            _record(
                root,
                "history/06_history_depth_response",
                "History-depth response",
                "Native paired-case 95% bootstrap CIs. X positions use the measured mean number of prior encounters actually retained; each full-history point is therefore located at its observed mean rather than an evenly spaced categorical position.",
                fig,
            )
        )

    if incremental:
        transition_order: list[str] = []
        transition_labels: dict[str, str] = {}
        for row in incremental:
            key = f"{row.get('from_depth_label')}→{row.get('to_depth_label')}"
            if key not in transition_order:
                transition_order.append(key)
                transition_labels[key] = key
        transition_colors = plt.get_cmap("viridis")(
            np.linspace(.15, .85, max(1, len(transition_order)))
        )

        def _stacked(normalized: bool, key: str, title: str) -> dict[str, str]:
            fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), sharex=True, sharey=normalized)
            for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
                rows = [row for row in incremental if row.get("model_label") == model]
                exposures = sorted({float(row["exposure_fraction"]) for row in rows})
                x = np.arange(len(exposures), dtype=float)
                positive_bottom = np.zeros(len(exposures), dtype=float)
                negative_bottom = np.zeros(len(exposures), dtype=float)
                matrix = np.zeros((len(transition_order), len(exposures)), dtype=float)
                for exposure_index, exposure in enumerate(exposures):
                    current = [row for row in rows if abs(float(row["exposure_fraction"]) - exposure) < 1e-9]
                    lookup = {f"{row.get('from_depth_label')}→{row.get('to_depth_label')}": row for row in current}
                    for transition_index, transition in enumerate(transition_order):
                        row = lookup.get(transition)
                        if row is not None and row.get("nll_improvement") is not None:
                            matrix[transition_index, exposure_index] = float(row["nll_improvement"])
                if normalized:
                    totals = matrix.sum(axis=0)
                    valid = np.abs(totals) > 1e-12
                    matrix[:, valid] = matrix[:, valid] / totals[valid]
                    matrix[:, ~valid] = 0.0
                for transition_index, transition in enumerate(transition_order):
                    values = matrix[transition_index]
                    bottoms = np.where(values >= 0, positive_bottom, negative_bottom)
                    ax.bar(
                        x,
                        values,
                        bottom=bottoms,
                        width=.72,
                        color=transition_colors[transition_index],
                        label=transition_labels[transition],
                    )
                    positive_bottom += np.where(values >= 0, values, 0)
                    negative_bottom += np.where(values < 0, values, 0)
                ax.axhline(0, color="black", lw=.8)
                _panel_label(ax, panel_index, model)
                ax.set_xticks(x, [f"{100 * exposure:.0f}%" for exposure in exposures], rotation=0)
                if panel_index >= 2:
                    ax.set_xlabel("Training exposure")
                if panel_index % 2 == 0:
                    ax.set_ylabel("Share of 0→full gain" if normalized else "Incremental ΔNLL")
                style_axes(ax)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)), frameon=False, fontsize=8)
            fig.suptitle(title, y=.985)
            fig.subplots_adjust(wspace=.08, hspace=.15, bottom=.14, top=.92)
            note = (
                "Bars show NLL(before)-NLL(after) for each successive history-depth transition. Native segment-level paired-case CIs remain in the source table but are not overlaid on stacked segments."
                if not normalized
                else "Each stacked segment is divided by the sum of successive NLL improvements for that model/checkpoint; bars therefore show the share of the total 0→full history benefit attributable to each transition."
            )
            return _record(root, key, title, note, fig)

        output.append(
            _stacked(
                False,
                "history/07_history_depth_incremental",
                "Incremental benefit of additional prior encounters",
            )
        )
        output.append(
            _stacked(
                True,
                "history/07b_history_depth_incremental_normalized",
                "Normalized incremental history benefit",
            )
        )
    return output


def _matched(frame: Any, target: float) -> Any:
    import polars as pl

    pieces = []
    for model in MODEL_ORDER:
        q = frame.filter(pl.col("model_label") == model)
        if q.height == 0:
            continue
        exposures = [float(value) for value in q.get_column("exposure_fraction").drop_nulls().unique()]
        if not exposures:
            continue
        nearest = min(exposures, key=lambda value: abs(value - target))
        if abs(nearest - target) <= .03:
            pieces.append(q.filter((pl.col("exposure_fraction") - nearest).abs() < 1e-9))
    return pl.concat(pieces, how="vertical") if pieces else frame.head(0)


def _metric_ylim(future: Any, metric: str, fixed_min: float | None, fixed_max: float | None) -> tuple[float | None, float | None]:
    import polars as pl

    if fixed_min is not None and fixed_max is not None:
        return fixed_min, fixed_max
    values = [
        float(value)
        for value in future.filter(pl.col("metric") == metric).get_column("estimate").drop_nulls().to_list()
        if finite(value) is not None
    ]
    if not values:
        return fixed_min, fixed_max
    lo = min(values)
    hi = max(values)
    if metric == "brier_skill_score":
        lo = min(0.0, lo)
        hi = max(0.0, hi)
        span = max(.05, hi - lo)
        return lo - .08 * span, hi + .08 * span
    if fixed_min is None:
        span = max(.01, hi - lo)
        fixed_min = lo - .05 * span
    if fixed_max is None:
        fixed_max = hi * 1.08 if hi > 0 else hi + .01
    return fixed_min, fixed_max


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
        for metric, _, _, ymin, ymax in FUTURE_METRICS
    }
    fig, axes = plt.subplots(
        len(outcomes),
        len(FUTURE_METRICS),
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
        for col_index, (metric, label, direction, _, _) in enumerate(FUTURE_METRICS):
            ax = axes[row_index, col_index]
            metric_frame = endpoint.filter(pl.col("metric") == metric)
            available = [model for model in MODEL_ORDER if metric_frame.filter(pl.col("model_label") == model).height]
            width = .82 / max(1, len(available))
            for model_index, model in enumerate(available):
                values: list[float] = []
                lower: list[float | None] = []
                upper: list[float | None] = []
                for horizon in horizons:
                    q = metric_frame.filter(
                        (pl.col("model_label") == model)
                        & (pl.col("horizon_days") == horizon)
                    )
                    values.append(float(q.get_column("estimate")[0]) if q.height else np.nan)
                    lower.append(finite(q.get_column("ci_lower")[0]) if q.height else None)
                    upper.append(finite(q.get_column("ci_upper")[0]) if q.height else None)
                yy = np.asarray(values, dtype=float)
                lo = np.asarray([np.nan if value is None else value for value in lower])
                hi = np.asarray([np.nan if value is None else value for value in upper])
                valid = np.isfinite(yy) & np.isfinite(lo) & np.isfinite(hi)
                kwargs: dict[str, Any] = {}
                if bool(valid.any()):
                    kwargs["yerr"] = np.vstack([
                        np.where(valid, yy - lo, 0),
                        np.where(valid, hi - yy, 0),
                    ])
                    kwargs["capsize"] = 0
                ax.bar(
                    x - .41 + width / 2 + model_index * width,
                    yy,
                    width=width,
                    color=MODEL_COLORS[model],
                    alpha=.88,
                    **kwargs,
                )
            if row_index == 0:
                arrow = "↑" if direction.startswith("higher") else "↓"
                ax.set_title(f"{label} {arrow}\n{direction}", fontsize=10.5, weight="bold", pad=9)
            if col_index == 0:
                ax.set_ylabel(row_label, fontsize=9.5, weight="bold")
            ax.set_xticks(
                x,
                [f"{horizon // 365}y" if long_horizon else f"{horizon}d" for horizon in horizons],
                fontsize=8,
            )
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[model]) for model in MODEL_ORDER]
    fig.legend(handles, MODEL_ORDER, loc="lower center", ncol=4, frameon=False)
    title = (
        "Long-horizon forecasting at matched training exposure"
        if long_horizon
        else "Short-horizon forecasting at matched training exposure"
    )
    fig.suptitle(title, y=.995, fontsize=15, weight="bold")
    fig.tight_layout(rect=[.025, .05, 1, .965], w_pad=1.25, h_pad=1.4)
    # Probability error (Brier) is separated from skill/calibration; coverage is
    # separated from probability-quality columns.  This placement follows the
    # review markup and keeps the metric-direction headers visually coherent.
    for col_after in (2, 4):
        right = axes[0, col_after].get_position().x1
        left = axes[0, col_after + 1].get_position().x0
        xpos = (right + left) / 2
        fig.add_artist(
            Line2D(
                [xpos, xpos],
                [.07, .93],
                transform=fig.transFigure,
                color="#B8B8B8",
                linewidth=1.0,
            )
        )
    key = (
        "future/08_long_horizon_metric_matrix"
        if long_horizon
        else "future/09_short_horizon_metric_matrix"
    )
    return _record(
        root,
        key,
        title,
        "Each metric column uses one common y scale across outcome rows. Column headers explicitly state metric direction. Native CIs are drawn when present; the current v1.1 scorer natively persists Brier-score CIs.",
        fig,
    )


def training_loss_rows(project_root: Path, frame: Any) -> list[dict[str, Any]]:
    """Read persisted per-log training loss without rerunning model forwards."""
    import polars as pl

    output: list[dict[str, Any]] = []
    for run in sorted(frame.get_column("run_name").drop_nulls().unique().to_list()):
        q = frame.filter(pl.col("run_name") == run)
        labels = q.get_column("model_label").drop_nulls().unique().to_list()
        if not labels:
            continue
        path = project_root / "reports/training" / str(run) / "metrics.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("type") != "train" or row.get("train_loss") is None:
                continue
            planned = int(row.get("planned_total_steps") or 0)
            step = int(row.get("step") or 0)
            exposure = finite(row.get("overall_progress_percent"))
            if exposure is None and planned > 0:
                exposure = 100.0 * step / planned
            output.append(
                {
                    "run_name": str(run),
                    "model_label": str(labels[0]),
                    "step": step,
                    "exposure_percent": exposure,
                    "train_loss": float(row["train_loss"]),
                    "tokens_seen": int(row.get("tokens_seen") or 0),
                }
            )
    return output


def training_loss_figure(rows: list[dict[str, Any]], root: Path) -> dict[str, str] | None:
    import matplotlib.pyplot as plt

    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for model in MODEL_ORDER:
        current = sorted([row for row in rows if row["model_label"] == model], key=lambda row: row["step"])
        if not current:
            continue
        x = np.asarray([float(row["exposure_percent"]) for row in current], dtype=float)
        y = np.asarray([float(row["train_loss"]) for row in current], dtype=float)
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.18, linewidth=.8)
        # Five-log moving average suppresses minibatch/log-window noise while the
        # faint raw trace remains visible.
        window = min(5, len(y))
        if window > 1:
            kernel = np.ones(window) / window
            smooth = np.convolve(y, kernel, mode="valid")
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
    ax.set_ylabel("Training NLL")
    ax.set_title("Training loss vs training exposure")
    apply_training_exposure_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        "core/01b_training_nll_learning",
        "Training loss vs training exposure",
        "Training loss is read directly from trainer metrics.jsonl. Faint lines show logged token-weighted training-loss windows; thick lines show a five-log moving average. No inferential CI is attached to stochastic training minibatches.",
        fig,
    )


def _training_loss_at_step(training: Sequence[Mapping[str, Any]], run: str, step: int) -> float | None:
    rows = [row for row in training if str(row["run_name"]) == str(run)]
    if not rows:
        return None
    nearest = min(rows, key=lambda row: abs(int(row["step"]) - int(step)))
    return float(nearest["train_loss"])


def performance_vs_training_loss(frame: Any, training: list[dict[str, Any]], root: Path) -> dict[str, str] | None:
    """Curiosity-inspired view of downstream metrics against optimization loss."""
    import matplotlib.pyplot as plt
    import polars as pl

    if not training:
        return None
    panels: list[tuple[str, str, list[dict[str, Any]]]] = []

    encounter = frame.filter(
        (pl.col("evaluation_type") == "encounter_completion")
        & (pl.col("metric") == "end_to_end_macro_case_f1")
    ).to_dicts()
    panels.append(("Current encounter F1", "higher is better", encounter))

    next_skill = frame.filter(
        (pl.col("evaluation_type") == "future_next_encounter")
        & (pl.col("metric") == "brier_skill_score")
        & (pl.col("probability_mode") == "end_to_end")
    )
    if "group_type" in next_skill.columns:
        preferred = next_skill.filter(pl.col("group_type") == "overall")
        if preferred.height:
            next_skill = preferred
    panels.append(("Next-encounter Brier skill", "higher is better", next_skill.to_dicts()))

    future = frame.filter(
        (pl.col("evaluation_type") == "shared_future_forecast")
        & (pl.col("metric") == "auroc")
        & (pl.col("probability_mode") == "end_to_end")
    )
    for panel_name, title in (("ambulatory", "Short-horizon mean AUROC"), ("long_term_shared", "Long-horizon mean AUROC")):
        q = future.filter(pl.col("panel") == panel_name)
        grouped = []
        if q.height:
            for key, group in q.group_by(["model_label", "run_name", "artifact_step", "exposure_fraction"]):
                model, run, step, exposure = key
                values = [float(value) for value in group.get_column("estimate").drop_nulls().to_list()]
                if values:
                    grouped.append({
                        "model_label": model,
                        "run_name": run,
                        "artifact_step": step,
                        "exposure_fraction": exposure,
                        "estimate": float(np.mean(values)),
                    })
        panels.append((title, "higher is better", grouped))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    any_point = False
    for panel_index, (ax, (title, direction, rows)) in enumerate(zip(axes.flat, panels, strict=True)):
        for model in MODEL_ORDER:
            current = [row for row in rows if str(row.get("model_label")) == model]
            xx: list[float] = []
            yy: list[float] = []
            exposure: list[float] = []
            for row in current:
                loss = _training_loss_at_step(training, str(row["run_name"]), int(row["artifact_step"]))
                estimate = finite(row.get("estimate"))
                if loss is None or estimate is None:
                    continue
                xx.append(loss)
                yy.append(estimate)
                exposure.append(100 * float(row.get("exposure_fraction") or 0))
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
                for xpos, ypos, exp in zip(xx, yy, exposure, strict=True):
                    if exp in {25.0, 50.0, 75.0, 100.0}:
                        ax.annotate(f"{exp:.0f}%", (xpos, ypos), xytext=(3, 3), textcoords="offset points", fontsize=6, alpha=.65)
        ax.set_title(f"({chr(65 + panel_index)}) {title}\n{direction}", fontsize=10)
        ax.set_xlabel("Logged training NLL near checkpoint")
        ax.set_ylabel(title)
        style_axes(ax)
    if not any_point:
        plt.close(fig)
        return None
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Downstream performance vs training loss", y=.985)
    fig.subplots_adjust(wspace=.24, hspace=.27, bottom=.11, top=.89)
    return _record(
        root,
        "core/02b_downstream_vs_training_loss",
        "Downstream performance vs training loss",
        "Curiosity-inspired analysis using SEEK's persisted trainer logs and frozen evaluation outputs. Each point is a model/checkpoint; training loss is the nearest logged training-loss window to that checkpoint. No new model inference is performed.",
        fig,
    )


def compute_scaling_figure(frame: Any, root: Path) -> dict[str, str] | None:
    """Plot held-out NLL against the standard approximate dense-transformer 6ND compute proxy."""
    import matplotlib.pyplot as plt
    import polars as pl

    rows = frame.filter(
        (pl.col("evaluation_type") == "token_loss")
        & (pl.col("metric") == "overall_nll")
    ).to_dicts()
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for model in MODEL_ORDER:
        current = sorted([row for row in rows if row.get("model_label") == model], key=lambda row: int(row.get("tokens_seen") or 0))
        xx: list[float] = []
        yy: list[float] = []
        for row in current:
            params = finite(row.get("parameter_count"))
            tokens = finite(row.get("tokens_seen"))
            if params is None or tokens is None:
                continue
            # Approximate training FLOPs, following the common 6 * parameters *
            # training-tokens convention.  This is an algorithmic compute proxy,
            # not a hardware-counter measurement.
            flops = 6.0 * params * tokens
            xx.append(flops / 1e15)  # PFLOP
            yy.append(float(row["estimate"]))
        if xx:
            ax.plot(xx, yy, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], linewidth=1.8, label=model, alpha=.85)
    ax.set_xscale("log")
    ax.set_xlabel("Approximate cumulative training compute (PFLOP; 6 × parameters × tokens)")
    ax.set_ylabel("Held-out NLL")
    ax.set_title("Held-out loss vs approximate training compute")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        "compute/18_loss_vs_training_flops",
        "Held-out loss vs approximate training compute",
        "Approximate algorithmic training compute uses FLOPs ≈ 6ND, where N is trainable parameter count and D is cumulative training tokens. It is intended for model-scale comparison and is not an accelerator FLOP counter.",
        fig,
    )


def rollout_convergence_figure(frame: Any, root: Path, matched_exposure: float) -> dict[str, str] | None:
    """Render v1.1 Monte Carlo convergence from retained rollout-convergence tables."""
    import matplotlib.pyplot as plt
    import polars as pl

    future = _matched(
        frame.filter(pl.col("evaluation_type") == "shared_future_forecast"),
        matched_exposure,
    )
    if future.height == 0:
        return None
    source_rows = future.select([
        "model_label", "run_name", "artifact_step", "exposure_fraction", "source_path"
    ]).drop_nulls().unique().to_dicts()
    records: list[dict[str, Any]] = []
    for source in source_rows:
        root_path = Path(str(source["source_path"]))
        candidates = [
            root_path / "rollout_convergence.parquet",
            root_path / "scoring" / "rollout_convergence.parquet",
            root_path.parent / "scoring" / "rollout_convergence.parquet",
            root_path / "finalized" / "rollout_convergence.parquet",
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            matches = list(root_path.glob("**/rollout_convergence.parquet")) if root_path.exists() else []
            path = matches[0] if matches else None
        if path is None:
            continue
        try:
            table = pl.read_parquet(path)
        except Exception:
            continue
        required = {"rollout_count", "mean_absolute_probability_delta_vs_32"}
        if not required.issubset(table.columns):
            continue
        # End-to-end is the primary probability definition. Aggregate all frozen
        # outcomes/horizons so one curve summarizes test-time sampling stability.
        if "probability_mode" in table.columns:
            primary = table.filter(pl.col("probability_mode") == "end_to_end")
            if primary.height:
                table = primary
        for rollout_count, group in table.group_by("rollout_count"):
            count = int(rollout_count[0] if isinstance(rollout_count, tuple) else rollout_count)
            values = [
                float(value)
                for value in group.get_column("mean_absolute_probability_delta_vs_32").drop_nulls().to_list()
            ]
            if values:
                records.append({
                    **source,
                    "rollout_count": count,
                    "mean_abs_delta": float(np.mean(values)),
                })
    if not records:
        return None
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for model in MODEL_ORDER:
        rows = sorted([row for row in records if row["model_label"] == model], key=lambda row: row["rollout_count"])
        if not rows:
            continue
        # If multiple matched FULL checkpoints exist, summarize across them at
        # each rollout count rather than letting repeated curves obscure the plot.
        by_count: dict[int, list[float]] = {}
        for row in rows:
            by_count.setdefault(int(row["rollout_count"]), []).append(float(row["mean_abs_delta"]))
        xx = sorted(by_count)
        yy = [float(np.mean(by_count[count])) for count in xx]
        ax.plot(xx, yy, marker=MODEL_MARKERS[model], color=MODEL_COLORS[model], linewidth=2, label=model, alpha=.86)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("Simulated trajectories per case")
    ax.set_ylabel("Mean |probability(N) - probability(32)|")
    ax.set_title("Monte Carlo rollout convergence at matched training exposure")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        "future/09b_rollout_convergence",
        "Monte Carlo rollout convergence",
        "Uses the retained v1.1 rollout_convergence table and the prespecified nested N=1,2,4,8,16,32 trajectory counts. The y-axis is mean absolute end-to-end probability deviation from the N=32 estimate, averaged over available frozen outcomes/horizons and matched FULL checkpoints.",
        fig,
    )


def _completed_evaluation_records(frame: Any, complete: set[tuple[str, int]]) -> list[dict[str, Any]]:
    import polars as pl

    telemetry = frame.filter(pl.col("evaluation_type") == "evaluation_telemetry")
    by: dict[tuple[str, int, int, str, float], dict[str, Any]] = {}
    for row in telemetry.to_dicts():
        key_id = (str(row["run_name"]), int(row["artifact_step"]))
        if key_id not in complete:
            continue
        key = (
            str(row["model_label"]),
            int(row.get("milestone_index") or 0),
            int(row["artifact_step"]),
            str(row.get("evaluation_tier") or "unknown"),
            float(row.get("exposure_fraction") or 0),
        )
        record = by.setdefault(
            key,
            {
                "model_label": key[0],
                "milestone_index": key[1],
                "artifact_step": key[2],
                "evaluation_tier": key[3],
                "exposure_fraction": key[4],
                "wall_seconds": 0.0,
                "gpu_energy_kwh": 0.0,
                "stages": {},
            },
        )
        metric = str(row["metric"])
        value = finite(row.get("estimate"))
        if value is None or metric not in {"wall_seconds", "gpu_energy_kwh"}:
            continue
        record[metric] += float(value)
        stage = str(row.get("group_value") or "")
        stage_values = record["stages"].setdefault(
            stage,
            {"wall_seconds": 0.0, "gpu_energy_kwh": 0.0},
        )
        stage_values[metric] += float(value)
    return list(by.values())


def evaluation_systems(frame: Any, complete: set[tuple[str, int]], root: Path) -> list[dict[str, str]]:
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
                    marker=MODEL_MARKERS[model],
                    color=MODEL_COLORS[model],
                    lw=2,
                    label=model,
                    alpha=.86,
                )
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        apply_training_exposure_axis(ax)
        style_axes(ax)
        ax.legend(frameon=False)
        fig.tight_layout()
        output.append(_record(root, key, title, "Completed checkpoints only; direct systems measurements. X-axis is actual training exposure.", fig))

    # Every completed checkpoint, separated by scientific workload tier.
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
        ax.set_title(f"{tier.upper()} checkpoints")
        ax.set_xlabel("Evaluation wall time / checkpoint (h)")
        ax.set_ylabel("Evaluation GPU energy / checkpoint (kWh)")
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Evaluation time-energy relationship by checkpoint tier", y=.98)
    fig.tight_layout(rect=[0, .07, 1, .95])
    output.append(_record(root, "systems/14_evaluation_time_energy", "Evaluation time-energy relationship by checkpoint tier", "Each point is one completed checkpoint; labels show training exposure. FAST and FULL evaluations are separated because their scientific workloads differ.", fig))

    # General model-level summary: one point per model over all completed work,
    # plus a FULL-only panel for like-for-like scientific workload comparison.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    for ax, tier in zip(axes, (None, "full"), strict=True):
        for model in MODEL_ORDER:
            rows = [
                row for row in records
                if row["model_label"] == model
                and (tier is None or row["evaluation_tier"] == tier)
            ]
            if not rows:
                continue
            xval = float(np.mean([float(row["wall_seconds"]) for row in rows])) / 3600
            yval = float(np.mean([float(row["gpu_energy_kwh"]) for row in rows]))
            ax.scatter(xval, yval, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], s=95)
            ax.annotate(f"{model} (n={len(rows)})", (xval, yval), xytext=(6, 5), textcoords="offset points", fontsize=8)
        ax.set_title("All completed evaluations" if tier is None else "FULL evaluations only")
        ax.set_xlabel("Mean wall time / checkpoint (h)")
        ax.set_ylabel("Mean GPU energy / checkpoint (kWh)")
        style_axes(ax)
    fig.suptitle("Evaluation time-energy tradeoff by model", y=.98)
    fig.tight_layout(rect=[0, 0, 1, .94])
    output.append(_record(root, "systems/15_evaluation_model_time_energy", "Evaluation time-energy tradeoff by model", "One point per model. Panel A summarizes all completed evaluations; panel B restricts to FULL checkpoints for like-for-like scientific workload comparison.", fig))

    # One point per model-stage; y log scale handles the orders-of-magnitude
    # spread visible in the v3 review packet while retaining wall time in hours.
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
    ax.set(xlabel="Mean stage wall time (h)", ylabel="Mean stage GPU energy (kWh; log scale)", title="FULL evaluation stage time-energy profile")
    style_axes(ax)
    from matplotlib.lines import Line2D
    model_handles = [Line2D([0], [0], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], linestyle="None", label=model) for model in MODEL_ORDER]
    stage_handles = black_style_handles([(label, "None", marker) for label, marker in EVALUATION_STAGE_STYLES.values()])
    legend1 = ax.legend(handles=model_handles, title="Model color", loc="upper left", frameon=False)
    ax.add_artist(legend1)
    ax.legend(handles=stage_handles, title="Evaluation stage marker", loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    output.append(_record(root, "systems/16_evaluation_stage_time_energy", "FULL evaluation stage time-energy profile", "Each point is the mean wall time and GPU energy for one model-stage across completed FULL checkpoints. GPU energy uses a logarithmic y-axis; administrative marker stages are omitted.", fig))
    return output
