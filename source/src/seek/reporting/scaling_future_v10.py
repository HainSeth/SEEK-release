"""v10 future-forecast presentation refinements.

Adds a dedicated directionality row and spacing to the long/short metric matrices,
and augments the Monte Carlo convergence violin with empirical PDF/CDF views.
No model inference is performed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import seek.reporting.scaling_plots_future as _future
import seek.reporting.scaling_rollout_violin_v6 as _violin
from seek.reporting.scaling_plots_v5 import _convergence_distributions
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_ORDER,
    black_style_handles,
    save_figure,
    style_axes,
)

METRICS = (
    ("auroc", "AUROC", .5, 1.0, "↑ better"),
    ("auprc", "AUPRC", 0.0, 1.0, "↑ better"),
    ("brier_score", "Brier score", 0.0, None, "↓ better"),
    ("brier_skill_score", "Brier skill", None, None, "↑ better"),
    ("expected_calibration_error", "ECE", 0.0, None, "↓ better"),
    ("coverage_fraction", "Coverage", 0.0, 1.0, "↑ better"),
)
# A real spacer separates Brier score and Brier skill. Grid column 3 is empty.
METRIC_GRID_COLUMNS = (0, 1, 2, 4, 5, 6)
ROLLOUT_COUNTS = (1, 2, 4, 8, 16)
ROLLOUT_STYLES = (
    ("-", "o"),
    ("--", "s"),
    ("-.", "^"),
    (":", "D"),
    ((0, (3, 1, 1, 1)), "P"),
)


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any, **extra: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note, **extra}


def _draw_bar_confidence_intervals(
    ax: Any,
    *,
    positions: Sequence[float],
    lower: Sequence[float | None],
    upper: Sequence[float | None],
    bar_width: float,
) -> None:
    """Draw absolute CI endpoints without assuming the point estimate lies inside.

    Matplotlib's ``bar(..., yerr=...)`` expects non-negative distances from the
    bar height. Percentile/recovered confidence intervals can legitimately sit
    wholly above or below a point estimate, so converting absolute lower/upper
    endpoints into ``estimate-lower`` and ``upper-estimate`` can create negative
    yerr values. Drawing the retained endpoints directly is both more robust and
    scientifically faithful.
    """
    xx = np.asarray(positions, dtype=float)
    lo = np.asarray([np.nan if value is None else float(value) for value in lower], dtype=float)
    hi = np.asarray([np.nan if value is None else float(value) for value in upper], dtype=float)
    valid = np.isfinite(xx) & np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
    if not bool(valid.any()):
        return
    cap_half_width = max(.008, float(bar_width) * .16)
    for xpos, low, high in zip(xx[valid], lo[valid], hi[valid], strict=True):
        ax.vlines(float(xpos), float(low), float(high), color="0.20", linewidth=.72, zorder=4)
        ax.hlines(
            [float(low), float(high)],
            float(xpos) - cap_half_width,
            float(xpos) + cap_half_width,
            color="0.20",
            linewidth=.72,
            zorder=4,
        )


def future_matrix(frame: Any, root: Path, matched_exposure: float, long_horizon: bool) -> dict[str, Any] | None:
    """Outcome rows × metric columns at the requested matched exposure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import polars as pl

    future = _future._matched(
        frame.filter(
            (pl.col("evaluation_type") == "shared_future_forecast")
            & (pl.col("probability_mode") == "end_to_end")
        ),
        float(matched_exposure),
    )
    if future.height == 0:
        return None

    outcomes = _future.LONG_OUTCOMES if long_horizon else _future.SHORT_OUTCOMES
    ylimits = {
        metric: _future._metric_ylim(future, metric, ymin, ymax)
        for metric, _label, ymin, ymax, _direction in METRICS
    }
    fig = plt.figure(figsize=(23.0, 3.20 * len(outcomes) + .65))
    grid = fig.add_gridspec(
        len(outcomes),
        7,
        width_ratios=(1, 1, 1, .13, 1, 1, 1),
        wspace=.26,
        hspace=.32,
    )
    axes: list[list[Any]] = []
    for row_index in range(len(outcomes)):
        row_axes = []
        for grid_column in METRIC_GRID_COLUMNS:
            row_axes.append(fig.add_subplot(grid[row_index, grid_column]))
        axes.append(row_axes)

    for row_index, definition in enumerate(outcomes):
        if long_horizon:
            outcome, row_label = definition
            panel = "long_term_shared"
        else:
            panel, outcome, row_label = definition
        endpoint = future.filter(
            (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome)
        )
        horizons = sorted(
            int(value)
            for value in endpoint.get_column("horizon_days").drop_nulls().unique()
        )
        x = np.arange(len(horizons), dtype=float)
        for metric_index, (metric, label, _ymin, _ymax, direction) in enumerate(METRICS):
            ax = axes[row_index][metric_index]
            metric_frame = endpoint.filter(pl.col("metric") == metric)
            available = [
                model
                for model in MODEL_ORDER
                if metric_frame.filter(pl.col("model_label") == model).height
            ]
            width = .82 / max(1, len(available))
            for model_index, model in enumerate(available):
                estimates: list[float] = []
                lower: list[float | None] = []
                upper: list[float | None] = []
                for horizon in horizons:
                    q = metric_frame.filter(
                        (pl.col("model_label") == model)
                        & (pl.col("horizon_days") == int(horizon))
                    )
                    estimates.append(float(q.get_column("estimate")[0]) if q.height else np.nan)
                    lower.append(finite(q.get_column("ci_lower")[0]) if q.height else None)
                    upper.append(finite(q.get_column("ci_upper")[0]) if q.height else None)
                yy = np.asarray(estimates, dtype=float)
                positions = x - .41 + width / 2 + model_index * width
                ax.bar(
                    positions,
                    yy,
                    width=width,
                    color=MODEL_COLORS[model],
                )
                _draw_bar_confidence_intervals(
                    ax,
                    positions=positions,
                    lower=lower,
                    upper=upper,
                    bar_width=width,
                )
            if row_index == 0:
                ax.set_title(label, fontsize=11.7, weight="bold", pad=8)
            if row_index == len(outcomes) - 1:
                ax.text(
                    .5,
                    -.30,
                    direction,
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=8.3,
                    color="0.37",
                )
            if metric_index == 0:
                ax.set_ylabel(row_label, fontsize=9.6, weight="bold")
            ax.set_xticks(
                x,
                [f"{h // 365}y" if long_horizon else f"{h}d" for h in horizons],
                fontsize=8,
            )
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[model]) for model in MODEL_ORDER]
    fig.legend(handles, MODEL_ORDER, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .005))
    title = (
        "Long-horizon forecasting at matched training exposure"
        if long_horizon
        else "Short-horizon forecasting at matched training exposure"
    )
    fig.suptitle(title, y=.985, fontsize=14.5, weight="bold")
    fig.subplots_adjust(left=.075, right=.992, top=.92, bottom=.105)

    # Use the empty spacer between Brier score and Brier skill as a deliberate
    # visual break; the separator is centered in that extra whitespace.
    left = axes[0][2].get_position().x1
    right = axes[0][3].get_position().x0
    fig.add_artist(
        Line2D(
            [(left + right) / 2, (left + right) / 2],
            [.105, .91],
            transform=fig.transFigure,
            color="#D9D9D9",
            linewidth=.65,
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
        "Each metric column uses a common y-axis scale across outcome rows. Metric direction is stated in a dedicated footer row rather than repeated in column titles. A true spacer separates Brier score from Brier skill so the probability-quality columns do not visually run together. Native confidence-interval endpoints are drawn directly, so percentile/recovered intervals need not contain the point estimate. No uncertainty is invented where the retained scorer does not support it.",
        fig,
    )


def _distribution_support(distributions: Mapping[str, Mapping[int, np.ndarray]]) -> float:
    values: list[np.ndarray] = []
    for model in MODEL_ORDER:
        for count in ROLLOUT_COUNTS:
            arr = np.asarray((distributions.get(model) or {}).get(count, []), dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size:
                values.append(arr)
    if not values:
        return .1
    combined = np.concatenate(values)
    return max(.02, min(1.0, float(np.quantile(combined, .995)) * 1.05))


def _distribution_view(
    distributions: Mapping[str, Mapping[int, np.ndarray]],
    root: Path,
    *,
    kind: str,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    if kind not in {"pdf", "cdf"}:
        raise ValueError(kind)
    support = _distribution_support(distributions)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.1), sharex=True, sharey=(kind == "cdf"))
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        by_count = distributions.get(model) or {}
        for (count, (linestyle, marker)) in zip(ROLLOUT_COUNTS, ROLLOUT_STYLES, strict=True):
            values = np.asarray(by_count.get(count, []), dtype=float)
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            if kind == "pdf":
                bins = np.linspace(0.0, support, 61)
                clipped = values[values <= support]
                if clipped.size == 0:
                    continue
                density, edges = np.histogram(clipped, bins=bins, density=True)
                centers = (edges[:-1] + edges[1:]) / 2
                ax.plot(
                    centers,
                    density,
                    color=MODEL_COLORS[model],
                    linestyle=linestyle,
                    linewidth=1.05,
                    alpha=.88,
                    label=f"N={count}",
                )
            else:
                ordered = np.sort(values)
                y = np.arange(1, ordered.size + 1, dtype=float) / ordered.size
                if ordered.size > 2500:
                    index = np.linspace(0, ordered.size - 1, 2500, dtype=int)
                    ordered = ordered[index]
                    y = y[index]
                ax.plot(
                    ordered,
                    y,
                    color=MODEL_COLORS[model],
                    linestyle=linestyle,
                    linewidth=1.05,
                    alpha=.88,
                    label=f"N={count}",
                )
        ax.set_xlim(0.0, support)
        if kind == "cdf":
            ax.set_ylim(0.0, 1.0)
        if panel_index >= 2:
            ax.set_xlabel("|probability(N) − probability(32)|")
        if panel_index % 2 == 0:
            ax.set_ylabel("Density" if kind == "pdf" else "Cumulative probability")
        ax.set_title(f"({chr(65 + panel_index)}) {model}", loc="left", fontsize=9.5, weight="bold")
        style_axes(ax)
    handles = black_style_handles(
        [(f"N={count}", linestyle, marker) for count, (linestyle, marker) in zip(ROLLOUT_COUNTS, ROLLOUT_STYLES, strict=True)]
    )
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    title = (
        "Monte Carlo probability-deviation density"
        if kind == "pdf"
        else "Monte Carlo probability-deviation cumulative distribution"
    )
    fig.suptitle(title, y=.99)
    fig.subplots_adjust(wspace=.08, hspace=.13, bottom=.12, top=.92)
    key = f"future/09b_rollout_convergence_{kind}"
    note = (
        "Empirical density curves use the exact retained case/outcome/horizon absolute probability deviations from the N=32 reference; the x-axis is limited at the pooled 99.5th percentile only for display, while density values are computed from retained observations within that displayed support."
        if kind == "pdf"
        else
        "Empirical cumulative-distribution curves use the exact retained case/outcome/horizon absolute probability deviations from the N=32 reference. Curves may be deterministically thinned to 2,500 plotted coordinates without changing the underlying empirical distribution."
    )
    return _record(root, key, title, note, fig)


def rollout_convergence_figure(frame: Any, root: Path, matched_exposure: float) -> dict[str, Any] | None:
    distributions = _convergence_distributions(frame, float(matched_exposure))
    if not distributions:
        return None
    primary = _violin.rollout_convergence_figure(frame, root, float(matched_exposure))
    if primary is None:
        return None
    pdf = _distribution_view(distributions, root, kind="pdf")
    cdf = _distribution_view(distributions, root, kind="cdf")
    existing = list(primary.get("alternates") or [])
    existing.extend(
        [
            {"label": "empirical PDF by model", "png": pdf["png"], "pdf": pdf["pdf"]},
            {"label": "empirical CDF by model", "png": cdf["png"], "pdf": cdf["pdf"]},
        ]
    )
    primary["alternates"] = existing
    primary["ci_note"] = (
        str(primary.get("ci_note") or "")
        + " Lettered alternate views additionally show empirical probability-deviation PDFs and CDFs by model and rollout count to make distributional convergence easier to interpret."
    )
    return primary
