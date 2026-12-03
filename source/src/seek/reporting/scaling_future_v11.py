"""v11 future-forecast reporting refinements.

Keeps the frozen v1.1 estimands intact while standardizing Figure 12/13 canvas
sizes and making Monte Carlo convergence distributions easier to interpret.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

import seek.reporting.scaling_plots_future as _future
import seek.reporting.scaling_rollout_violin_v6 as _violin
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import MODEL_COLORS, MODEL_ORDER, save_figure, style_axes

METRICS = (
    ("auroc", "AUROC", .5, 1.0, "↑ better"),
    ("auprc", "AUPRC", 0.0, 1.0, "↑ better"),
    ("brier_score", "Brier score", 0.0, None, "↓ better"),
    ("brier_skill_score", "Brier skill", None, None, "↑ better"),
    ("expected_calibration_error", "ECE", 0.0, None, "↓ better"),
    ("coverage_fraction", "Coverage", 0.0, 1.0, "↑ better"),
)
METRIC_GRID_COLUMNS = (0, 1, 2, 4, 5, 6)
ROLLOUT_COUNTS = (1, 2, 4, 8, 16)
DISPLAY_TAIL = .25


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any, **extra: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note, **extra}


def _draw_interval(ax: Any, *, x: float, estimate: float, lower: float | None, upper: float | None, color: str) -> None:
    """Draw an absolute lower→upper interval without assuming it contains estimate."""
    if lower is None or upper is None:
        return
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return
    lo, hi = sorted((float(lower), float(upper)))
    ax.vlines(float(x), lo, hi, color=color, linewidth=.85, alpha=.92, zorder=4)
    cap = .018
    ax.hlines([lo, hi], float(x) - cap, float(x) + cap, color=color, linewidth=.75, alpha=.92, zorder=4)


def future_matrix(frame: Any, root: Path, matched_exposure: float, long_horizon: bool) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import polars as pl

    future = _future._matched(
        frame.filter((pl.col("evaluation_type") == "shared_future_forecast") & (pl.col("probability_mode") == "end_to_end")),
        float(matched_exposure),
    )
    if future.height == 0:
        return None
    outcomes = _future.LONG_OUTCOMES if long_horizon else _future.SHORT_OUTCOMES
    ylimits = {metric: _future._metric_ylim(future, metric, ymin, ymax) for metric, _label, ymin, ymax, _direction in METRICS}

    # Fixed canvas for Figures 12 and 13 so review/manuscript sizing is identical.
    fig = plt.figure(figsize=(23.0, 16.6))
    grid = fig.add_gridspec(
        len(outcomes), 7, width_ratios=(1, 1, 1, .13, 1, 1, 1),
        wspace=.26, hspace=.32,
    )
    axes: list[list[Any]] = []
    for row_index in range(len(outcomes)):
        axes.append([fig.add_subplot(grid[row_index, col]) for col in METRIC_GRID_COLUMNS])

    for row_index, definition in enumerate(outcomes):
        if long_horizon:
            outcome, row_label = definition; panel = "long_term_shared"
        else:
            panel, outcome, row_label = definition
        endpoint = future.filter((pl.col("panel") == panel) & (pl.col("outcome_name") == outcome))
        horizons = sorted(int(v) for v in endpoint.get_column("horizon_days").drop_nulls().unique())
        x = np.arange(len(horizons), dtype=float)
        for metric_index, (metric, label, _ymin, _ymax, direction) in enumerate(METRICS):
            ax = axes[row_index][metric_index]
            metric_frame = endpoint.filter(pl.col("metric") == metric)
            available = [m for m in MODEL_ORDER if metric_frame.filter(pl.col("model_label") == m).height]
            width = .82 / max(1, len(available))
            for model_index, model in enumerate(available):
                estimates: list[float] = []; lower: list[float | None] = []; upper: list[float | None] = []
                for horizon in horizons:
                    q = metric_frame.filter((pl.col("model_label") == model) & (pl.col("horizon_days") == int(horizon)))
                    estimates.append(float(q.get_column("estimate")[0]) if q.height else np.nan)
                    lower.append(finite(q.get_column("ci_lower")[0]) if q.height else None)
                    upper.append(finite(q.get_column("ci_upper")[0]) if q.height else None)
                positions = x - .41 + width / 2 + model_index * width
                ax.bar(positions, np.asarray(estimates, dtype=float), width=width, color=MODEL_COLORS[model], alpha=.88)
                for xpos, estimate, lo, hi in zip(positions, estimates, lower, upper, strict=True):
                    if np.isfinite(estimate):
                        _draw_interval(ax, x=float(xpos), estimate=float(estimate), lower=lo, upper=hi, color=MODEL_COLORS[model])
            if row_index == 0:
                ax.set_title(label, fontsize=11.7, weight="bold", pad=8)
            if row_index == len(outcomes) - 1:
                ax.text(.5, -.30, direction, transform=ax.transAxes, ha="center", va="top", fontsize=8.3, color="0.37")
            if metric_index == 0:
                ax.set_ylabel(row_label, fontsize=9.6, weight="bold")
            ax.set_xticks(x, [f"{h // 365}y" if long_horizon else f"{h}d" for h in horizons], fontsize=8)
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None: ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in MODEL_ORDER]
    fig.legend(handles, MODEL_ORDER, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .008))
    title = "Long-horizon forecasting at matched training exposure" if long_horizon else "Short-horizon forecasting at matched training exposure"
    fig.suptitle(title, y=.988, fontsize=14.5, weight="bold")
    fig.subplots_adjust(left=.075, right=.992, top=.94, bottom=.105)
    left = axes[0][2].get_position().x1; right = axes[0][3].get_position().x0
    fig.add_artist(Line2D([(left + right) / 2] * 2, [.105, .925], transform=fig.transFigure, color="#E0E0E0", linewidth=.55))
    key = "future/08_long_horizon_metric_matrix" if long_horizon else "future/09_short_horizon_metric_matrix"
    return _record(
        root, key, title,
        "Figures 12 and 13 use the same fixed canvas size. Each metric column has one shared y scale across outcome rows, with a dedicated directionality footer and a visual spacer between Brier score and Brier skill. Confidence intervals are drawn from their absolute retained/recovered lower and upper endpoints, which remains valid even when a percentile interval does not contain the plotted point estimate.",
        fig,
    )


def _signed_convergence(frame: Any, matched_exposure: float) -> dict[str, dict[int, np.ndarray]]:
    """Reconstruct signed p(N)-p(32) from retained compact rollouts."""
    import polars as pl

    future = _future._matched(
        frame.filter((pl.col("evaluation_type") == "shared_future_forecast") & (pl.col("probability_mode") == "end_to_end")),
        float(matched_exposure),
    )
    source_rows = future.select(["model_label", "source_path"]).drop_nulls().unique().to_dicts()
    output: dict[str, dict[int, list[float]]] = {m: {n: [] for n in ROLLOUT_COUNTS} for m in MODEL_ORDER}
    for source in source_rows:
        model = str(source["model_label"])
        if model not in output: continue
        scoring = Path(str(source["source_path"])); compact_path = scoring / "compact_rollouts.parquet"; probability_path = scoring / "case_probabilities.parquet"
        if not compact_path.exists() or not probability_path.exists(): continue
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
                for outcome_name, horizon in endpoints:
                    column = f"first_{outcome_name}_days"
                    if column not in case.columns: continue
                    first_days = case.get_column(column).to_list()
                    events = np.asarray([1.0 if value is not None and float(value) <= float(horizon) else 0.0 for value in first_days], dtype=float)
                    if events.size < 32: continue
                    reference = float(np.mean(events[:32]))
                    for count in ROLLOUT_COUNTS:
                        output[model][count].append(float(np.mean(events[:count])) - reference)
    return {m: {n: np.asarray(v, dtype=float) for n, v in by_n.items() if v} for m, by_n in output.items() if any(by_n.values())}


def _bucket_view(distributions: Mapping[str, Mapping[int, np.ndarray]], root: Path, *, absolute: bool, cumulative: bool) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not distributions: return None
    if absolute:
        edges = np.linspace(0.0, DISPLAY_TAIL, 26)
        xlabel = "|p(N) − p(32)|"
    else:
        edges = np.linspace(-DISPLAY_TAIL, DISPLAY_TAIL, 41)
        xlabel = "p(N) − p(32)"
    centers = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, 5, figsize=(18.0, 3.9), sharex=True, sharey=True)
    any_values = False
    for ax, count in zip(axes, ROLLOUT_COUNTS, strict=True):
        for model in MODEL_ORDER:
            values = np.asarray((distributions.get(model) or {}).get(count, []), dtype=float)
            values = values[np.isfinite(values)]
            if absolute: values = np.abs(values)
            values = values[(values >= edges[0]) & (values <= edges[-1])]
            if values.size == 0: continue
            any_values = True
            mass, _ = np.histogram(values, bins=edges)
            mass = mass.astype(float) / float(values.size)
            y = np.cumsum(mass) if cumulative else mass
            ax.step(centers, y, where="mid", color=MODEL_COLORS[model], linewidth=1.15, alpha=.90, label=model)
        ax.set_title(f"N={count}", fontsize=9.5, weight="bold")
        ax.set_xlabel(xlabel, fontsize=8)
        style_axes(ax)
        ax.spines["top"].set_visible(True); ax.spines["top"].set_linewidth(.7)
    if not any_values:
        plt.close(fig); return None
    axes[0].set_ylabel("Cumulative mass" if cumulative else "Probability mass")
    axes[-1].spines["right"].set_visible(True); axes[-1].spines["right"].set_linewidth(.7)
    handles, labels = axes[0].get_legend_handles_labels(); fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    descriptor = ("absolute" if absolute else "signed") + (" cumulative-mass" if cumulative else " probability-mass")
    title = f"Monte Carlo {descriptor} distribution by rollout count"
    fig.suptitle(title, y=.99); fig.subplots_adjust(wspace=0, bottom=.22, top=.86)
    key = f"future/09b_rollout_{'absolute' if absolute else 'signed'}_{'cmf' if cumulative else 'pmf'}"
    return _record(root, key, title, f"Bucketed {'absolute' if absolute else 'signed'} p(N)-p(32) values reconstructed from retained compact rollouts. Panels are grouped by rollout count so all four SEEK models are directly overlaid at a common N. Display tails are truncated at ±0.25 (or 0-0.25 for absolute error); observations outside the displayed support are omitted from the plotted conditional mass but remain in the retained artifacts.", fig)


def _mse_view(distributions: Mapping[str, Mapping[int, np.ndarray]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not distributions: return None
    fig, ax = plt.subplots(figsize=(8.0, 5.0)); any_values = False
    for model in MODEL_ORDER:
        xx: list[int] = []; yy: list[float] = []
        for count in ROLLOUT_COUNTS:
            values = np.asarray((distributions.get(model) or {}).get(count, []), dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                xx.append(count); yy.append(float(np.mean(values ** 2)))
        if xx:
            any_values = True; ax.plot(xx, yy, color=MODEL_COLORS[model], linewidth=1.35, marker="o", markersize=3.5, label=model)
    if not any_values:
        plt.close(fig); return None
    ax.set_xticks(ROLLOUT_COUNTS); ax.set_xlabel("Simulated trajectories per case"); ax.set_ylabel("Mean squared probability error vs N=32")
    ax.set_title("Monte Carlo probability MSE convergence"); style_axes(ax); ax.legend(frameon=False); fig.tight_layout()
    return _record(root, "future/09b_rollout_mse", "Monte Carlo probability MSE convergence", "Each point is the mean squared signed deviation [p(N)-p(32)]² across the exact retained scored case/outcome/horizon units. N=32 is the reference; no additional model generation is performed.", fig)


def rollout_convergence_figure(frame: Any, root: Path, matched_exposure: float) -> dict[str, Any] | None:
    signed = _signed_convergence(frame, float(matched_exposure))
    if not signed: return None
    primary = _violin.rollout_convergence_figure(frame, root, float(matched_exposure))
    if primary is None: return None
    additions = []
    for absolute, cumulative, label in (
        (True, False, "absolute-error bucketed PMF by N"),
        (True, True, "absolute-error bucketed CMF by N"),
        (False, False, "signed-error bucketed PMF by N"),
        (False, True, "signed-error bucketed CMF by N"),
    ):
        record = _bucket_view(signed, root, absolute=absolute, cumulative=cumulative)
        if record is not None: additions.append({"label": label, "png": record["png"], "pdf": record["pdf"]})
    mse = _mse_view(signed, root)
    if mse is not None: additions.append({"label": "probability MSE vs rollout count", "png": mse["png"], "pdf": mse["pdf"]})
    primary["alternates"] = list(primary.get("alternates") or []) + additions
    primary["ci_note"] = str(primary.get("ci_note") or "") + " Lettered distributional companions group panels by rollout count (N=1/2/4/8/16) with all four models overlaid, include absolute and signed bucketed probability-mass/cumulative-mass views truncated at 0.25 for display, and summarize mean squared probability deviation from N=32."
    return primary
