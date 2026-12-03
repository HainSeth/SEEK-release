"""Manuscript figures for retained-artifact near-term SEEK analyses."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    save_figure,
    style_axes,
)

ROOT_NAME = "seek-near-term-science-v1"

CAPTION_METADATA: dict[str, dict[str, Any]] = {
    "diagnostic/41_downstream_vs_heldout_nll": {
        "figure_number": 42,
        "section": "Generative loss and downstream performance",
        "subfigures": "Four panels show current-encounter end-to-end F1, next-encounter Brier skill, short-horizon mean AUROC, and long-horizon mean AUROC against held-out overall token NLL across the frozen 4-model × 4-checkpoint scaling grid.",
        "shows": "Whether improved held-out generative sequence modeling is associated with improved downstream clinical performance across model size and training exposure.",
        "generation": "Each point joins a frozen scientific evaluation checkpoint to its frozen held-out packed-window token-loss estimate. Spearman correlation, a linear descriptive fit, and a bounded monotonic saturating descriptive fit are empirical summaries of the observed grid and are not universal scaling laws; checkpoint observations within model families are not treated as independent randomized samples.",
    },
    "diagnostic/42_rollout_count_clinical_performance": {
        "figure_number": 43,
        "section": "Test-time simulation scaling",
        "subfigures": "Panels show macro endpoint AUROC, AUPRC, and Brier score for SEEK-T/S/M/L as retained Monte Carlo trajectories per case increase through N=1,2,4,8,16,32.",
        "shows": "How clinical predictive performance changes as test-time simulation budget increases while holding the trained model and frozen evaluation cases fixed.",
        "generation": "For N<32, each point averages 100 deterministic nested uniform-without-replacement subsets of the 32 retained trajectories per case. Bands are the 2.5th-97.5th percentiles across Monte Carlo subset replicates and therefore quantify simulation-sampling variability, not population confidence intervals. N=32 is the exact retained-rollout estimate.",
    },
}


def _root(project_root: Path) -> Path:
    return Path(project_root).resolve() / "reports/experiments" / ROOT_NAME


def _record(root: Path, key: str, title: str, note: str, fig: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": note}


def _downstream_loss_figure(project_root: Path, root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    source = _root(project_root) / "downstream_vs_heldout_nll"
    points_path = source / "aligned_points.parquet"
    fits_path = source / "descriptive_fits.parquet"
    if not points_path.exists() or not fits_path.exists():
        return None
    points = pl.read_parquet(points_path)
    fits = pl.read_parquet(fits_path)
    analyses = points.get_column("analysis_name").unique(maintain_order=True).to_list()
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2))
    for ax, name in zip(axes.flat, analyses, strict=False):
        current = points.filter(pl.col("analysis_name") == name)
        fit_rows = fits.filter(pl.col("analysis_name") == name).to_dicts()
        fit = fit_rows[0] if fit_rows else {}
        for model in MODEL_ORDER:
            q = current.filter(pl.col("model_label") == model).sort("heldout_nll")
            if q.height == 0:
                continue
            ax.scatter(
                q.get_column("heldout_nll"),
                q.get_column("performance"),
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                s=28,
                label=model,
                alpha=.88,
            )
        xmin = float(current.get_column("heldout_nll").min())
        xmax = float(current.get_column("heldout_nll").max())
        xx = np.linspace(xmin, xmax, 200)
        intercept = fit.get("linear_intercept")
        slope = fit.get("linear_slope")
        if intercept is not None and slope is not None:
            ax.plot(xx, float(intercept) + float(slope) * xx, color="0.30", linestyle="--", linewidth=1.0)
        floor = fit.get("saturation_floor")
        amplitude = fit.get("saturation_amplitude")
        rate = fit.get("saturation_rate")
        if floor is not None and amplitude is not None and rate is not None:
            yy = float(floor) + float(amplitude) * (1.0 - np.exp(-float(rate) * np.maximum(xmax - xx, 0.0)))
            ax.plot(xx, yy, color="0.05", linewidth=1.15)
        rho = fit.get("spearman_rho")
        subtitle = str(name)
        if rho is not None:
            subtitle += f"\nSpearman ρ={float(rho):.2f}"
        ax.set_title(subtitle)
        ax.set_xlabel("Held-out overall NLL (lower is better)")
        ax.set_ylabel("Downstream performance")
        ax.invert_xaxis()
        style_axes(ax)
    for ax in axes.flat[len(analyses):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, .05, 1, 1])
    return _record(
        root,
        "diagnostic/41_downstream_vs_heldout_nll",
        "Downstream clinical performance versus held-out generative loss",
        "Descriptive relationships across the frozen model/checkpoint scaling grid. Lower NLL is plotted to the right. Fits summarize the observed grid and are not asserted as universal scaling laws.",
        fig,
    )


def _rollout_count_figure(project_root: Path, root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    path = _root(project_root) / "rollout_count_clinical_performance/replicate_metrics.parquet"
    if not path.exists():
        return None
    replicates = pl.read_parquet(path)
    metrics = (("auroc", "AUROC"), ("auprc", "AUPRC"), ("brier_score", "Brier score"))
    macro = replicates.group_by(["model_label", "rollout_count", "subset_replicate"]).agg(
        [pl.col(metric).mean().alias(metric) for metric, _label in metrics]
    )
    counts = sorted(int(value) for value in macro.get_column("rollout_count").unique().to_list())
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.35))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        for model in MODEL_ORDER:
            current = macro.filter(pl.col("model_label") == model)
            if current.height == 0:
                continue
            xs: list[int] = []
            means: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for count in counts:
                values = current.filter(pl.col("rollout_count") == count).get_column(metric).drop_nulls().to_numpy()
                if not len(values):
                    continue
                xs.append(count)
                means.append(float(np.mean(values)))
                lows.append(float(np.quantile(values, .025)))
                highs.append(float(np.quantile(values, .975)))
            ax.plot(
                xs,
                means,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                linewidth=1.35,
                label=model,
            )
            ax.fill_between(xs, lows, highs, color=MODEL_COLORS[model], alpha=.10, linewidth=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(counts, [str(value) for value in counts])
        ax.set_xlabel("Simulated trajectories per case")
        ax.set_ylabel(label)
        style_axes(ax)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        "diagnostic/42_rollout_count_clinical_performance",
        "Clinical predictive performance versus Monte Carlo rollout count",
        "Macro endpoint performance from retained trajectories only. Shaded bands quantify Monte Carlo subset variability rather than population-sampling uncertainty; N=32 is the exact retained-rollout reference.",
        fig,
    )


def near_term_science_figures(
    *, project_root: Path, root: Path
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    figures: list[dict[str, Any]] = []
    gaps: list[str] = []
    downstream = _downstream_loss_figure(project_root, root)
    if downstream is None:
        gaps.append("Downstream-versus-held-out-NLL retained-artifact analysis is unavailable.")
    else:
        figures.append(downstream)
    rollout = _rollout_count_figure(project_root, root)
    if rollout is None:
        gaps.append("Clinical-performance-versus-rollout-count retained-artifact analysis is unavailable.")
    else:
        figures.append(rollout)
    return figures, gaps, {
        "manuscript_ready": bool(figures),
        "figure_count": len(figures),
        "source_experiment": ROOT_NAME,
        "no_model_inference": True,
    }
