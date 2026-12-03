"""v6 violin rendering for shared-future Monte Carlo convergence."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from seek.reporting.scaling_plots_v5 import _convergence_distributions
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    anchor_y_at_zero,
    save_figure,
    style_axes,
)


def _render(
    distributions: Mapping[str, Mapping[int, np.ndarray]],
    root: Path,
    *,
    key: str,
    ylim: tuple[float, float] | None,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    counts = (1, 2, 4, 8, 16)
    centers = np.arange(len(counts), dtype=float)
    offsets = {"SEEK-T": -.27, "SEEK-S": -.09, "SEEK-M": .09, "SEEK-L": .27}
    rng = np.random.default_rng(1729)
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for model in MODEL_ORDER:
        by_count = distributions.get(model) or {}
        positions: list[float] = []
        datasets: list[np.ndarray] = []
        means: list[float] = []
        for index, count in enumerate(counts):
            values = np.asarray(by_count.get(count, []), dtype=float)
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            means.append(float(np.mean(values)))
            # Density rendering can be expensive with hundreds of thousands of
            # values. Sampling affects only the violin shape; the plotted mean is
            # always computed from the complete retained distribution.
            rendered = values
            if rendered.size > 20_000:
                rendered = rendered[rng.choice(rendered.size, size=20_000, replace=False)]
            positions.append(centers[index] + offsets[model])
            datasets.append(rendered)
        if not datasets:
            continue
        violin = ax.violinplot(
            datasets,
            positions=positions,
            widths=.16,
            showmeans=False,
            showmedians=True,
            showextrema=False,
        )
        for body in violin["bodies"]:
            body.set_facecolor(MODEL_COLORS[model])
            body.set_edgecolor(MODEL_COLORS[model])
            body.set_alpha(.35)
        if "cmedians" in violin:
            violin["cmedians"].set_color(MODEL_COLORS[model])
            violin["cmedians"].set_linewidth(1.4)
        ax.scatter(
            positions,
            means,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            s=24,
            label=model,
            zorder=3,
        )
    ax.set_xticks(centers, [str(value) for value in counts])
    ax.set_xlabel("Simulated trajectories per case")
    ax.set_ylabel("|probability(N) − probability(32)|")
    ax.set_title("Monte Carlo rollout convergence at matched training exposure")
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        # The quantity is an absolute deviation and therefore cannot be
        # negative. Anchor zero to the horizontal axis rather than leaving an
        # arbitrary Matplotlib margin beneath it.
        anchor_y_at_zero(ax, force=True)
    style_axes(ax)
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    png, pdf = save_figure(fig, root, key)
    return {
        "key": key,
        "title": "Monte Carlo rollout convergence",
        "png": png,
        "pdf": pdf,
        "ci_note": (
            "Violins show the exact scored case/outcome/horizon distribution of absolute end-to-end probability deviation from the N=32 reference, reconstructed from retained compact_rollouts.parquet and case_probabilities.parquet. N=32 is the reference and is omitted. Violin center bars are medians and model markers are full-distribution means; no connecting lines are drawn. A deterministic maximum of 20,000 values is used only for density rendering when a distribution is larger."
        ),
    }


def rollout_convergence_figure(frame: Any, root: Path, matched_exposure: float) -> dict[str, Any] | None:
    distributions = _convergence_distributions(frame, matched_exposure)
    if not distributions:
        return None
    primary = _render(
        distributions,
        root,
        key="future/09b_rollout_convergence",
        ylim=None,
    )
    alternate_02 = _render(
        distributions,
        root,
        key="future/09b_rollout_convergence_y0_0p2",
        ylim=(0.0, .2),
    )
    alternate_01 = _render(
        distributions,
        root,
        key="future/09b_rollout_convergence_y0_0p1",
        ylim=(0.0, .1),
    )
    primary["alternates"] = [
        {"label": "y-axis 0–0.2", "png": alternate_02["png"], "pdf": alternate_02["pdf"]},
        {"label": "y-axis 0–0.1", "png": alternate_01["png"], "pdf": alternate_01["pdf"]},
    ]
    return primary