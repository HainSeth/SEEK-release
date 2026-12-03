"""Review refinements for SEEK evaluation systems figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from seek.reporting.scaling_plots_revision import _completed_evaluation_records
from seek.reporting.scaling_plots_v6 import evaluation_systems as _evaluation_systems_v6
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    anchor_x_at_zero,
    anchor_y_at_zero,
    apply_training_exposure_axis,
    model_offset_x,
    save_figure,
    style_axes,
)


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note}


def _cumulative_figure(
    records: list[dict[str, Any]],
    root: Path,
    *,
    metric: str,
    ylabel: str,
    key: str,
    title: str,
    scale: float,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for model in MODEL_ORDER:
        rows = sorted(
            [row for row in records if row["model_label"] == model],
            key=lambda row: row["exposure_fraction"],
        )
        if not rows:
            continue
        exposure = [100.0 * float(row["exposure_fraction"]) for row in rows]
        ax.plot(
            model_offset_x(exposure, model),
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
    anchor_y_at_zero(ax, force=True)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(
        root,
        key,
        title,
        "Completed checkpoints only; direct systems measurements. Model-specific x offsets follow the shared multi-model training-exposure style. The cumulative non-negative quantity is anchored at zero.",
        fig,
    )


def _tier_time_energy_figure(records: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    """Figure 21: compare FAST and FULL checkpoints, never pooled 'All'."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), sharex=False, sharey=False)
    for ax, tier in zip(axes, ("fast", "full"), strict=True):
        for model in MODEL_ORDER:
            rows = [
                row for row in records
                if row["model_label"] == model
                and str(row.get("evaluation_tier") or "").lower() == tier
            ]
            if not rows:
                continue
            x = np.asarray([float(row["wall_seconds"]) / 3600.0 for row in rows], dtype=float)
            y = np.asarray([float(row["gpu_energy_kwh"]) for row in rows], dtype=float)
            xmean, ymean = float(np.mean(x)), float(np.mean(y))
            xsd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
            ysd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
            ax.scatter(
                x,
                y,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                s=34,
                alpha=.20,
            )
            ax.errorbar(
                xmean,
                ymean,
                xerr=xsd,
                yerr=ysd,
                fmt=MODEL_MARKERS[model],
                color=MODEL_COLORS[model],
                markersize=8,
                capsize=4,
                elinewidth=1.3,
            )
            ax.annotate(
                f"{model} (n={len(rows)})",
                (xmean, ymean),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_title(f"{tier.upper()} evaluations")
        ax.set_xlabel("Wall time / checkpoint (h)")
        ax.set_ylabel("GPU energy / checkpoint (kWh)")
        # Both axes are physically non-negative. Start at the origin rather than
        # showing Matplotlib's default padding below/left of zero.
        anchor_x_at_zero(ax, force=True)
        anchor_y_at_zero(ax, force=True)
        style_axes(ax)
    fig.suptitle("Evaluation time-energy tradeoff by model and checkpoint tier", y=.98)
    fig.tight_layout(rect=[0, 0, 1, .94])
    return _record(
        root,
        "systems/15_evaluation_model_time_energy",
        "Evaluation time-energy tradeoff by model and checkpoint tier",
        "FAST and FULL evaluation checkpoints are shown separately. Faint points are individual completed checkpoints; large points are arithmetic means and horizontal/vertical bars are ±1 SD descriptive checkpoint-to-checkpoint spread, not inferential run-to-run confidence intervals.",
        fig,
    )


def evaluation_systems(frame: Any, complete: set[tuple[str, int]], root: Path) -> list[dict[str, Any]]:
    existing = _evaluation_systems_v6(frame, complete, root)
    completed = _completed_evaluation_records(frame, complete)
    if not completed:
        return existing

    replacements: dict[str, dict[str, Any]] = {
        "systems/12_evaluation_cumulative_wall": _cumulative_figure(
            completed,
            root,
            metric="wall_seconds",
            ylabel="Cumulative evaluation wall time (h)",
            key="systems/12_evaluation_cumulative_wall",
            title="Cumulative evaluation wall time",
            scale=1.0 / 3600.0,
        ),
        "systems/13_evaluation_cumulative_energy": _cumulative_figure(
            completed,
            root,
            metric="gpu_energy_kwh",
            ylabel="Cumulative evaluation GPU energy (kWh)",
            key="systems/13_evaluation_cumulative_energy",
            title="Cumulative evaluation GPU energy",
            scale=1.0,
        ),
        "systems/15_evaluation_model_time_energy": _tier_time_energy_figure(completed, root),
    }
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in existing:
        key = str(record["key"])
        output.append(replacements.get(key, record))
        seen.add(key)
    for key, record in replacements.items():
        if key not in seen:
            output.append(record)
    return output
