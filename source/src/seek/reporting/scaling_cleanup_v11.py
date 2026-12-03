"""Deduplicated v11 history/systems rendering.

Older presentation wrappers intentionally rendered inherited figures and then
replaced selected records. That was convenient during rapid review, but it
caused the same expensive PNG/PDF assets to be written several times per
battery. This module emits the accepted final v11 history and systems records
directly, without changing any scientific inputs or estimands.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import seek.reporting.scaling_plots_v8 as _v8
import seek.reporting.scaling_plots_v10 as _v10
from seek.reporting.scaling_evaluation_systems_v6 import (
    _cumulative_figure,
    _tier_time_energy_figure,
)
from seek.reporting.scaling_plots_revision import (
    EVALUATION_STAGE_STYLES,
    _completed_evaluation_records,
)
from seek.reporting.scaling_plots_v11 import (
    _history_effect_variant,
    _normalized_history_depth,
    _normalized_incremental,
)
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    save_figure,
    style_axes,
)


def history_figures(
    effects: list[dict[str, Any]],
    depth: list[dict[str, Any]],
    incremental: list[dict[str, Any]],
    root: Path,
) -> list[dict[str, Any]]:
    """Emit Figures 8-11 directly, with no inherited throw-away renders."""
    output: list[dict[str, Any]] = []

    primary = _history_effect_variant(
        effects,
        root,
        key="history/05_history_effects",
        order=(
            "useful_history_gain",
            "long_range_history_benefit",
            "wrong_history_interference",
            "patient_specificity",
        ),
        flip_wrong_vs_none=True,
    )
    alternate = _history_effect_variant(
        effects,
        root,
        key="history/05_history_effects_original_order",
        order=(
            "useful_history_gain",
            "patient_specificity",
            "wrong_history_interference",
            "long_range_history_benefit",
        ),
        flip_wrong_vs_none=False,
    )
    if primary is not None:
        if alternate is not None:
            primary["alternates"] = [
                {
                    "label": "original contrast order/sign",
                    "png": alternate["png"],
                    "pdf": alternate["pdf"],
                }
            ]
        output.append(primary)

    depth_primary = _v10._history_depth_figure(depth, root, 1.0)
    depth_normalized = _normalized_history_depth(depth, root, 1.0)
    if depth_primary is not None:
        if depth_normalized is not None:
            depth_primary["alternates"] = [
                {
                    "label": "normalized NLL percent error",
                    "png": depth_normalized["png"],
                    "pdf": depth_normalized["pdf"],
                }
            ]
            depth_primary["ci_note"] += (
                " A separately lettered alternate reports NLL excess as a "
                "percent of full-history NLL."
            )
        output.append(depth_primary)

    raw_incremental = _v8._history_incremental_figure(
        incremental,
        root,
        normalized=False,
        key="history/07_history_depth_incremental",
        title="Incremental benefit of additional prior encounters",
    )
    if raw_incremental is not None:
        output.append(raw_incremental)

    normalized_incremental = _normalized_incremental(incremental, root)
    if normalized_incremental is not None:
        output.append(normalized_incremental)

    return output


def _stage_time_energy_figure(
    records: list[dict[str, Any]],
    root: Path,
) -> dict[str, Any] | None:
    """Final accepted FULL-evaluation stage time/energy profile."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    any_point = False
    for model in MODEL_ORDER:
        full = [
            row
            for row in records
            if row["model_label"] == model
            and str(row.get("evaluation_tier") or "").lower() == "full"
        ]
        for stage, (stage_label, marker) in EVALUATION_STAGE_STYLES.items():
            values = [
                row["stages"].get(stage)
                for row in full
                if row["stages"].get(stage) is not None
            ]
            if not values:
                continue
            xval = float(
                np.mean([float(value["wall_seconds"]) for value in values])
            ) / 3600.0
            yval = float(
                np.mean([float(value["gpu_energy_kwh"]) for value in values])
            )
            if yval <= 0:
                continue
            any_point = True
            ax.scatter(
                xval,
                yval,
                color=MODEL_COLORS[model],
                marker=marker,
                s=72,
                alpha=.82,
            )
            ax.annotate(
                model.removeprefix("SEEK-"),
                (xval, yval),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7,
                color=MODEL_COLORS[model],
            )
    if not any_point:
        plt.close(fig)
        return None

    ax.set_yscale("log")
    ax.set_xlabel("Mean stage wall time (h)")
    ax.set_ylabel("Mean stage GPU energy (kWh; log scale)")
    ax.set_title("FULL evaluation stage time-energy profile")
    style_axes(ax)
    model_handles = [
        Line2D(
            [0],
            [0],
            marker=MODEL_MARKERS[model],
            color="none",
            markerfacecolor=MODEL_COLORS[model],
            markeredgecolor=MODEL_COLORS[model],
            label=model,
            linestyle="None",
        )
        for model in MODEL_ORDER
    ]
    stage_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="black",
            label=label,
            linestyle="None",
        )
        for label, marker in EVALUATION_STAGE_STYLES.values()
    ]
    first = ax.legend(
        handles=model_handles,
        title="Model color",
        loc="upper left",
        frameon=False,
        fontsize=8,
    )
    ax.add_artist(first)
    ax.legend(
        handles=stage_handles,
        title="Evaluation stage marker",
        loc="lower right",
        frameon=False,
        fontsize=7,
    )
    fig.tight_layout()
    png, pdf = save_figure(
        fig,
        root,
        "systems/16_evaluation_stage_time_energy",
    )
    return {
        "key": "systems/16_evaluation_stage_time_energy",
        "title": "FULL evaluation stage time-energy profile",
        "png": png,
        "pdf": pdf,
        "ci_note": (
            "Each point is the mean wall time and GPU energy for one model-stage "
            "across completed FULL checkpoints. GPU energy uses a logarithmic "
            "y-axis; administrative marker stages are omitted."
        ),
    }


def evaluation_systems(
    frame: Any,
    complete: set[tuple[str, int]],
    root: Path,
) -> list[dict[str, Any]]:
    """Emit the five accepted evaluation-systems figures exactly once."""
    completed = _completed_evaluation_records(frame, complete)
    if not completed:
        return []

    output: list[dict[str, Any]] = [
        _cumulative_figure(
            completed,
            root,
            metric="wall_seconds",
            ylabel="Cumulative evaluation wall time (h)",
            key="systems/12_evaluation_cumulative_wall",
            title="Cumulative evaluation wall time",
            scale=1.0 / 3600.0,
        ),
        _cumulative_figure(
            completed,
            root,
            metric="gpu_energy_kwh",
            ylabel="Cumulative evaluation GPU energy (kWh)",
            key="systems/13_evaluation_cumulative_energy",
            title="Cumulative evaluation GPU energy",
            scale=1.0,
        ),
    ]

    checkpoint_tier = _v8._tier_checkpoint_time_energy(completed, root)
    if checkpoint_tier is not None:
        output.append(checkpoint_tier)
    output.append(_tier_time_energy_figure(completed, root))
    stage = _stage_time_energy_figure(completed, root)
    if stage is not None:
        output.append(stage)
    return output
