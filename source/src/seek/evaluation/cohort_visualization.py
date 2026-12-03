"""Static visualizations for frozen-cohort checkpoint comparisons."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


METRIC_LABELS = {
    "micro_f1": "Conditional micro F1",
    "end_to_end_macro_case_f1": "E2E macro F1",
    "macro_task_score": "Task score",
    "usable_fraction": "Usable fraction",
    "closure_accuracy": "Closure accuracy",
}


def _step(row: Mapping[str, Any], fallback: int) -> float:
    value = row.get("artifact_step")
    return float(fallback if value is None else value)


def _ci_by_label_metric(
    result: Mapping[str, Any],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    return {
        (str(row["label"]), str(row["metric"])): row
        for row in result.get("checkpoint_bootstrap", [])
    }


def _smart_ylim(values: Sequence[float], *, minimum_span: float = 0.18) -> tuple[float, float]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if finite.size == 0:
        return 0.0, 1.0
    low = float(np.min(finite))
    high = float(np.max(finite))
    span = max(high - low, minimum_span)
    pad = max(0.025, 0.14 * span)
    midpoint = (low + high) / 2.0
    lower = max(0.0, min(low - pad, midpoint - minimum_span / 2.0))
    upper = min(1.0, max(high + pad, midpoint + minimum_span / 2.0))
    if upper - lower < minimum_span:
        if lower <= 0:
            upper = min(1.0, minimum_span)
        elif upper >= 1:
            lower = max(0.0, 1.0 - minimum_span)
    return lower, upper


def _plot_metric_group(
    *,
    result: Mapping[str, Any],
    metrics: Sequence[str],
    title: str,
    output_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    checkpoints = list(result["checkpoint_summary"])
    ci_rows = _ci_by_label_metric(result)
    x = np.asarray(
        [_step(row, index) for index, row in enumerate(checkpoints)],
        dtype=float,
    )

    all_bounds: list[float] = []
    prepared: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for metric in metrics:
        y = np.asarray([float(row[metric]) for row in checkpoints], dtype=float)
        lower: list[float] = []
        upper: list[float] = []
        has_ci = True
        for row, estimate in zip(checkpoints, y, strict=True):
            ci = ci_rows.get((str(row["label"]), metric))
            if ci is None or ci.get("ci_lower") is None or ci.get("ci_upper") is None:
                has_ci = False
                break
            lower.append(max(0.0, estimate - float(ci["ci_lower"])))
            upper.append(max(0.0, float(ci["ci_upper"]) - estimate))
            all_bounds.extend((float(ci["ci_lower"]), float(ci["ci_upper"])))
        all_bounds.extend(y.tolist())
        prepared.append(
            (metric, y, np.asarray([lower, upper], dtype=float) if has_ci else None)
        )

    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    markers = ("o", "s", "D", "^")
    linestyles = ("-", "--", "-.", ":")
    for index, (metric, y, yerr) in enumerate(prepared):
        kwargs = {
            "marker": markers[index % len(markers)],
            "markersize": 6,
            "linewidth": 2.2,
            "linestyle": linestyles[index % len(linestyles)],
            "label": METRIC_LABELS.get(metric, metric),
        }
        if yerr is not None:
            ax.errorbar(x, y, yerr=yerr, capsize=4, capthick=1.2, **kwargs)
        else:
            ax.plot(x, y, **kwargs)

    lower, upper = _smart_ylim(all_bounds)
    ax.set_ylim(lower, upper)
    ax.set_xticks(x, [f"{int(value):,}" for value in x])
    ax.set_title(title, fontsize=15, pad=16)
    ax.text(
        0.0,
        1.01,
        "95% case-bootstrap confidence intervals; y-axis zoomed to observed range",
        transform=ax.transAxes,
        fontsize=9.5,
        color="0.42",
        va="bottom",
    )
    ax.set_xlabel("Training step", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.grid(axis="y", alpha=0.20, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.legend(frameon=False, ncol=min(len(metrics), 3), loc="best", fontsize=10)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _latest_stratum_matrix(
    result: Mapping[str, Any], *, metric: str
) -> tuple[list[str], list[str], np.ndarray, str] | None:
    rows = list(result.get("stratum_summary", []))
    if not rows:
        return None
    latest_label = str(result["checkpoint_summary"][-1]["label"])
    rows = [
        row
        for row in rows
        if str(row.get("label")) == latest_label
        and str(row.get("group_type")) == "stratum"
    ]
    cells: dict[tuple[str, str], float] = {}
    encounter_types: set[str] = set()
    length_bins: set[str] = set()
    for row in rows:
        group_value = str(row.get("group_value", ""))
        if "::" not in group_value:
            continue
        encounter_type, length_bin = group_value.split("::", 1)
        value = row.get(metric)
        if value is None:
            continue
        encounter_types.add(encounter_type)
        length_bins.add(length_bin)
        cells[(encounter_type, length_bin)] = float(value)
    if not cells:
        return None
    preferred_bins = ["short", "medium", "long"]
    bins = [value for value in preferred_bins if value in length_bins]
    bins.extend(sorted(length_bins - set(bins)))
    encounters = sorted(encounter_types)
    matrix = np.full((len(encounters), len(bins)), np.nan, dtype=float)
    for row_index, encounter in enumerate(encounters):
        for column_index, length_bin in enumerate(bins):
            if (encounter, length_bin) in cells:
                matrix[row_index, column_index] = cells[(encounter, length_bin)]
    return encounters, bins, matrix, latest_label


def _pretty_encounter(value: str) -> str:
    return value.replace("_", " ").title()


def _plot_stratum_heatmap(
    *,
    result: Mapping[str, Any],
    metric: str,
    metric_label: str,
    output_path: Path,
) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prepared = _latest_stratum_matrix(result, metric=metric)
    if prepared is None:
        return None
    encounters, bins, matrix, latest_label = prepared
    step = latest_label.replace("step_", "").lstrip("0") or latest_label

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    image = ax.imshow(matrix, vmin=0.0, vmax=1.0, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(bins)), labels=[value.title() for value in bins])
    ax.set_yticks(range(len(encounters)), labels=[_pretty_encounter(value) for value in encounters])
    ax.set_xlabel("Target length", fontsize=11)
    ax.set_ylabel("Encounter type", fontsize=11)
    ax.set_title(f"{metric_label} by stratum at step {step}", fontsize=15, pad=12)
    ax.tick_params(labelsize=10)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            if not np.isfinite(value):
                continue
            rgba = image.cmap(image.norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black" if luminance > 0.58 else "white",
                fontsize=11,
                fontweight="medium",
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(metric_label, fontsize=10)
    colorbar.ax.tick_params(labelsize=9)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_cohort_comparison_plots(
    *, result: Mapping[str, Any], output_root: Path
) -> dict[str, str]:
    """Write presentation-ready PNG plots from a cohort comparison result."""

    output_root = Path(output_root).resolve()
    plot_root = output_root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    learning = _plot_metric_group(
        result=result,
        metrics=("micro_f1", "end_to_end_macro_case_f1", "macro_task_score"),
        title="SEEK checkpoint learning curve",
        output_path=plot_root / "learning_curve.png",
    )
    files["learning_curve_plot"] = str(learning)

    completion = _plot_metric_group(
        result=result,
        metrics=("usable_fraction", "closure_accuracy"),
        title="SEEK structural completion across checkpoints",
        output_path=plot_root / "completion_curve.png",
    )
    files["completion_curve_plot"] = str(completion)

    task_heatmap = _plot_stratum_heatmap(
        result=result,
        metric="macro_task_score",
        metric_label="Task score",
        output_path=plot_root / "latest_stratum_task_score.png",
    )
    if task_heatmap is not None:
        files["stratum_task_score_plot"] = str(task_heatmap)

    usable_heatmap = _plot_stratum_heatmap(
        result=result,
        metric="usable_fraction",
        metric_label="Usable fraction",
        output_path=plot_root / "latest_stratum_usable_fraction.png",
    )
    if usable_heatmap is not None:
        files["stratum_usable_fraction_plot"] = str(usable_heatmap)
    return files
