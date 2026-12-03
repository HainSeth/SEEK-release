"""Integrate repeated-exposure and retained-artifact analyses as figure alternates.

The numbered manuscript figures remain the original one-pass SEEK scaling
experiment. SEEK-M 2x/4x experiments reuse the same unique training corpus and
are shown only in explicitly labeled alternates. They retain the SEEK-M hue and
use line style, marker shape, opacity, or hatch to distinguish training budgets.
No model inference is performed here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import seek.reporting.scaling_plots_future as _future
import seek.reporting.scaling_supervised_baselines as _supervised
from seek.evaluation.task_specific_risk_contract import (
    EXPERIMENT_ROOT_NAME as TASK_SPECIFIC_ROOT_NAME,
    PRIMARY_COMPARATOR,
)
from seek.reporting.scaling_future_v11 import METRICS, METRIC_GRID_COLUMNS, _draw_interval
from seek.reporting.scaling_near_term_science import (
    _downstream_loss_figure,
    _rollout_count_figure,
)
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    DEFAULT_LINEWIDTH,
    FAMILY_STYLES,
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    WITHIN_MODEL_STYLES,
    black_style_handles,
    model_offset_x,
    plot_with_ci,
    save_figure,
    style_axes,
)

REPEATED_EXPERIMENT_ROOT_NAME = "seek-m-repeated-exposure-v1"
REPEATED_EXPOSURE_TICKS = (25.0, 50.0, 75.0, 100.0, 200.0, 400.0)
M_COLOR = MODEL_COLORS["SEEK-M"]


def _experiment_root(project_root: Path) -> Path:
    return Path(project_root).resolve() / "reports/experiments" / REPEATED_EXPERIMENT_ROOT_NAME


def repeated_exposure_identity(project_root: Path) -> dict[int, dict[str, Any]]:
    """Return exposure-pass -> exact run/checkpoint identity from the frozen summary."""
    import polars as pl

    path = _experiment_root(project_root) / "summary.parquet"
    if not path.exists():
        return {}
    frame = pl.read_parquet(path)
    required = {"exposure_passes", "run_name", "artifact_step"}
    if not required.issubset(frame.columns):
        return {}
    output: dict[int, dict[str, Any]] = {}
    for row in frame.select("exposure_passes", "run_name", "artifact_step").to_dicts():
        exposure = int(row["exposure_passes"])
        output[exposure] = {
            "exposure_passes": exposure,
            "run_name": str(row["run_name"]),
            "artifact_step": int(row["artifact_step"]),
        }
    return dict(sorted(output.items()))


def primary_reporting_frame(frame: Any, project_root: Path) -> tuple[Any, dict[str, Any]]:
    """Remove M 2x/4x runs from the numbered one-pass figure battery."""
    import polars as pl

    identity = repeated_exposure_identity(project_root)
    excluded = sorted(
        row["run_name"] for exposure, row in identity.items() if int(exposure) > 1
    )
    metadata = {
        "identity": identity,
        "excluded_run_names": excluded,
        "primary_policy": "one-pass SEEK scaling only; repeated-exposure runs are alternates",
    }
    if not excluded or "run_name" not in frame.columns:
        return frame, metadata
    return frame.filter(~pl.col("run_name").is_in(excluded)), metadata


def _repeat_summary(project_root: Path) -> Any | None:
    import polars as pl

    path = _experiment_root(project_root) / "summary.parquet"
    if not path.exists():
        return None
    frame = pl.read_parquet(path).sort("exposure_passes")
    required = {
        "exposure_passes", "run_name", "artifact_step",
        "overall_nll", "overall_ci_lower", "overall_ci_upper",
        "clinical_nll", "clinical_ci_lower", "clinical_ci_upper",
    }
    return frame if required.issubset(frame.columns) else None


def _token_loss_root(project_root: Path, exposure: int) -> Path:
    return _experiment_root(project_root) / f"{int(exposure)}x/token_loss"


def _repeat_family_value(project_root: Path, exposure: int, family: str) -> float | None:
    import polars as pl

    path = _token_loss_root(project_root, exposure) / "family_metrics.parquet"
    if not path.exists():
        return None
    frame = pl.read_parquet(path)
    if not {"family", "mean_nll"}.issubset(frame.columns):
        return None
    values = (
        frame.filter(pl.col("family") == str(family))
        .get_column("mean_nll").drop_nulls().to_list()
    )
    return float(values[0]) if len(values) == 1 else None


def _repeat_role_value(project_root: Path, exposure: int, metric: str) -> float | None:
    """Read repeated token-role values from their native frozen artifacts."""
    import polars as pl

    root = _token_loss_root(project_root, exposure)
    summary_path = root / "summary.json"
    if metric in {"overall_nll", "clinical_nll", "structural_nll"} and summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if metric == "overall_nll":
            overall = payload.get("overall") or {}
            value = payload.get("overall_mean_nll")
            if value is None:
                value = overall.get("mean_nll")
            return None if value is None else float(value)
        composite_name = (
            "clinical_content" if metric == "clinical_nll" else "structural_scaffolding"
        )
        value = ((payload.get("composites") or {}).get(composite_name) or {}).get("mean_nll")
        return None if value is None else float(value)

    if metric == "encounter_context_nll":
        path = root / "role_metrics.parquet"
        if not path.exists():
            return None
        frame = pl.read_parquet(path)
        role_column = "role" if "role" in frame.columns else "evaluation_role"
        if role_column not in frame.columns or "mean_nll" not in frame.columns:
            return None
        values = (
            frame.filter(pl.col(role_column) == "encounter_context")
            .get_column("mean_nll").drop_nulls().to_list()
        )
        return float(values[0]) if len(values) == 1 else None
    return None


def _repeat_interval(
    summary_rows: Mapping[int, Mapping[str, Any]], exposure: int, metric: str
) -> tuple[float | None, float | None]:
    row = summary_rows.get(int(exposure))
    if row is None:
        return None, None
    if metric == "overall_nll":
        return finite(row.get("overall_ci_lower")), finite(row.get("overall_ci_upper"))
    if metric == "clinical_nll":
        return finite(row.get("clinical_ci_lower")), finite(row.get("clinical_ci_upper"))
    return None, None


def _exact_frame_rows(
    frame: Any, identity: Mapping[str, Any], *, evaluation_type: str
) -> Any:
    import polars as pl

    return frame.filter(
        (pl.col("run_name") == str(identity["run_name"]))
        & (pl.col("artifact_step") == int(identity["artifact_step"]))
        & (pl.col("evaluation_type") == str(evaluation_type))
    )


def _set_extended_exposure_axis(ax: Any, *, xlabel: bool = True) -> None:
    """Use a log2 exposure axis so one-pass curves are not visually crushed."""
    ax.set_xscale("log", base=2)
    ax.set_xlim(20.0, 440.0)
    ax.set_xticks(
        REPEATED_EXPOSURE_TICKS,
        ["25%", "50%", "75%", "1×", "2×", "4×"],
    )
    for exposure in REPEATED_EXPOSURE_TICKS:
        ax.axvline(exposure, color="0.84", linewidth=.65, alpha=.18, zorder=0)
    ax.axvline(100.0, color="0.45", linewidth=.75, linestyle="--", alpha=.50, zorder=0)
    if xlabel:
        ax.set_xlabel("Training-stream exposure")


def _append_alternate(
    figures: list[dict[str, Any]],
    *,
    key: str,
    label: str,
    record: Mapping[str, Any] | None,
) -> bool:
    if record is None:
        return False
    for figure in figures:
        if str(figure.get("key")) != str(key):
            continue
        alternates = list(figure.get("alternates") or [])
        alternate = {"label": str(label), "png": record["png"], "pdf": record["pdf"]}
        if not any(str(existing.get("png")) == str(alternate["png"]) for existing in alternates):
            alternates.append(alternate)
        figure["alternates"] = alternates
        return True
    return False


def _nll_learning_alternate(
    frame: Any,
    token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    project_root: Path,
    root: Path,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    summary = _repeat_summary(project_root)
    if summary is None or summary.height < 2:
        return None
    primary, _ = primary_reporting_frame(frame, project_root)
    current = primary.filter(
        (pl.col("evaluation_type") == "token_loss")
        & (pl.col("metric") == "overall_nll")
    )
    if current.height == 0:
        return None

    fig, ax = plt.subplots(figsize=(8.7, 5.3))
    for model in MODEL_ORDER:
        rows = current.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
        if not rows:
            continue
        cis = [
            token_ci.get((str(row["run_name"]), int(row["artifact_step"]), "overall_nll"))
            for row in rows
        ]
        exposure = [100.0 * float(row["exposure_fraction"]) for row in rows]
        plot_with_ci(
            ax,
            x=model_offset_x(exposure, model),
            y=[float(row["estimate"]) for row in rows],
            lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
            upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
            color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model, capsize=0,
        )

    rows = summary.to_dicts()
    plot_with_ci(
        ax,
        x=[100.0 * int(row["exposure_passes"]) for row in rows],
        y=[float(row["overall_nll"]) for row in rows],
        lower=[float(row["overall_ci_lower"]) for row in rows],
        upper=[float(row["overall_ci_upper"]) for row in rows],
        color=M_COLOR, marker="o", linestyle="--", linewidth=DEFAULT_LINEWIDTH,
        label="SEEK-M repeated budgets", capsize=2.3,
    )
    ax.set_ylabel("Held-out NLL")
    ax.set_title("Held-out token loss with SEEK-M repeated-exposure budgets")
    _set_extended_exposure_axis(ax)
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels, strict=True):
        unique.setdefault(str(label), handle)
    ax.legend(unique.values(), unique.keys(), frameon=False, ncol=2)
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "core/01_heldout_nll_learning_repeated_m")
    return {"png": png, "pdf": pdf}


def _smoothed_training_trace(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    current = sorted(rows, key=lambda row: int(row.get("step") or 0))
    if not current:
        empty = np.asarray([], dtype=float)
        return empty, empty, empty, empty
    x = np.asarray([float(row["exposure_percent"]) for row in current], dtype=float)
    y = np.asarray([float(row["train_loss"]) for row in current], dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if not x.size:
        return x, y, x, y
    window = min(5, len(y))
    if window > 1:
        smooth = np.convolve(y, np.ones(window) / window, mode="valid")
        smooth_x = x[window - 1:]
    else:
        smooth_x, smooth = x, y
    return x, y, smooth_x, smooth


def _training_loss_alternate(
    training: Sequence[Mapping[str, Any]], project_root: Path, root: Path
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    identity = repeated_exposure_identity(project_root)
    if not {1, 2}.issubset(identity):
        return None
    repeated_runs = {row["run_name"] for exposure, row in identity.items() if exposure > 1}
    primary_rows = [row for row in training if str(row.get("run_name")) not in repeated_runs]

    fig, ax = plt.subplots(figsize=(8.7, 5.3))
    for model in ("SEEK-T", "SEEK-S", "SEEK-L"):
        rows = [row for row in primary_rows if str(row.get("model_label")) == model]
        x, y, smooth_x, smooth_y = _smoothed_training_trace(rows)
        if not x.size:
            continue
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.14, linewidth=.60)
        ax.plot(
            smooth_x, smooth_y, color=MODEL_COLORS[model],
            linewidth=DEFAULT_LINEWIDTH, alpha=.88,
        )

    repeat_styles = {1: "-", 2: "--", 4: ":"}
    plotted_budgets: list[int] = []
    for exposure, identity_row in identity.items():
        rows = [
            row for row in training
            if str(row.get("run_name")) == str(identity_row["run_name"])
        ]
        x, y, smooth_x, smooth_y = _smoothed_training_trace(rows)
        if not x.size:
            continue
        plotted_budgets.append(int(exposure))
        scale = float(exposure)
        linestyle = repeat_styles.get(int(exposure), "-")
        ax.plot(
            x * scale, y, color=M_COLOR, alpha=.12, linewidth=.58, linestyle=linestyle
        )
        ax.plot(
            smooth_x * scale, smooth_y, color=M_COLOR, linewidth=DEFAULT_LINEWIDTH,
            alpha=.94, linestyle=linestyle,
        )

    if not plotted_budgets:
        plt.close(fig)
        return None
    ax.set_ylim(.5, 1.5)
    ax.set_ylabel("Training NLL")
    ax.set_title("Optimization traces with SEEK-M repeated-exposure budgets")
    _set_extended_exposure_axis(ax)
    style_axes(ax)
    architecture_handles = [
        Line2D([0], [0], color=MODEL_COLORS[model], lw=DEFAULT_LINEWIDTH, label=model)
        for model in ("SEEK-T", "SEEK-S", "SEEK-M", "SEEK-L")
    ]
    budget_handles = [
        Line2D(
            [0], [0], color=M_COLOR, lw=DEFAULT_LINEWIDTH,
            linestyle=repeat_styles[exposure], label=f"SEEK-M {exposure}× plan",
        )
        for exposure in plotted_budgets if exposure in repeat_styles
    ]
    first = ax.legend(
        handles=architecture_handles, frameon=False, loc="upper right", title="Architecture"
    )
    ax.add_artist(first)
    ax.legend(handles=budget_handles, frameon=False, loc="lower left", title="SEEK-M budget")
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "core/01b_training_nll_learning_repeated_m")
    return {"png": png, "pdf": pdf}


def _metric_point(
    frame: Any,
    identity: Mapping[str, Any],
    *,
    evaluation_type: str,
    metric: str,
) -> float | None:
    import polars as pl

    query = _exact_frame_rows(frame, identity, evaluation_type=evaluation_type).filter(
        pl.col("metric") == str(metric)
    )
    values = query.get_column("estimate").drop_nulls().to_list() if query.height else []
    return float(values[0]) if len(values) == 1 else None


def _plot_primary_encounter(
    ax: Any,
    current: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    metric: str,
) -> None:
    import polars as pl

    query = current.filter(pl.col("metric") == metric)
    for model in MODEL_ORDER:
        rows = query.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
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
            color=MODEL_COLORS[model], marker=None, label=model, capsize=0,
        )


def _plot_repeated_metric_extension(
    ax: Any,
    frame: Any,
    identity: Mapping[int, Mapping[str, Any]],
    *,
    evaluation_type: str,
    metric: str,
) -> bool:
    x: list[float] = []
    y: list[float] = []
    for exposure, row in identity.items():
        value = _metric_point(
            frame, row, evaluation_type=evaluation_type, metric=metric
        )
        if value is not None:
            x.append(100.0 * float(exposure))
            y.append(float(value))
    if len(x) < 2:
        return False
    order = np.argsort(np.asarray(x))
    ax.plot(
        np.asarray(x)[order], np.asarray(y)[order], color=M_COLOR,
        linestyle="--", marker="o", markersize=3.8,
        linewidth=DEFAULT_LINEWIDTH, alpha=.95,
    )
    return True


def _encounter_alternates(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    project_root: Path,
    root: Path,
) -> list[tuple[str, dict[str, Any]]]:
    import matplotlib.pyplot as plt
    import polars as pl

    identity = repeated_exposure_identity(project_root)
    if not {1, 2}.issubset(identity):
        return []
    primary, _ = primary_reporting_frame(frame, project_root)
    current = primary.filter(pl.col("evaluation_type") == "encounter_completion")
    if current.height == 0:
        return []

    outputs: list[tuple[str, dict[str, Any]]] = []
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), sharex=True)
    specs = (
        ("usable_fraction", "Usable rollout fraction", (.75, .95)),
        ("macro_task_score", "Macro task score", (.25, .60)),
    )
    for index, (ax, (metric, title, ylim)) in enumerate(zip(axes, specs, strict=True)):
        _plot_primary_encounter(ax, current, ci_map, metric)
        _plot_repeated_metric_extension(
            ax, frame, identity, evaluation_type="encounter_completion", metric=metric
        )
        ax.set_ylim(*ylim)
        ax.set_ylabel(title)
        _set_extended_exposure_axis(ax)
        style_axes(ax)
        ax.text(
            .955, .055, f"({chr(65 + index)})", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=10.2, weight="bold",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Current-encounter performance with SEEK-M repeated exposure", y=.985)
    fig.subplots_adjust(wspace=.18, bottom=.19, top=.90)
    png, pdf = save_figure(fig, root, "core/02_current_encounter_learning_repeated_m")
    outputs.append(("with SEEK-M 2×/4× repeated-exposure extension", {"png": png, "pdf": pdf}))

    f1fig, f1axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharex=True, sharey=True)
    f1specs = (
        ("end_to_end_macro_case_f1", "End-to-end"),
        ("conditional_macro_case_f1", "Conditional usable"),
    )
    for index, (ax, (metric, title)) in enumerate(zip(f1axes, f1specs, strict=True)):
        _plot_primary_encounter(ax, current, ci_map, metric)
        _plot_repeated_metric_extension(
            ax, frame, identity, evaluation_type="encounter_completion", metric=metric
        )
        ax.set_ylim(.30, .65)
        _set_extended_exposure_axis(ax)
        if index == 0:
            ax.set_ylabel("F1")
        else:
            ax.tick_params(axis="y", labelleft=False)
        style_axes(ax)
        if index == 0:
            ax.spines["right"].set_visible(False)
        else:
            ax.spines["left"].set_visible(False)
            ax.spines["right"].set_visible(True)
            ax.spines["right"].set_linewidth(.8)
        ax.spines["top"].set_visible(True)
        ax.spines["top"].set_linewidth(.8)
        ax.text(
            .94, .065, f"({chr(65 + index)}) {title}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.0, weight="bold",
        )
    f1handles, f1labels = f1axes[0].get_legend_handles_labels()
    f1fig.legend(f1handles, f1labels, loc="lower center", ncol=4, frameon=False)
    f1fig.suptitle("Current-encounter F1 with SEEK-M repeated exposure", y=.985)
    f1fig.subplots_adjust(wspace=0, bottom=.20, top=.89)
    png, pdf = save_figure(f1fig, root, "core/02_current_encounter_f1_repeated_m")
    outputs.append(("clinical-content F1 with SEEK-M 2×/4×", {"png": png, "pdf": pdf}))
    return outputs


def _token_panel_alternate(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    project_root: Path,
    root: Path,
    *,
    styles: Mapping[str, tuple[str, Any, str]],
    key: str,
    title: str,
    family_mode: bool,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    identity = repeated_exposure_identity(project_root)
    if not {1, 2}.issubset(identity):
        return None
    primary, _ = primary_reporting_frame(frame, project_root)
    current = primary.filter(pl.col("evaluation_type") == "token_loss")
    if current.height == 0:
        return None
    summary = _repeat_summary(project_root)
    summary_rows = {
        int(row["exposure_passes"]): row
        for row in (summary.to_dicts() if summary is not None else [])
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.3), sharey=True)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        model_frame = current.filter(pl.col("model_label") == model)
        runs = model_frame.get_column("run_name").drop_nulls().unique().to_list()
        if runs:
            run = str(runs[0])
            steps = sorted(
                int(value)
                for value in model_frame.get_column("artifact_step").drop_nulls().unique().to_list()
            )
            for metric, (label, linestyle, marker) in styles.items():
                points = []
                for step in steps:
                    ci = ci_map.get((run, step, metric))
                    exposure = (
                        model_frame.filter(pl.col("artifact_step") == step)
                        .get_column("exposure_fraction").drop_nulls().to_list()
                    )
                    if ci is not None and exposure:
                        points.append((100.0 * float(exposure[0]), ci))
                if points:
                    plot_with_ci(
                        ax,
                        x=[point[0] for point in points],
                        y=[float(point[1]["estimate"]) for point in points],
                        lower=[finite(point[1].get("ci_lower")) for point in points],
                        upper=[finite(point[1].get("ci_upper")) for point in points],
                        color=MODEL_COLORS[model], marker=marker, linestyle=linestyle,
                        label=label, capsize=0,
                    )

        if model == "SEEK-M":
            for metric, (_label, linestyle, marker) in styles.items():
                x: list[float] = []
                y: list[float] = []
                lower: list[float | None] = []
                upper: list[float | None] = []
                for exposure in sorted(identity):
                    value = (
                        _repeat_family_value(project_root, exposure, metric)
                        if family_mode
                        else _repeat_role_value(project_root, exposure, metric)
                    )
                    if value is None:
                        continue
                    lo, hi = (
                        (None, None)
                        if family_mode
                        else _repeat_interval(summary_rows, exposure, metric)
                    )
                    x.append(100.0 * float(exposure))
                    y.append(float(value))
                    lower.append(lo)
                    upper.append(hi)
                if len(x) >= 2:
                    plot_with_ci(
                        ax,
                        x=x, y=y, lower=lower, upper=upper,
                        color=M_COLOR, marker=marker,
                        linestyle="--" if linestyle == "-" else linestyle,
                        linewidth=DEFAULT_LINEWIDTH, capsize=2.0,
                    )
        ax.text(
            .89, .90, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes,
            va="top", ha="right", color=MODEL_COLORS[model], fontsize=9.6, weight="bold",
        )
        _set_extended_exposure_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
        else:
            ax.tick_params(axis="y", labelleft=False)
        style_axes(ax)
        if panel_index < 2:
            ax.spines["top"].set_visible(True)
            ax.spines["top"].set_linewidth(.8)
        if panel_index % 2 == 1:
            ax.spines["right"].set_visible(True)
            ax.spines["right"].set_linewidth(.8)
    legend_styles = [(label, linestyle, marker) for label, linestyle, marker in styles.values()]
    fig.legend(
        handles=black_style_handles(legend_styles),
        loc="lower center", ncol=min(5, len(legend_styles)), frameon=False,
        bbox_to_anchor=(.5, .01),
    )
    fig.suptitle(title, y=.99)
    fig.subplots_adjust(wspace=0, hspace=0, bottom=.13, top=.93)
    png, pdf = save_figure(fig, root, key)
    return {"png": png, "pdf": pdf}


def _future_series(
    frame: Any, project_root: Path, matched_exposure: float
) -> list[dict[str, Any]]:
    import polars as pl

    primary, _ = primary_reporting_frame(frame, project_root)
    primary_future = _future._matched(
        primary.filter(
            (pl.col("evaluation_type") == "shared_future_forecast")
            & (pl.col("probability_mode") == "end_to_end")
        ),
        float(matched_exposure),
    )
    series: list[dict[str, Any]] = []
    for model in ("SEEK-T", "SEEK-S", "SEEK-M"):
        query = primary_future.filter(pl.col("model_label") == model)
        if query.height:
            series.append({
                "label": model, "frame": query, "color": MODEL_COLORS[model],
                "alpha": .88, "hatch": None,
            })
    identity = repeated_exposure_identity(project_root)
    for exposure in (2, 4):
        row = identity.get(exposure)
        if row is None:
            continue
        query = _exact_frame_rows(
            frame, row, evaluation_type="shared_future_forecast"
        ).filter(pl.col("probability_mode") == "end_to_end")
        if query.height:
            series.append({
                "label": f"SEEK-M {exposure}×", "frame": query, "color": M_COLOR,
                "alpha": .68 if exposure == 2 else .50,
                "hatch": "//" if exposure == 2 else "xx",
            })
    query = primary_future.filter(pl.col("model_label") == "SEEK-L")
    if query.height:
        series.append({
            "label": "SEEK-L", "frame": query, "color": MODEL_COLORS["SEEK-L"],
            "alpha": .88, "hatch": None,
        })
    return series


def _future_matrix_alternate(
    frame: Any,
    project_root: Path,
    root: Path,
    matched_exposure: float,
    long_horizon: bool,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import polars as pl

    series = _future_series(frame, project_root, matched_exposure)
    if not any(item["label"].startswith("SEEK-M 2×") or item["label"].startswith("SEEK-M 4×") for item in series):
        return None
    combined = pl.concat([item["frame"] for item in series], how="vertical_relaxed")
    outcomes = _future.LONG_OUTCOMES if long_horizon else _future.SHORT_OUTCOMES
    ylimits = {
        metric: _future._metric_ylim(combined, metric, ymin, ymax)
        for metric, _label, ymin, ymax, _direction in METRICS
    }

    fig = plt.figure(figsize=(23.0, 16.6))
    grid = fig.add_gridspec(
        len(outcomes), 7, width_ratios=(1, 1, 1, .13, 1, 1, 1),
        wspace=.26, hspace=.32,
    )
    axes: list[list[Any]] = [
        [fig.add_subplot(grid[row_index, column]) for column in METRIC_GRID_COLUMNS]
        for row_index in range(len(outcomes))
    ]

    for row_index, definition in enumerate(outcomes):
        if long_horizon:
            outcome, row_label = definition
            panel = "long_term_shared"
        else:
            panel, outcome, row_label = definition
        endpoint = combined.filter(
            (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome)
        )
        horizons = sorted(
            int(value) for value in endpoint.get_column("horizon_days").drop_nulls().unique()
        )
        x = np.arange(len(horizons), dtype=float)
        for metric_index, (metric, label, _ymin, _ymax, direction) in enumerate(METRICS):
            ax = axes[row_index][metric_index]
            available = [
                item for item in series
                if item["frame"].filter(
                    (pl.col("panel") == panel)
                    & (pl.col("outcome_name") == outcome)
                    & (pl.col("metric") == metric)
                ).height
            ]
            width = .84 / max(1, len(available))
            for series_index, item in enumerate(available):
                metric_frame = item["frame"].filter(
                    (pl.col("panel") == panel)
                    & (pl.col("outcome_name") == outcome)
                    & (pl.col("metric") == metric)
                )
                estimates: list[float] = []
                lower: list[float | None] = []
                upper: list[float | None] = []
                for horizon in horizons:
                    query = metric_frame.filter(pl.col("horizon_days") == int(horizon))
                    estimates.append(float(query.get_column("estimate")[0]) if query.height else np.nan)
                    lower.append(finite(query.get_column("ci_lower")[0]) if query.height else None)
                    upper.append(finite(query.get_column("ci_upper")[0]) if query.height else None)
                positions = x - .42 + width / 2 + series_index * width
                ax.bar(
                    positions, np.asarray(estimates, dtype=float), width=width,
                    color=item["color"], alpha=float(item["alpha"]), hatch=item["hatch"],
                    edgecolor=item["color"], linewidth=.45,
                )
                for xpos, estimate, lo, hi in zip(positions, estimates, lower, upper, strict=True):
                    if np.isfinite(estimate):
                        _draw_interval(
                            ax, x=float(xpos), estimate=float(estimate),
                            lower=lo, upper=hi, color=item["color"],
                        )
            if row_index == 0:
                ax.set_title(label, fontsize=11.7, weight="bold", pad=8)
            if row_index == len(outcomes) - 1:
                ax.text(
                    .5, -.30, direction, transform=ax.transAxes,
                    ha="center", va="top", fontsize=8.3, color="0.37",
                )
            if metric_index == 0:
                ax.set_ylabel(row_label, fontsize=9.6, weight="bold")
            ax.set_xticks(
                x,
                [f"{horizon // 365}y" if long_horizon else f"{horizon}d" for horizon in horizons],
                fontsize=8,
            )
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)

    handles = [
        Patch(
            facecolor=item["color"], edgecolor=item["color"], alpha=float(item["alpha"]),
            hatch=item["hatch"], label=item["label"],
        )
        for item in series
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=len(handles), frameon=False,
        bbox_to_anchor=(.5, .008),
    )
    title = (
        "Long-horizon forecasting with SEEK-M repeated exposure"
        if long_horizon else "Short-horizon forecasting with SEEK-M repeated exposure"
    )
    fig.suptitle(title, y=.988, fontsize=14.5, weight="bold")
    fig.subplots_adjust(left=.075, right=.992, top=.94, bottom=.105)
    left = axes[0][2].get_position().x1
    right = axes[0][3].get_position().x0
    fig.add_artist(
        Line2D(
            [(left + right) / 2] * 2, [.105, .925], transform=fig.transFigure,
            color="#E0E0E0", linewidth=.55,
        )
    )
    key = (
        "future/08_long_horizon_metric_matrix_repeated_m"
        if long_horizon else "future/09_short_horizon_metric_matrix_repeated_m"
    )
    png, pdf = save_figure(fig, root, key)
    return {"png": png, "pdf": pdf}


def _find_case_probability_table(frame: Any, identity: Mapping[str, Any]) -> Path | None:
    query = (
        _exact_frame_rows(frame, identity, evaluation_type="shared_future_forecast")
        .select("source_path").drop_nulls().unique()
    )
    for value in query.get_column("source_path").to_list() if query.height else []:
        path = _supervised._find_table(str(value), "case_probabilities.parquet")
        if path is not None:
            return Path(path)
    return None


def _primary_l_identity(frame: Any, project_root: Path) -> dict[str, Any] | None:
    import polars as pl

    primary, _ = primary_reporting_frame(frame, project_root)
    query = primary.filter(
        (pl.col("evaluation_type") == "shared_future_forecast")
        & (pl.col("model_label") == "SEEK-L")
        & pl.col("source_path").is_not_null()
    )
    if query.height == 0:
        return None
    rows = (
        query.select("run_name", "artifact_step", "exposure_fraction")
        .drop_nulls().unique()
        .sort(["exposure_fraction", "artifact_step"], descending=[True, True])
        .to_dicts()
    )
    if not rows:
        return None
    return {
        "run_name": str(rows[0]["run_name"]),
        "artifact_step": int(rows[0]["artifact_step"]),
        "exposure_passes": 1,
    }


def _repeated_supervised_forest(
    frame: Any, project_root: Path, root: Path
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import polars as pl

    identity = repeated_exposure_identity(project_root)
    if not {1, 2}.issubset(identity):
        return None
    l_identity = _primary_l_identity(frame, project_root)
    if l_identity is None:
        return None

    benchmark_root = Path(project_root) / "reports/experiments" / TASK_SPECIFIC_ROOT_NAME
    predictions_path = benchmark_root / "predictions.parquet"
    if not predictions_path.exists():
        return None
    predictions = pl.read_parquet(predictions_path)
    if "model_name" not in predictions.columns:
        return None
    baseline = predictions.filter(pl.col("model_name") == str(PRIMARY_COMPARATOR))
    if baseline.height == 0:
        return None

    series_definitions = [("SEEK-M 1×", identity[1], M_COLOR, "o", -.18)]
    if 2 in identity:
        series_definitions.append(("SEEK-M 2×", identity[2], M_COLOR, "s", -.06))
    if 4 in identity:
        series_definitions.append(("SEEK-M 4×", identity[4], M_COLOR, "D", .06))
    series_definitions.append(("SEEK-L 1×", l_identity, MODEL_COLORS["SEEK-L"], "^", .18))

    tables: dict[str, Any] = {}
    for label, identity_row, _color, _marker, _offset in series_definitions:
        path = _find_case_probability_table(frame, identity_row)
        if path is None:
            continue
        tables[label] = pl.read_parquet(path).filter(
            (pl.col("probability_mode") == "end_to_end")
            & pl.col("probability").is_not_null()
        )
    if len(tables) < 3:
        return None

    endpoint_keys = sorted({
        (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"]))
        for row in baseline.select("panel", "outcome_name", "horizon_days").unique().to_dicts()
    })
    if not endpoint_keys:
        return None

    results: dict[str, list[dict[str, Any]]] = {label: [] for label in tables}
    for series_index, (label, _identity_row, _color, _marker, _offset) in enumerate(series_definitions):
        table = tables.get(label)
        if table is None:
            continue
        for endpoint_index, (panel, outcome, horizon) in enumerate(endpoint_keys):
            base = baseline.filter(
                (pl.col("panel") == panel)
                & (pl.col("outcome_name") == outcome)
                & (pl.col("horizon_days") == int(horizon))
            ).select("evaluation_case_id", "label", "probability").rename(
                {"probability": "baseline_probability"}
            )
            seek = table.filter(
                (pl.col("panel") == panel)
                & (pl.col("outcome_name") == outcome)
                & (pl.col("horizon_days") == int(horizon))
            ).select("evaluation_case_id", "label", "probability").rename(
                {"label": "seek_label", "probability": "seek_probability"}
            )
            paired = base.join(seek, on="evaluation_case_id", how="inner").filter(
                pl.col("label") == pl.col("seek_label")
            )
            if paired.height == 0:
                continue
            stats = _supervised._paired_stats(
                paired.get_column("baseline_probability").to_list(),
                paired.get_column("seek_probability").to_list(),
                paired.get_column("label").to_list(),
                samples=2000,
                seed=1729 + 100_000 * series_index + endpoint_index,
                confidence_level=.95,
            )
            if stats:
                results[label].append({
                    "panel": panel, "outcome_name": outcome,
                    "horizon_days": int(horizon), **stats,
                })

    reference_label = next(
        (
            label for label in ("SEEK-M 1×", "SEEK-M 2×", "SEEK-M 4×", "SEEK-L 1×")
            if results.get(label)
        ),
        None,
    )
    if reference_label is None:
        return None
    reference = sorted(
        results[reference_label],
        key=lambda row: (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"])),
    )
    endpoint_order = [
        (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"]))
        for row in reference
    ]
    if not endpoint_order:
        return None

    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, max(7.4, .34 * len(endpoint_order) + 2.2)), sharey=True
    )
    y = np.arange(len(endpoint_order), dtype=float)
    specs = (
        ("auroc_delta", "auroc_ci_lower", "auroc_ci_upper", "Paired AUROC difference"),
        ("auprc_delta", "auprc_ci_lower", "auprc_ci_upper", "Paired AUPRC difference"),
    )
    lookup = {
        label: {
            (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"])): row
            for row in rows
        }
        for label, rows in results.items()
    }
    for ax, (estimate, lower, upper, xlabel) in zip(axes, specs, strict=True):
        for label, _identity_row, color, marker, offset in series_definitions:
            if label not in lookup:
                continue
            xx: list[float] = []
            yy: list[float] = []
            xerr_low: list[float] = []
            xerr_high: list[float] = []
            for index, endpoint in enumerate(endpoint_order):
                row = lookup[label].get(endpoint)
                if row is None:
                    continue
                value = finite(row.get(estimate))
                lo = finite(row.get(lower))
                hi = finite(row.get(upper))
                if value is None or lo is None or hi is None:
                    continue
                xx.append(value)
                yy.append(float(y[index] + offset))
                xerr_low.append(value - lo)
                xerr_high.append(hi - value)
            if xx:
                ax.errorbar(
                    xx, yy, xerr=np.vstack([xerr_low, xerr_high]),
                    fmt=marker, color=color, markersize=3.5, capsize=0,
                    elinewidth=.8, alpha=.94 if "1×" in label else .78,
                    label=label,
                )
        ax.axvline(0.0, color="black", linewidth=.7)
        ax.set_xlabel(xlabel)
        style_axes(ax)
    label_rows = [
        {"panel": panel, "outcome_name": outcome, "horizon_days": horizon}
        for panel, outcome, horizon in endpoint_order
    ]
    axes[0].set_yticks(y, [_supervised._endpoint_label(row) for row in label_rows], fontsize=7.2)
    axes[0].invert_yaxis()
    handles = [
        Line2D(
            [0], [0], color=color, marker=marker, linestyle="None",
            markersize=4.3, label=label,
        )
        for label, _identity_row, color, marker, _offset in series_definitions
        if label in tables
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle("Repeated-exposure SEEK-M and SEEK-L versus task-specific XGBoost", y=.995)
    fig.tight_layout(rect=[0, .045, 1, .97])
    png, pdf = save_figure(fig, root, "supervised/34_seek_l_endpoint_forest_repeated_m")
    return {"png": png, "pdf": pdf}


def attach_integrated_alternates(
    figures: list[dict[str, Any]],
    *,
    frame: Any,
    training: Sequence[Mapping[str, Any]],
    token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    family_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    encounter_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    project_root: Path,
    root: Path,
    matched_exposure: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Render and attach alternates without assigning new manuscript numbers."""
    gaps: list[str] = []
    identity = repeated_exposure_identity(project_root)
    if identity and max(identity) > 1:
        repeated_specs = (
            (
                "core/01_heldout_nll_learning",
                "SEEK-M 2×/4× repeated-exposure extension",
                _nll_learning_alternate(frame, token_ci, project_root, root),
            ),
            (
                "core/01b_training_nll_learning",
                "SEEK-M 1×/2×/4× optimization plans",
                _training_loss_alternate(training, project_root, root),
            ),
            (
                "token/03_decomposition_by_model",
                "SEEK-M 2×/4× token-role extension",
                _token_panel_alternate(
                    frame, token_ci, project_root, root,
                    styles=WITHIN_MODEL_STYLES,
                    key="token/03_decomposition_by_model_repeated_m",
                    title="Clinical vs structural token loss with SEEK-M repeated exposure",
                    family_mode=False,
                ),
            ),
            (
                "token/04_family_nll_by_model",
                "SEEK-M 2×/4× token-family extension",
                _token_panel_alternate(
                    frame, family_ci, project_root, root,
                    styles=FAMILY_STYLES,
                    key="token/04_family_nll_by_model_repeated_m",
                    title="Clinical token-family loss with SEEK-M repeated exposure",
                    family_mode=True,
                ),
            ),
            (
                "future/08_long_horizon_metric_matrix",
                "with SEEK-M 2×/4× repeated-exposure budgets",
                _future_matrix_alternate(frame, project_root, root, matched_exposure, True),
            ),
            (
                "future/09_short_horizon_metric_matrix",
                "with SEEK-M 2×/4× repeated-exposure budgets",
                _future_matrix_alternate(frame, project_root, root, matched_exposure, False),
            ),
            (
                "supervised/34_seek_l_endpoint_forest",
                "M 1×/2×/4× and L 1× versus XGBoost",
                _repeated_supervised_forest(frame, project_root, root),
            ),
        )
        for key, label, record in repeated_specs:
            if record is not None and not _append_alternate(
                figures, key=key, label=label, record=record
            ):
                gaps.append(
                    f"Could not attach repeated-exposure alternate to {key}; primary figure missing."
                )

        for label, record in _encounter_alternates(frame, encounter_ci, project_root, root):
            if not _append_alternate(
                figures, key="core/02_current_encounter_learning", label=label, record=record
            ):
                gaps.append("Could not attach repeated-exposure alternate to Figure 4.")
    else:
        gaps.append(
            "SEEK-M repeated-exposure artifacts unavailable; Figures 2/3/4/6/7/12/13/35 have no 2×/4× alternates."
        )

    downstream = _downstream_loss_figure(project_root, root)
    if downstream is not None:
        if not _append_alternate(
            figures,
            key="core/02b_downstream_vs_training_loss",
            label="held-out generative NLL versus downstream performance",
            record=downstream,
        ):
            gaps.append("Could not attach held-out-NLL relationship alternate to Figure 5.")
    else:
        gaps.append(
            "Held-out-NLL/downstream retained-artifact analysis unavailable for Figure 5 alternate."
        )

    rollout = _rollout_count_figure(project_root, root)
    if rollout is not None:
        if not _append_alternate(
            figures,
            key="future/09b_rollout_convergence",
            label="clinical predictive performance versus rollout count",
            record=rollout,
        ):
            gaps.append("Could not attach clinical rollout-count alternate to Figure 14.")
    else:
        gaps.append(
            "Clinical-performance/rollout-count retained-artifact analysis unavailable for Figure 14 alternate."
        )
    return figures, gaps
