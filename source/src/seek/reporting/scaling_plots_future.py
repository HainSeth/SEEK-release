"""Future-forecast and systems plots for SEEK scaling reports."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    STANDARD_TRAINING_EXPOSURE_TICKS,
    apply_training_exposure_axis,
    black_style_handles,
    save_figure,
    style_axes,
)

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
    ("auroc", "AUROC", .5, 1.0),
    ("auprc", "AUPRC", 0.0, 1.0),
    ("brier_score", "Brier score ↓", 0.0, None),
    ("brier_skill_score", "Brier skill ↑", None, None),
    ("expected_calibration_error", "ECE ↓", 0.0, None),
    ("coverage_fraction", "Coverage", 0.0, 1.0),
)

# Meaningful timed stages. Administrative marker stages are intentionally omitted
# from stage-level systems plots because their wall/energy contribution is tiny.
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


def _matched(frame: Any, target: float) -> Any:
    import polars as pl

    pieces = []
    for model in MODEL_ORDER:
        q = frame.filter(pl.col("model_label") == model)
        if q.height == 0:
            continue
        exps = [float(v) for v in q.get_column("exposure_fraction").drop_nulls().unique()]
        if not exps:
            continue
        nearest = min(exps, key=lambda e: abs(e - target))
        if abs(nearest - target) <= .03:
            pieces.append(q.filter((pl.col("exposure_fraction") - nearest).abs() < 1e-9))
    return pl.concat(pieces, how="vertical") if pieces else frame.head(0)


def _metric_ylim(future: Any, metric: str, fixed_min: float | None, fixed_max: float | None) -> tuple[float | None, float | None]:
    import polars as pl

    if fixed_min is not None and fixed_max is not None:
        return fixed_min, fixed_max
    q = future.filter(pl.col("metric") == metric).get_column("estimate").drop_nulls().to_list()
    values = np.asarray([float(v) for v in q if finite(v) is not None], dtype=float)
    if values.size == 0:
        return fixed_min, fixed_max
    lo = float(np.min(values))
    hi = float(np.max(values))
    if metric == "brier_skill_score":
        lo = min(0.0, lo)
        hi = max(0.0, hi)
        span = max(.05, hi - lo)
        return lo - .08 * span, hi + .08 * span
    if fixed_min is not None:
        lo = fixed_min
    else:
        span = max(.01, hi - lo)
        lo -= .05 * span
    if fixed_max is not None:
        hi = fixed_max
    else:
        hi = hi * 1.08 if hi > 0 else hi + .01
    return lo, hi


def future_matrix(frame: Any, root: Path, matched_exposure: float, long_horizon: bool) -> dict[str, str] | None:
    """Render outcome rows × metric columns with one shared scale per metric column."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import polars as pl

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
        for metric, _, ymin, ymax in FUTURE_METRICS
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
        endpoint = future.filter(
            (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome)
        )
        horizons = sorted(
            int(v) for v in endpoint.get_column("horizon_days").drop_nulls().unique()
        )
        x = np.arange(len(horizons), dtype=float)
        for col_index, (metric, label, _, _) in enumerate(FUTURE_METRICS):
            ax = axes[row_index, col_index]
            metric_frame = endpoint.filter(pl.col("metric") == metric)
            available = [
                model
                for model in MODEL_ORDER
                if metric_frame.filter(pl.col("model_label") == model).height
            ]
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
                lo = np.asarray([np.nan if v is None else v for v in lower], dtype=float)
                hi = np.asarray([np.nan if v is None else v for v in upper], dtype=float)
                valid = np.isfinite(yy) & np.isfinite(lo) & np.isfinite(hi)
                kwargs: dict[str, Any] = {}
                if bool(valid.any()):
                    kwargs = {
                        "yerr": np.vstack([
                            np.where(valid, yy - lo, 0),
                            np.where(valid, hi - yy, 0),
                        ]),
                        "capsize": 2,
                    }
                ax.bar(
                    x - .41 + width / 2 + model_index * width,
                    yy,
                    width=width,
                    color=MODEL_COLORS[model],
                    **kwargs,
                )
            if row_index == 0:
                ax.set_title(label, fontsize=12, weight="bold", pad=10)
            if col_index == 0:
                ax.set_ylabel(row_label, fontsize=10, weight="bold")
            ax.set_xticks(
                x,
                [f"{h // 365}y" if long_horizon else f"{h}d" for h in horizons],
                fontsize=8,
            )
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in MODEL_ORDER]
    fig.legend(handles, MODEL_ORDER, loc="lower center", ncol=4, frameon=False)
    title = (
        "Long-horizon forecasting at matched training exposure"
        if long_horizon
        else "Short-horizon forecasting at matched training exposure"
    )
    fig.suptitle(title, y=.995, fontsize=15, weight="bold")
    fig.tight_layout(rect=[.025, .05, 1, .975], w_pad=1.4, h_pad=1.5)
    # Subtle dividers separate discrimination | probability quality | coverage.
    for col_after in (1, 4):
        right = axes[0, col_after].get_position().x1
        left = axes[0, col_after + 1].get_position().x0
        xpos = (right + left) / 2
        fig.add_artist(Line2D([xpos, xpos], [.07, .94], transform=fig.transFigure,
                              color="#C7C7C7", linewidth=.8))
    key = (
        "future/08_long_horizon_metric_matrix"
        if long_horizon
        else "future/09_short_horizon_metric_matrix"
    )
    return _record(
        root,
        key,
        title,
        "Each metric column uses a common y-axis scale across outcome rows. Native CIs are drawn when present; the current v1.1 scorer natively persists Brier-score CIs.",
        fig,
    )


def training_systems(rows: list[dict[str, Any]], root: Path) -> list[dict[str, str]]:
    import matplotlib.pyplot as plt

    output: list[dict[str, str]] = []
    complete = [r for r in rows if r.get("wall_seconds") and r.get("tokens_per_second")]
    if complete:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        for row in complete:
            model = str(row["model_label"])
            x = float(row["wall_seconds"]) / 3600
            y = float(row["tokens_per_second"]) / 1000
            ax.scatter(x, y, s=90, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model])
            ax.annotate(model, (x, y), xytext=(6, 5), textcoords="offset points")
        ax.set(
            xlabel="Training wall time (h)",
            ylabel="Training throughput (k token/s)",
            title="Training time-throughput tradeoff",
        )
        style_axes(ax)
        fig.tight_layout()
        output.append(_record(root, "systems/10_training_time_throughput", "Training time-throughput tradeoff", "Single-run systems measurements; no replicate-run CI.", fig))

    energy = [r for r in rows if r.get("gpu_energy_kwh") is not None]
    if energy:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
        models = [str(r["model_label"]) for r in energy]
        x = np.arange(len(energy))
        axes[0].bar(x, [float(r["gpu_energy_kwh"]) for r in energy], color=[MODEL_COLORS[m] for m in models])
        axes[0].set_xticks(x, models)
        axes[0].set(ylabel="Measured GPU energy (kWh)", title="Training GPU energy")
        style_axes(axes[0])
        labels = [
            f"{m}\n{100 * float(r.get('telemetry_coverage') or 0):.0f}% coverage"
            for m, r in zip(models, energy, strict=True)
        ]
        axes[1].bar(x, [float(r["gpu_kwh_per_100m_tokens"]) for r in energy], color=[MODEL_COLORS[m] for m in models])
        axes[1].set_xticks(x, labels)
        axes[1].set(ylabel="GPU energy (kWh / 100M tokens)", title="Training energy intensity")
        style_axes(axes[1])
        fig.tight_layout()
        output.append(_record(root, "systems/11_training_energy", "Training GPU energy", "Direct hardware telemetry in kWh; coverage is displayed and missing runs are not extrapolated.", fig))

        timed_energy = [r for r in energy if r.get("wall_seconds")]
        if timed_energy:
            fig, ax = plt.subplots(figsize=(7.2, 5.1))
            for row in timed_energy:
                model = str(row["model_label"])
                xval = float(row["wall_seconds"]) / 3600
                yval = float(row["gpu_energy_kwh"])
                ax.scatter(xval, yval, s=90, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model])
                coverage = 100 * float(row.get("telemetry_coverage") or 0)
                ax.annotate(f"{model} ({coverage:.0f}% measured)", (xval, yval), xytext=(6, 5), textcoords="offset points", fontsize=8)
            ax.set(xlabel="Training wall time (h)", ylabel="Measured GPU energy (kWh)", title="Training time-energy relationship")
            style_axes(ax)
            fig.tight_layout()
            output.append(_record(root, "systems/11b_training_time_energy", "Training time-energy relationship", "Direct training telemetry in kWh; incomplete telemetry coverage is explicitly labeled.", fig))
    return output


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
        if value is None:
            continue
        if metric in {"wall_seconds", "gpu_energy_kwh"}:
            record[metric] += float(value)
            stage = str(row.get("group_value") or "")
            stage_values = record["stages"].setdefault(stage, {"wall_seconds": 0.0, "gpu_energy_kwh": 0.0})
            stage_values[metric] += float(value)
    return list(by.values())


def evaluation_systems(frame: Any, complete: set[tuple[str, int]], root: Path) -> list[dict[str, str]]:
    import matplotlib.pyplot as plt

    records = _completed_evaluation_records(frame, complete)
    if not records:
        return []
    output: list[dict[str, str]] = []

    # Cumulative burden across exposure; exposure is the scientific x-axis.
    for metric, ylabel, key, title, scale in (
        ("wall_seconds", "Cumulative evaluation wall time (h)", "systems/12_evaluation_cumulative_wall", "Cumulative evaluation wall time", 1 / 3600),
        ("gpu_energy_kwh", "Cumulative evaluation GPU energy (kWh)", "systems/13_evaluation_cumulative_energy", "Cumulative evaluation GPU energy", 1),
    ):
        fig, ax = plt.subplots(figsize=(8, 5.2))
        for model in MODEL_ORDER:
            rows = sorted([r for r in records if r["model_label"] == model], key=lambda r: r["exposure_fraction"])
            if rows:
                ax.plot(
                    [100 * float(r["exposure_fraction"]) for r in rows],
                    np.cumsum([float(r[metric]) * scale for r in rows]),
                    marker=MODEL_MARKERS[model],
                    color=MODEL_COLORS[model],
                    lw=2,
                    label=model,
                )
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        apply_training_exposure_axis(ax)
        style_axes(ax)
        ax.legend(frameon=False)
        fig.tight_layout()
        output.append(_record(root, key, title, "Completed checkpoints only; direct systems measurements. X-axis is actual training exposure rather than checkpoint ordinal.", fig))

    # Per-checkpoint time/energy relation, separated by FAST/FULL and labeled by exposure.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharex=False, sharey=False)
    for ax, tier in zip(axes, ("fast", "full"), strict=True):
        for model in MODEL_ORDER:
            rows = [r for r in records if r["model_label"] == model and r["evaluation_tier"] == tier]
            if not rows:
                continue
            xx = [float(r["wall_seconds"]) / 3600 for r in rows]
            yy = [float(r["gpu_energy_kwh"]) for r in rows]
            ax.scatter(xx, yy, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], s=62, label=model)
            for xval, yval, row in zip(xx, yy, rows, strict=True):
                ax.annotate(f"{100 * float(row['exposure_fraction']):.0f}%", (xval, yval), xytext=(4, 3), textcoords="offset points", fontsize=7)
        ax.set_title(f"{tier.upper()} checkpoints")
        ax.set_xlabel("Evaluation wall time per checkpoint (h)")
        ax.set_ylabel("Evaluation GPU energy per checkpoint (kWh)")
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Evaluation time-energy relationship by checkpoint tier", y=.98)
    fig.tight_layout(rect=[0, .07, 1, .95])
    output.append(_record(root, "systems/14_evaluation_time_energy", "Evaluation time-energy relationship by checkpoint tier", "Each point is one completed checkpoint; labels show training exposure. FAST and FULL evaluations are separated because their scientific workloads differ.", fig))

    # One dot per model within each tier: mean per completed checkpoint.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    for ax, tier in zip(axes, ("fast", "full"), strict=True):
        for model in MODEL_ORDER:
            rows = [r for r in records if r["model_label"] == model and r["evaluation_tier"] == tier]
            if not rows:
                continue
            xval = float(np.mean([float(r["wall_seconds"]) for r in rows])) / 3600
            yval = float(np.mean([float(r["gpu_energy_kwh"]) for r in rows]))
            ax.scatter(xval, yval, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], s=95)
            ax.annotate(f"{model} (n={len(rows)})", (xval, yval), xytext=(6, 5), textcoords="offset points", fontsize=8)
        ax.set_title(f"Mean {tier.upper()} evaluation")
        ax.set_xlabel("Mean wall time / completed checkpoint (h)")
        ax.set_ylabel("Mean GPU energy / completed checkpoint (kWh)")
        style_axes(ax)
    fig.suptitle("Evaluation time-energy tradeoff by model", y=.98)
    fig.tight_layout(rect=[0, 0, 1, .94])
    output.append(_record(root, "systems/15_evaluation_model_time_energy", "Evaluation time-energy tradeoff by model", "One point per model within FAST and FULL evaluation tiers; values are means across completed checkpoints and n is labeled.", fig))

    # One point per model-stage, restricted to substantive FULL-evaluation stages.
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    for model in MODEL_ORDER:
        full = [r for r in records if r["model_label"] == model and r["evaluation_tier"] == "full"]
        for stage, (stage_label, marker) in EVALUATION_STAGE_STYLES.items():
            vals = [r["stages"].get(stage) for r in full if r["stages"].get(stage) is not None]
            if not vals:
                continue
            xval = float(np.mean([float(v["wall_seconds"]) for v in vals])) / 3600
            yval = float(np.mean([float(v["gpu_energy_kwh"]) for v in vals]))
            ax.scatter(xval, yval, color=MODEL_COLORS[model], marker=marker, s=72)
            ax.annotate(model.removeprefix("SEEK-"), (xval, yval), xytext=(4, 3), textcoords="offset points", fontsize=7, color=MODEL_COLORS[model])
    ax.set(xlabel="Mean stage wall time (h)", ylabel="Mean stage GPU energy (kWh)", title="FULL evaluation stage time-energy profile")
    style_axes(ax)
    model_handles = [plt.Line2D([0], [0], color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], linestyle="None", label=m) for m in MODEL_ORDER]
    stage_handles = black_style_handles([(label, "None", marker) for label, marker in EVALUATION_STAGE_STYLES.values()])
    legend1 = ax.legend(handles=model_handles, title="Model color", loc="upper left", frameon=False)
    ax.add_artist(legend1)
    ax.legend(handles=stage_handles, title="Evaluation stage marker", loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    output.append(_record(root, "systems/16_evaluation_stage_time_energy", "FULL evaluation stage time-energy profile", "Each point is the mean wall time and GPU energy for one model-stage across completed FULL checkpoints. Administrative marker stages are omitted.", fig))
    return output
