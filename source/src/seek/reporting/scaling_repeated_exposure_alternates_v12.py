"""Combined repeated-exposure manuscript alternates.

The numbered manuscript battery remains the original one-pass SEEK-T/S/M/L
experiment.  Independently planned repeated-exposure runs are excluded from
those primaries and are shown only in combined lettered alternates. Architecture
is encoded by the existing SEEK hue; exposure budget is encoded by line style,
hatch, opacity, or marker.  No model inference is performed here.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import seek.reporting.scaling_repeated_exposure_alternates as _legacy
import seek.reporting.scaling_task_curves_v8 as _task_curves
from seek.evaluation.task_specific_risk_contract import PRIMARY_COMPARATOR
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    DEFAULT_LINEWIDTH,
    DEFAULT_MARKERSIZE,
    FAMILY_STYLES,
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    WITHIN_MODEL_STYLES,
    black_style_handles,
    plot_with_ci,
    save_figure,
    style_axes,
)

_REPEAT_RUN_RE = re.compile(r"^(seek-[tsml])-repeat-([0-9]+)x(?:-|$)", re.IGNORECASE)
_PROFILE_TO_LABEL = {
    "seek-t": "SEEK-T",
    "seek-s": "SEEK-S",
    "seek-m": "SEEK-M",
    "seek-l": "SEEK-L",
}
_EXPOSURE_LINESTYLES = {1: "-", 2: "--", 4: ":", 8: "-."}
_EXPOSURE_HATCHES = {1: None, 2: "//", 4: "xx", 8: ".."}
_EXPOSURE_MARKERS = {1: "o", 2: "s", 4: "D", 8: "P"}


def _parsed_repeat(run_name: str) -> tuple[str, int] | None:
    match = _REPEAT_RUN_RE.match(str(run_name))
    if match is None:
        return None
    model = _PROFILE_TO_LABEL.get(match.group(1).lower())
    exposure = int(match.group(2))
    if model is None or exposure < 2:
        return None
    return model, exposure


def _one_pass_identity(frame: Any, model_label: str) -> dict[str, Any] | None:
    import polars as pl

    if "run_name" not in frame.columns:
        return None
    query = frame.filter(pl.col("model_label") == str(model_label))
    rows: list[dict[str, Any]] = []
    for row in query.select(
        "run_name", "artifact_step", "exposure_fraction"
    ).drop_nulls().unique().to_dicts():
        if _parsed_repeat(str(row["run_name"])) is not None:
            continue
        rows.append(row)
    if not rows:
        return None
    distance = min(abs(float(row["exposure_fraction"]) - 1.0) for row in rows)
    near = [row for row in rows if abs(abs(float(row["exposure_fraction"]) - 1.0) - distance) < 1e-12]
    row = max(near, key=lambda value: int(value["artifact_step"]))
    return {
        "exposure_passes": 1,
        "run_name": str(row["run_name"]),
        "artifact_step": int(row["artifact_step"]),
    }


def repeated_exposure_catalog(
    frame: Any, project_root: Path
) -> dict[str, dict[int, dict[str, Any]]]:
    """Return exact one-pass/repeated identities grouped by architecture."""
    import polars as pl

    output: dict[str, dict[int, dict[str, Any]]] = {}

    # SEEK-M's frozen repeated-exposure summary remains authoritative because it
    # is the prespecified paired held-out-loss experiment.
    for exposure, identity in _legacy.repeated_exposure_identity(project_root).items():
        output.setdefault("SEEK-M", {})[int(exposure)] = dict(identity)

    if "run_name" in frame.columns:
        for run_name in frame.get_column("run_name").drop_nulls().unique().to_list():
            parsed = _parsed_repeat(str(run_name))
            if parsed is None:
                continue
            model_label, exposure = parsed
            q = frame.filter(pl.col("run_name") == str(run_name))
            steps = [int(value) for value in q.get_column("artifact_step").drop_nulls().unique().to_list()]
            if not steps:
                continue
            output.setdefault(model_label, {})[int(exposure)] = {
                "exposure_passes": int(exposure),
                "run_name": str(run_name),
                "artifact_step": max(steps),
            }

    for model in MODEL_ORDER:
        identity = _one_pass_identity(frame, model)
        if identity is not None:
            output.setdefault(model, {}).setdefault(1, identity)

    return {
        model: dict(sorted(identities.items()))
        for model, identities in output.items()
        if identities
    }


def primary_reporting_frame(frame: Any, project_root: Path) -> tuple[Any, dict[str, Any]]:
    """Exclude every repeated-exposure run from the numbered one-pass battery."""
    import polars as pl

    excluded: set[str] = set()
    if "run_name" in frame.columns:
        for run_name in frame.get_column("run_name").drop_nulls().unique().to_list():
            if _parsed_repeat(str(run_name)) is not None:
                excluded.add(str(run_name))
    for exposure, identity in _legacy.repeated_exposure_identity(project_root).items():
        if int(exposure) > 1:
            excluded.add(str(identity["run_name"]))

    catalog = repeated_exposure_catalog(frame, project_root)
    metadata = {
        "identity": catalog,
        "excluded_run_names": sorted(excluded),
        "primary_policy": "one-pass SEEK scaling only; repeated-exposure runs are combined lettered alternates",
    }
    if not excluded or "run_name" not in frame.columns:
        return frame, metadata
    return frame.filter(~pl.col("run_name").is_in(sorted(excluded))), metadata


def _series_label(model: str, exposure: int) -> str:
    return f"{model} ({int(exposure)}×)"


def _series_style(model: str, exposure: int) -> dict[str, Any]:
    return {
        "color": MODEL_COLORS[model],
        "linestyle": _EXPOSURE_LINESTYLES.get(int(exposure), "-."),
        "hatch": _EXPOSURE_HATCHES.get(int(exposure), ".."),
        "alpha": 0.90 if int(exposure) == 1 else 0.72 if int(exposure) == 2 else 0.58,
        "marker": MODEL_MARKERS[model],
        "forest_marker": _EXPOSURE_MARKERS.get(int(exposure), "P"),
    }


def _series_definitions(
    frame: Any, project_root: Path, *, include_ts: bool = True
) -> list[dict[str, Any]]:
    catalog = repeated_exposure_catalog(frame, project_root)
    output: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        identities = catalog.get(model, {})
        if not identities:
            continue
        exposures = [1] if model in {"SEEK-T", "SEEK-S"} else sorted(identities)
        if not include_ts and model in {"SEEK-T", "SEEK-S"}:
            continue
        for exposure in exposures:
            identity = identities.get(int(exposure))
            if identity is None:
                continue
            output.append({
                "label": _series_label(model, exposure),
                "model_label": model,
                "exposure_passes": int(exposure),
                "identity": identity,
                **_series_style(model, exposure),
            })
    return output


def _exact_rows(frame: Any, identity: Mapping[str, Any], evaluation_type: str) -> Any:
    return _legacy._exact_frame_rows(frame, identity, evaluation_type=str(evaluation_type))


def _metric_row(
    frame: Any,
    identity: Mapping[str, Any],
    *,
    evaluation_type: str,
    metric: str,
) -> dict[str, float | None] | None:
    import polars as pl

    q = _exact_rows(frame, identity, evaluation_type).filter(pl.col("metric") == str(metric))
    if q.height == 0:
        return None
    row = q.row(0, named=True)
    return {
        "estimate": finite(row.get("estimate")),
        "ci_lower": finite(row.get("ci_lower")),
        "ci_upper": finite(row.get("ci_upper")),
    }


def _set_extended_axis(ax: Any, *, xlabel: bool = True) -> None:
    _legacy._set_extended_exposure_axis(ax, xlabel=xlabel)


def _architecture_and_budget_legends(ax: Any, *, repeated_models: Sequence[str]) -> None:
    from matplotlib.lines import Line2D

    models = [model for model in MODEL_ORDER if model in set(repeated_models) or model in {"SEEK-T", "SEEK-S"}]
    architecture = [
        Line2D([0], [0], color=MODEL_COLORS[model], lw=DEFAULT_LINEWIDTH, label=model)
        for model in models
    ]
    budgets = [
        Line2D([0], [0], color="0.25", lw=DEFAULT_LINEWIDTH, linestyle="--", label="Repeated-exposure continuation")
    ]
    first = ax.legend(handles=architecture, frameon=False, loc="upper right", title="Architecture")
    ax.add_artist(first)
    ax.legend(handles=budgets, frameon=False, loc="lower left")


def _combined_nll_alternate(
    frame: Any,
    token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]],
    project_root: Path,
    root: Path,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    primary, _ = primary_reporting_frame(frame, project_root)
    current = primary.filter(
        (pl.col("evaluation_type") == "token_loss")
        & (pl.col("metric") == "overall_nll")
    )
    if current.height == 0:
        return None
    catalog = repeated_exposure_catalog(frame, project_root)
    repeated_models = [model for model in ("SEEK-M", "SEEK-L") if max(catalog.get(model, {1})) > 1]
    if not repeated_models:
        return None

    fig, ax = plt.subplots(figsize=(8.9, 5.35))
    for model in MODEL_ORDER:
        rows = current.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
        if not rows:
            continue
        cis = [token_ci.get((str(row["run_name"]), int(row["artifact_step"]), "overall_nll")) for row in rows]
        plot_with_ci(
            ax,
            x=[100.0 * float(row["exposure_fraction"]) for row in rows],
            y=[float(row["estimate"]) for row in rows],
            lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
            upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            linestyle="-",
            linewidth=DEFAULT_LINEWIDTH,
            capsize=0,
        )

    for model in repeated_models:
        x: list[float] = []
        y: list[float] = []
        lower: list[float | None] = []
        upper: list[float | None] = []
        for exposure, identity in sorted(catalog[model].items()):
            row = _metric_row(frame, identity, evaluation_type="token_loss", metric="overall_nll")
            if row is None or row["estimate"] is None:
                if model == "SEEK-M":
                    summary = _legacy._repeat_summary(project_root)
                    q = summary.filter(pl.col("exposure_passes") == int(exposure)) if summary is not None else None
                    if q is None or q.height == 0:
                        continue
                    value = float(q.get_column("overall_nll")[0])
                    lo = float(q.get_column("overall_ci_lower")[0])
                    hi = float(q.get_column("overall_ci_upper")[0])
                else:
                    continue
            else:
                value = float(row["estimate"])
                lo, hi = row["ci_lower"], row["ci_upper"]
            x.append(100.0 * float(exposure)); y.append(value); lower.append(lo); upper.append(hi)
        if len(x) >= 2:
            plot_with_ci(
                ax, x=x, y=y, lower=lower, upper=upper,
                color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                linestyle="--", linewidth=DEFAULT_LINEWIDTH + .15, capsize=2.0,
            )

    ax.set_ylabel("Held-out NLL")
    ax.set_title("Held-out token loss with fixed-architecture repeated exposure")
    _set_extended_axis(ax)
    style_axes(ax)
    _architecture_and_budget_legends(ax, repeated_models=repeated_models)
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "core/01_heldout_nll_learning_repeated_combined")
    return {"png": png, "pdf": pdf}


def _combined_training_alternate(
    training: Sequence[Mapping[str, Any]], frame: Any, project_root: Path, root: Path
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    catalog = repeated_exposure_catalog(frame, project_root)
    repeated_models = [model for model in ("SEEK-M", "SEEK-L") if max(catalog.get(model, {1})) > 1]
    if not repeated_models:
        return None
    repeated_runs = {
        str(identity["run_name"])
        for identities in catalog.values()
        for exposure, identity in identities.items()
        if int(exposure) > 1
    }
    primary_rows = [row for row in training if str(row.get("run_name")) not in repeated_runs]

    fig, ax = plt.subplots(figsize=(8.9, 5.35))
    for model in MODEL_ORDER:
        rows = [row for row in primary_rows if str(row.get("model_label")) == model]
        x, y, smooth_x, smooth_y = _legacy._smoothed_training_trace(rows)
        if not x.size:
            continue
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.12, linewidth=.55)
        ax.plot(smooth_x, smooth_y, color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, alpha=.92)

    plotted_budgets: set[int] = {1}
    for model in repeated_models:
        for exposure, identity in sorted(catalog[model].items()):
            if int(exposure) <= 1:
                continue
            rows = [row for row in training if str(row.get("run_name")) == str(identity["run_name"])]
            x, y, smooth_x, smooth_y = _legacy._smoothed_training_trace(rows)
            if not x.size:
                continue
            plotted_budgets.add(int(exposure))
            scale = float(exposure)
            linestyle = _EXPOSURE_LINESTYLES.get(int(exposure), "-.")
            ax.plot(x * scale, y, color=MODEL_COLORS[model], alpha=.10, linewidth=.52, linestyle=linestyle)
            ax.plot(
                smooth_x * scale, smooth_y, color=MODEL_COLORS[model],
                linewidth=DEFAULT_LINEWIDTH, alpha=.96, linestyle=linestyle,
            )

    ax.set_ylim(.5, 1.5)
    ax.set_ylabel("Training NLL")
    ax.set_title("Optimization traces with independently planned repeated-exposure budgets")
    _set_extended_axis(ax)
    style_axes(ax)
    architecture = [
        Line2D([0], [0], color=MODEL_COLORS[model], lw=DEFAULT_LINEWIDTH, label=model)
        for model in MODEL_ORDER
    ]
    budget = [
        Line2D([0], [0], color="0.25", lw=DEFAULT_LINEWIDTH,
               linestyle=_EXPOSURE_LINESTYLES.get(exposure, "-."), label=f"{exposure}× planned budget")
        for exposure in sorted(plotted_budgets)
    ]
    first = ax.legend(handles=architecture, frameon=False, loc="upper right", title="Architecture")
    ax.add_artist(first)
    ax.legend(handles=budget, frameon=False, loc="lower left", title="Optimization plan")
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "core/01b_training_nll_learning_repeated_combined")
    return {"png": png, "pdf": pdf}


def _plot_primary_encounter(
    ax: Any,
    current: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    metric: str,
) -> None:
    import polars as pl

    q = current.filter(pl.col("metric") == str(metric))
    for model in MODEL_ORDER:
        rows = q.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
        if not rows:
            continue
        cis = [ci_map.get((str(row["run_name"]), int(row["artifact_step"]), metric)) for row in rows]
        plot_with_ci(
            ax,
            x=[100.0 * float(row["exposure_fraction"]) for row in rows],
            y=[float(row["estimate"]) for row in rows],
            lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
            upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
            color=MODEL_COLORS[model], marker=None, linestyle="-", linewidth=DEFAULT_LINEWIDTH,
            capsize=0,
        )


def _plot_model_extension(
    ax: Any,
    frame: Any,
    catalog: Mapping[str, Mapping[int, Mapping[str, Any]]],
    model: str,
    *,
    evaluation_type: str,
    metric: str,
) -> bool:
    x: list[float] = []; y: list[float] = []
    for exposure, identity in sorted(catalog.get(model, {}).items()):
        row = _metric_row(frame, identity, evaluation_type=evaluation_type, metric=metric)
        if row is not None and row["estimate"] is not None:
            x.append(100.0 * float(exposure)); y.append(float(row["estimate"]))
    if len(x) < 2:
        return False
    ax.plot(
        x, y, color=MODEL_COLORS[model], linestyle="--", marker=MODEL_MARKERS[model],
        markersize=4.0, linewidth=DEFAULT_LINEWIDTH + .1, alpha=.96,
    )
    return True


def _combined_encounter_alternates(
    frame: Any,
    ci_map: Mapping[tuple[str, int, str], Mapping[str, Any]],
    project_root: Path,
    root: Path,
) -> list[tuple[str, dict[str, Any]]]:
    import matplotlib.pyplot as plt
    import polars as pl

    catalog = repeated_exposure_catalog(frame, project_root)
    repeated_models = [model for model in ("SEEK-M", "SEEK-L") if max(catalog.get(model, {1})) > 1]
    if not repeated_models:
        return []
    primary, _ = primary_reporting_frame(frame, project_root)
    current = primary.filter(pl.col("evaluation_type") == "encounter_completion")
    if current.height == 0:
        return []

    outputs: list[tuple[str, dict[str, Any]]] = []
    specs = (
        (
            "combined SEEK-M/L current-encounter extension",
            (("usable_fraction", "Usable rollout fraction", (.75, .95)), ("macro_task_score", "Macro task score", (.25, .60))),
            "core/02_current_encounter_learning_repeated_combined",
            "Current-encounter performance with repeated exposure",
        ),
        (
            "combined SEEK-M/L clinical-content F1",
            (("end_to_end_macro_case_f1", "End-to-end F1", (.30, .65)), ("conditional_macro_case_f1", "Conditional-usable F1", (.30, .65))),
            "core/02_current_encounter_f1_repeated_combined",
            "Current-encounter F1 with repeated exposure",
        ),
    )
    for label, panel_specs, key, title in specs:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.45), sharex=True)
        for index, (ax, (metric, ylabel, ylim)) in enumerate(zip(axes, panel_specs, strict=True)):
            _plot_primary_encounter(ax, current, ci_map, metric)
            for model in repeated_models:
                _plot_model_extension(ax, frame, catalog, model, evaluation_type="encounter_completion", metric=metric)
            ax.set_ylim(*ylim); ax.set_ylabel(ylabel); _set_extended_axis(ax); style_axes(ax)
            ax.text(.955, .055, f"({chr(65 + index)})", transform=ax.transAxes, ha="right", va="bottom", fontsize=10.2, weight="bold")
        architecture = [
            plt.Line2D([0], [0], color=MODEL_COLORS[model], lw=DEFAULT_LINEWIDTH, label=model)
            for model in MODEL_ORDER
        ]
        extension = plt.Line2D([0], [0], color="0.25", linestyle="--", lw=DEFAULT_LINEWIDTH, label="Repeated-exposure continuation")
        fig.legend(handles=architecture + [extension], loc="lower center", ncol=5, frameon=False)
        fig.suptitle(title, y=.985); fig.subplots_adjust(wspace=.18, bottom=.20, top=.90)
        png, pdf = save_figure(fig, root, key)
        outputs.append((label, {"png": png, "pdf": pdf}))
    return outputs


def _token_artifact_root(frame: Any, identity: Mapping[str, Any]) -> Path | None:
    q = _exact_rows(frame, identity, "token_loss")
    if q.height == 0 or "source_path" not in q.columns:
        return None
    values = q.get_column("source_path").drop_nulls().unique().to_list()
    return Path(str(values[0])) if values else None


def _token_value(
    frame: Any,
    project_root: Path,
    model: str,
    exposure: int,
    identity: Mapping[str, Any],
    metric: str,
    *,
    family_mode: bool,
) -> float | None:
    import polars as pl

    if model == "SEEK-M":
        value = (
            _legacy._repeat_family_value(project_root, exposure, metric)
            if family_mode
            else _legacy._repeat_role_value(project_root, exposure, metric)
        )
        if value is not None:
            return float(value)

    root = _token_artifact_root(frame, identity)
    if root is None:
        return None
    if family_mode:
        path = root / "family_metrics.parquet"
        if not path.exists():
            return None
        table = pl.read_parquet(path)
        if not {"family", "mean_nll"}.issubset(table.columns):
            return None
        values = table.filter(pl.col("family") == str(metric)).get_column("mean_nll").drop_nulls().to_list()
        return float(values[0]) if len(values) == 1 else None

    summary_path = root / "summary.json"
    if metric in {"overall_nll", "clinical_nll", "structural_nll"} and summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if metric == "overall_nll":
            value = payload.get("overall_mean_nll")
            if value is None:
                value = (payload.get("overall") or {}).get("mean_nll")
            return None if value is None else float(value)
        composite = "clinical_content" if metric == "clinical_nll" else "structural_scaffolding"
        value = ((payload.get("composites") or {}).get(composite) or {}).get("mean_nll")
        return None if value is None else float(value)
    if metric == "encounter_context_nll":
        path = root / "role_metrics.parquet"
        if not path.exists():
            return None
        table = pl.read_parquet(path)
        role_column = "role" if "role" in table.columns else "evaluation_role"
        if role_column not in table.columns or "mean_nll" not in table.columns:
            return None
        values = table.filter(pl.col(role_column) == "encounter_context").get_column("mean_nll").drop_nulls().to_list()
        return float(values[0]) if len(values) == 1 else None
    return None


def _combined_token_alternate(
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

    catalog = repeated_exposure_catalog(frame, project_root)
    repeated_models = [model for model in ("SEEK-M", "SEEK-L") if max(catalog.get(model, {1})) > 1]
    if not repeated_models:
        return None
    primary, _ = primary_reporting_frame(frame, project_root)
    current = primary.filter(pl.col("evaluation_type") == "token_loss")
    if current.height == 0:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.35), sharey=True)
    for panel_index, (ax, model) in enumerate(zip(axes.flat, MODEL_ORDER, strict=True)):
        mf = current.filter(pl.col("model_label") == model)
        runs = mf.get_column("run_name").drop_nulls().unique().to_list()
        if runs:
            run = str(runs[0])
            steps = sorted(int(value) for value in mf.get_column("artifact_step").drop_nulls().unique().to_list())
            for metric, (label, linestyle, marker) in styles.items():
                points = []
                for step in steps:
                    ci = ci_map.get((run, step, metric))
                    exposure = mf.filter(pl.col("artifact_step") == step).get_column("exposure_fraction").drop_nulls().to_list()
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
                        linewidth=DEFAULT_LINEWIDTH, capsize=0,
                    )

        if model in repeated_models:
            for metric, (_label, linestyle, marker) in styles.items():
                x: list[float] = []; y: list[float] = []
                for exposure, identity in sorted(catalog[model].items()):
                    value = _token_value(
                        frame, project_root, model, int(exposure), identity,
                        metric, family_mode=family_mode,
                    )
                    if value is not None:
                        x.append(100.0 * float(exposure)); y.append(float(value))
                if len(x) >= 2:
                    ax.plot(
                        x, y, color=MODEL_COLORS[model], marker=marker,
                        linestyle="--" if linestyle == "-" else linestyle,
                        linewidth=DEFAULT_LINEWIDTH + .05, alpha=.97,
                    )
        ax.text(.89, .90, f"({chr(65 + panel_index)}) {model}", transform=ax.transAxes,
                va="top", ha="right", color=MODEL_COLORS[model], fontsize=9.6, weight="bold")
        _set_extended_axis(ax, xlabel=panel_index >= 2)
        if panel_index % 2 == 0:
            ax.set_ylabel("Held-out NLL")
        else:
            ax.tick_params(axis="y", labelleft=False)
        style_axes(ax)
    legend_styles = [(label, linestyle, marker) for label, linestyle, marker in styles.values()]
    fig.legend(handles=black_style_handles(legend_styles), loc="lower center", ncol=min(5, len(legend_styles)), frameon=False, bbox_to_anchor=(.5, .01))
    fig.suptitle(title, y=.99); fig.subplots_adjust(wspace=0, hspace=0, bottom=.13, top=.93)
    png, pdf = save_figure(fig, root, key)
    return {"png": png, "pdf": pdf}


def _future_series(frame: Any, project_root: Path) -> list[dict[str, Any]]:
    import polars as pl

    output: list[dict[str, Any]] = []
    for item in _series_definitions(frame, project_root, include_ts=True):
        q = _exact_rows(frame, item["identity"], "shared_future_forecast").filter(
            pl.col("probability_mode") == "end_to_end"
        )
        if q.height == 0:
            continue
        output.append({**item, "frame": q})
    return output


def _combined_future_matrix(
    frame: Any,
    project_root: Path,
    root: Path,
    *,
    long_horizon: bool,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import polars as pl

    series = _future_series(frame, project_root)
    if not any(int(item["exposure_passes"]) > 1 for item in series):
        return None
    combined = pl.concat([item["frame"] for item in series], how="vertical_relaxed")
    outcomes = _legacy._future.LONG_OUTCOMES if long_horizon else _legacy._future.SHORT_OUTCOMES
    ylimits = {
        metric: _legacy._future._metric_ylim(combined, metric, ymin, ymax)
        for metric, _label, ymin, ymax, _direction in _legacy.METRICS
    }

    fig = plt.figure(figsize=(23.5, 16.8))
    grid = fig.add_gridspec(len(outcomes), 7, width_ratios=(1, 1, 1, .13, 1, 1, 1), wspace=.27, hspace=.32)
    axes: list[list[Any]] = [
        [fig.add_subplot(grid[row_index, column]) for column in _legacy.METRIC_GRID_COLUMNS]
        for row_index in range(len(outcomes))
    ]
    for row_index, definition in enumerate(outcomes):
        if long_horizon:
            outcome, row_label = definition; panel = "long_term_shared"
        else:
            panel, outcome, row_label = definition
        endpoint = combined.filter((pl.col("panel") == panel) & (pl.col("outcome_name") == outcome))
        horizons = sorted(int(value) for value in endpoint.get_column("horizon_days").drop_nulls().unique())
        x = np.arange(len(horizons), dtype=float)
        for metric_index, (metric, label, _ymin, _ymax, direction) in enumerate(_legacy.METRICS):
            ax = axes[row_index][metric_index]
            available = [
                item for item in series
                if item["frame"].filter(
                    (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome) & (pl.col("metric") == metric)
                ).height
            ]
            width = .86 / max(1, len(available))
            for series_index, item in enumerate(available):
                metric_frame = item["frame"].filter(
                    (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome) & (pl.col("metric") == metric)
                )
                estimates: list[float] = []; lower: list[float | None] = []; upper: list[float | None] = []
                for horizon in horizons:
                    q = metric_frame.filter(pl.col("horizon_days") == int(horizon))
                    estimates.append(float(q.get_column("estimate")[0]) if q.height else np.nan)
                    lower.append(finite(q.get_column("ci_lower")[0]) if q.height and "ci_lower" in q.columns else None)
                    upper.append(finite(q.get_column("ci_upper")[0]) if q.height and "ci_upper" in q.columns else None)
                positions = x - .43 + width / 2 + series_index * width
                ax.bar(
                    positions, np.asarray(estimates, dtype=float), width=width,
                    color=item["color"], alpha=float(item["alpha"]), hatch=item["hatch"],
                    edgecolor=item["color"], linewidth=.42,
                )
                for xpos, estimate, lo, hi in zip(positions, estimates, lower, upper, strict=True):
                    if np.isfinite(estimate):
                        _legacy._draw_interval(ax, x=float(xpos), estimate=float(estimate), lower=lo, upper=hi, color=item["color"])
            if row_index == 0:
                ax.set_title(label, fontsize=11.5, weight="bold", pad=8)
            if row_index == len(outcomes) - 1:
                ax.text(.5, -.30, direction, transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color="0.37")
            if metric_index == 0:
                ax.set_ylabel(row_label, fontsize=9.5, weight="bold")
            ax.set_xticks(x, [f"{horizon // 365}y" if long_horizon else f"{horizon}d" for horizon in horizons], fontsize=8)
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)

    handles = [
        Patch(facecolor=item["color"], edgecolor=item["color"], alpha=float(item["alpha"]), hatch=item["hatch"], label=item["label"])
        for item in series
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(7, len(handles)), frameon=False, bbox_to_anchor=(.5, .008))
    title = "Long-horizon forecasting with repeated-exposure extensions" if long_horizon else "Short-horizon forecasting with repeated-exposure extensions"
    fig.suptitle(title, y=.988, fontsize=14.5, weight="bold")
    fig.subplots_adjust(left=.075, right=.992, top=.94, bottom=.105)
    left = axes[0][2].get_position().x1; right = axes[0][3].get_position().x0
    fig.add_artist(Line2D([(left + right) / 2] * 2, [.105, .925], transform=fig.transFigure, color="#E0E0E0", linewidth=.55))
    key = "future/08_long_horizon_metric_matrix_repeated_combined" if long_horizon else "future/09_short_horizon_metric_matrix_repeated_combined"
    png, pdf = save_figure(fig, root, key)
    return {"png": png, "pdf": pdf}


def _case_series(frame: Any, project_root: Path) -> list[dict[str, Any]]:
    import polars as pl

    output: list[dict[str, Any]] = []
    for item in _series_definitions(frame, project_root, include_ts=True):
        path = _legacy._find_case_probability_table(frame, item["identity"])
        if path is None:
            continue
        try:
            cases = pl.read_parquet(path).filter(
                (pl.col("probability_mode") == "end_to_end") & pl.col("probability").is_not_null()
            )
        except Exception:
            continue
        output.append({**item, "cases": cases})
    return output


def _diagnostic_curve_records(frame: Any, project_root: Path, root: Path) -> list[tuple[str, str, dict[str, Any]]]:
    import matplotlib.pyplot as plt

    series = _case_series(frame, project_root)
    if not any(int(item["exposure_passes"]) > 1 for item in series):
        return []
    outputs: list[tuple[str, str, dict[str, Any]]] = []
    specs = (
        (False, "roc", "diagnostic/29_short_roc_curves", "diagnostic/29_short_roc_curves_repeated_combined"),
        (True, "roc", "diagnostic/30_long_roc_curves", "diagnostic/30_long_roc_curves_repeated_combined"),
        (False, "calibration", "diagnostic/31_short_calibration_curves", "diagnostic/31_short_calibration_curves_repeated_combined"),
        (True, "calibration", "diagnostic/32_long_calibration_curves", "diagnostic/32_long_calibration_curves_repeated_combined"),
    )
    for long_horizon, kind, parent_key, key in specs:
        outcomes = _task_curves.LONG_OUTCOMES if long_horizon else _task_curves.SHORT_OUTCOMES
        horizons = _task_curves.LONG_HORIZONS if long_horizon else _task_curves.SHORT_HORIZONS
        fig, axes = plt.subplots(
            len(outcomes), len(horizons), figsize=(8.45, 2.60 * len(outcomes) + 1.30),
            squeeze=False, sharex=True, sharey=True,
        )
        any_curve = False
        for row_index, definition in enumerate(outcomes):
            if long_horizon:
                outcome, row_label = definition; panel = "long_term_shared"
            else:
                panel, outcome, row_label = definition
            for col_index, horizon in enumerate(horizons):
                ax = axes[row_index, col_index]
                ax.plot([0, 1], [0, 1], linestyle="--", color="0.72", linewidth=.70, zorder=0)
                for item in series:
                    q = _task_curves._endpoint_rows(item["cases"], panel=panel, outcome=outcome, horizon=horizon)
                    if q.height == 0:
                        continue
                    probabilities = q.get_column("probability").to_list(); labels = q.get_column("label").to_list()
                    if kind == "roc":
                        curve = _task_curves._roc(probabilities, labels)
                        if curve is None:
                            continue
                        xx, yy = curve
                        ax.plot(xx, yy, color=item["color"], linestyle=item["linestyle"], linewidth=DEFAULT_LINEWIDTH, alpha=float(item["alpha"]), label=item["label"])
                    else:
                        curve = _task_curves._calibration(probabilities, labels, bins=10)
                        if curve is None:
                            continue
                        xx, yy, _counts = curve
                        ax.plot(
                            xx, yy, color=item["color"], linestyle=item["linestyle"], marker=item["marker"],
                            linewidth=DEFAULT_LINEWIDTH, markersize=DEFAULT_MARKERSIZE - .8,
                            alpha=float(item["alpha"]), label=item["label"],
                        )
                    any_curve = True
                ax.set_xlim(-.025, 1.025); ax.set_ylim(-.025, 1.025); ax.set_aspect("equal", adjustable="box")
                if row_index == 0:
                    ax.set_title(f"{horizon // 365} y" if long_horizon else f"{horizon} d", fontsize=9.2, pad=5)
                if col_index == 0:
                    ax.set_ylabel(row_label + ("\nTPR" if kind == "roc" else "\nObserved frequency"), fontsize=7.8)
                else:
                    ax.tick_params(axis="y", labelleft=False)
                if row_index == len(outcomes) - 1:
                    ax.set_xlabel("False-positive rate" if kind == "roc" else "Mean predicted probability", fontsize=7.6)
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                style_axes(ax)
        if not any_curve:
            plt.close(fig); continue
        handles = [
            plt.Line2D([0], [0], color=item["color"], linestyle=item["linestyle"], marker=None if kind == "roc" else item["marker"], lw=DEFAULT_LINEWIDTH, label=item["label"])
            for item in series
        ]
        fig.legend(handles=handles, loc="lower center", ncol=min(7, len(handles)), frameon=False)
        scope = "Long-horizon" if long_horizon else "Short-horizon"; diagnostic = "ROC curves" if kind == "roc" else "calibration curves"
        fig.suptitle(f"{scope} task-level {diagnostic} with repeated-exposure extensions", y=.995)
        fig.subplots_adjust(left=.13, right=.995, bottom=.080, top=.955, wspace=0, hspace=0)
        png, pdf = save_figure(fig, root, key)
        outputs.append((parent_key, "combined repeated-exposure diagnostic curves", {"png": png, "pdf": pdf}))
    return outputs


def _primary_supervised_rows(root: Path) -> list[dict[str, Any]]:
    import polars as pl

    path = Path(root) / "uncertainty" / "supervised_risk_comparison.parquet"
    if not path.exists():
        return []
    try:
        frame = pl.read_parquet(path)
    except Exception:
        return []
    return frame.to_dicts()


def _repeated_supervised_rows(frame: Any, project_root: Path, root: Path) -> list[dict[str, Any]]:
    import polars as pl

    benchmark_root = Path(project_root) / "reports/experiments" / _legacy.TASK_SPECIFIC_ROOT_NAME
    predictions_path = benchmark_root / "predictions.parquet"
    if not predictions_path.exists():
        return []
    predictions = pl.read_parquet(predictions_path)
    if "model_name" not in predictions.columns:
        return []
    baseline = predictions.filter(pl.col("model_name") == str(PRIMARY_COMPARATOR))
    if baseline.height == 0:
        return []

    repeated = [item for item in _series_definitions(frame, project_root, include_ts=False) if int(item["exposure_passes"]) > 1]
    endpoint_keys = sorted({
        (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"]))
        for row in baseline.select("panel", "outcome_name", "horizon_days").unique().to_dicts()
    })
    output: list[dict[str, Any]] = []
    for series_index, item in enumerate(repeated):
        path = _legacy._find_case_probability_table(frame, item["identity"])
        if path is None:
            continue
        table = pl.read_parquet(path).filter(
            (pl.col("probability_mode") == "end_to_end") & pl.col("probability").is_not_null()
        )
        for endpoint_index, (panel, outcome, horizon) in enumerate(endpoint_keys):
            base = baseline.filter(
                (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome) & (pl.col("horizon_days") == int(horizon))
            ).select("evaluation_case_id", "label", "probability").rename({"probability": "baseline_probability"})
            seek = table.filter(
                (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome) & (pl.col("horizon_days") == int(horizon))
            ).select("evaluation_case_id", "label", "probability").rename({"label": "seek_label", "probability": "seek_probability"})
            paired = base.join(seek, on="evaluation_case_id", how="inner").filter(pl.col("label") == pl.col("seek_label"))
            if paired.height == 0:
                continue
            stats = _legacy._supervised._paired_stats(
                paired.get_column("baseline_probability").to_list(),
                paired.get_column("seek_probability").to_list(),
                paired.get_column("label").to_list(),
                samples=2000,
                seed=3729 + 100_000 * series_index + endpoint_index,
                confidence_level=.95,
            )
            if stats:
                output.append({
                    "series_label": item["label"], "model_label": item["model_label"],
                    "exposure_passes": int(item["exposure_passes"]),
                    "panel": panel, "outcome_name": outcome, "horizon_days": int(horizon),
                    "baseline_model": PRIMARY_COMPARATOR, **stats,
                })
    audit = Path(root) / "uncertainty" / "repeated_exposure_supervised_comparison.parquet"
    audit.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(output, infer_schema_length=None).write_parquet(audit, compression="zstd", statistics=True) if output else pl.DataFrame().write_parquet(audit)
    return output


def _combined_supervised_records(frame: Any, project_root: Path, root: Path) -> list[tuple[str, str, dict[str, Any]]]:
    import matplotlib.pyplot as plt

    primary_rows = _primary_supervised_rows(root)
    repeated_rows = _repeated_supervised_rows(frame, project_root, root)
    if not primary_rows or not repeated_rows:
        return []

    normalized_primary = [
        {**row, "series_label": _series_label(str(row["model_label"]), 1), "exposure_passes": 1}
        for row in primary_rows
    ]
    all_rows = normalized_primary + repeated_rows
    series_order = [
        item["label"] for item in _series_definitions(frame, project_root, include_ts=True)
        if any(str(row.get("series_label")) == item["label"] for row in all_rows)
    ]
    style_lookup = {
        item["label"]: item for item in _series_definitions(frame, project_root, include_ts=True)
    }

    outputs: list[tuple[str, str, dict[str, Any]]] = []
    # Figure 34 extension: endpoint distributions for every one-pass/repeated series.
    specs = (("auroc_delta", "AUROC difference"), ("auprc_delta", "AUPRC difference"), ("brier_improvement", "Brier improvement"))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.55), sharey=False)
    positions = np.arange(len(series_order), dtype=float)
    for ax, (metric, title) in zip(axes, specs, strict=True):
        for index, label in enumerate(series_order):
            item = style_lookup[label]
            values = np.asarray([float(row[metric]) for row in all_rows if row.get("series_label") == label and row.get(metric) is not None], dtype=float)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            jitter = np.linspace(-.08, .08, values.size) if values.size > 1 else np.asarray([0.0])
            ax.scatter(np.full(values.size, positions[index]) + jitter, values, s=12, color=item["color"], alpha=float(item["alpha"]) * .48)
            ax.plot([positions[index]-.16, positions[index]+.16], [float(np.median(values))]*2, color=item["color"], lw=2.0, linestyle=item["linestyle"])
        ax.axhline(0, color="black", lw=.7)
        ax.set_xticks(positions, [label.replace("SEEK-", "") for label in series_order], rotation=38, ha="right")
        ax.set_xlabel("Model and training exposure"); ax.set_ylabel(title); ax.set_title(title); style_axes(ax)
    fig.suptitle("SEEK forecasts versus prespecified task-specific XGBoost with repeated-exposure extensions", y=.99)
    fig.tight_layout(rect=[0, 0, 1, .94])
    png, pdf = save_figure(fig, root, "supervised/33_task_specific_baseline_summary_repeated_combined")
    outputs.append(("supervised/33_task_specific_baseline_summary", "combined repeated-exposure task-specific summary", {"png": png, "pdf": pdf}))

    # Figure 35 extension: properly named M/L fixed-architecture series only.
    forest_labels = [label for label in series_order if label.startswith("SEEK-M") or label.startswith("SEEK-L")]
    endpoint_order = sorted({
        (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"]))
        for row in all_rows if row.get("series_label") in forest_labels
    })
    lookup = {
        label: {
            (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"])): row
            for row in all_rows if row.get("series_label") == label
        }
        for label in forest_labels
    }
    if endpoint_order:
        fig, axes = plt.subplots(1, 2, figsize=(13.6, max(7.5, .34 * len(endpoint_order) + 2.2)), sharey=True)
        y = np.arange(len(endpoint_order), dtype=float)
        offsets = np.linspace(-.20, .20, max(1, len(forest_labels)))
        forest_specs = (("auroc_delta", "auroc_ci_lower", "auroc_ci_upper", "Paired AUROC difference"), ("auprc_delta", "auprc_ci_lower", "auprc_ci_upper", "Paired AUPRC difference"))
        for ax, (estimate, lower, upper, xlabel) in zip(axes, forest_specs, strict=True):
            for label, offset in zip(forest_labels, offsets, strict=True):
                item = style_lookup[label]
                xx: list[float] = []; yy: list[float] = []; xlo: list[float] = []; xhi: list[float] = []
                for index, endpoint in enumerate(endpoint_order):
                    row = lookup[label].get(endpoint)
                    if row is None:
                        continue
                    value = finite(row.get(estimate)); lo = finite(row.get(lower)); hi = finite(row.get(upper))
                    if value is None or lo is None or hi is None:
                        continue
                    xx.append(value); yy.append(float(y[index] + offset)); xlo.append(value - lo); xhi.append(hi - value)
                if xx:
                    ax.errorbar(
                        xx, yy, xerr=np.vstack([xlo, xhi]), fmt=item["forest_marker"],
                        color=item["color"], markersize=3.8, capsize=0, elinewidth=.8,
                        alpha=float(item["alpha"]), label=label,
                    )
            ax.axvline(0.0, color="black", linewidth=.7); ax.set_xlabel(xlabel); style_axes(ax)
        label_rows = [{"panel": p, "outcome_name": o, "horizon_days": h} for p, o, h in endpoint_order]
        axes[0].set_yticks(y, [_legacy._supervised._endpoint_label(row) for row in label_rows], fontsize=7.2); axes[0].invert_yaxis()
        handles = [
            plt.Line2D([0], [0], color=style_lookup[label]["color"], marker=style_lookup[label]["forest_marker"], linestyle="None", markersize=4.5, label=label)
            for label in forest_labels
        ]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
        fig.suptitle("SEEK-M and SEEK-L repeated exposure versus prespecified task-specific XGBoost", y=.995)
        fig.tight_layout(rect=[0, .045, 1, .97])
        png, pdf = save_figure(fig, root, "supervised/34_seek_l_endpoint_forest_repeated_combined")
        outputs.append(("supervised/34_seek_l_endpoint_forest", "SEEK-M/L repeated exposures versus XGBoost", {"png": png, "pdf": pdf}))
    return outputs


def _append_alternate(figures: list[dict[str, Any]], *, key: str, label: str, record: Mapping[str, Any]) -> bool:
    return _legacy._append_alternate(figures, key=key, label=label, record=record)


def _render_group(payload: Mapping[str, Any]) -> dict[str, Any]:
    import polars as pl

    started = time.perf_counter()
    frame = pl.read_parquet(Path(str(payload["frame_path"])))
    project_root = Path(str(payload["project_root"])); root = Path(str(payload["root"])); group = str(payload["group"])
    records: list[tuple[str, str, dict[str, Any]]] = []
    gaps: list[str] = []

    if group == "core":
        nll = _combined_nll_alternate(frame, payload.get("token_ci") or {}, project_root, root)
        training = _combined_training_alternate(payload.get("training") or [], frame, project_root, root)
        token = _combined_token_alternate(
            frame, payload.get("token_ci") or {}, project_root, root,
            styles=WITHIN_MODEL_STYLES, key="token/03_decomposition_by_model_repeated_combined",
            title="Clinical vs structural token loss with repeated-exposure extensions", family_mode=False,
        )
        family = _combined_token_alternate(
            frame, payload.get("family_ci") or {}, project_root, root,
            styles=FAMILY_STYLES, key="token/04_family_nll_by_model_repeated_combined",
            title="Clinical token-family loss with repeated-exposure extensions", family_mode=True,
        )
        for parent, label, record in (
            ("core/01_heldout_nll_learning", "combined SEEK-M/L repeated-exposure extension", nll),
            ("core/01b_training_nll_learning", "combined SEEK-M/L optimization plans", training),
            ("token/03_decomposition_by_model", "combined SEEK-M/L token-role extension", token),
            ("token/04_family_nll_by_model", "combined SEEK-M/L token-family extension", family),
        ):
            if record is not None: records.append((parent, label, record))
            else: gaps.append(f"Combined repeated-exposure alternate unavailable for {parent}.")
        for label, record in _combined_encounter_alternates(frame, payload.get("encounter_ci") or {}, project_root, root):
            records.append(("core/02_current_encounter_learning", label, record))

    elif group == "future":
        for long_horizon, parent in ((True, "future/08_long_horizon_metric_matrix"), (False, "future/09_short_horizon_metric_matrix")):
            record = _combined_future_matrix(frame, project_root, root, long_horizon=long_horizon)
            if record is not None: records.append((parent, "combined repeated-exposure endpoint matrix", record))
            else: gaps.append(f"Combined repeated-exposure endpoint matrix unavailable for {parent}.")

    elif group == "diagnostic":
        records.extend(_diagnostic_curve_records(frame, project_root, root))

    elif group == "supervised":
        records.extend(_combined_supervised_records(frame, project_root, root))

    elif group == "near_term":
        downstream = _legacy._downstream_loss_figure(project_root, root)
        rollout = _legacy._rollout_count_figure(project_root, root)
        if downstream is not None:
            records.append(("core/02b_downstream_vs_training_loss", "held-out generative NLL versus downstream performance", downstream))
        if rollout is not None:
            records.append(("future/09b_rollout_convergence", "clinical predictive performance versus rollout count", rollout))

    return {
        "group": group,
        "records": records,
        "gaps": gaps,
        "elapsed_seconds": time.perf_counter() - started,
    }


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
    jobs: int = 1,
    frame_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Render combined alternates, parallelizing independent figure families."""
    import polars as pl

    catalog = repeated_exposure_catalog(frame, project_root)
    if not any(max(catalog.get(model, {1})) > 1 for model in ("SEEK-M", "SEEK-L")):
        return figures, ["No completed SEEK-M/SEEK-L repeated-exposure evaluations were found."]

    if frame_path is None:
        frame_path = Path(root) / "uncertainty" / "integrated_alternates" / "combined_reporting_frame.parquet"
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(frame_path, compression="zstd", statistics=True)

    groups = ("core", "future", "diagnostic", "supervised", "near_term")
    base_payload = {
        "frame_path": str(frame_path),
        "project_root": str(Path(project_root).resolve()),
        "root": str(Path(root).resolve()),
        "matched_exposure": float(matched_exposure),
    }
    payloads = []
    for group in groups:
        payload = {**base_payload, "group": group}
        if group == "core":
            payload.update({
                "training": list(training),
                "token_ci": dict(token_ci),
                "family_ci": dict(family_ci),
                "encounter_ci": dict(encounter_ci),
            })
        payloads.append(payload)

    workers = max(1, min(int(jobs), len(payloads)))
    print(f"[scaling-alternates] rendering {len(payloads)} independent groups with {workers} process(es)", flush=True)
    results: dict[str, dict[str, Any]] = {}
    if workers == 1:
        for payload in payloads:
            result = _render_group(payload); results[str(result["group"])] = result
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            futures = {executor.submit(_render_group, payload): str(payload["group"]) for payload in payloads}
            for future in as_completed(futures):
                result = future.result(); results[str(result["group"])] = result

    gaps: list[str] = []
    for group in groups:
        result = results[group]
        print(f"[scaling-alternates] {group:<10s} {float(result['elapsed_seconds']):6.1f}s", flush=True)
        gaps.extend(str(value) for value in result.get("gaps") or [])
        for parent, label, record in result.get("records") or []:
            if not _append_alternate(figures, key=str(parent), label=str(label), record=record):
                gaps.append(f"Could not attach combined alternate '{label}' to {parent}; primary figure missing.")
    return figures, gaps
