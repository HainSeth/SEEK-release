"""Compute comparison for task-specific risk models and SEEK future-risk inference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from seek.evaluation.supervised_risk_streamed_fit import completed_model_job
from seek.evaluation.task_specific_risk_contract import EXPERIMENT_ROOT_NAME
from seek.reporting.scaling_style import MODEL_COLORS, MODEL_MARKERS, MODEL_ORDER, save_figure, style_axes

FUTURE_STAGES = {"FUTURE_GENERATION_COMPLETE", "SCORING_COMPLETE"}


def _record(root: Path, key: str, title: str, note: str, fig: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": note}


def _dedicated_rows(project_root: Path) -> list[dict[str, Any]]:
    root = Path(project_root).resolve() / "reports/experiments" / EXPERIMENT_ROOT_NAME / "fit_jobs"
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/*/*/manifest.json")):
        manifest = completed_model_job(path.parent)
        if manifest is None:
            continue
        telemetry = manifest.get("runtime_telemetry") or {}
        energy = telemetry.get("energy") or {}
        gpu = energy.get("gpu") or {}
        cpu = energy.get("cpu") or {}
        rows.append(
            {
                "panel": str(manifest.get("panel") or ""),
                "outcome_name": str(manifest.get("outcome_name") or ""),
                "horizon_days": int(manifest.get("horizon_days") or 0),
                "model_name": str(manifest.get("model_name") or ""),
                "device": str(manifest.get("execution_device") or "unknown"),
                "wall_seconds": float(manifest.get("elapsed_seconds") or 0.0),
                "peak_rss_mb": float(manifest.get("peak_rss_mb") or 0.0),
                "gpu_energy_kwh": gpu.get("energy_kwh"),
                "cpu_energy_kwh": cpu.get("energy_kwh"),
                "measured_energy_kwh": energy.get("measured_energy_kwh"),
                "telemetry_recorded": bool(telemetry),
            }
        )
    return rows


def _seek_future_rows(frame: Any) -> list[dict[str, Any]]:
    """Recover terminal FULL future-generation+scoring telemetry for each SEEK model."""
    import polars as pl

    telemetry = frame.filter(
        (pl.col("evaluation_type") == "evaluation_telemetry")
        & (pl.col("evaluation_tier").cast(pl.String).str.to_lowercase() == "full")
        & pl.col("group_value").is_in(sorted(FUTURE_STAGES))
        & pl.col("metric").is_in(["wall_seconds", "gpu_energy_kwh"])
    )
    if telemetry.height == 0:
        return []

    by: dict[tuple[str, str, int, float], dict[str, Any]] = {}
    for row in telemetry.to_dicts():
        key = (
            str(row["model_label"]),
            str(row["run_name"]),
            int(row["artifact_step"]),
            float(row.get("exposure_fraction") or 0.0),
        )
        record = by.setdefault(
            key,
            {
                "model_label": key[0],
                "run_name": key[1],
                "artifact_step": key[2],
                "exposure_fraction": key[3],
                "wall_seconds": 0.0,
                "gpu_energy_kwh": 0.0,
                "stages": set(),
            },
        )
        stage = str(row.get("group_value") or "")
        metric = str(row.get("metric") or "")
        value = row.get("estimate")
        if stage in FUTURE_STAGES and value is not None and metric in {"wall_seconds", "gpu_energy_kwh"}:
            record[metric] += float(value)
            record["stages"].add(stage)

    complete = [row for row in by.values() if row["stages"] == FUTURE_STAGES]
    terminal: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        candidates = [row for row in complete if row["model_label"] == model]
        if not candidates:
            continue
        terminal.append(max(candidates, key=lambda row: (float(row["exposure_fraction"]), int(row["artifact_step"]))))
    return terminal


def _dedicated_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for model in ("logistic", "xgboost"):
        current = [row for row in rows if row["model_name"] == model]
        if not current:
            continue
        gpu_values = [float(row["gpu_energy_kwh"]) for row in current if row.get("gpu_energy_kwh") is not None]
        total_values = [float(row["measured_energy_kwh"]) for row in current if row.get("measured_energy_kwh") is not None]
        result[model] = {
            "jobs": len(current),
            "wall_seconds": float(sum(float(row["wall_seconds"]) for row in current)),
            "gpu_energy_kwh": None if len(gpu_values) != len(current) else float(sum(gpu_values)),
            "measured_energy_kwh": None if len(total_values) != len(current) else float(sum(total_values)),
            "max_peak_rss_mb": max(float(row["peak_rss_mb"]) for row in current),
        }
    return result


def _wall_figure(dedicated: Mapping[str, Mapping[str, Any]], seek: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    labels: list[str] = []
    values: list[float] = []
    for model, label in (("logistic", "Logistic\n(task-specific)"), ("xgboost", "XGBoost\n(task-specific)")):
        if model in dedicated:
            labels.append(label); values.append(float(dedicated[model]["wall_seconds"]) / 3600.0)
    for row in seek:
        labels.append(str(row["model_label"])); values.append(float(row["wall_seconds"]) / 3600.0)
    if not values:
        return None
    fig, ax = plt.subplots(figsize=(8.7, 5.2))
    x = np.arange(len(values), dtype=float)
    ax.bar(x, values)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Cumulative risk-task wall time (h)")
    ax.set_title("Dedicated risk-model fitting versus SEEK future-risk inference")
    ax.set_ylim(bottom=0)
    style_axes(ax)
    fig.tight_layout()
    return _record(
        root,
        "systems/36_task_specific_risk_wall",
        "Risk-task wall time: dedicated models versus SEEK",
        "Direct wall-clock systems measurements. Dedicated-model bars sum endpoint-specific feature-matrix assembly, model fit/validation, and held-out scoring across the benchmark endpoints. SEEK bars use the terminal FULL checkpoint and sum only future generation plus future scoring telemetry. SEEK pretraining is a shared upstream cost reported separately in the training systems figures; dedicated models incur a new fit cost for each endpoint.",
        fig,
    )


def _energy_figure(dedicated: Mapping[str, Mapping[str, Any]], seek: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    xgb = dedicated.get("xgboost")
    if xgb is None or xgb.get("gpu_energy_kwh") is None:
        return None
    labels = ["XGBoost\n(task-specific)"] + [str(row["model_label"]) for row in seek]
    values = [float(xgb["gpu_energy_kwh"])] + [float(row["gpu_energy_kwh"]) for row in seek]
    fig, ax = plt.subplots(figsize=(8.3, 5.2))
    x = np.arange(len(values), dtype=float)
    ax.bar(x, values)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Cumulative GPU energy (kWh)")
    ax.set_title("GPU energy for risk prediction workflows")
    ax.set_ylim(bottom=0)
    style_axes(ax)
    fig.tight_layout()
    return _record(
        root,
        "systems/37_task_specific_risk_energy",
        "Risk-task GPU energy: XGBoost versus SEEK",
        "Direct GPU-energy measurements only. Task-specific XGBoost sums all endpoint fit/validation/scoring jobs; SEEK uses future generation plus scoring at each terminal FULL checkpoint. CPU logistic regression is omitted from this GPU-energy panel. Missing energy is never inferred from device TDP.",
        fig,
    )


def _time_energy_figure(dedicated: Mapping[str, Mapping[str, Any]], seek: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    xgb = dedicated.get("xgboost")
    if xgb is None or xgb.get("gpu_energy_kwh") is None:
        return None
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    xgb_x = float(xgb["wall_seconds"]) / 3600.0
    xgb_y = float(xgb["gpu_energy_kwh"])
    ax.scatter([xgb_x], [xgb_y], marker="X", s=80)
    ax.annotate("XGBoost\n(task-specific)", (xgb_x, xgb_y), xytext=(6, 5), textcoords="offset points", fontsize=8)
    for row in seek:
        model = str(row["model_label"])
        xx = float(row["wall_seconds"]) / 3600.0
        yy = float(row["gpu_energy_kwh"])
        ax.scatter([xx], [yy], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], s=65)
        ax.annotate(model, (xx, yy), xytext=(6, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Cumulative risk-task wall time (h)")
    ax.set_ylabel("Cumulative GPU energy (kWh)")
    ax.set_title("Risk prediction time-energy tradeoff")
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    style_axes(ax)
    fig.tight_layout()
    return _record(
        root,
        "systems/38_task_specific_risk_time_energy",
        "Risk-task time-energy tradeoff",
        "Direct systems measurements with the same workload definitions as the adjacent wall-time and GPU-energy figures. XGBoost includes endpoint-specific training plus scoring; SEEK includes task-agnostic future rollout generation plus scoring. SEEK foundation-model pretraining is shared across tasks and is reported separately rather than charged once per endpoint.",
        fig,
    )


def task_specific_risk_compute_figures(
    frame: Any, *, project_root: Path, root: Path
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    dedicated_rows = _dedicated_rows(project_root)
    dedicated = _dedicated_summary(dedicated_rows)
    seek = _seek_future_rows(frame)
    gaps: list[str] = []
    output: list[dict[str, Any]] = []

    wall = _wall_figure(dedicated, seek, root)
    if wall is not None:
        output.append(wall)
    else:
        gaps.append("Task-specific risk compute: wall-time inputs are unavailable.")

    energy = _energy_figure(dedicated, seek, root)
    if energy is not None:
        output.append(energy)
    else:
        gaps.append("Task-specific risk compute: complete measured XGBoost GPU energy is unavailable; rerun missing jobs with telemetry.")

    tradeoff = _time_energy_figure(dedicated, seek, root)
    if tradeoff is not None:
        output.append(tradeoff)

    metadata = {
        "dedicated_model_scope": "sum of endpoint-specific feature-matrix assembly + fit/validation + held-out scoring",
        "seek_scope": "terminal FULL future generation + future scoring",
        "seek_pretraining_accounting": "shared upstream cost reported separately in training systems figures",
        "dedicated_summary": dedicated,
        "seek_terminal_future_compute": [
            {k: (sorted(v) if isinstance(v, set) else v) for k, v in row.items()}
            for row in seek
        ],
    }
    audit_root = Path(root).resolve() / "systems"
    audit_root.mkdir(parents=True, exist_ok=True)
    (audit_root / "task_specific_risk_compute.json").write_text(
        json.dumps({"metadata": metadata, "gaps": gaps}, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return output, gaps, metadata
