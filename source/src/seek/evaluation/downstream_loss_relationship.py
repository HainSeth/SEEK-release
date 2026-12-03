"""Descriptive downstream-performance relationships with held-out token NLL."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def saturating_curve(nll: np.ndarray, floor: float, amplitude: float, rate: float, nll_max: float) -> np.ndarray:
    """Monotonic higher-is-better saturation as held-out NLL decreases."""
    x = np.asarray(nll, dtype=np.float64)
    return floor + amplitude * (1.0 - np.exp(-rate * np.maximum(0.0, float(nll_max) - x)))


def fit_relationship(nll: Sequence[float], performance: Sequence[float]) -> dict[str, float | None]:
    from scipy.optimize import curve_fit
    from scipy.stats import spearmanr

    x = np.asarray(nll, dtype=np.float64)
    y = np.asarray(performance, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3:
        return {
            "n": int(x.size),
            "spearman_rho": None,
            "spearman_p": None,
            "linear_intercept": None,
            "linear_slope": None,
            "linear_r2": None,
            "saturation_floor": None,
            "saturation_amplitude": None,
            "saturation_rate": None,
            "saturation_r2": None,
        }
    rho, pvalue = spearmanr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    linear_pred = intercept + slope * x
    total = float(np.sum((y - np.mean(y)) ** 2))
    linear_r2 = None if total <= 0 else float(1.0 - np.sum((y - linear_pred) ** 2) / total)

    nll_max = float(np.max(x))
    spread = max(float(np.max(y) - np.min(y)), 1e-6)
    saturation: tuple[float, float, float] | None = None
    saturation_r2: float | None = None
    try:
        params, _cov = curve_fit(
            lambda values, floor, amplitude, rate: saturating_curve(values, floor, amplitude, rate, nll_max),
            x,
            y,
            p0=(float(np.min(y)), spread, 3.0 / max(float(np.ptp(x)), 1e-3)),
            bounds=([-np.inf, 0.0, 0.0], [np.inf, np.inf, np.inf]),
            maxfev=20000,
        )
        saturation = (float(params[0]), float(params[1]), float(params[2]))
        pred = saturating_curve(x, *saturation, nll_max)
        saturation_r2 = None if total <= 0 else float(1.0 - np.sum((y - pred) ** 2) / total)
    except (RuntimeError, ValueError, FloatingPointError):
        saturation = None

    return {
        "n": int(x.size),
        "spearman_rho": float(rho),
        "spearman_p": float(pvalue),
        "linear_intercept": float(intercept),
        "linear_slope": float(slope),
        "linear_r2": linear_r2,
        "saturation_floor": None if saturation is None else saturation[0],
        "saturation_amplitude": None if saturation is None else saturation[1],
        "saturation_rate": None if saturation is None else saturation[2],
        "saturation_r2": saturation_r2,
    }


def relationship_rows(frame: Any) -> list[dict[str, Any]]:
    """Join the existing compact downstream summaries to exact held-out NLL rows."""
    import polars as pl
    from seek.reporting.scaling_plots_v8 import _downstream_rows

    token = frame.filter(
        (pl.col("evaluation_type") == "token_loss")
        & (pl.col("metric") == "overall_nll")
    )
    nll_by_checkpoint = {
        (str(row["run_name"]), int(row["artifact_step"])): float(row["estimate"])
        for row in token.select("run_name", "artifact_step", "estimate").drop_nulls().to_dicts()
    }
    output: list[dict[str, Any]] = []
    for analysis_name, _ylabel, rows in _downstream_rows(frame):
        for row in rows:
            key = (str(row["run_name"]), int(row["artifact_step"]))
            nll = nll_by_checkpoint.get(key)
            estimate = row.get("estimate")
            if nll is None or estimate is None:
                continue
            output.append(
                {
                    "analysis_name": str(analysis_name),
                    "model_label": str(row["model_label"]),
                    "run_name": str(row["run_name"]),
                    "artifact_step": int(row["artifact_step"]),
                    "exposure_fraction": float(row["exposure_fraction"]),
                    "heldout_nll": float(nll),
                    "performance": float(estimate),
                }
            )
    return output
