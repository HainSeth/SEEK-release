"""Task-level ROC and calibration curves from retained v1.1 case probabilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_plots_revision import LONG_OUTCOMES, SHORT_OUTCOMES
from seek.reporting.scaling_style import (
    DEFAULT_LINEWIDTH,
    DEFAULT_MARKERSIZE,
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    save_figure,
    style_axes,
)

SHORT_HORIZONS = (30, 60, 90)
LONG_HORIZONS = (730, 1825, 3650)


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note}


def _matched_sources(frame: Any, matched_exposure: float) -> list[dict[str, Any]]:
    import polars as pl

    q = frame.filter(
        (pl.col("evaluation_type") == "shared_future_forecast")
        & (pl.col("probability_mode") == "end_to_end")
    )
    if q.height == 0:
        return []
    candidates = (
        q.select(["model_label", "run_name", "artifact_step", "exposure_fraction", "source_path"])
        .drop_nulls(["model_label", "run_name", "artifact_step", "exposure_fraction", "source_path"])
        .unique()
        .to_dicts()
    )
    selected: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        rows = [row for row in candidates if str(row["model_label"]) == model]
        if not rows:
            continue
        best = min(rows, key=lambda row: abs(float(row["exposure_fraction"]) - matched_exposure))
        if abs(float(best["exposure_fraction"]) - matched_exposure) <= .03:
            selected.append(best)
    return selected


def _load_cases(frame: Any, matched_exposure: float) -> dict[str, Any]:
    import polars as pl

    result: dict[str, Any] = {}
    for source in _matched_sources(frame, matched_exposure):
        root = Path(str(source["source_path"]))
        path = root / "case_probabilities.parquet"
        if not path.exists():
            matches = sorted(root.rglob("case_probabilities.parquet")) if root.exists() else []
            path = matches[0] if matches else path
        if not path.exists():
            continue
        try:
            cases = pl.read_parquet(path)
        except Exception:
            continue
        required = {"panel", "outcome_name", "horizon_days", "probability_mode", "label", "probability"}
        if not required.issubset(cases.columns):
            continue
        result[str(source["model_label"])] = cases.filter(
            (pl.col("probability_mode") == "end_to_end") & pl.col("probability").is_not_null()
        )
    return result


def _roc(probability: Sequence[float], label: Sequence[int]) -> tuple[np.ndarray, np.ndarray] | None:
    p = np.asarray(probability, dtype=float)
    y = np.asarray(label, dtype=int)
    valid = np.isfinite(p)
    p, y = p[valid], y[valid]
    positives = int(np.sum(y == 1)); negatives = int(np.sum(y == 0))
    if p.size == 0 or positives == 0 or negatives == 0:
        return None
    order = np.argsort(-p, kind="mergesort")
    p, y = p[order], y[order]
    tp = np.cumsum(y == 1); fp = np.cumsum(y == 0)
    distinct = np.r_[np.where(np.diff(p) != 0)[0], p.size - 1]
    tpr = np.r_[0.0, tp[distinct] / positives, 1.0]
    fpr = np.r_[0.0, fp[distinct] / negatives, 1.0]
    return fpr.astype(float), tpr.astype(float)


def _calibration(probability: Sequence[float], label: Sequence[int], bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    p = np.asarray(probability, dtype=float)
    y = np.asarray(label, dtype=float)
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if p.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    assignment = np.minimum(np.searchsorted(edges, p, side="right") - 1, int(bins) - 1)
    assignment = np.maximum(assignment, 0)
    mean_p: list[float] = []; observed: list[float] = []; counts: list[int] = []
    for index in range(int(bins)):
        mask = assignment == index
        if not np.any(mask):
            continue
        mean_p.append(float(np.mean(p[mask]))); observed.append(float(np.mean(y[mask]))); counts.append(int(mask.sum()))
    return np.asarray(mean_p), np.asarray(observed), np.asarray(counts)


def _endpoint_rows(cases: Any, *, panel: str, outcome: str, horizon: int) -> Any:
    import polars as pl

    return cases.filter(
        (pl.col("panel") == panel)
        & (pl.col("outcome_name") == outcome)
        & (pl.col("horizon_days") == int(horizon))
    )


def _curve_matrix(
    frame: Any,
    root: Path,
    *,
    matched_exposure: float,
    long_horizon: bool,
    kind: str,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    cases_by_model = _load_cases(frame, matched_exposure)
    if not cases_by_model:
        return None
    outcomes = LONG_OUTCOMES if long_horizon else SHORT_OUTCOMES
    horizons = LONG_HORIZONS if long_horizon else SHORT_HORIZONS
    nrows = len(outcomes); ncols = len(horizons)
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 2.25 * nrows + 1.45), squeeze=False, sharex=True, sharey=True)
    any_curve = False
    for row_index, definition in enumerate(outcomes):
        if long_horizon:
            outcome, row_label = definition; panel = "long_term_shared"
        else:
            panel, outcome, row_label = definition
        for col_index, horizon in enumerate(horizons):
            ax = axes[row_index, col_index]
            if kind == "roc":
                ax.plot([0, 1], [0, 1], linestyle="--", color="0.55", linewidth=.8, zorder=0)
            else:
                ax.plot([0, 1], [0, 1], linestyle="--", color="0.45", linewidth=.8, zorder=0)
            for model in MODEL_ORDER:
                cases = cases_by_model.get(model)
                if cases is None:
                    continue
                q = _endpoint_rows(cases, panel=panel, outcome=outcome, horizon=horizon)
                if q.height == 0:
                    continue
                probabilities = q.get_column("probability").to_list()
                labels = q.get_column("label").to_list()
                if kind == "roc":
                    curve = _roc(probabilities, labels)
                    if curve is None:
                        continue
                    x, y = curve
                    ax.plot(x, y, color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, label=model, alpha=.86)
                else:
                    curve = _calibration(probabilities, labels, bins=10)
                    if curve is None:
                        continue
                    x, y, counts = curve
                    ax.plot(
                        x, y, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                        linewidth=DEFAULT_LINEWIDTH, markersize=DEFAULT_MARKERSIZE - .3,
                        label=model, alpha=.86,
                    )
                any_curve = True
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            if row_index == 0:
                ax.set_title(f"{horizon // 365} y" if long_horizon else f"{horizon} d")
            if col_index == 0:
                ax.set_ylabel(row_label + ("\nTPR" if kind == "roc" else "\nObserved frequency"), fontsize=8.3)
            if row_index == nrows - 1:
                ax.set_xlabel("False-positive rate" if kind == "roc" else "Mean predicted probability")
            style_axes(ax)
    if not any_curve:
        plt.close(fig)
        return None
    handles = [plt.Line2D([0], [0], color=MODEL_COLORS[model], marker=None if kind == "roc" else MODEL_MARKERS[model], lw=DEFAULT_LINEWIDTH, label=model) for model in MODEL_ORDER if model in cases_by_model]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    scope = "Long-horizon" if long_horizon else "Short-horizon"
    diagnostic = "ROC curves" if kind == "roc" else "calibration curves"
    fig.suptitle(f"{scope} task-level {diagnostic} at matched training exposure", y=.995)
    fig.tight_layout(rect=[0, .045, 1, .97], w_pad=.5, h_pad=.5)
    if kind == "roc":
        key = "diagnostic/30_long_roc_curves" if long_horizon else "diagnostic/29_short_roc_curves"
        note = "Curves are reconstructed directly from the retained end-to-end per-case probabilities and binary labels used by the locked v1.1 scorer at the model checkpoint nearest 25% training exposure. Each panel is one frozen task/horizon endpoint; the diagonal is chance performance. Scalar AUROC 95% case-bootstrap intervals are reported in the matched-exposure metric matrices rather than adding visually dense bootstrap bands to every ROC curve."
    else:
        key = "diagnostic/32_long_calibration_curves" if long_horizon else "diagnostic/31_short_calibration_curves"
        note = "Curves are reconstructed from the retained end-to-end per-case probabilities and labels used by the locked v1.1 scorer at the model checkpoint nearest 25% training exposure. Probabilities are grouped into ten fixed-width bins; each plotted point is mean predicted probability versus observed event frequency among nonempty bins and the diagonal denotes perfect calibration. Scalar ECE/Brier 95% case-bootstrap intervals are reported in the matched-exposure metric matrices rather than assigning an independent CI to each reliability-bin point."
    return _record(root, key, f"{scope} task-level {diagnostic}", note, fig)


def task_curve_figures(frame: Any, root: Path, matched_exposure: float) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for long_horizon, kind in ((False, "roc"), (True, "roc"), (False, "calibration"), (True, "calibration")):
        result = _curve_matrix(
            frame, root, matched_exposure=matched_exposure,
            long_horizon=long_horizon, kind=kind,
        )
        if result is not None:
            output.append(result)
    return output
