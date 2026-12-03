"""v11 task-level ROC/calibration presentation.

Reuses retained v1.1 case probabilities; changes layout only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import seek.reporting.scaling_task_curves_v8 as _v8
from seek.reporting.scaling_plots_revision import LONG_OUTCOMES, SHORT_OUTCOMES
from seek.reporting.scaling_style import DEFAULT_LINEWIDTH, DEFAULT_MARKERSIZE, MODEL_COLORS, MODEL_MARKERS, MODEL_ORDER, save_figure, style_axes

SHORT_HORIZONS = (30, 60, 90)
LONG_HORIZONS = (730, 1825, 3650)


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note}


def _curve_matrix(
    frame: Any,
    root: Path,
    *,
    matched_exposure: float,
    long_horizon: bool,
    kind: str,
    cases_by_model: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if cases_by_model is None:
        cases_by_model = _v8._load_cases(frame, matched_exposure)
    if not cases_by_model:
        return None
    outcomes = LONG_OUTCOMES if long_horizon else SHORT_OUTCOMES
    horizons = LONG_HORIZONS if long_horizon else SHORT_HORIZONS
    nrows, ncols = len(outcomes), len(horizons)
    # Square axes + zero inter-panel gutters. Overall height differs only because
    # short horizon has one additional task row.
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(8.25, 2.55 * nrows + 1.15),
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
            ax.plot([0, 1], [0, 1], linestyle="--", color="0.70", linewidth=.70, zorder=0)
            for model in MODEL_ORDER:
                cases = cases_by_model.get(model)
                if cases is None: continue
                q = _v8._endpoint_rows(cases, panel=panel, outcome=outcome, horizon=horizon)
                if q.height == 0: continue
                probabilities = q.get_column("probability").to_list(); labels = q.get_column("label").to_list()
                if kind == "roc":
                    curve = _v8._roc(probabilities, labels)
                    if curve is None: continue
                    x, y = curve
                    ax.plot(x, y, color=MODEL_COLORS[model], linewidth=DEFAULT_LINEWIDTH, label=model, alpha=.88)
                else:
                    curve = _v8._calibration(probabilities, labels, bins=10)
                    if curve is None: continue
                    x, y, _counts = curve
                    ax.plot(x, y, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], linewidth=DEFAULT_LINEWIDTH, markersize=DEFAULT_MARKERSIZE - .6, label=model, alpha=.88)
                any_curve = True
            ax.set_xlim(-.025, 1.025); ax.set_ylim(-.025, 1.025)
            ax.set_aspect("equal", adjustable="box")
            if row_index == 0:
                ax.set_title(f"{horizon // 365} y" if long_horizon else f"{horizon} d", fontsize=9.2, pad=5)
            if col_index == 0:
                ax.set_ylabel(row_label + ("\nTPR" if kind == "roc" else "\nObserved frequency"), fontsize=7.8)
            else:
                ax.tick_params(axis="y", labelleft=False)
            if row_index == nrows - 1:
                ax.set_xlabel("False-positive rate" if kind == "roc" else "Mean predicted probability", fontsize=7.6)
            else:
                ax.tick_params(axis="x", labelbottom=False)
            style_axes(ax)
            if row_index == 0:
                ax.spines["top"].set_visible(True); ax.spines["top"].set_linewidth(.7)
            if col_index == ncols - 1:
                ax.spines["right"].set_visible(True); ax.spines["right"].set_linewidth(.7)
    if not any_curve:
        plt.close(fig); return None
    handles = [plt.Line2D([0], [0], color=MODEL_COLORS[m], marker=None if kind == "roc" else MODEL_MARKERS[m], lw=DEFAULT_LINEWIDTH, label=m) for m in MODEL_ORDER if m in cases_by_model]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    scope = "Long-horizon" if long_horizon else "Short-horizon"; diagnostic = "ROC curves" if kind == "roc" else "calibration curves"
    fig.suptitle(f"{scope} task-level {diagnostic} at matched training exposure", y=.995)
    fig.subplots_adjust(left=.13, right=.995, bottom=.075, top=.955, wspace=0, hspace=0)
    if kind == "roc":
        key = "diagnostic/30_long_roc_curves" if long_horizon else "diagnostic/29_short_roc_curves"
        note = "Curves are reconstructed from retained end-to-end per-case probabilities and labels at matched training exposure. Every subplot is square with common limits slightly beyond [0,1] so curves at the boundaries remain visible; panel gutters are removed and the diagonal is chance performance. Scalar AUROC bootstrap intervals remain in the metric matrices rather than adding dense bands to every ROC panel."
    else:
        key = "diagnostic/32_long_calibration_curves" if long_horizon else "diagnostic/31_short_calibration_curves"
        note = "Reliability curves use ten fixed-width probability bins from retained end-to-end per-case probabilities. Every subplot is square with common limits slightly beyond [0,1], zero inter-panel gutters, and the diagonal denotes perfect calibration. Scalar ECE/Brier bootstrap intervals remain in the metric matrices rather than assigning an independent interval to every reliability-bin point."
    return _record(root, key, f"{scope} task-level {diagnostic}", note, fig)


def task_curve_figures(frame: Any, root: Path, matched_exposure: float) -> list[dict[str, Any]]:
    # The retained per-case probability artifacts are comparatively large. Load
    # them once and reuse the exact same in-memory tables across all four
    # ROC/calibration matrices rather than paying four serial parquet scans.
    cases_by_model = _v8._load_cases(frame, float(matched_exposure))
    if not cases_by_model:
        return []
    output: list[dict[str, Any]] = []
    for long_horizon, kind in ((False, "roc"), (True, "roc"), (False, "calibration"), (True, "calibration")):
        result = _curve_matrix(
            frame,
            root,
            matched_exposure=float(matched_exposure),
            long_horizon=long_horizon,
            kind=kind,
            cases_by_model=cases_by_model,
        )
        if result is not None: output.append(result)
    return output
