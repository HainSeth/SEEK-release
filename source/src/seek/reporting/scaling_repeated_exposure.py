"""Manuscript reporting for the SEEK-M repeated-exposure diagnostic."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_style import (
    MODEL_COLORS,
    DEFAULT_LINEWIDTH,
    plot_with_ci,
    save_figure,
    style_axes,
)

EXPERIMENT_ROOT_NAME = "seek-m-repeated-exposure-v1"

CAPTION_METADATA: dict[str, dict[str, Any]] = {
    "diagnostic/39_repeated_exposure_loss": {
        "figure_number": 40,
        "section": "Repeated-exposure diagnostic",
        "subfigures": "Panels show (A) overall held-out token NLL and (B) clinical-content held-out token NLL for SEEK-M trained for 1×, 2×, and 4× exposure to the same frozen training stream; any subsequently added exposure is included automatically.",
        "shows": "Whether additional optimization on the same unique training corpus continues to reduce frozen held-out sequence-modeling loss after the original approximately one-pass budget.",
        "generation": "All points use the same frozen packed-window held-out sample. Error bars are 95% paired packed-window bootstrap intervals. Repeated-exposure runs are independently planned to their full learning-rate-schedule horizon, so this is a training-budget/data-reuse diagnostic rather than a unique-data scaling experiment.",
    },
    "diagnostic/40_repeated_exposure_family_delta": {
        "figure_number": 41,
        "section": "Repeated-exposure diagnostic",
        "subfigures": "A horizontal bar chart shows token-family NLL change from 1× to the largest completed repeated-exposure SEEK-M run; labels include each family's held-out target-token fraction.",
        "shows": "Which clinical, contextual, demographic, temporal, and structural token families account for continued held-out improvement with repeated exposure.",
        "generation": "Family-level point estimates are read directly from the frozen token-loss family_metrics.parquet artifacts. Negative values indicate lower held-out NLL. No family-level confidence interval is fabricated where the repeated-exposure summary did not persist one.",
    },
    "diagnostic/43_repeated_exposure_clinical": {
        "figure_number": 44,
        "section": "Repeated-exposure diagnostic",
        "subfigures": "Four panels show current-encounter end-to-end F1, next-encounter Brier skill, short-horizon mean AUROC, and long-horizon mean AUROC for the exact terminal SEEK-M 1×, 2×, and 4× FULL evaluations.",
        "shows": "Whether the held-out generative improvements obtained by additional optimization on the same unique training corpus translate into improved downstream clinical forecasting within one fixed model architecture.",
        "generation": "Exposure-to-run/checkpoint identity comes from the paired SEEK-M repeated-exposure loss experiment. Clinical values are read from the frozen FULL evaluation artifacts collected into the scaling result cube. Short- and long-horizon AUROC values are descriptive means over the same prespecified endpoint sets used elsewhere in the manuscript; no pseudo-confidence interval is assigned to these across-task means.",
    },
}


def _experiment_root(project_root: Path) -> Path:
    return Path(project_root).resolve() / "reports/experiments" / EXPERIMENT_ROOT_NAME


def _summary_frame(project_root: Path) -> Any | None:
    import polars as pl

    path = _experiment_root(project_root) / "summary.parquet"
    if not path.exists():
        return None
    frame = pl.read_parquet(path).sort("exposure_passes")
    required = {
        "exposure_passes",
        "overall_nll",
        "overall_ci_lower",
        "overall_ci_upper",
        "overall_delta_vs_1x",
        "overall_delta_ci_lower",
        "overall_delta_ci_upper",
        "clinical_nll",
        "clinical_ci_lower",
        "clinical_ci_upper",
        "clinical_delta_vs_1x",
        "clinical_delta_ci_lower",
        "clinical_delta_ci_upper",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Repeated-exposure summary is missing columns: {missing}")
    return frame


def _clinical_performance_frame(project_root: Path) -> Any | None:
    import polars as pl

    path = _experiment_root(project_root) / "clinical_performance/summary.parquet"
    if not path.exists():
        return None
    frame = pl.read_parquet(path).sort(["analysis_name", "exposure_passes"])
    required = {
        "exposure_passes",
        "run_name",
        "artifact_step",
        "analysis_name",
        "performance",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Repeated-exposure clinical summary is missing columns: {missing}")
    return frame


def _composites(project_root: Path, exposures: Sequence[int]) -> dict[int, dict[str, float]]:
    root = _experiment_root(project_root)
    output: dict[int, dict[str, float]] = {}
    for exposure in exposures:
        path = root / f"{int(exposure)}x/token_loss/summary.json"
        if not path.exists():
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        composites = value.get("composites") or {}
        row: dict[str, float] = {}
        for name in ("structural_scaffolding", "clinical_content", "non_structural"):
            payload = composites.get(name) or {}
            if payload.get("mean_nll") is not None:
                row[name] = float(payload["mean_nll"])
        output[int(exposure)] = row
    return output


def _family_frame(project_root: Path, exposure: int) -> Any | None:
    import polars as pl

    path = _experiment_root(project_root) / f"{int(exposure)}x/token_loss/family_metrics.parquet"
    if not path.exists():
        return None
    return pl.read_parquet(path).select("family", "target_fraction", "mean_nll")


def _record(root: Path, key: str, title: str, note: str, fig: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": note}


def _loss_figure(frame: Any, root: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    rows = frame.to_dicts()
    x = [int(row["exposure_passes"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.25), sharex=True)
    for ax, prefix, title in (
        (axes[0], "overall", "Overall held-out NLL"),
        (axes[1], "clinical", "Clinical-content held-out NLL"),
    ):
        plot_with_ci(
            ax,
            x=x,
            y=[float(row[f"{prefix}_nll"]) for row in rows],
            lower=[float(row[f"{prefix}_ci_lower"]) for row in rows],
            upper=[float(row[f"{prefix}_ci_upper"]) for row in rows],
            color=MODEL_COLORS["SEEK-M"],
            marker="o",
            linestyle="-",
            linewidth=DEFAULT_LINEWIDTH,
            capsize=2.5,
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [f"{value}×" for value in x])
        ax.set_xlabel("Training-stream exposure")
        ax.set_ylabel("Negative log-likelihood")
        ax.set_title(title)
        style_axes(ax)
    fig.tight_layout()
    return _record(
        root,
        "diagnostic/39_repeated_exposure_loss",
        "SEEK-M held-out loss with repeated training-stream exposure",
        "Same frozen packed-window held-out sample at every exposure; 95% paired packed-window bootstrap intervals. Lower NLL is better. Repeated exposure changes the planned optimization horizon but not the unique training corpus.",
        fig,
    )


def _clinical_performance_figure(project_root: Path, root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    frame = _clinical_performance_frame(project_root)
    if frame is None or frame.height == 0:
        return None
    preferred = (
        "Current-encounter F1",
        "Next-encounter Brier skill",
        "Short-horizon AUROC",
        "Long-horizon AUROC",
    )
    available = set(str(value) for value in frame.get_column("analysis_name").unique().to_list())
    analyses = [name for name in preferred if name in available]
    if not analyses:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.0), sharex=True)
    color = MODEL_COLORS["SEEK-M"]
    for ax, analysis in zip(axes.flat, analyses, strict=False):
        q = frame.filter(frame["analysis_name"] == analysis).sort("exposure_passes")
        x = [int(value) for value in q.get_column("exposure_passes").to_list()]
        y = [float(value) for value in q.get_column("performance").to_list()]
        ax.plot(x, y, marker="o", linewidth=DEFAULT_LINEWIDTH, color=color)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [f"{value}×" for value in x])
        ax.set_title(analysis)
        ax.set_ylabel("Performance")
        style_axes(ax)
    for ax in axes.flat[len(analyses):]:
        ax.axis("off")
    for ax in axes[1, :]:
        if ax.get_visible():
            ax.set_xlabel("Training-stream exposure")
    fig.suptitle("SEEK-M clinical performance with repeated training-stream exposure", y=.99)
    fig.tight_layout(rect=[0, 0, 1, .97])
    return _record(
        root,
        "diagnostic/43_repeated_exposure_clinical",
        "SEEK-M downstream clinical performance with repeated exposure",
        "Exact terminal FULL-evaluation point summaries at 1×, 2×, and 4× exposure to the same unique training corpus. Short- and long-horizon AUROC are descriptive means over frozen endpoint sets; no pseudo-confidence interval is assigned to an across-task mean.",
        fig,
    )


def _family_delta_figure(project_root: Path, frame: Any, root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    exposures = [int(value) for value in frame.get_column("exposure_passes").to_list()]
    if len(exposures) < 2:
        return None
    baseline = min(exposures)
    terminal = max(exposures)
    one = _family_frame(project_root, baseline)
    last = _family_frame(project_root, terminal)
    if one is None or last is None:
        return None
    joined = (
        one.rename({"mean_nll": "baseline_nll", "target_fraction": "baseline_fraction"})
        .join(
            last.rename({"mean_nll": "terminal_nll", "target_fraction": "terminal_fraction"}),
            on="family",
            how="inner",
        )
        .with_columns((pl.col("terminal_nll") - pl.col("baseline_nll")).alias("delta_nll"))
        .sort("delta_nll")
    )
    if joined.height == 0:
        return None
    labels = [
        f"{str(row['family']).replace('_', ' ')} ({100.0 * float(row['baseline_fraction']):.1f}%)"
        for row in joined.to_dicts()
    ]
    values = joined.get_column("delta_nll").to_numpy().astype(float, copy=False)
    y = np.arange(len(values), dtype=float)
    fig_height = max(5.2, 0.34 * len(values) + 1.8)
    fig, ax = plt.subplots(figsize=(8.4, fig_height))
    ax.barh(y, values, color=MODEL_COLORS["SEEK-M"], alpha=0.82)
    ax.axvline(0.0, color="0.25", linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(f"Change in held-out NLL ({terminal}× − {baseline}×); lower is better")
    ax.set_title(f"Token-family response to repeated exposure: SEEK-M {baseline}× to {terminal}×")
    style_axes(ax)
    fig.tight_layout()
    return _record(
        root,
        "diagnostic/40_repeated_exposure_family_delta",
        "Token-family held-out loss changes with repeated SEEK-M exposure",
        f"Point-estimate change from {baseline}× to {terminal}× on the frozen held-out token-loss sample. Parenthetical labels show each family's target-token fraction. Negative values indicate improvement.",
        fig,
    )


def repeated_exposure_figures(
    *, project_root: Path, root: Path
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    frame = _summary_frame(project_root)
    if frame is None:
        reason = "SEEK-M repeated-exposure summary.parquet is unavailable."
        return [], [reason], {"manuscript_ready": False, "reason": reason}
    figures = [_loss_figure(frame, root)]
    family = _family_delta_figure(project_root, frame, root)
    if family is not None:
        figures.append(family)
    clinical = _clinical_performance_figure(project_root, root)
    if clinical is not None:
        figures.append(clinical)
    exposures = [int(value) for value in frame.get_column("exposure_passes").to_list()]
    metadata = {
        "manuscript_ready": True,
        "experiment": EXPERIMENT_ROOT_NAME,
        "exposures": exposures,
        "largest_exposure": max(exposures),
        "clinical_full_evaluation_available": clinical is not None,
        "interpretation": "training-budget/data-reuse diagnostic on a fixed unique corpus; not unique-data scaling",
    }
    return figures, [], metadata


def _text_table_record(
    *,
    root: Path,
    key: str,
    title: str,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    table_number: int,
    caption: str,
) -> dict[str, Any]:
    base = Path(root) / key
    base.parent.mkdir(parents=True, exist_ok=True)
    csv_path = base.with_suffix(".csv")
    md_path = base.with_suffix(".md")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "table_number": int(table_number),
        "key": key,
        "title": title,
        "caption": caption,
        "columns": list(columns),
        "rows": [dict(row) for row in rows],
        "csv": str(csv_path.relative_to(root)),
        "md": str(md_path.relative_to(root)),
        "render_mode": "text",
    }


def _ci(value: float, lower: float, upper: float, digits: int = 4) -> str:
    return f"{value:.{digits}f} [{lower:.{digits}f}, {upper:.{digits}f}]"


def repeated_exposure_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    frame = _summary_frame(project_root)
    if frame is None:
        return None
    exposures = [int(value) for value in frame.get_column("exposure_passes").to_list()]
    composites = _composites(project_root, exposures)
    rows: list[dict[str, str]] = []
    for row in frame.to_dicts():
        exposure = int(row["exposure_passes"])
        comp = composites.get(exposure, {})
        rows.append(
            {
                "Exposure": f"{exposure}×",
                "Overall NLL (95% CI)": _ci(float(row["overall_nll"]), float(row["overall_ci_lower"]), float(row["overall_ci_upper"])),
                "Overall Δ vs 1× (95% CI)": _ci(float(row["overall_delta_vs_1x"]), float(row["overall_delta_ci_lower"]), float(row["overall_delta_ci_upper"])),
                "Clinical-content NLL (95% CI)": _ci(float(row["clinical_nll"]), float(row["clinical_ci_lower"]), float(row["clinical_ci_upper"])),
                "Clinical Δ vs 1× (95% CI)": _ci(float(row["clinical_delta_vs_1x"]), float(row["clinical_delta_ci_lower"]), float(row["clinical_delta_ci_upper"])),
                "Structural NLL": "—" if "structural_scaffolding" not in comp else f"{comp['structural_scaffolding']:.4f}",
                "Non-structural NLL": "—" if "non_structural" not in comp else f"{comp['non_structural']:.4f}",
            }
        )
    columns = (
        "Exposure",
        "Overall NLL (95% CI)",
        "Overall Δ vs 1× (95% CI)",
        "Clinical-content NLL (95% CI)",
        "Clinical Δ vs 1× (95% CI)",
        "Structural NLL",
        "Non-structural NLL",
    )
    return _text_table_record(
        root=root,
        key="tables/table5_repeated_exposure",
        title="SEEK-M repeated-exposure held-out loss",
        columns=columns,
        rows=rows,
        table_number=5,
        caption=(
            "SEEK-M was trained with learning-rate schedules planned to progressively larger exposure horizons while reusing the same unique frozen training stream. Overall and clinical-content estimates use the identical frozen packed-window held-out sample; intervals and deltas are from the prespecified paired packed-window bootstrap. Structural and non-structural values are retained composite point estimates. This experiment diagnoses optimization benefit under data reuse and is not a unique-data scaling or compute-optimal study."
        ),
    )
