#!/usr/bin/env python3
"""Quantify descriptive downstream-performance relationships with held-out NLL."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seek.evaluation.downstream_loss_relationship import (
    fit_relationship,
    relationship_rows,
    saturating_curve,
)

DEFAULT_RESULTS = ROOT / "reports/experiments/seek-scaling-v1/results.parquet"
DEFAULT_OUTPUT = ROOT / "reports/experiments/seek-near-term-science-v1/downstream_vs_heldout_nll"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return p


def main() -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    args = _parser().parse_args()
    frame = pl.read_parquet(args.results.resolve())
    rows = relationship_rows(frame)
    if not rows:
        raise SystemExit("No aligned held-out NLL/downstream checkpoint rows found")
    points = pl.DataFrame(rows).sort(["analysis_name", "model_label", "exposure_fraction"])

    fits: list[dict[str, object]] = []
    analyses = points.get_column("analysis_name").unique(maintain_order=True).to_list()
    for name in analyses:
        current = points.filter(pl.col("analysis_name") == name)
        result = fit_relationship(
            current.get_column("heldout_nll").to_numpy(),
            current.get_column("performance").to_numpy(),
        )
        fits.append({"analysis_name": str(name), **result})
    fit_frame = pl.DataFrame(fits)

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4))
    for ax, name in zip(axes.flat, analyses, strict=False):
        current = points.filter(pl.col("analysis_name") == name)
        fit = next(row for row in fits if row["analysis_name"] == name)
        for model in sorted(current.get_column("model_label").unique().to_list()):
            q = current.filter(pl.col("model_label") == model).sort("heldout_nll")
            ax.scatter(q.get_column("heldout_nll"), q.get_column("performance"), s=24, label=str(model))
        xmin = float(current.get_column("heldout_nll").min())
        xmax = float(current.get_column("heldout_nll").max())
        xx = np.linspace(xmin, xmax, 200)
        if fit.get("linear_intercept") is not None and fit.get("linear_slope") is not None:
            yy = float(fit["linear_intercept"]) + float(fit["linear_slope"]) * xx
            ax.plot(xx, yy, linestyle="--", linewidth=1.1, label="linear descriptive fit")
        if fit.get("saturation_floor") is not None:
            yy = saturating_curve(
                xx,
                float(fit["saturation_floor"]),
                float(fit["saturation_amplitude"]),
                float(fit["saturation_rate"]),
                xmax,
            )
            ax.plot(xx, yy, linewidth=1.2, label="saturating descriptive fit")
        rho = fit.get("spearman_rho")
        ax.set_title(f"{name}\nSpearman ρ={float(rho):.2f}" if rho is not None else str(name))
        ax.set_xlabel("Held-out NLL (lower is better)")
        ax.set_ylabel("Downstream performance")
        ax.invert_xaxis()
        ax.grid(alpha=.22)
    for ax in axes.flat[len(analyses):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False)
    fig.suptitle("Downstream clinical performance versus held-out generative loss", y=.99)
    fig.subplots_adjust(bottom=.14, top=.90, wspace=.24, hspace=.30)

    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    points_path = output / "aligned_points.parquet"
    fits_path = output / "descriptive_fits.parquet"
    csv_path = output / "descriptive_fits.csv"
    png = output / "downstream_performance_vs_heldout_nll.png"
    pdf = output / "downstream_performance_vs_heldout_nll.pdf"
    points.write_parquet(points_path)
    fit_frame.write_parquet(fits_path)
    fit_frame.write_csv(csv_path)
    fig.savefig(png, dpi=240, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print("=== DOWNSTREAM PERFORMANCE VS HELD-OUT NLL ===")
    for row in fits:
        print(
            f"{str(row['analysis_name']):30s} n={int(row['n']):2d} "
            f"rho={row.get('spearman_rho')} linear_R2={row.get('linear_r2')} "
            f"saturation_R2={row.get('saturation_r2')}"
        )
    print(f"points: {points_path}")
    print(f"fits:   {fits_path}")
    print(f"figure: {png}")
    print("Fits are descriptive empirical summaries across model/checkpoint observations, not universal scaling laws.")


if __name__ == "__main__":
    main()
