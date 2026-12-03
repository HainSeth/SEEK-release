#!/usr/bin/env python3
"""Summarize SEEK-M 1x/2x/4x FULL downstream performance from collected artifacts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seek.evaluation.repeated_exposure_clinical import repeated_exposure_clinical_rows

DEFAULT_RESULTS = ROOT / "reports/experiments/seek-scaling-v1/results.parquet"
DEFAULT_LOSS = ROOT / "reports/experiments/seek-m-repeated-exposure-v1/summary.parquet"
DEFAULT_OUTPUT = ROOT / "reports/experiments/seek-m-repeated-exposure-v1/clinical_performance"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--loss-summary", type=Path, default=DEFAULT_LOSS)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return p


def main() -> None:
    import polars as pl

    args = _parser().parse_args()
    results = pl.read_parquet(args.results.resolve())
    loss = pl.read_parquet(args.loss_summary.resolve())
    rows = repeated_exposure_clinical_rows(results, loss)
    frame = pl.DataFrame(rows).sort(["analysis_name", "exposure_passes"])

    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    parquet = output / "summary.parquet"
    csv = output / "summary.csv"
    frame.write_parquet(parquet)
    frame.write_csv(csv)

    print("=== SEEK-M REPEATED-EXPOSURE CLINICAL PERFORMANCE ===")
    for analysis in frame.get_column("analysis_name").unique(maintain_order=True).to_list():
        q = frame.filter(pl.col("analysis_name") == analysis).sort("exposure_passes")
        values = "  ".join(
            f"{int(row['exposure_passes'])}x={float(row['performance']):.6f}"
            for row in q.to_dicts()
        )
        print(f"{str(analysis):30s} {values}")
    print(f"summary: {parquet}")
    print("These are exact frozen FULL-evaluation point summaries; short/long AUROC values are descriptive means across their prespecified endpoint sets.")


if __name__ == "__main__":
    main()
