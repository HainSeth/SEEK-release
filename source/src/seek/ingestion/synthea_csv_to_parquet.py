from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl


def convert_csv_to_parquet(
    input_path: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> dict:
    """
    Convert one Synthea CSV file to a source-preserving Parquet file.

    Stage 1 intentionally reads all columns as strings. Semantic typing,
    terminology normalization, and event alignment occur in later stages.
    """

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Use --overwrite to replace existing files."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Read lazily and disable schema inference so source values are preserved
    # without type decisions at the ingestion stage.
    frame = pl.scan_csv(
        input_path,
        infer_schema=False,
    )

    # Stream directly to compressed Parquet.
    frame.sink_parquet(
        output_path,
        compression="zstd",
    )

    # Validate the result.
    csv_summary = (
        pl.scan_csv(
            input_path,
            infer_schema=False,
        )
        .select(pl.len().alias("row_count"))
        .collect(engine="streaming")
    )

    parquet_summary = (
        pl.scan_parquet(output_path)
        .select(pl.len().alias("row_count"))
        .collect(engine="streaming")
    )

    csv_rows = csv_summary.item()
    parquet_rows = parquet_summary.item()

    csv_columns = pl.scan_csv(
        input_path,
        infer_schema=False,
    ).collect_schema().names()

    parquet_columns = pl.scan_parquet(
        output_path
    ).collect_schema().names()

    if csv_rows != parquet_rows:
        raise ValueError(
            f"Row-count mismatch for {input_path.name}: "
            f"CSV={csv_rows:,}, Parquet={parquet_rows:,}"
        )

    if csv_columns != parquet_columns:
        raise ValueError(
            f"Column mismatch for {input_path.name}:\n"
            f"CSV: {csv_columns}\n"
            f"Parquet: {parquet_columns}"
        )

    return {
        "table": input_path.stem,
        "source_file": str(input_path),
        "output_file": str(output_path),
        "rows": csv_rows,
        "columns": len(csv_columns),
        "source_bytes": input_path.stat().st_size,
        "parquet_bytes": output_path.stat().st_size,
        "compression_ratio": (
            output_path.stat().st_size / input_path.stat().st_size
            if input_path.stat().st_size
            else None
        ),
    }


def convert_directory(
    input_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> list[dict]:
    """
    Convert every CSV file in a Synthea CSV output directory.
    """

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for input_path in csv_files:
        output_path = output_dir / f"{input_path.stem}.parquet"

        print(f"Converting {input_path.name} -> {output_path.name}")

        result = convert_csv_to_parquet(
            input_path,
            output_path,
            overwrite=overwrite,
        )

        results.append(result)

        print(
            f"  {result['rows']:,} rows, "
            f"{result['source_bytes'] / 1_000_000:.1f} MB -> "
            f"{result['parquet_bytes'] / 1_000_000:.1f} MB"
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Synthea CSV output to source-preserving Parquet."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing Synthea CSV files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where Parquet files will be written.",
    )

    parser.add_argument(
        "--report",
        type=Path,
        help="Optional path for a JSON conversion report.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing Parquet files.",
    )

    args = parser.parse_args()

    results = convert_directory(
        args.input_dir,
        args.output_dir,
        overwrite=args.overwrite,
    )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )

    total_source = sum(result["source_bytes"] for result in results)
    total_parquet = sum(result["parquet_bytes"] for result in results)

    print()
    print(f"Converted {len(results)} tables")
    print(f"CSV size:     {total_source / 1_000_000_000:.3f} GB")
    print(f"Parquet size: {total_parquet / 1_000_000_000:.3f} GB")

    if total_source:
        print(
            f"Parquet/CSV:  {total_parquet / total_source:.3f}"
        )


if __name__ == "__main__":
    main()