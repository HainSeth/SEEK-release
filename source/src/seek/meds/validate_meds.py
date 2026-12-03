#!/usr/bin/env python3
"""Validate a completed SEEK MEDS build.

The normal entry point is ``build_meds.py``. It calls this validator before a
MEDS dataset is accepted as complete. The standalone CLI is retained for
inspection, but it is not required during the normal workflow.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)
EXPECTED_SPLITS = {"train", "tuning", "held_out"}
FORBIDDEN_PREFIXES = (
    "CONDITION//",
    "CONDITION_RESOLVED//",
    "MEDICATION_START//",
    "MEDICATION_STOP//",
    "OBSERVATION//",
    "PROCEDURE_START//",
    "PROCEDURE_END//",
    "IMMUNIZATION//",
)


def _schema_name(dtype: pa.DataType) -> str:
    return str(dtype)


def _validate_core_arrow_schema(shard: Path) -> dict[str, str]:
    """Validate the physical core schema without rejecting Arrow large_string.

    MEDS-Extract 0.6.2 finalizes shards through ``meds.DataSchema.align``. With
    the current Polars/PyArrow stack, a Parquet read can expose string columns as
    ``large_string``. Both are lossless UTF-8 string representations. We verify
    that the installed MEDS schema can align a sample row group, then validate
    the aligned result strictly.
    """
    import meds

    schema = pq.read_schema(shard)
    required = {"subject_id", "time", "code"}
    missing = required - set(schema.names)
    if missing:
        raise ValueError(f"{shard} is missing core MEDS columns: {sorted(missing)}")

    subject_type = schema.field("subject_id").type
    time_type = schema.field("time").type
    code_type = schema.field("code").type

    if not pa.types.is_int64(subject_type):
        raise ValueError(f"{shard}: subject_id must be int64, found {subject_type}")
    if not pa.types.is_timestamp(time_type) or time_type.unit != "us":
        raise ValueError(f"{shard}: time must be timestamp[us], found {time_type}")
    if not (pa.types.is_string(code_type) or pa.types.is_large_string(code_type)):
        raise ValueError(f"{shard}: code must be UTF-8 string, found {code_type}")
    if "numeric_value" in schema.names:
        numeric_type = schema.field("numeric_value").type
        if not pa.types.is_float32(numeric_type):
            raise ValueError(
                f"{shard}: numeric_value must be float32 when present, found {numeric_type}"
            )

    parquet_file = pq.ParquetFile(shard)
    sample_columns = [name for name in ("subject_id", "time", "code", "numeric_value") if name in schema.names]
    if parquet_file.num_row_groups:
        sample = parquet_file.read_row_group(0, columns=sample_columns)
    else:
        sample = pq.read_table(shard, columns=sample_columns)
    aligned = meds.DataSchema.align(sample)
    meds.DataSchema.validate(aligned)

    return {
        "subject_id": _schema_name(subject_type),
        "time": _schema_name(time_type),
        "code": _schema_name(code_type),
        "numeric_value": (
            _schema_name(schema.field("numeric_value").type)
            if "numeric_value" in schema.names
            else "absent"
        ),
    }


def _read_manifest(staging_root: Path) -> dict[str, Any]:
    path = staging_root / "support" / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing preparation manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_code_metadata(path: Path) -> set[str]:
    """Validate the MEDS code metadata table and return its listed codes."""
    import meds

    table = pq.read_table(path)
    aligned = meds.CodeMetadataSchema.align(table)
    meds.CodeMetadataSchema.validate(aligned)
    return {code for code in aligned.column("code").to_pylist() if code is not None}


def _validate_complete_code_metadata(
    observed_codes: set[str],
    metadata_codes: set[str],
    *,
    expected_code_count: int,
) -> dict[str, Any]:
    """Require complete code metadata for the SEEK MEDS contract.

    MEDS itself permits partial metadata, but SEEK prepares a comprehensive
    one-row-per-code table. Missing or extra metadata therefore indicates a
    broken metadata link and must fail the end-to-end build.
    """
    missing_codes = sorted(observed_codes - metadata_codes)
    extra_codes = sorted(metadata_codes - observed_codes)
    matched_count = len(observed_codes & metadata_codes)
    coverage = matched_count / len(observed_codes) if observed_codes else 1.0

    if len(observed_codes) != expected_code_count:
        raise ValueError(
            "Prepared code metadata does not match observed vocabulary size: "
            f"prepared={expected_code_count:,}, observed={len(observed_codes):,}"
        )
    if missing_codes or extra_codes:
        raise ValueError(
            "SEEK requires complete metadata/codes.parquet coverage: "
            f"missing={len(missing_codes):,} {missing_codes[:10]}, "
            f"extra={len(extra_codes):,} {extra_codes[:10]}"
        )

    return {
        "metadata_code_count": len(metadata_codes),
        "metadata_observed_code_count": matched_count,
        "metadata_missing_code_count": 0,
        "metadata_extra_code_count": 0,
        "metadata_code_coverage": coverage,
        "metadata_missing_code_examples": [],
        "metadata_extra_code_examples": [],
    }


def validate_dataset(
    meds_root: Path,
    *,
    staging_root: Path,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate MEDS output and exact staging-to-final accounting."""
    meds_root = meds_root.resolve()
    staging_root = staging_root.resolve()
    metadata_dir = meds_root / "metadata"
    data_dir = meds_root / "data"

    required_metadata = (
        metadata_dir / "codes.parquet",
        metadata_dir / "dataset.json",
        metadata_dir / "subject_splits.parquet",
    )
    missing_metadata = [str(path) for path in required_metadata if not path.exists()]
    if missing_metadata:
        raise FileNotFoundError(f"Missing MEDS metadata files: {missing_metadata}")

    shards = sorted(data_dir.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No MEDS data shards found under {data_dir}")

    physical_schemas = {str(path.relative_to(meds_root)): _validate_core_arrow_schema(path) for path in shards}
    scan = pl.scan_parquet(shards)
    columns = set(scan.collect_schema().names())
    required_columns = {"subject_id", "time", "code"}
    missing_columns = required_columns - columns
    if missing_columns:
        raise ValueError(f"MEDS shards are missing columns: {sorted(missing_columns)}")

    summary = scan.select(
        pl.len().alias("events"),
        pl.col("subject_id").n_unique().alias("subjects"),
        pl.col("subject_id").null_count().alias("null_subject_ids"),
        pl.col("code").null_count().alias("null_codes"),
    ).collect().row(0, named=True)
    total_events = int(summary["events"])
    subject_count = int(summary["subjects"])
    if summary["null_subject_ids"] or summary["null_codes"]:
        raise ValueError(
            "Core MEDS identifiers contain nulls: "
            f"subject_id={summary['null_subject_ids']}, code={summary['null_codes']}"
        )

    manifest = _read_manifest(staging_root)
    staging_events = int(manifest["total_events"])
    staging_subjects = int(manifest["subject_count"])
    if total_events != staging_events:
        raise ValueError(
            "Staging-to-final event accounting failed: "
            f"prepared={staging_events:,}, final={total_events:,}"
        )
    if subject_count != staging_subjects:
        raise ValueError(
            "Staging-to-final subject accounting failed: "
            f"prepared={staging_subjects:,}, final={subject_count:,}"
        )

    event_counts = scan.select(
        (pl.col("code") == "MEDS_BIRTH").sum().alias("birth"),
        (pl.col("code") == "MEDS_DEATH").sum().alias("death"),
        pl.col("code").str.starts_with("SEX//").sum().alias("sex"),
        pl.col("code").str.starts_with("RACE//").sum().alias("race"),
    ).collect().row(0, named=True)

    expected_counts = manifest["event_counts"]
    for family in ("birth", "death", "sex", "race"):
        actual = int(event_counts[family])
        expected = int(expected_counts[family])
        if actual != expected:
            raise ValueError(
                f"{family} event accounting failed: prepared={expected:,}, final={actual:,}"
            )
    if int(event_counts["birth"]) != subject_count:
        raise ValueError("Every MEDS subject must have exactly one MEDS_BIRTH event")
    if int(event_counts["sex"]) != subject_count:
        raise ValueError("Every MEDS subject must retain exactly one SEX event")
    if int(event_counts["race"]) != subject_count:
        raise ValueError("Every MEDS subject must retain exactly one RACE event")

    forbidden_filter = pl.any_horizontal(
        *[pl.col("code").str.starts_with(prefix) for prefix in FORBIDDEN_PREFIXES]
    )
    forbidden_examples = scan.filter(forbidden_filter).select("code").unique().limit(10).collect()
    if forbidden_examples.height:
        raise ValueError(f"Excluded v0 event families are present: {forbidden_examples.to_dicts()}")

    if "numeric_value" in columns:
        bad_numeric = (
            scan.filter(pl.col("numeric_value").is_not_null())
            .filter(~pl.col("code").str.starts_with("LOINC//"))
            .select("code")
            .unique()
            .limit(10)
            .collect()
        )
        if bad_numeric.height:
            raise ValueError(
                "Non-LOINC events contain numeric_value: "
                f"{bad_numeric.to_dicts()}"
            )

    splits = pl.read_parquet(metadata_dir / "subject_splits.parquet")
    if splits.height != splits["subject_id"].n_unique():
        raise ValueError("metadata/subject_splits.parquet contains duplicate subjects")
    split_names = set(splits["split"].to_list())
    if split_names != EXPECTED_SPLITS:
        raise ValueError(
            f"Expected splits {sorted(EXPECTED_SPLITS)}, found {sorted(split_names)}"
        )
    if splits.height != subject_count:
        raise ValueError(
            f"Subject split coverage failed: splits={splits.height:,}, data={subject_count:,}"
        )

    observed_codes = set(scan.select("code").unique().collect()["code"].to_list())
    metadata_codes = _validate_code_metadata(metadata_dir / "codes.parquet")
    metadata_coverage = _validate_complete_code_metadata(
        observed_codes,
        metadata_codes,
        expected_code_count=int(manifest["code_metadata_rows"]),
    )

    dataset_metadata = json.loads((metadata_dir / "dataset.json").read_text(encoding="utf-8"))
    import meds

    meds.DatasetMetadataSchema.validate(dataset_metadata)

    split_counts = (
        splits.group_by("split")
        .agg(pl.len().alias("subjects"))
        .sort("split")
        .to_dicts()
    )
    report: dict[str, Any] = {
        "status": "passed",
        "meds_root": str(meds_root),
        "subject_count": subject_count,
        "event_count": total_events,
        "staging_event_count": staging_events,
        "shard_count": len(shards),
        "observed_code_count": len(observed_codes),
        **metadata_coverage,
        "event_counts": {key: int(value) for key, value in event_counts.items()},
        "split_subject_counts": split_counts,
        "physical_schemas": physical_schemas,
    }

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "validation.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    LOGGER.info(
        "Code metadata coverage: %s/%s observed codes (%.1f%%)",
        metadata_coverage["metadata_observed_code_count"],
        len(observed_codes),
        100 * metadata_coverage["metadata_code_coverage"],
    )
    LOGGER.info(
        "Validated MEDS dataset: %s subjects, %s events, %s shards",
        f"{subject_count:,}",
        f"{total_events:,}",
        len(shards),
    )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a completed SEEK MEDS dataset.")
    parser.add_argument("meds_root", type=Path)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    validate_dataset(
        args.meds_root,
        staging_root=args.staging_root,
        report_dir=args.report_dir,
    )


if __name__ == "__main__":
    main()
