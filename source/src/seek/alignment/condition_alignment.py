from __future__ import annotations

"""Synthea condition alignment pipeline.

Normal use:
    python src/seek/alignment/condition_alignment.py run --sizes small full

Individual stages:
    python src/seek/alignment/condition_alignment.py build-official-map ...
    python src/seek/alignment/condition_alignment.py assess ...
    python src/seek/alignment/condition_alignment.py build-semantics ...
    python src/seek/alignment/condition_alignment.py build-diagnosis-map ...
    python src/seek/alignment/condition_alignment.py align ...
"""

import argparse
import io
import json
import shutil
from contextlib import redirect_stdout
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import polars as pl


PIPELINE_VERSION = "2026-07-28-direct-schema-v1"
ALIGNMENT_SCHEMA_VERSION = "1.0"


ICD10CM_MAP_REFSET_ID = "6011000124106"
FSN_DESCRIPTION_TYPE_ID = "900000000000003001"
FSN_TYPE_ID = "900000000000003001"
IS_A_TYPE_ID = "116680003"
SNOMED_ROOT_ID = "138875005"

STATUS_ORDER = {
    "automatic": 1,
    "conditional": 2,
    "conditional_or_no_target": 3,
    "not_in_official_map": 4,
}

ICD10CM_PATTERN = r"^[A-Z][0-9A-Z]{2}(?:\.[0-9A-Z]{1,4})?$"
HISTORICAL_TARGET_PATTERN = r"->\s*(\d+)\s*\|"

OFFICIAL_MAP_FILES = (
    "snomed_to_icd10cm_full_map.parquet",
    "snomed_to_icd10cm_source_summary.parquet",
    "snomed_to_icd10cm_auto.parquet",
)

# High-frequency Synthea condition-table concepts that are not useful medical
# event tokens for this project. The rows are retained for auditability but
# marked INCLUDE_IN_MODEL=False.
if __package__:
    from ._local_rules import load_rule as _load_private_rule
else:
    from _local_rules import load_rule as _load_private_rule

EXCLUDED_SOURCE_CODES = _load_private_rule("condition_alignment", "EXCLUDED_SOURCE_CODES")

SOCIAL_CONTEXT_PATTERN = (
    r"(?i)"
    r"employment|labor force|social isolation|social contact|"
    r"education|school education|transport|transportation|"
    r"housing|homeless|food insecurity|financial|poverty|"
    r"refugee|incarcerat|marital status"
)



def call_stage(
    stage,
    *,
    verbose: bool,
    **kwargs,
):
    """Run a pipeline stage, suppressing its detailed stdout unless requested."""
    if verbose:
        return stage(**kwargs)

    with redirect_stdout(io.StringIO()):
        return stage(**kwargs)


def summarize_aligned_conditions(path: Path) -> dict[str, int | float]:
    """Return the key validation counts for an aligned conditions file."""
    summary = (
        pl.scan_parquet(path)
        .select(
            pl.len().alias("condition_events"),
            pl.col("PATIENT").n_unique().alias("unique_patients"),
            (pl.col("EVENT_FAMILY") == "diagnosis")
            .sum()
            .alias("diagnosis_events"),
            (
                (pl.col("EVENT_FAMILY") == "diagnosis")
                & (pl.col("SYSTEM") == "ICD10CM")
            )
            .sum()
            .alias("mapped_diagnosis_events"),
            (~pl.col("INCLUDE_IN_MODEL"))
            .sum()
            .alias("excluded_events"),
            pl.col("SNOMED_SEMANTIC_TAG")
            .is_null()
            .sum()
            .alias("events_missing_triage"),
        )
        .collect()
        .row(0, named=True)
    )

    diagnosis_events = int(summary["diagnosis_events"])
    mapped_diagnosis_events = int(summary["mapped_diagnosis_events"])
    summary["mapped_diagnosis_percent"] = (
        100.0 * mapped_diagnosis_events / diagnosis_events
        if diagnosis_events
        else 0.0
    )
    return summary


def summarize_diagnosis_map(path: Path) -> dict[str, int | float]:
    """Return key coverage counts for the generated diagnosis map."""
    summary = (
        pl.scan_parquet(path)
        .select(
            pl.len().alias("disorder_codes"),
            pl.col("has_icd10cm_mapping")
            .sum()
            .alias("mapped_disorder_codes"),
            pl.col("condition_event_count")
            .sum()
            .alias("disorder_events"),
            pl.col("condition_event_count")
            .filter(pl.col("has_icd10cm_mapping"))
            .sum()
            .alias("mapped_disorder_events"),
        )
        .collect()
        .row(0, named=True)
    )

    disorder_events = int(summary["disorder_events"])
    mapped_disorder_events = int(summary["mapped_disorder_events"])
    summary["mapped_event_percent"] = (
        100.0 * mapped_disorder_events / disorder_events
        if disorder_events
        else 0.0
    )
    return summary


def require_dataframe_columns(
    frame: pl.DataFrame,
    required: set[str],
    frame_name: str,
) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(
            f"{frame_name} is missing required columns: {sorted(missing)}"
        )


def require_schema_columns(
    schema: pl.Schema,
    required: set[str],
    frame_name: str,
) -> None:
    missing = required - set(schema.names())
    if missing:
        raise RuntimeError(
            f"{frame_name} is missing required columns: {sorted(missing)}"
        )

def find_one(root: Path, pattern: str) -> Path:
    matches = list(root.glob(pattern))

    if len(matches) != 1:
        formatted = "\n".join(f"  {path}" for path in matches)
        raise RuntimeError(
            f"Expected exactly one file matching:\n"
            f"  {pattern}\n"
            f"Found {len(matches)}:\n{formatted}"
        )

    return matches[0]

def read_rf2(path: Path) -> pl.DataFrame:
    """
    Read an SNOMED CT RF2 tab-separated file.

    RF2 is TSV, but it does not use CSV-style quote escaping. Some SNOMED
    descriptions contain literal quotation marks, so Polars quote handling
    must be disabled.
    """
    return pl.read_csv(
        path,
        separator="\t",
        quote_char=None,
        infer_schema_length=0,
        null_values=[""],
    )

def build_official_map(snomed_root: Path, output_dir: Path) -> None:
    map_path = find_one(
        snomed_root,
        "Snapshot/Refset/Map/"
        "der2_iisssccRefset_ExtendedMapSnapshot_*.txt",
    )
    description_path = find_one(
        snomed_root,
        "Snapshot/Terminology/"
        "sct2_Description_Snapshot-en_*.txt",
    )

    print(f"Map file:         {map_path}")
    print(f"Description file: {description_path}")

    raw_map = read_rf2(map_path)

    required_columns = {
        "id",
        "effectiveTime",
        "active",
        "moduleId",
        "refsetId",
        "referencedComponentId",
        "mapGroup",
        "mapPriority",
        "mapRule",
        "mapAdvice",
        "mapTarget",
        "correlationId",
        "mapCategoryId",
    }

    missing = required_columns - set(raw_map.columns)
    if missing:
        raise RuntimeError(
            f"Extended-map file is missing expected columns: {sorted(missing)}"
        )

    # Get readable names for map-category identifiers.
    descriptions = (
        read_rf2(description_path)
        .filter(
            (pl.col("active") == "1")
            & (pl.col("typeId") == FSN_DESCRIPTION_TYPE_ID)
        )
        .select(
            pl.col("conceptId").alias("mapCategoryId"),
            pl.col("term").alias("map_category"),
        )
        .unique(subset=["mapCategoryId"], keep="first")
    )

    map_rows = (
        raw_map
        .filter(
            (pl.col("active") == "1")
            & (pl.col("refsetId") == ICD10CM_MAP_REFSET_ID)
        )
        .with_columns(
            pl.col("referencedComponentId").alias("snomed_code"),
            pl.col("mapGroup").cast(pl.Int32).alias("map_group"),
            pl.col("mapPriority").cast(pl.Int32).alias("map_priority"),
            pl.col("mapRule")
            .fill_null("")
            .str.strip_chars()
            .alias("map_rule"),
            pl.col("mapAdvice")
            .fill_null("")
            .str.strip_chars()
            .alias("map_advice"),
            pl.col("mapTarget")
            .fill_null("")
            .str.strip_chars()
            .alias("icd10cm_code"),
        )
        .with_columns(
            (pl.col("map_rule") == "TRUE").alias("is_unconditional"),
            (pl.col("icd10cm_code") != "").alias("has_target"),
        )
        .join(descriptions, on="mapCategoryId", how="left")
        .select(
            "snomed_code",
            "map_group",
            "map_priority",
            "map_rule",
            "map_advice",
            "icd10cm_code",
            "is_unconditional",
            "has_target",
            "mapCategoryId",
            "map_category",
            "correlationId",
            "effectiveTime",
            "moduleId",
            "id",
        )
        .sort(
            "snomed_code",
            "map_group",
            "map_priority",
        )
    )

    # A concept is safe to map without patient context only when every active
    # map row is unconditional and every row has an ICD-10-CM target.
    source_summary = (
        map_rows
        .group_by("snomed_code")
        .agg(
            pl.len().alias("rule_count"),
            pl.col("map_group").n_unique().alias("map_group_count"),
            pl.col("is_unconditional")
            .all()
            .alias("all_rules_unconditional"),
            pl.col("has_target")
            .all()
            .alias("all_rows_have_targets"),
            pl.col("map_category")
            .drop_nulls()
            .unique()
            .sort()
            .alias("map_categories"),
        )
        .with_columns(
            (
                pl.col("all_rules_unconditional")
                & pl.col("all_rows_have_targets")
            ).alias("auto_mappable")
        )
        .sort("snomed_code")
    )

    auto_sources = (
        source_summary
        .filter(pl.col("auto_mappable"))
        .select("snomed_code")
    )

    # This may contain more than one ICD-10-CM code per SNOMED concept.
    # map_group preserves the required ordering and grouping.
    automatic_map = (
        map_rows
        .join(auto_sources, on="snomed_code", how="semi")
        .filter(pl.col("has_target"))
        .select(
            "snomed_code",
            "map_group",
            "map_priority",
            "icd10cm_code",
            "map_advice",
            "map_category",
        )
        .sort(
            "snomed_code",
            "map_group",
            "map_priority",
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    full_output = output_dir / "snomed_to_icd10cm_full_map.parquet"
    summary_output = output_dir / "snomed_to_icd10cm_source_summary.parquet"
    automatic_output = output_dir / "snomed_to_icd10cm_auto.parquet"

    map_rows.write_parquet(full_output)
    source_summary.write_parquet(summary_output)
    automatic_map.write_parquet(automatic_output)

    total_sources = source_summary.height
    automatic_sources = auto_sources.height
    complex_sources = total_sources - automatic_sources

    automatic_percentage = (
        100.0 * automatic_sources / total_sources
        if total_sources
        else 0.0
    )

    print()
    print("=== OFFICIAL MAP SUMMARY ===")
    print(f"Active source concepts:       {total_sources:,}")
    print(f"Automatically mappable:       {automatic_sources:,}")
    print(f"Conditional or unresolved:    {complex_sources:,}")
    print(f"Automatically mappable share: {automatic_percentage:.1f}%")
    print()
    print("Wrote:")
    print(f"  {full_output}")
    print(f"  {summary_output}")
    print(f"  {automatic_output}")

    print()
    print("=== SAMPLE CONDITIONAL RULES ===")
    print(
        map_rows
        .filter(~pl.col("is_unconditional"))
        .select(
            "snomed_code",
            "map_group",
            "map_priority",
            "map_rule",
            "icd10cm_code",
            "map_advice",
        )
        .head(20)
    )

def assess_condition_coverage(
    conditions_path: Path,
    map_dir: Path,
    output_dir: Path,
) -> None:
    summary_path = (
        map_dir / "snomed_to_icd10cm_source_summary.parquet"
    )
    full_map_path = (
        map_dir / "snomed_to_icd10cm_full_map.parquet"
    )
    automatic_map_path = (
        map_dir / "snomed_to_icd10cm_auto.parquet"
    )

    for path in [
        conditions_path,
        summary_path,
        full_map_path,
        automatic_map_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    conditions_raw = pl.read_parquet(conditions_path)

    require_dataframe_columns(
        conditions_raw,
        {"CODE", "DESCRIPTION", "PATIENT"},
        "Synthea conditions",
    )

    source_summary = pl.read_parquet(summary_path)
    full_map = pl.read_parquet(full_map_path)
    automatic_map = pl.read_parquet(automatic_map_path)

    require_dataframe_columns(
        source_summary,
        {
            "snomed_code",
            "rule_count",
            "map_group_count",
            "all_rules_unconditional",
            "all_rows_have_targets",
            "auto_mappable",
        },
        "SNOMED source summary",
    )

    require_dataframe_columns(
        full_map,
        {
            "snomed_code",
            "map_group",
            "map_priority",
            "map_rule",
            "map_advice",
            "icd10cm_code",
            "is_unconditional",
            "has_target",
            "map_category",
        },
        "SNOMED full map",
    )

    conditions = (
        conditions_raw
        .select(
            pl.col("CODE")
            .cast(pl.String)
            .str.strip_chars()
            .alias("snomed_code"),

            pl.col("DESCRIPTION")
            .cast(pl.String)
            .alias("synthea_description"),

            pl.col("PATIENT")
            .cast(pl.String)
            .alias("patient_id"),

            *(
                [
                    pl.col("SYSTEM")
                    .cast(pl.String)
                    .alias("source_system")
                ]
                if "SYSTEM" in conditions_raw.columns
                else []
            ),
        )
        .filter(
            pl.col("snomed_code").is_not_null()
            & (pl.col("snomed_code") != "")
        )
    )

    if conditions.is_empty():
        raise RuntimeError(
            f"No usable condition codes found in {conditions_path}"
        )

    # Summarize the Synthea data at the SNOMED-code level.
    code_stats = (
        conditions
        .group_by("snomed_code")
        .agg(
            pl.len().alias("condition_event_count"),

            pl.col("patient_id")
            .n_unique()
            .alias("patient_count"),

            pl.col("synthea_description")
            .drop_nulls()
            .first()
            .alias("synthea_description"),

            pl.col("synthea_description")
            .drop_nulls()
            .n_unique()
            .alias("description_count"),
        )
    )

    # Summarize ICD-10-CM targets and conditional rules from the full map.
    map_details = (
        full_map
        .group_by("snomed_code")
        .agg(
            pl.col("icd10cm_code")
            .filter(pl.col("has_target"))
            .n_unique()
            .alias("icd10cm_target_count"),

            pl.col("icd10cm_code")
            .filter(pl.col("has_target"))
            .unique()
            .sort()
            .alias("icd10cm_codes"),

            pl.col("map_category")
            .drop_nulls()
            .unique()
            .sort()
            .alias("map_categories"),

            pl.col("map_rule")
            .filter(~pl.col("is_unconditional"))
            .unique()
            .sort()
            .alias("conditional_rules"),

            pl.col("map_advice")
            .filter(~pl.col("is_unconditional"))
            .unique()
            .sort()
            .alias("conditional_map_advice"),
        )
    )
    source_summary_for_join = source_summary.select(
    "snomed_code",
    "rule_count",
    "map_group_count",
    "all_rules_unconditional",
    "all_rows_have_targets",
    "auto_mappable",
    )
    
    code_report = (
        code_stats
        .join(
            source_summary_for_join,
            on="snomed_code",
            how="left",
        )
        .join(
            map_details,
            on="snomed_code",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("rule_count").is_null())
            .then(pl.lit("not_in_official_map"))

            .when(pl.col("auto_mappable"))
            .then(pl.lit("automatic"))

            .when(~pl.col("all_rows_have_targets"))
            .then(pl.lit("conditional_or_no_target"))

            .otherwise(pl.lit("conditional"))
            .alias("mapping_status")
        )
        .with_columns(
            pl.col("mapping_status")
            .replace_strict(
                STATUS_ORDER,
                default=99,
                return_dtype=pl.Int8,
            )
            .alias("status_order"),

            pl.col("icd10cm_target_count")
            .fill_null(0),

            pl.col("auto_mappable")
            .fill_null(False),

            pl.col("all_rules_unconditional")
            .fill_null(False),

            pl.col("all_rows_have_targets")
            .fill_null(False),
        )
        .sort(
            "status_order",
            "condition_event_count",
            "snomed_code",
            descending=[False, True, False],
        )
    )

    # Label each condition event so patient-level counts are exact.
    event_report = (
        conditions
        .join(
            code_report.select(
                "snomed_code",
                "mapping_status",
                "status_order",
            ),
            on="snomed_code",
            how="left",
        )
    )

    total_codes = code_report.height
    total_events = conditions.height
    total_patients = conditions.select(
        pl.col("patient_id").n_unique()
    ).item()

    code_summary = (
        code_report
        .group_by(
            "mapping_status",
            "status_order",
        )
        .agg(
            pl.len().alias("unique_snomed_codes"),

            pl.col("condition_event_count")
            .sum()
            .alias("condition_events"),
        )
    )

    patient_summary = (
        event_report
        .group_by(
            "mapping_status",
            "status_order",
        )
        .agg(
            pl.col("patient_id")
            .n_unique()
            .alias("patients_with_status")
        )
    )

    coverage_summary = (
        code_summary
        .join(
            patient_summary,
            on=["mapping_status", "status_order"],
            how="left",
        )
        .with_columns(
            (
                100
                * pl.col("unique_snomed_codes")
                / total_codes
            )
            .round(1)
            .alias("unique_code_percent"),

            (
                100
                * pl.col("condition_events")
                / total_events
            )
            .round(1)
            .alias("condition_event_percent"),

            (
                100
                * pl.col("patients_with_status")
                / total_patients
            )
            .round(1)
            .alias("patient_percent"),
        )
        .sort("status_order")
        .select(
            "mapping_status",
            "unique_snomed_codes",
            "unique_code_percent",
            "condition_events",
            "condition_event_percent",
            "patients_with_status",
            "patient_percent",
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    code_parquet_path = (
        output_dir / "snomed_icd10cm_coverage_by_code.parquet"
    )
    code_csv_path = (
        output_dir / "snomed_icd10cm_coverage_by_code.csv"
    )
    summary_csv_path = (
        output_dir / "snomed_icd10cm_coverage_summary.csv"
    )
    missing_csv_path = (
        output_dir / "snomed_icd10cm_not_in_official_map.csv"
    )
    review_csv_path = (
        output_dir / "snomed_icd10cm_requires_review.csv"
    )
    dataset_auto_map_path = (
        output_dir / "snomed_to_icd10cm_auto_for_dataset.parquet"
    )

    # Preserve list-valued columns in Parquet.
    code_report.write_parquet(code_parquet_path)

    # Convert list-valued fields into readable strings for CSV output.
    code_report_csv = (
        code_report
        .with_columns(
            pl.col("icd10cm_codes")
            .list.join(" | ")
            .alias("icd10cm_codes"),

            pl.col("map_categories")
            .list.join(" | ")
            .alias("map_categories"),

            pl.col("conditional_rules")
            .list.join(" || ")
            .alias("conditional_rules"),

            pl.col("conditional_map_advice")
            .list.join(" || ")
            .alias("conditional_map_advice"),
        )
        .drop("status_order")
    )

    nested_columns = [
        name
        for name, dtype in code_report_csv.schema.items()
        if isinstance(dtype, (pl.List, pl.Array, pl.Struct))
    ]
    
    if nested_columns:
        raise RuntimeError(
            "CSV report still contains nested columns that must be "
            f"converted to strings or removed: {nested_columns}"
        )
        
    code_report_csv.write_csv(code_csv_path)
    coverage_summary.write_csv(summary_csv_path)

    code_report_csv.filter(
        pl.col("mapping_status") == "not_in_official_map"
    ).write_csv(missing_csv_path)

    code_report_csv.filter(
        pl.col("mapping_status").is_in(
            [
                "conditional",
                "conditional_or_no_target",
            ]
        )
    ).write_csv(review_csv_path)

    dataset_codes = code_report.select("snomed_code")

    dataset_automatic_map = (
        automatic_map
        .join(
            dataset_codes,
            on="snomed_code",
            how="semi",
        )
        .sort(
            "snomed_code",
            "map_group",
            "map_priority",
        )
    )

    dataset_automatic_map.write_parquet(
        dataset_auto_map_path
    )

    print()
    print("=== INPUT ===")
    print(f"Conditions:       {conditions_path}")
    print(f"Condition events: {total_events:,}")
    print(f"Unique patients:  {total_patients:,}")
    print(f"Unique codes:     {total_codes:,}")

    if "source_system" in conditions.columns:
        print()
        print("=== SOURCE SYSTEM VALUES ===")
        print(
            conditions
            .group_by("source_system")
            .len()
            .sort("len", descending=True)
        )

    print()
    print("=== SNOMED TO ICD-10-CM COVERAGE ===")
    print(coverage_summary)

    auto_row = coverage_summary.filter(
        pl.col("mapping_status") == "automatic"
    )

    if not auto_row.is_empty():
        automatic_codes = auto_row["unique_snomed_codes"][0]
        automatic_code_percent = auto_row["unique_code_percent"][0]
        automatic_events = auto_row["condition_events"][0]
        automatic_event_percent = auto_row[
            "condition_event_percent"
        ][0]

        print()
        print(
            "Automatically mappable unique codes: "
            f"{automatic_codes:,} "
            f"({automatic_code_percent:.1f}%)"
        )
        print(
            "Automatically mappable events:       "
            f"{automatic_events:,} "
            f"({automatic_event_percent:.1f}%)"
        )

    print()
    print("=== WROTE ===")
    for path in [
        summary_csv_path,
        code_parquet_path,
        code_csv_path,
        missing_csv_path,
        review_csv_path,
        dataset_auto_map_path,
    ]:
        print(f"  {path}")

def build_condition_semantics(
    coverage_path: Path,
    snomed_root: Path,
    output_dir: Path,
) -> None:
    concept_path = find_one(
        snomed_root,
        "Snapshot/Terminology/sct2_Concept_Snapshot_*.txt",
    )
    description_path = find_one(
        snomed_root,
        "Snapshot/Terminology/sct2_Description_Snapshot-en_*.txt",
    )
    relationship_path = find_one(
        snomed_root,
        "Snapshot/Terminology/sct2_Relationship_Snapshot_*.txt",
    )
    association_path = find_one(
        snomed_root,
        "Snapshot/Refset/Content/"
        "der2_cRefset_AssociationSnapshot_*.txt",
    )

    coverage = pl.read_parquet(coverage_path)

    required_coverage_columns = {
        "snomed_code",
        "synthea_description",
        "condition_event_count",
        "patient_count",
        "mapping_status",
    }

    missing = required_coverage_columns - set(coverage.columns)
    if missing:
        raise RuntimeError(
            f"Coverage report is missing columns: {sorted(missing)}"
        )

    dataset_codes = set(
        coverage.get_column("snomed_code")
        .drop_nulls()
        .cast(pl.String)
        .to_list()
    )

    concepts = (
        read_rf2(concept_path)
        .select(
            pl.col("id").alias("snomed_code"),
            (pl.col("active") == "1").alias("snomed_active"),
            pl.col("effectiveTime").alias("concept_effective_time"),
            pl.col("moduleId").alias("concept_module_id"),
        )
        .filter(pl.col("snomed_code").is_in(dataset_codes))
    )

    descriptions_raw = read_rf2(description_path)

    # Snapshot files can retain an inactive FSN as the latest description
    # state for an inactive concept. Prefer an active FSN when one exists,
    # otherwise retain the latest available FSN.
    fsn = (
        descriptions_raw
        .filter(pl.col("typeId") == FSN_TYPE_ID)
        .with_columns(
            (pl.col("active") == "1").alias("_description_active")
        )
        .sort(
            ["conceptId", "_description_active", "effectiveTime"],
            descending=[False, True, True],
        )
        .unique(subset=["conceptId"], keep="first")
        .select(
            pl.col("conceptId").alias("snomed_code"),
            pl.col("term").alias("snomed_fsn"),
        )
        .with_columns(
            pl.col("snomed_fsn")
            .str.extract(r"\(([^()]*)\)$", group_index=1)
            .alias("semantic_tag")
        )
    )

    fsn_lookup = dict(
        fsn.select("snomed_code", "snomed_fsn").iter_rows()
    )

    relationships = (
        read_rf2(relationship_path)
        .filter(
            (pl.col("active") == "1")
            & (pl.col("typeId") == IS_A_TYPE_ID)
        )
        .select("sourceId", "destinationId")
    )

    parents: dict[str, set[str]] = defaultdict(set)

    for source_id, destination_id in relationships.iter_rows():
        parents[source_id].add(destination_id)

    top_level_ids = {
        source_id
        for source_id, destination_id in relationships.iter_rows()
        if destination_id == SNOMED_ROOT_ID
    }

    @lru_cache(maxsize=None)
    def find_top_level_ancestors(concept_id: str) -> tuple[str, ...]:
        found: set[str] = set()
        visited: set[str] = set()
        stack = [concept_id]

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)

            for parent_id in parents.get(current, set()):
                if parent_id in top_level_ids:
                    found.add(parent_id)
                elif parent_id != SNOMED_ROOT_ID:
                    stack.append(parent_id)

        return tuple(sorted(found))

    hierarchy_rows: list[dict[str, object]] = []

    for code in sorted(dataset_codes):
        ancestor_ids = list(find_top_level_ancestors(code))
        ancestor_terms = [
            fsn_lookup.get(ancestor_id, ancestor_id)
            for ancestor_id in ancestor_ids
        ]

        hierarchy_rows.append(
            {
                "snomed_code": code,
                "top_level_ancestor_ids": ancestor_ids,
                "top_level_ancestors": ancestor_terms,
            }
        )

    hierarchy = pl.DataFrame(hierarchy_rows)

    associations = read_rf2(association_path)

    association_type_names = fsn.select(
        pl.col("snomed_code").alias("refsetId"),
        pl.col("snomed_fsn").alias("association_type"),
    )

    target_names = fsn.select(
        pl.col("snomed_code").alias("targetComponentId"),
        pl.col("snomed_fsn").alias("association_target_fsn"),
    )

    association_summary = (
        associations
        .filter(
            (pl.col("active") == "1")
            & pl.col("referencedComponentId").is_in(dataset_codes)
        )
        .select(
            pl.col("referencedComponentId").alias("snomed_code"),
            "refsetId",
            "targetComponentId",
        )
        .join(
            association_type_names,
            on="refsetId",
            how="left",
        )
        .join(
            target_names,
            on="targetComponentId",
            how="left",
        )
        .with_columns(
            pl.concat_str(
                [
                    pl.col("association_type")
                    .fill_null(pl.col("refsetId")),
                    pl.lit(" -> "),
                    pl.col("targetComponentId"),
                    pl.lit(" | "),
                    pl.col("association_target_fsn")
                    .fill_null("unknown target"),
                ]
            ).alias("association")
        )
        .group_by("snomed_code")
        .agg(
            pl.col("association")
            .unique()
            .sort()
            .alias("historical_associations")
        )
    )

    report = (
        coverage
        .join(concepts, on="snomed_code", how="left")
        .join(fsn, on="snomed_code", how="left")
        .join(hierarchy, on="snomed_code", how="left")
        .join(
            association_summary,
            on="snomed_code",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("snomed_active") == False)
            .then(pl.lit("resolve_inactive_concept"))

            .when(
                pl.col("semantic_tag").is_in(
                    [
                        "person",
                        "morphologic abnormality",
                        "situation with explicit context",
                    ]
                )
            )
            .then(pl.lit("exclude_from_diagnosis_stream"))

            .when(pl.col("semantic_tag") == "disorder")
            .then(pl.lit("diagnosis_candidate"))

            .when(pl.col("semantic_tag") == "finding")
            .then(pl.lit("review_finding"))

            .otherwise(pl.lit("review_other"))
            .alias("initial_triage")
        )
        .sort(
            "initial_triage",
            "condition_event_count",
            descending=[False, True],
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / "snomed_condition_semantic_triage.parquet"
    csv_path = output_dir / "snomed_condition_semantic_triage.csv"
    summary_path = output_dir / "snomed_condition_semantic_triage_summary.csv"

    report.write_parquet(parquet_path)

    report_csv = report.with_columns(
        pl.col("top_level_ancestor_ids")
        .list.join(" | ")
        .alias("top_level_ancestor_ids"),

        pl.col("top_level_ancestors")
        .list.join(" | ")
        .alias("top_level_ancestors"),

        pl.col("historical_associations")
        .list.join(" || ")
        .alias("historical_associations"),

        # These list-valued fields came from the coverage report.
        pl.col("icd10cm_codes")
        .list.join(" | ")
        .alias("icd10cm_codes"),

        pl.col("map_categories")
        .list.join(" | ")
        .alias("map_categories"),

        pl.col("conditional_rules")
        .list.join(" || ")
        .alias("conditional_rules"),

        pl.col("conditional_map_advice")
        .list.join(" || ")
        .alias("conditional_map_advice"),
    )

    nested_columns = [
        name
        for name, dtype in report_csv.schema.items()
        if isinstance(dtype, (pl.List, pl.Array, pl.Struct))
    ]

    if nested_columns:
        raise RuntimeError(
            "CSV output still contains nested columns: "
            f"{nested_columns}"
        )

    report_csv.write_csv(csv_path)

    summary = (
        report
        .group_by("initial_triage", "mapping_status")
        .agg(
            pl.len().alias("unique_codes"),
            pl.col("condition_event_count")
            .sum()
            .alias("condition_events"),
            pl.col("patient_count")
            .sum()
            .alias("summed_code_patient_counts"),
        )
        .sort("condition_events", descending=True)
    )

    summary.write_csv(summary_path)

    print()
    print("=== TRIAGE SUMMARY ===")
    print(summary)

    print()
    print("=== INACTIVE DATASET CONCEPTS ===")
    print(
        report
        .filter(pl.col("snomed_active") == False)
        .select(
            "snomed_code",
            "synthea_description",
            "snomed_fsn",
            "condition_event_count",
            "mapping_status",
            "historical_associations",
        )
        .sort("condition_event_count", descending=True)
    )

    print()
    print("=== HIGH-FREQUENCY NON-DISORDER FINDINGS ===")
    print(
        report
        .filter(pl.col("initial_triage") == "review_finding")
        .select(
            "snomed_code",
            "synthea_description",
            "snomed_fsn",
            "condition_event_count",
            "mapping_status",
            "top_level_ancestors",
        )
        .sort("condition_event_count", descending=True)
        .head(30)
    )

    print()
    print("=== WROTE ===")
    print(f"  {parquet_path}")
    print(f"  {csv_path}")
    print(f"  {summary_path}")

def build_candidate_map(full_map: pl.DataFrame) -> pl.DataFrame:
    """Choose one deterministic ICD-10-CM candidate per SNOMED concept.

    This is intentionally a prototype-oriented heuristic, not a complete
    implementation of the SNOMED CT complex-map rule engine.
    """
    candidates = (
        full_map
        .with_columns(
            pl.col("map_rule")
            .fill_null("")
            .str.strip_chars()
            .str.to_uppercase()
            .alias("map_rule_normalized"),

            pl.col("icd10cm_code")
            .fill_null("")
            .str.strip_chars()
            .str.to_uppercase()
            .alias("icd10cm_code_raw"),
        )
        .with_columns(
            pl.col("icd10cm_code_raw")
            .str.replace_all(r"\?", "A")
            .alias("icd10cm_code_normalized"),

            pl.when(pl.col("map_rule_normalized") == "TRUE")
            .then(pl.lit(0))
            .when(pl.col("map_rule_normalized") == "OTHERWISE TRUE")
            .then(pl.lit(1))
            .otherwise(pl.lit(2))
            .alias("rule_rank"),
        )
        .with_columns(
            pl.col("icd10cm_code_normalized")
            .str.contains(ICD10CM_PATTERN)
            .alias("target_is_usable"),

            (
                pl.col("icd10cm_code_raw")
                != pl.col("icd10cm_code_normalized")
            ).alias("target_was_normalized"),
        )
        .filter(pl.col("target_is_usable"))
        .with_columns(
            pl.when(pl.col("map_rule_normalized") == "TRUE")
            .then(pl.lit("official_true"))
            .when(pl.col("map_rule_normalized") == "OTHERWISE TRUE")
            .then(pl.lit("official_otherwise_true"))
            .when(pl.col("target_was_normalized"))
            .then(pl.lit("heuristic_rule_placeholder_normalized"))
            .otherwise(pl.lit("heuristic_first_usable_rule"))
            .alias("direct_mapping_method")
        )
        # Map group 1 is treated as the primary classification group. Within
        # that group, prefer TRUE, then OTHERWISE TRUE, then the first usable
        # conditional branch by official map priority.
        .sort(
            [
                "snomed_code",
                "map_group",
                "rule_rank",
                "map_priority",
                "target_was_normalized",
                "icd10cm_code_normalized",
            ]
        )
        .unique(subset=["snomed_code"], keep="first")
        .select(
            "snomed_code",
            pl.col("snomed_code").alias("mapped_snomed_code"),
            pl.col("icd10cm_code_normalized").alias("icd10cm_code"),
            "direct_mapping_method",
            "map_group",
            "map_priority",
            pl.col("map_rule").alias("selected_map_rule"),
            pl.col("map_advice").alias("selected_map_advice"),
            "target_was_normalized",
        )
    )

    return candidates

def build_historical_fallbacks(
    diagnoses: pl.DataFrame,
    direct_candidates: pl.DataFrame,
) -> pl.DataFrame:
    """Map inactive source concepts through a historical association.

    Historical associations can be approximate. For this prototype we prefer
    stronger association labels, then choose the first associated active
    concept that already has an ICD-10-CM candidate.
    """
    historical_links = (
        diagnoses
        .filter(~pl.col("snomed_active"))
        .select(
            pl.col("snomed_code").alias("source_snomed_code"),
            "historical_associations",
        )
        .explode("historical_associations", empty_as_null=True)
        .filter(pl.col("historical_associations").is_not_null())
        .with_columns(
            pl.col("historical_associations")
            .str.extract(HISTORICAL_TARGET_PATTERN, group_index=1)
            .alias("historical_target_snomed"),

            pl.when(
                pl.col("historical_associations")
                .str.contains("SAME AS", literal=True)
            )
            .then(pl.lit(0))
            .when(
                pl.col("historical_associations")
                .str.contains("REPLACED BY", literal=True)
            )
            .then(pl.lit(1))
            .when(
                pl.col("historical_associations")
                .str.contains("POSSIBLY EQUIVALENT", literal=True)
            )
            .then(pl.lit(2))
            .when(
                pl.col("historical_associations")
                .str.contains("PARTIALLY EQUIVALENT", literal=True)
            )
            .then(pl.lit(3))
            .otherwise(pl.lit(4))
            .alias("association_rank"),
        )
        .filter(pl.col("historical_target_snomed").is_not_null())
    )

    replacement_candidates = direct_candidates.rename(
        {
            "snomed_code": "historical_target_snomed",
            "direct_mapping_method": "replacement_mapping_method",
        }
    )

    return (
        historical_links
        .join(
            replacement_candidates,
            on="historical_target_snomed",
            how="inner",
        )
        .sort(
            [
                "source_snomed_code",
                "association_rank",
                "map_group",
                "map_priority",
            ]
        )
        .unique(subset=["source_snomed_code"], keep="first")
        .select(
            pl.col("source_snomed_code").alias("snomed_code"),
            "mapped_snomed_code",
            "icd10cm_code",
            pl.concat_str(
                [
                    pl.lit("historical_association:"),
                    pl.col("replacement_mapping_method"),
                ]
            ).alias("mapping_method"),
            "map_group",
            "map_priority",
            "selected_map_rule",
            "selected_map_advice",
            "target_was_normalized",
            pl.col("historical_target_snomed"),
            pl.col("historical_associations")
            .alias("selected_historical_association"),
        )
    )

def build_heuristic_diagnosis_map(
    triage_path: Path,
    full_map_path: Path,
    output_dir: Path,
    minimum_event_coverage: float,
) -> None:
    triage = pl.read_parquet(triage_path)
    full_map = pl.read_parquet(full_map_path)

    require_dataframe_columns(
        triage,
        {
            "snomed_code",
            "synthea_description",
            "snomed_fsn",
            "semantic_tag",
            "snomed_active",
            "condition_event_count",
            "patient_count",
            "historical_associations",
        },
        "Semantic triage table",
    )

    require_dataframe_columns(
        full_map,
        {
            "snomed_code",
            "map_group",
            "map_priority",
            "map_rule",
            "map_advice",
            "icd10cm_code",
        },
        "Official SNOMED to ICD-10-CM map",
    )

    diagnoses = (
        triage
        .filter(pl.col("semantic_tag") == "disorder")
        .select(
            "snomed_code",
            "synthea_description",
            "snomed_fsn",
            "snomed_active",
            "condition_event_count",
            "patient_count",
            "historical_associations",
        )
    )

    direct_candidates = build_candidate_map(full_map)

    direct_for_diagnoses = (
        diagnoses
        .select("snomed_code")
        .join(direct_candidates, on="snomed_code", how="inner")
        .with_columns(
            pl.col("direct_mapping_method").alias("mapping_method"),
            pl.lit(None, dtype=pl.String).alias("historical_target_snomed"),
            pl.lit(None, dtype=pl.String)
            .alias("selected_historical_association"),
        )
        .drop("direct_mapping_method")
    )

    historical_fallbacks = build_historical_fallbacks(
        diagnoses=diagnoses,
        direct_candidates=direct_candidates,
    )

    selected_mappings = (
        pl.concat(
            [direct_for_diagnoses, historical_fallbacks],
            how="diagonal_relaxed",
        )
        .with_columns(
            pl.when(
                pl.col("mapping_method") == "official_true"
            )
            .then(pl.lit(0))
            .when(
                pl.col("mapping_method") == "official_otherwise_true"
            )
            .then(pl.lit(1))
            .when(
                pl.col("mapping_method")
                .str.starts_with("heuristic_")
            )
            .then(pl.lit(2))
            .otherwise(pl.lit(3))
            .alias("_method_rank")
        )
        .sort(["snomed_code", "_method_rank"])
        .unique(subset=["snomed_code"], keep="first")
        .drop("_method_rank")
    )

    source_map = (
        diagnoses
        .join(selected_mappings, on="snomed_code", how="left")
        .with_columns(
            pl.col("icd10cm_code")
            .is_not_null()
            .alias("has_icd10cm_mapping"),

            pl.when(pl.col("icd10cm_code").is_not_null())
            .then(pl.col("mapping_method"))
            .when(~pl.col("snomed_active"))
            .then(pl.lit("snomed_only_inactive"))
            .otherwise(pl.lit("snomed_only_no_candidate"))
            .alias("mapping_method"),
        )
        .sort(
            "condition_event_count",
            descending=True,
        )
    )

    summary = (
        source_map
        .group_by("mapping_method")
        .agg(
            pl.len().alias("unique_disorder_codes"),
            pl.col("condition_event_count")
            .sum()
            .alias("disorder_events"),
        )
        .sort("disorder_events", descending=True)
    )

    total_codes = source_map.height
    total_events = int(source_map["condition_event_count"].sum())

    mapped = source_map.filter(pl.col("has_icd10cm_mapping"))
    mapped_codes = mapped.height
    mapped_events = int(mapped["condition_event_count"].sum())

    code_coverage = (
        100.0 * mapped_codes / total_codes
        if total_codes
        else 0.0
    )
    event_coverage = (
        100.0 * mapped_events / total_events
        if total_events
        else 0.0
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    map_path = output_dir / "pragmatic_diagnosis_map_by_source.parquet"
    summary_path = output_dir / "pragmatic_diagnosis_map_summary.csv"

    source_map.write_parquet(map_path)
    summary.write_csv(summary_path)

    print()
    print("=== HEURISTIC DIAGNOSIS MAP ===")
    print(f"Disorder codes:           {total_codes:,}")
    print(f"Disorder events:          {total_events:,}")
    print(
        "Mapped disorder codes:    "
        f"{mapped_codes:,} ({code_coverage:.1f}%)"
    )
    print(
        "Mapped disorder events:   "
        f"{mapped_events:,} ({event_coverage:.1f}%)"
    )

    print()
    print("=== MAPPING METHODS ===")
    print(summary)

    print()
    print("=== UNMAPPED DISORDERS ===")
    print(
        source_map
        .filter(~pl.col("has_icd10cm_mapping"))
        .select(
            "snomed_code",
            "synthea_description",
            "snomed_active",
            "condition_event_count",
            "mapping_method",
        )
        .sort("condition_event_count", descending=True)
    )

    if event_coverage < minimum_event_coverage:
        print()
        print(
            "WARNING: mapped disorder-event coverage is below "
            f"the requested {minimum_event_coverage:.1f}% threshold."
        )

    print()
    print("=== WROTE ===")
    print(f"  {map_path}")
    print(f"  {summary_path}")

def align_conditions(
    conditions_path: Path,
    triage_path: Path,
    diagnosis_map_path: Path,
    output_path: Path,
) -> None:
    """Align Synthea condition rows directly to the strict v0 schema.

    Every source row is retained. Only mapped SNOMED disorder concepts receive
    active ICD-10-CM fields and INCLUDE_IN_MODEL=True. Non-diagnosis concepts,
    excluded artifacts, and unmapped diagnoses remain auditable through the
    SOURCE_* and SNOMED_* fields but do not expose active model codes.
    """
    for path in [conditions_path, triage_path, diagnosis_map_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    conditions = pl.scan_parquet(conditions_path)
    triage = pl.scan_parquet(triage_path)
    diagnosis_map = pl.scan_parquet(diagnosis_map_path)

    require_schema_columns(
        conditions.collect_schema(),
        {
            "START",
            "STOP",
            "PATIENT",
            "ENCOUNTER",
            "SYSTEM",
            "CODE",
            "DESCRIPTION",
        },
        "Synthea conditions",
    )
    require_schema_columns(
        triage.collect_schema(),
        {"snomed_code", "snomed_fsn", "semantic_tag", "snomed_active"},
        "SNOMED semantic triage",
    )
    require_schema_columns(
        diagnosis_map.collect_schema(),
        {
            "snomed_code",
            "mapped_snomed_code",
            "icd10cm_code",
            "mapping_method",
            "has_icd10cm_mapping",
        },
        "Pragmatic diagnosis map",
    )

    source_row_count = int(
        conditions.select(pl.len().alias("rows")).collect().item()
    )

    triage_for_join = (
        triage
        .select(
            pl.col("snomed_code").alias("SOURCE_CODE"),
            pl.col("snomed_fsn").alias("SNOMED_FSN"),
            pl.col("semantic_tag").alias("SNOMED_SEMANTIC_TAG"),
            pl.col("snomed_active").alias("SNOMED_ACTIVE"),
        )
        .unique(subset=["SOURCE_CODE"], keep="first")
    )
    map_for_join = (
        diagnosis_map
        .select(
            pl.col("snomed_code").alias("SOURCE_CODE"),
            pl.col("mapped_snomed_code").alias("MAPPED_SNOMED_CODE"),
            pl.col("icd10cm_code").alias("ICD10CM_CODE"),
            pl.col("mapping_method").alias("ICD10CM_MAPPING_METHOD"),
            pl.col("has_icd10cm_mapping").alias("HAS_ICD10CM_MAPPING"),
        )
        .unique(subset=["SOURCE_CODE"], keep="first")
    )

    aligned = (
        conditions
        .with_row_index("_source_row_id")
        .with_columns(
            pl.col("CODE").cast(pl.String).str.strip_chars().alias("SOURCE_CODE"),
            pl.col("SYSTEM").cast(pl.String).alias("SOURCE_SYSTEM"),
            pl.col("DESCRIPTION").cast(pl.String).alias("SOURCE_DESCRIPTION"),
        )
        .join(triage_for_join, on="SOURCE_CODE", how="left")
        .join(map_for_join, on="SOURCE_CODE", how="left")
        .with_columns(
            pl.when(pl.col("SOURCE_CODE").is_in(EXCLUDED_SOURCE_CODES))
            .then(pl.lit("excluded_artifact"))
            .when(pl.col("SNOMED_SEMANTIC_TAG") == "disorder")
            .then(pl.lit("diagnosis"))
            .when(
                pl.col("SOURCE_DESCRIPTION")
                .fill_null("")
                .str.contains(SOCIAL_CONTEXT_PATTERN)
            )
            .then(pl.lit("social_context"))
            .when(pl.col("SNOMED_SEMANTIC_TAG") == "situation")
            .then(pl.lit("history_or_status"))
            .when(pl.col("SNOMED_SEMANTIC_TAG") == "finding")
            .then(pl.lit("clinical_finding"))
            .when(pl.col("SNOMED_SEMANTIC_TAG") == "event")
            .then(pl.lit("clinical_event"))
            .when(pl.col("SNOMED_SEMANTIC_TAG") == "person")
            .then(pl.lit("social_context"))
            .when(pl.col("SNOMED_SEMANTIC_TAG") == "morphologic abnormality")
            .then(pl.lit("excluded_artifact"))
            .when(pl.col("SNOMED_SEMANTIC_TAG").is_null())
            .then(pl.lit("unclassified_snomed"))
            .otherwise(pl.lit("other_snomed"))
            .alias("EVENT_FAMILY")
        )
        .with_columns(
            (
                (pl.col("EVENT_FAMILY") == "diagnosis")
                & pl.col("HAS_ICD10CM_MAPPING").fill_null(False)
                & pl.col("ICD10CM_CODE").is_not_null()
            ).alias("INCLUDE_IN_MODEL")
        )
        .with_columns(
            pl.col("INCLUDE_IN_MODEL").alias("INCLUDE_IN_DIAGNOSIS_STREAM"),
            pl.when(pl.col("INCLUDE_IN_MODEL"))
            .then(pl.lit("ICD10CM"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_SYSTEM"),
            pl.when(pl.col("INCLUDE_IN_MODEL"))
            .then(pl.col("ICD10CM_CODE"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_CODE"),
            # No official ICD-10-CM description table is used in this stage.
            # Keep the source SNOMED label in SOURCE_DESCRIPTION rather than
            # presenting it as an ICD-10-CM description.
            pl.lit(None, dtype=pl.String).alias("NORMALIZED_DESCRIPTION"),
            pl.when(pl.col("INCLUDE_IN_MODEL"))
            .then(pl.lit("mapped"))
            .when(pl.col("EVENT_FAMILY") == "diagnosis")
            .then(pl.lit("unmapped"))
            .when(pl.col("EVENT_FAMILY") == "excluded_artifact")
            .then(pl.lit("excluded_artifact"))
            .otherwise(pl.lit("excluded_non_diagnosis"))
            .alias("ALIGNMENT_STATUS"),
            pl.when(pl.col("INCLUDE_IN_MODEL"))
            .then(pl.col("ICD10CM_MAPPING_METHOD"))
            .when(pl.col("EVENT_FAMILY") == "diagnosis")
            .then(pl.lit("no_icd10cm_mapping"))
            .when(pl.col("EVENT_FAMILY") == "excluded_artifact")
            .then(pl.lit("source_or_semantic_exclusion"))
            .otherwise(pl.lit("semantic_exclusion"))
            .alias("ALIGNMENT_METHOD"),
            pl.lit(None, dtype=pl.String).alias("ALIGNMENT_NOTE"),
            pl.lit(ALIGNMENT_SCHEMA_VERSION).alias("ALIGNMENT_SCHEMA_VERSION"),
        )
        .with_columns(
            pl.col("NORMALIZED_CODE").alias("CODE"),
            pl.col("NORMALIZED_SYSTEM").alias("SYSTEM"),
            pl.col("NORMALIZED_DESCRIPTION").alias("DESCRIPTION"),
        )
        .sort("_source_row_id")
        .drop("_source_row_id")
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    aligned.sink_parquet(temporary_path, compression="zstd")

    output = pl.scan_parquet(temporary_path)
    validation = (
        output
        .select(
            pl.len().alias("rows"),
            (
                pl.col("INCLUDE_IN_MODEL")
                & (
                    pl.col("SYSTEM").is_null()
                    | (pl.col("SYSTEM") != "ICD10CM")
                    | pl.col("CODE").is_null()
                )
            ).sum().alias("invalid_included_rows"),
            (
                ~pl.col("INCLUDE_IN_MODEL")
                & (
                    pl.col("SYSTEM").is_not_null()
                    | pl.col("CODE").is_not_null()
                    | pl.col("DESCRIPTION").is_not_null()
                )
            ).sum().alias("active_fields_on_excluded_rows"),
        )
        .collect()
        .row(0, named=True)
    )
    if int(validation["rows"]) != source_row_count:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Condition alignment changed the source row count: "
            f"{source_row_count:,} -> {int(validation['rows']):,}"
        )
    if int(validation["invalid_included_rows"]):
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Condition alignment produced included rows without valid ICD-10-CM codes"
        )
    if int(validation["active_fields_on_excluded_rows"]):
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Condition alignment exposed active code fields on excluded rows"
        )

    temporary_path.replace(output_path)
    output = pl.scan_parquet(output_path)

    totals = (
        output
        .select(
            pl.len().alias("condition_events"),
            pl.col("PATIENT").n_unique().alias("unique_patients"),
            pl.col("SOURCE_CODE").n_unique().alias("unique_source_codes"),
            pl.col("CODE").drop_nulls().n_unique().alias("unique_output_codes"),
            pl.col("INCLUDE_IN_MODEL").sum().alias("icd10cm_diagnosis_events"),
            (pl.col("EVENT_FAMILY") == "diagnosis").sum().alias("diagnosis_events"),
            pl.col("SNOMED_SEMANTIC_TAG").is_null().sum().alias("events_missing_triage"),
            (~pl.col("INCLUDE_IN_MODEL")).sum().alias("excluded_events"),
        )
        .collect()
    )
    family_summary = (
        output
        .group_by("EVENT_FAMILY", "SYSTEM", "INCLUDE_IN_MODEL")
        .agg(
            pl.len().alias("events"),
            pl.col("SOURCE_CODE").n_unique().alias("unique_source_codes"),
            pl.col("PATIENT").n_unique().alias("unique_patients"),
        )
        .sort("events", descending=True)
        .collect()
    )
    mapping_summary = (
        output
        .filter(pl.col("EVENT_FAMILY") == "diagnosis")
        .group_by("ALIGNMENT_STATUS", "ALIGNMENT_METHOD", "SYSTEM")
        .agg(
            pl.len().alias("events"),
            pl.col("SOURCE_CODE").n_unique().alias("unique_source_codes"),
        )
        .sort("events", descending=True)
        .collect()
    )
    missing_triage = (
        output
        .filter(pl.col("SNOMED_SEMANTIC_TAG").is_null())
        .group_by("SOURCE_CODE", "SOURCE_DESCRIPTION", "SOURCE_SYSTEM")
        .agg(pl.len().alias("events"))
        .sort("events", descending=True)
        .collect()
    )

    total_diagnoses = int(totals["diagnosis_events"][0])
    mapped_diagnoses = int(totals["icd10cm_diagnosis_events"][0])
    mapped_percent = (
        100.0 * mapped_diagnoses / total_diagnoses if total_diagnoses else 0.0
    )

    print()
    print("=== ALIGNED CONDITIONS ===")
    print(f"Input:                  {conditions_path}")
    print(f"Output:                 {output_path}")
    print(f"Condition events:       {int(totals['condition_events'][0]):,}")
    print(f"Unique patients:        {int(totals['unique_patients'][0]):,}")
    print(f"Unique source codes:    {int(totals['unique_source_codes'][0]):,}")
    print(f"Unique output codes:    {int(totals['unique_output_codes'][0]):,}")
    print(f"Diagnosis events:       {total_diagnoses:,}")
    print(f"ICD-10-CM diagnoses:    {mapped_diagnoses:,} ({mapped_percent:.1f}%)")
    print(f"Events missing triage:  {int(totals['events_missing_triage'][0]):,}")
    print(f"Excluded model events:  {int(totals['excluded_events'][0]):,}")
    print()
    print("=== EVENT FAMILIES ===")
    print(family_summary)
    print()
    print("=== DIAGNOSIS ALIGNMENT METHODS ===")
    print(mapping_summary)
    if not missing_triage.is_empty():
        print()
        print("=== CODES MISSING FROM TRIAGE ===")
        print(missing_triage)
    print()
    print(f"Wrote: {output_path}")

def ensure_project_root(root: Path) -> None:
    required = [
        root / "src" / "seek" / "alignment",
        root / "data" / "interim" / "synthea_parquet",
        root / "resources" / "snomed_ct_us",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise RuntimeError(
            "The selected project root is missing required paths:\n"
            f"{formatted}"
        )


def run_condition_alignment(
    project_root: Path,
    snomed_version: str,
    sizes: list[str],
    reference_size: str,
    rebuild_official_map: bool,
    keep_diagnostics: bool,
    minimum_event_coverage: float,
    verbose: bool,
) -> None:
    """Run the complete condition-alignment workflow."""

    root = project_root.resolve()
    ensure_project_root(root)

    print("=== CONDITION ALIGNMENT ===")
    print(f"Pipeline version: {PIPELINE_VERSION}")

    sizes = list(dict.fromkeys(sizes))
    if not sizes:
        raise ValueError("At least one dataset size must be provided.")

    snomed_root = (
        root / "resources" / "snomed_ct_us" / snomed_version
    )
    if not snomed_root.exists():
        raise FileNotFoundError(
            f"SNOMED release directory not found: {snomed_root}"
        )

    reference_conditions = (
        root
        / "data"
        / "interim"
        / "synthea_parquet"
        / reference_size
        / "conditions.parquet"
    )
    if not reference_conditions.exists():
        raise FileNotFoundError(
            f"Reference conditions file not found: {reference_conditions}"
        )

    condition_vocab_dir = (
        root / "data" / "interim" / "vocab" / "conditions"
    )
    official_map_dir = condition_vocab_dir / "official"
    diagnostics_dir = (
        root
        / "reports"
        / "alignment"
        / "_condition_alignment_work"
    )

    semantic_metadata_path = (
        condition_vocab_dir / "condition_code_semantics.parquet"
    )
    diagnosis_map_path = (
        condition_vocab_dir
        / "pragmatic_diagnosis_map_by_source.parquet"
    )
    diagnosis_summary_path = (
        condition_vocab_dir
        / "pragmatic_diagnosis_map_summary.csv"
    )

    condition_vocab_dir.mkdir(parents=True, exist_ok=True)
    official_map_dir.mkdir(parents=True, exist_ok=True)

    official_outputs = [
        official_map_dir / filename
        for filename in OFFICIAL_MAP_FILES
    ]
    official_map_complete = all(
        path.exists() for path in official_outputs
    )

    if rebuild_official_map or not official_map_complete:
        call_stage(
            build_official_map,
            verbose=verbose,
            snomed_root=snomed_root,
            output_dir=official_map_dir,
        )
        print("Official SNOMED map: built")
    else:
        print("Official SNOMED map: reused")

    if diagnostics_dir.exists():
        shutil.rmtree(diagnostics_dir)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    call_stage(
        assess_condition_coverage,
        verbose=verbose,
        conditions_path=reference_conditions,
        map_dir=official_map_dir,
        output_dir=diagnostics_dir,
    )
    reference_summary = (
        pl.scan_parquet(reference_conditions)
        .select(
            pl.len().alias("events"),
            pl.col("PATIENT").n_unique().alias("patients"),
            pl.col("CODE").n_unique().alias("codes"),
        )
        .collect()
        .row(0, named=True)
    )
    print(
        f"Reference dataset ({reference_size}): "
        f"{int(reference_summary['events']):,} events, "
        f"{int(reference_summary['patients']):,} patients, "
        f"{int(reference_summary['codes']):,} codes"
    )

    coverage_path = (
        diagnostics_dir
        / "snomed_icd10cm_coverage_by_code.parquet"
    )
    call_stage(
        build_condition_semantics,
        verbose=verbose,
        coverage_path=coverage_path,
        snomed_root=snomed_root,
        output_dir=diagnostics_dir,
    )

    generated_semantics = (
        diagnostics_dir
        / "snomed_condition_semantic_triage.parquet"
    )
    if not generated_semantics.exists():
        raise RuntimeError(
            "Semantic triage completed without producing the expected file: "
            f"{generated_semantics}"
        )

    shutil.copy2(generated_semantics, semantic_metadata_path)
    semantic_code_count = pl.read_parquet(
        semantic_metadata_path,
        columns=["snomed_code"],
    ).height
    print(f"Condition semantics: {semantic_code_count:,} codes")

    call_stage(
        build_heuristic_diagnosis_map,
        verbose=verbose,
        triage_path=semantic_metadata_path,
        full_map_path=(
            official_map_dir
            / "snomed_to_icd10cm_full_map.parquet"
        ),
        output_dir=condition_vocab_dir,
        minimum_event_coverage=minimum_event_coverage,
    )
    diagnosis_summary = summarize_diagnosis_map(diagnosis_map_path)
    print(
        "Diagnosis map: "
        f"{int(diagnosis_summary['mapped_disorder_codes']):,}/"
        f"{int(diagnosis_summary['disorder_codes']):,} codes, "
        f"{int(diagnosis_summary['mapped_disorder_events']):,}/"
        f"{int(diagnosis_summary['disorder_events']):,} events "
        f"({float(diagnosis_summary['mapped_event_percent']):.1f}%)"
    )

    aligned_outputs: list[str] = []
    for size in sizes:
        conditions_path = (
            root
            / "data"
            / "interim"
            / "synthea_parquet"
            / size
            / "conditions.parquet"
        )
        output_path = (
            root
            / "data"
            / "interim"
            / "EMR_aligned"
            / size
            / "conditions.parquet"
        )
        if not conditions_path.exists():
            raise FileNotFoundError(
                f"Conditions file for size '{size}' not found: "
                f"{conditions_path}"
            )

        call_stage(
            align_conditions,
            verbose=verbose,
            conditions_path=conditions_path,
            triage_path=semantic_metadata_path,
            diagnosis_map_path=diagnosis_map_path,
            output_path=output_path,
        )
        aligned_summary = summarize_aligned_conditions(output_path)
        print(
            f"{size}: "
            f"{int(aligned_summary['condition_events']):,} events, "
            f"{int(aligned_summary['mapped_diagnosis_events']):,}/"
            f"{int(aligned_summary['diagnosis_events']):,} ICD-10-CM diagnoses "
            f"({float(aligned_summary['mapped_diagnosis_percent']):.1f}%), "
            f"{int(aligned_summary['excluded_events']):,} excluded, "
            f"{int(aligned_summary['events_missing_triage']):,} missing triage"
        )
        aligned_outputs.append(str(output_path.relative_to(root)))

    if not keep_diagnostics:
        shutil.rmtree(diagnostics_dir)

    manifest = {
        "pipeline": "condition_alignment",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snomed_version": snomed_version,
        "reference_size": reference_size,
        "aligned_sizes": sizes,
        "inputs": {
            "snomed_root": str(snomed_root.relative_to(root)),
            "reference_conditions": str(
                reference_conditions.relative_to(root)
            ),
        },
        "outputs": {
            "official_map_dir": str(
                official_map_dir.relative_to(root)
            ),
            "condition_code_semantics": str(
                semantic_metadata_path.relative_to(root)
            ),
            "diagnosis_map": str(
                diagnosis_map_path.relative_to(root)
            ),
            "diagnosis_map_summary": str(
                diagnosis_summary_path.relative_to(root)
            ),
            "aligned_conditions": aligned_outputs,
        },
    }

    manifest_path = condition_vocab_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print("Status: complete")
    print(f"Manifest: {manifest_path.relative_to(root)}")
    if verbose:
        print("Canonical reusable artifacts:")
        print(f"  {semantic_metadata_path.relative_to(root)}")
        print(f"  {diagnosis_map_path.relative_to(root)}")
        print(f"  {diagnosis_summary_path.relative_to(root)}")
        for output in aligned_outputs:
            print(f"  {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and apply a pragmatic SNOMED-to-ICD-10-CM "
            "alignment for Synthea condition events."
        )
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run the complete condition-alignment pipeline.",
    )
    run_parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="SEEK repository root. Defaults to the current directory.",
    )
    run_parser.add_argument(
        "--snomed-version",
        default="20260301",
        help="Version directory under resources/snomed_ct_us.",
    )
    run_parser.add_argument(
        "--sizes",
        nargs="+",
        default=["small", "full"],
        help="Dataset sizes to align. Defaults to: small full.",
    )
    run_parser.add_argument(
        "--reference-size",
        default="full",
        help=(
            "Dataset used to define the shared condition-code universe. "
            "Defaults to full."
        ),
    )
    run_parser.add_argument(
        "--rebuild-official-map",
        action="store_true",
        help="Rebuild cached official SNOMED mapping tables.",
    )
    run_parser.add_argument(
        "--keep-diagnostics",
        action="store_true",
        help="Keep verbose coverage and semantic-triage reports.",
    )
    run_parser.add_argument(
        "--minimum-event-coverage",
        type=float,
        default=90.0,
        help="Warn if mapped disorder-event coverage falls below this value.",
    )
    run_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed diagnostic tables and intermediate paths.",
    )

    official_parser = subparsers.add_parser(
        "build-official-map",
        help="Build Parquet tables from the official SNOMED complex map.",
    )
    official_parser.add_argument(
        "--snomed-root",
        type=Path,
        required=True,
    )
    official_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    official_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed diagnostic tables and intermediate paths.",
    )

    assess_parser = subparsers.add_parser(
        "assess",
        help="Assess Synthea condition-code coverage in the official map.",
    )
    assess_parser.add_argument(
        "--conditions",
        type=Path,
        required=True,
    )
    assess_parser.add_argument(
        "--map-dir",
        type=Path,
        required=True,
    )
    assess_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    assess_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed diagnostic tables and intermediate paths.",
    )

    semantics_parser = subparsers.add_parser(
        "build-semantics",
        help="Enrich condition codes with SNOMED semantic metadata.",
    )
    semantics_parser.add_argument(
        "--coverage",
        type=Path,
        required=True,
    )
    semantics_parser.add_argument(
        "--snomed-root",
        type=Path,
        required=True,
    )
    semantics_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    semantics_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed diagnostic tables and intermediate paths.",
    )

    diagnosis_parser = subparsers.add_parser(
        "build-diagnosis-map",
        help="Build the heuristic SNOMED-disorder to ICD-10-CM map.",
    )
    diagnosis_parser.add_argument(
        "--triage",
        type=Path,
        required=True,
    )
    diagnosis_parser.add_argument(
        "--full-map",
        type=Path,
        required=True,
    )
    diagnosis_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    diagnosis_parser.add_argument(
        "--minimum-event-coverage",
        type=float,
        default=90.0,
    )
    diagnosis_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed diagnostic tables and intermediate paths.",
    )

    align_parser = subparsers.add_parser(
        "align",
        help="Apply semantic metadata and the diagnosis map to one dataset.",
    )
    align_parser.add_argument(
        "--conditions",
        type=Path,
        required=True,
    )
    align_parser.add_argument(
        "--triage",
        type=Path,
        required=True,
    )
    align_parser.add_argument(
        "--diagnosis-map",
        type=Path,
        required=True,
    )
    align_parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    align_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed diagnostic tables and intermediate paths.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        run_condition_alignment(
            project_root=args.project_root,
            snomed_version=args.snomed_version,
            sizes=args.sizes,
            reference_size=args.reference_size,
            rebuild_official_map=args.rebuild_official_map,
            keep_diagnostics=args.keep_diagnostics,
            minimum_event_coverage=args.minimum_event_coverage,
            verbose=args.verbose,
        )
    elif args.command == "build-official-map":
        call_stage(
            build_official_map,
            verbose=args.verbose,
            snomed_root=args.snomed_root,
            output_dir=args.output_dir,
        )
        print(f"Official map complete: {args.output_dir}")
    elif args.command == "assess":
        call_stage(
            assess_condition_coverage,
            verbose=args.verbose,
            conditions_path=args.conditions,
            map_dir=args.map_dir,
            output_dir=args.output_dir,
        )
        print(f"Coverage assessment complete: {args.output_dir}")
    elif args.command == "build-semantics":
        call_stage(
            build_condition_semantics,
            verbose=args.verbose,
            coverage_path=args.coverage,
            snomed_root=args.snomed_root,
            output_dir=args.output_dir,
        )
        print(f"Condition semantics complete: {args.output_dir}")
    elif args.command == "build-diagnosis-map":
        call_stage(
            build_heuristic_diagnosis_map,
            verbose=args.verbose,
            triage_path=args.triage,
            full_map_path=args.full_map,
            output_dir=args.output_dir,
            minimum_event_coverage=args.minimum_event_coverage,
        )
        print(f"Diagnosis map complete: {args.output_dir}")
    elif args.command == "align":
        call_stage(
            align_conditions,
            verbose=args.verbose,
            conditions_path=args.conditions,
            triage_path=args.triage,
            diagnosis_map_path=args.diagnosis_map,
            output_path=args.output,
        )
        summary = summarize_aligned_conditions(args.output)
        print(
            f"Alignment complete: {args.output} "
            f"({int(summary['condition_events']):,} events, "
            f"{float(summary['mapped_diagnosis_percent']):.1f}% diagnoses mapped)"
        )
    else:
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()