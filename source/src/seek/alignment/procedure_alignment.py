from __future__ import annotations

"""Pragmatic Synthea procedure alignment pipeline.

Normal use:
    python src/seek/alignment/procedure_alignment.py run --sizes small full

The pipeline uses:
    * the local SNOMED CT US Edition release for semantic validation
    * an Athena vocabulary download for CPT4-to-SNOMED relationships
    * an optional reviewed override CSV

It deliberately favors a simple, reproducible mapping over billing-grade
coding accuracy. Unmapped active non-dental procedures remain in the coverage
denominator. Dental procedures are reported separately, and multi-code reviewed
overrides are represented as pipe-delimited CPT combinations.
"""

import argparse
import csv
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import polars as pl


LOGGER = logging.getLogger(__name__)
PIPELINE_VERSION = "2026-07-28-direct-schema-v1"
ALIGNMENT_SCHEMA_VERSION = "1.0"
BUILD_MARKER = "SEEK_PROCEDURE_ALIGNMENT_DIRECT_SCHEMA_V1_20260728"

FSN_TYPE_ID = "900000000000003001"
CPT_CODE_PATTERN = re.compile(r"^[0-9A-Z]{5}$")
CPT_CATEGORY_I_PATTERN = re.compile(r"^[0-9]{5}$")
CPT_CATEGORY_II_PATTERN = re.compile(r"^[0-9]{4}F$")
CPT_CATEGORY_III_PATTERN = re.compile(r"^[0-9]{4}T$")
CPT_PLA_PATTERN = re.compile(r"^[0-9]{4}U$")

ATHENA_SNOMED_VOCABULARIES = {"SNOMED"}
ATHENA_CPT_VOCABULARIES = {"CPT4"}
ACTIVE_INVALID_REASON_VALUES = {None, ""}

# Conservative description-based dental classifier. Explicit override rows can
# force a dental exclusion or, when action=map, retain a reviewed CPT mapping.
DENTAL_PROCEDURE_PATTERN = (
    r"(?i)\b(?:dental|dentistry|dentur\w*|prosthodont\w*|orthodont\w*|"
    r"endodont\w*|tooth|teeth|gingiv\w*|periodont\w*|subgingival|"
    r"supragingival|bitewing|oral health|fluoride treatment|root canal)\b"
)

OVERRIDE_ACTION_MAP = "map"
CPT_COMBINATION_DELIMITER = "|"
OVERRIDE_ACTION_EXCLUDE_DENTAL = "exclude_dental"
VALID_OVERRIDE_ACTIONS = {
    OVERRIDE_ACTION_MAP,
    OVERRIDE_ACTION_EXCLUDE_DENTAL,
}

# Athena stores the useful CPT4/SNOMED crosswalk in dedicated relationship
# types, in addition to generic OMOP mapping relationships.  Each tuple is:
# (relationship_id, concept_id_1 vocabulary, concept_id_2 vocabulary,
#  mapping basis label, precedence rank).
ATHENA_CPT_SNOMED_RELATIONSHIPS = (
    ("CPT4 - SNOMED eq", "CPT4", "SNOMED", "athena_equivalent", 0),
    ("SNOMED - CPT4 eq", "SNOMED", "CPT4", "athena_equivalent", 0),
    ("CPT4 - SNOMED cat", "CPT4", "SNOMED", "athena_category", 1),
    ("SNOMED cat - CPT4", "SNOMED", "CPT4", "athena_category", 1),
    ("Maps to", "CPT4", "SNOMED", "athena_reverse_maps_to", 2),
    ("Mapped from", "SNOMED", "CPT4", "athena_mapped_from", 2),
)

REQUIRED_CONCEPT_COLUMNS = {
    "concept_id",
    "concept_name",
    "domain_id",
    "vocabulary_id",
    "concept_class_id",
    "standard_concept",
    "concept_code",
    "valid_start_date",
    "valid_end_date",
    "invalid_reason",
}

REQUIRED_RELATIONSHIP_COLUMNS = {
    "concept_id_1",
    "concept_id_2",
    "relationship_id",
    "valid_start_date",
    "valid_end_date",
    "invalid_reason",
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def normalize_code(value: Any) -> str:
    """Normalize codes read through CSV/Parquet without changing semantics."""
    if value is None:
        return ""
    return re.sub(r"\.0$", "", str(value).strip())


def require_columns(
    columns: Iterable[str],
    required: set[str],
    label: str,
) -> None:
    missing = required - set(columns)
    if missing:
        raise RuntimeError(f"{label} is missing required columns: {sorted(missing)}")


def find_one(root: Path, pattern: str) -> Path:
    matches = list(root.glob(pattern))
    if len(matches) != 1:
        formatted = "\n".join(f"  {path}" for path in matches)
        raise RuntimeError(
            f"Expected exactly one file matching:\n  {pattern}\n"
            f"Found {len(matches)}:\n{formatted}"
        )
    return matches[0]


def detect_separator(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        first_line = handle.readline()
    return "\t" if first_line.count("\t") > first_line.count(",") else ","


def read_header(path: Path, separator: str) -> list[str]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return next(csv.reader(handle, delimiter=separator))


def read_rf2(path: Path) -> pl.DataFrame:
    return pl.read_csv(
        path,
        separator="\t",
        quote_char=None,
        infer_schema_length=0,
        null_values=[""],
        encoding="utf8-lossy",
    )


def is_active_expr(column: str = "invalid_reason") -> pl.Expr:
    return pl.col(column).is_null() | (pl.col(column).cast(pl.String) == "")


def cpt_category_rank(code: str) -> int:
    code = code.upper().strip()
    if CPT_CATEGORY_I_PATTERN.fullmatch(code):
        return 0
    if CPT_CATEGORY_II_PATTERN.fullmatch(code):
        return 1
    if CPT_CATEGORY_III_PATTERN.fullmatch(code):
        return 2
    if CPT_PLA_PATTERN.fullmatch(code):
        return 3
    if CPT_CODE_PATTERN.fullmatch(code):
        return 4
    return 9


def configure_logging(*, verbose: bool, quiet: bool) -> None:
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )


# ---------------------------------------------------------------------------
# Source data and SNOMED semantic metadata
# ---------------------------------------------------------------------------


def read_procedures(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    procedures = pl.read_parquet(path)
    require_columns(
        procedures.columns,
        {"START", "PATIENT", "ENCOUNTER", "SYSTEM", "CODE", "DESCRIPTION"},
        "Synthea procedures",
    )

    return procedures.with_columns(
        pl.col("CODE")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace(r"\.0$", "")
        .alias("CODE"),
        pl.col("SYSTEM").cast(pl.String).alias("SYSTEM"),
        pl.col("DESCRIPTION").cast(pl.String).alias("DESCRIPTION"),
    )


def summarize_source_codes(procedures: pl.DataFrame) -> pl.DataFrame:
    return (
        procedures
        .filter(pl.col("CODE").is_not_null() & (pl.col("CODE") != ""))
        .group_by("CODE")
        .agg(
            pl.len().alias("procedure_event_count"),
            pl.col("PATIENT").n_unique().alias("patient_count"),
            pl.col("DESCRIPTION").drop_nulls().first().alias("synthea_description"),
            pl.col("DESCRIPTION").drop_nulls().n_unique().alias("description_count"),
            pl.col("SYSTEM").drop_nulls().first().alias("source_system"),
        )
        .rename({"CODE": "snomed_code"})
        .sort("procedure_event_count", descending=True)
    )


def build_procedure_semantics(
    source_codes: pl.DataFrame,
    snomed_root: Path,
) -> pl.DataFrame:
    concept_path = find_one(
        snomed_root,
        "Snapshot/Terminology/sct2_Concept_Snapshot_*.txt",
    )
    description_path = find_one(
        snomed_root,
        "Snapshot/Terminology/sct2_Description_Snapshot-en_*.txt",
    )

    dataset_codes = set(
        source_codes.get_column("snomed_code")
        .drop_nulls()
        .cast(pl.String)
        .to_list()
    )

    concepts = (
        read_rf2(concept_path)
        .filter(pl.col("id").is_in(dataset_codes))
        .select(
            pl.col("id").alias("snomed_code"),
            (pl.col("active") == "1").alias("snomed_active"),
            pl.col("effectiveTime").alias("snomed_effective_time"),
            pl.col("moduleId").alias("snomed_module_id"),
        )
    )

    fsn = (
        read_rf2(description_path)
        .filter(
            pl.col("conceptId").is_in(dataset_codes)
            & (pl.col("typeId") == FSN_TYPE_ID)
        )
        .with_columns((pl.col("active") == "1").alias("_description_active"))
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

    return (
        source_codes
        .join(concepts, on="snomed_code", how="left")
        .join(fsn, on="snomed_code", how="left")
        .with_columns(
            pl.concat_str(
                [
                    pl.col("synthea_description").fill_null(""),
                    pl.col("snomed_fsn").fill_null(""),
                ],
                separator=" ",
            ).alias("_dental_text"),
            (
                (pl.col("semantic_tag") == "procedure")
                & pl.col("snomed_active").fill_null(False)
            ).alias("is_active_snomed_procedure"),
        )
        .with_columns(
            pl.col("_dental_text")
            .str.contains(DENTAL_PROCEDURE_PATTERN)
            .fill_null(False)
            .alias("is_dental_procedure")
        )
        .with_columns(
            pl.when(pl.col("is_dental_procedure"))
            .then(pl.lit("dental_procedure"))
            .when(pl.col("semantic_tag") == "procedure")
            .then(pl.lit("procedure"))
            .when(pl.col("semantic_tag").is_null())
            .then(pl.lit("unclassified_snomed"))
            .otherwise(pl.lit("nonprocedure_snomed"))
            .alias("event_family"),
            (
                pl.col("is_active_snomed_procedure")
                & ~pl.col("is_dental_procedure")
            ).alias("eligible_for_cpt_mapping"),
            pl.when(pl.col("is_dental_procedure"))
            .then(pl.lit("dental_procedure"))
            .when(~pl.col("is_active_snomed_procedure"))
            .then(pl.lit("not_active_snomed_procedure"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("exclusion_reason"),
        )
        .drop("_dental_text")
        .sort("procedure_event_count", descending=True)
    )


# ---------------------------------------------------------------------------
# Athena vocabulary parsing and mapping
# ---------------------------------------------------------------------------


def normalize_athena_columns(frame: pl.DataFrame) -> pl.DataFrame:
    rename_map = {name: name.strip().lower() for name in frame.columns}
    return frame.rename(rename_map)


def read_athena_file(
    path: Path,
    required_columns: set[str],
) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    separator = detect_separator(path)
    header = read_header(path, separator)
    header_lookup = {name.strip().lower(): name for name in header if name.strip()}
    missing = required_columns - set(header_lookup)
    if missing:
        raise RuntimeError(f"{path} is missing required columns: {sorted(missing)}")

    selected = [header_lookup[name] for name in sorted(required_columns)]
    frame = pl.read_csv(
        path,
        separator=separator,
        columns=selected,
        quote_char=None,
        infer_schema_length=0,
        null_values=[""],
        truncate_ragged_lines=True,
        encoding="utf8-lossy",
    )
    return normalize_athena_columns(frame)


def load_athena_concepts(athena_dir: Path) -> pl.DataFrame:
    general_path = athena_dir / "CONCEPT.csv"
    cpt_path = athena_dir / "CONCEPT_CPT4.csv"

    frames: list[pl.DataFrame] = []

    if general_path.exists():
        general = read_athena_file(general_path, REQUIRED_CONCEPT_COLUMNS)
        general = general.with_columns(pl.lit(1).alias("_source_priority"))
        frames.append(general)

    if cpt_path.exists():
        cpt = read_athena_file(cpt_path, REQUIRED_CONCEPT_COLUMNS)
        cpt = cpt.with_columns(pl.lit(0).alias("_source_priority"))
        frames.append(cpt)

    if not frames:
        raise FileNotFoundError(
            f"Neither CONCEPT.csv nor CONCEPT_CPT4.csv was found in {athena_dir}"
        )

    concepts = pl.concat(frames, how="diagonal_relaxed")

    # CPT4 content may appear in both files. Prefer the dedicated licensed file,
    # then prefer rows with a populated concept name.
    concepts = (
        concepts
        .with_columns(
            pl.col("concept_id").cast(pl.Int64, strict=False),
            pl.col("concept_code").cast(pl.String).str.strip_chars(),
            pl.col("concept_name").cast(pl.String).str.strip_chars(),
            pl.col("vocabulary_id").cast(pl.String).str.strip_chars(),
            pl.col("domain_id").cast(pl.String).str.strip_chars(),
            pl.col("concept_class_id").cast(pl.String).str.strip_chars(),
            pl.col("standard_concept").cast(pl.String).str.strip_chars(),
            pl.col("invalid_reason").cast(pl.String).str.strip_chars(),
            pl.col("concept_name").is_null().cast(pl.Int8).alias("_name_missing"),
        )
        .filter(pl.col("concept_id").is_not_null())
        .sort(["concept_id", "_source_priority", "_name_missing"])
        .unique(subset=["concept_id"], keep="first")
        .drop("_source_priority", "_name_missing")
    )

    return concepts


def load_athena_relationships(athena_dir: Path) -> pl.DataFrame:
    path = athena_dir / "CONCEPT_RELATIONSHIP.csv"
    relationships = read_athena_file(path, REQUIRED_RELATIONSHIP_COLUMNS)

    return relationships.with_columns(
        pl.col("concept_id_1").cast(pl.Int64, strict=False),
        pl.col("concept_id_2").cast(pl.Int64, strict=False),
        pl.col("relationship_id").cast(pl.String).str.strip_chars(),
        pl.col("invalid_reason").cast(pl.String).str.strip_chars(),
    ).filter(
        pl.col("concept_id_1").is_not_null()
        & pl.col("concept_id_2").is_not_null()
        & is_active_expr()
    )


def build_athena_candidates(
    semantics: pl.DataFrame,
    concepts: pl.DataFrame,
    relationships: pl.DataFrame,
) -> pl.DataFrame:
    eligible_codes = semantics.filter(pl.col("eligible_for_cpt_mapping")).select(
        "snomed_code",
        "synthea_description",
        "snomed_fsn",
        "procedure_event_count",
        "patient_count",
    )

    active_concepts = concepts.filter(is_active_expr())

    snomed_concepts = (
        active_concepts
        .filter(pl.col("vocabulary_id").is_in(sorted(ATHENA_SNOMED_VOCABULARIES)))
        .select(
            pl.col("concept_id").alias("snomed_concept_id"),
            pl.col("concept_code").alias("snomed_code"),
            pl.col("concept_name").alias("athena_snomed_name"),
            pl.col("domain_id").alias("snomed_domain_id"),
        )
        .join(eligible_codes, on="snomed_code", how="inner")
        .unique(subset=["snomed_concept_id"], keep="first")
    )

    cpt_concepts = (
        active_concepts
        .filter(pl.col("vocabulary_id").is_in(sorted(ATHENA_CPT_VOCABULARIES)))
        .filter(pl.col("concept_code").str.contains(r"^[0-9A-Z]{5}$"))
        .select(
            pl.col("concept_id").alias("cpt_concept_id"),
            pl.col("concept_code").str.to_uppercase().alias("cpt_code"),
            pl.col("concept_name").alias("cpt_name"),
            pl.col("domain_id").alias("cpt_domain_id"),
            pl.col("concept_class_id").alias("cpt_concept_class_id"),
            pl.col("standard_concept").alias("cpt_standard_concept"),
        )
        .with_columns(
            pl.when(pl.col("cpt_name").is_null() | (pl.col("cpt_name") == ""))
            .then(pl.concat_str([pl.lit("CPT "), pl.col("cpt_code")]))
            .otherwise(pl.col("cpt_name"))
            .alias("cpt_name")
        )
        .unique(subset=["cpt_concept_id"], keep="first")
    )

    relationship_frames: list[pl.DataFrame] = []

    for (
        relationship_id,
        vocabulary_1,
        vocabulary_2,
        mapping_basis,
        mapping_basis_rank,
    ) in ATHENA_CPT_SNOMED_RELATIONSHIPS:
        selected_relationships = relationships.filter(
            pl.col("relationship_id") == relationship_id
        )

        if vocabulary_1 == "CPT4" and vocabulary_2 == "SNOMED":
            frame = selected_relationships.select(
                pl.col("concept_id_1").alias("cpt_concept_id"),
                pl.col("concept_id_2").alias("snomed_concept_id"),
                pl.col("relationship_id").alias("athena_relationship_id"),
            )
        elif vocabulary_1 == "SNOMED" and vocabulary_2 == "CPT4":
            frame = selected_relationships.select(
                pl.col("concept_id_1").alias("snomed_concept_id"),
                pl.col("concept_id_2").alias("cpt_concept_id"),
                pl.col("relationship_id").alias("athena_relationship_id"),
            )
        else:  # Defensive guard if a mapping specification is edited later.
            raise RuntimeError(
                "Unsupported Athena relationship orientation: "
                f"{vocabulary_1} -> {vocabulary_2}"
            )

        relationship_frames.append(
            frame
            .join(snomed_concepts, on="snomed_concept_id", how="inner")
            .join(cpt_concepts, on="cpt_concept_id", how="inner")
            .with_columns(
                pl.lit(mapping_basis).alias("mapping_basis"),
                pl.lit(mapping_basis_rank).alias("mapping_basis_rank"),
            )
        )

    columns = [
        "snomed_code",
        "snomed_concept_id",
        "athena_snomed_name",
        "snomed_domain_id",
        "synthea_description",
        "snomed_fsn",
        "procedure_event_count",
        "patient_count",
        "cpt_concept_id",
        "cpt_code",
        "cpt_name",
        "cpt_domain_id",
        "cpt_concept_class_id",
        "cpt_standard_concept",
        "athena_relationship_id",
        "mapping_basis",
        "mapping_basis_rank",
    ]

    candidates = pl.concat(
        [frame.select(columns) for frame in relationship_frames],
        how="diagonal_relaxed",
    )

    if candidates.is_empty():
        return pl.DataFrame(
            schema={
                "snomed_code": pl.String,
                "snomed_concept_id": pl.Int64,
                "synthea_description": pl.String,
                "snomed_fsn": pl.String,
                "procedure_event_count": pl.Int64,
                "patient_count": pl.Int64,
                "cpt_concept_id": pl.Int64,
                "cpt_code": pl.String,
                "cpt_name": pl.String,
                "athena_relationship_id": pl.String,
                "mapping_basis": pl.String,
                "mapping_basis_rank": pl.Int64,
                "cpt_category_rank": pl.Int64,
            }
        )

    rank_map = {
        code: cpt_category_rank(code)
        for code in candidates.get_column("cpt_code").unique().to_list()
    }

    return (
        candidates
        .with_columns(
            pl.col("cpt_code")
            .replace_strict(rank_map, default=9, return_dtype=pl.Int64)
            .alias("cpt_category_rank")
        )
        .sort(
            [
                "snomed_code",
                "cpt_code",
                "mapping_basis_rank",
                "athena_relationship_id",
                "cpt_concept_id",
            ]
        )
        .unique(subset=["snomed_code", "cpt_code"], keep="first")
        .sort(
            [
                "snomed_code",
                "mapping_basis_rank",
                "cpt_category_rank",
                "cpt_code",
            ]
        )
    )


# ---------------------------------------------------------------------------
# Overrides and deterministic map selection
# ---------------------------------------------------------------------------


def split_cpt_combination(value: str) -> list[str]:
    """Split a reviewed CPT override into one or more normalized components."""
    return [
        component.strip().upper()
        for component in value.split(CPT_COMBINATION_DELIMITER)
        if component.strip()
    ]


def load_overrides(path: Path | None) -> pl.DataFrame:
    schema = {
        "snomed_code": pl.String,
        "action": pl.String,
        "cpt_code": pl.String,
        "cpt_name": pl.String,
        "note": pl.String,
    }

    if path is None:
        return pl.DataFrame(schema=schema)
    if not path.exists():
        raise FileNotFoundError(f"Procedure override file not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        required = {"snomed_code", "cpt_code", "cpt_name", "note"}
        missing = required - fieldnames
        if missing:
            raise ValueError(f"Override file missing columns: {sorted(missing)}")

        # Backward compatibility: old files without an action column are
        # interpreted as mapping overrides.
        has_action_column = "action" in fieldnames

        rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            snomed_code = normalize_code(row.get("snomed_code"))
            action = str(row.get("action") or "").strip().lower()
            if not has_action_column or not action:
                action = OVERRIDE_ACTION_MAP

            cpt_code_raw = str(row.get("cpt_code") or "").strip()
            cpt_name_raw = str(row.get("cpt_name") or "").strip()
            cpt_codes = split_cpt_combination(cpt_code_raw)
            cpt_names = [
                component.strip()
                for component in cpt_name_raw.split(CPT_COMBINATION_DELIMITER)
                if component.strip()
            ]
            note = str(row.get("note") or "").strip()

            if not any([snomed_code, cpt_code_raw, cpt_name_raw, note]):
                continue
            if not snomed_code:
                raise ValueError(f"Missing snomed_code at override row {row_number}")
            if action not in VALID_OVERRIDE_ACTIONS:
                raise ValueError(
                    f"Invalid action {action!r} at override row {row_number}; "
                    f"expected one of {sorted(VALID_OVERRIDE_ACTIONS)}"
                )
            if action == OVERRIDE_ACTION_MAP:
                if not cpt_codes:
                    raise ValueError(f"Missing CPT code at override row {row_number}")
                invalid_codes = [
                    code for code in cpt_codes
                    if not CPT_CODE_PATTERN.fullmatch(code)
                ]
                if invalid_codes:
                    raise ValueError(
                        f"Invalid CPT code(s) {invalid_codes!r} "
                        f"at override row {row_number}"
                    )
                if not cpt_names:
                    raise ValueError(f"Missing cpt_name at override row {row_number}")
                if len(cpt_names) not in {1, len(cpt_codes)}:
                    raise ValueError(
                        "Multi-code override names must contain either one "
                        "combined label or one pipe-delimited name per CPT code "
                        f"at override row {row_number}"
                    )
                cpt_code = CPT_COMBINATION_DELIMITER.join(cpt_codes)
                cpt_name = CPT_COMBINATION_DELIMITER.join(cpt_names)
            else:
                cpt_code = ""
                cpt_name = ""

            if snomed_code in seen:
                raise ValueError(
                    f"Duplicate procedure override for SNOMED {snomed_code}"
                )

            seen.add(snomed_code)
            rows.append(
                {
                    "snomed_code": snomed_code,
                    "action": action,
                    "cpt_code": cpt_code,
                    "cpt_name": cpt_name,
                    "note": note,
                }
            )

    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)

def validate_overrides(
    overrides: pl.DataFrame,
    semantics: pl.DataFrame,
    concepts: pl.DataFrame,
) -> None:
    if overrides.is_empty():
        return

    dataset_codes = set(semantics.get_column("snomed_code").to_list())
    unused = sorted(set(overrides.get_column("snomed_code").to_list()) - dataset_codes)
    if unused:
        LOGGER.warning(
            "Procedure overrides not present in the reference dataset: %s",
            ", ".join(unused),
        )

    mapped_overrides = overrides.filter(pl.col("action") == OVERRIDE_ACTION_MAP)
    if mapped_overrides.is_empty():
        return

    active_cpt_codes = set(
        concepts
        .filter(is_active_expr())
        .filter(pl.col("vocabulary_id").is_in(sorted(ATHENA_CPT_VOCABULARIES)))
        .get_column("concept_code")
        .drop_nulls()
        .cast(pl.String)
        .str.to_uppercase()
        .to_list()
    )
    override_components = {
        code
        for value in mapped_overrides.get_column("cpt_code").to_list()
        for code in split_cpt_combination(str(value))
    }
    absent = sorted(override_components - active_cpt_codes)
    if absent:
        LOGGER.warning(
            "Override CPT codes absent from the selected Athena release: %s",
            ", ".join(absent),
        )


def build_selected_map(
    semantics: pl.DataFrame,
    candidates: pl.DataFrame,
    overrides: pl.DataFrame,
) -> pl.DataFrame:
    if candidates.is_empty():
        candidate_summary = pl.DataFrame(
            schema={
                "snomed_code": pl.String,
                "candidate_count": pl.Int64,
                "selected_cpt_concept_id": pl.Int64,
                "selected_cpt_code": pl.String,
                "selected_cpt_name": pl.String,
                "selected_mapping_basis": pl.String,
                "selected_athena_relationship_id": pl.String,
                "selected_cpt_category_rank": pl.Int64,
            }
        )
    else:
        candidate_summary = (
            candidates
            .sort(
                [
                    "snomed_code",
                    "mapping_basis_rank",
                    "cpt_category_rank",
                    "cpt_code",
                    "cpt_concept_id",
                ]
            )
            .group_by("snomed_code", maintain_order=True)
            .agg(
                pl.col("cpt_code").n_unique().alias("candidate_count"),
                pl.col("cpt_concept_id").first().alias("selected_cpt_concept_id"),
                pl.col("cpt_code").first().alias("selected_cpt_code"),
                pl.col("cpt_name").first().alias("selected_cpt_name"),
                pl.col("mapping_basis").first().alias("selected_mapping_basis"),
                pl.col("athena_relationship_id")
                .first()
                .alias("selected_athena_relationship_id"),
                pl.col("cpt_category_rank")
                .first()
                .alias("selected_cpt_category_rank"),
            )
        )

    overrides_for_join = overrides.rename(
        {
            "action": "override_action",
            "cpt_code": "override_cpt_code",
            "cpt_name": "override_cpt_name",
            "note": "override_note",
        }
    )

    result = (
        semantics
        .join(candidate_summary, on="snomed_code", how="left")
        .join(overrides_for_join, on="snomed_code", how="left")
        .with_columns(pl.col("candidate_count").fill_null(0))
        .with_columns(
            (
                (pl.col("override_action") == OVERRIDE_ACTION_EXCLUDE_DENTAL)
                | (
                    pl.col("is_dental_procedure")
                    & (pl.col("override_action") != OVERRIDE_ACTION_MAP)
                        .fill_null(True)
                )
            ).alias("effective_dental_exclusion"),
            (
                pl.col("is_active_snomed_procedure")
                & (
                    (~pl.col("is_dental_procedure"))
                    | (pl.col("override_action") == OVERRIDE_ACTION_MAP)
                )
                & (
                    (pl.col("override_action") != OVERRIDE_ACTION_EXCLUDE_DENTAL)
                    .fill_null(True)
                )
            ).alias("effective_cpt_eligibility"),
        )
        .with_columns(
            pl.when(pl.col("effective_dental_exclusion"))
            .then(pl.lit("dental_procedure"))
            .when(
                pl.col("is_dental_procedure")
                & (pl.col("override_action") == OVERRIDE_ACTION_MAP)
            )
            .then(pl.lit("procedure"))
            .otherwise(pl.col("event_family"))
            .alias("event_family"),
            pl.col("effective_cpt_eligibility").alias("eligible_for_cpt_mapping"),
            pl.when(pl.col("effective_dental_exclusion"))
            .then(pl.lit("dental_procedure"))
            .when(pl.col("override_action") == OVERRIDE_ACTION_MAP)
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(pl.col("exclusion_reason"))
            .alias("exclusion_reason"),
            pl.when(pl.col("effective_dental_exclusion"))
            .then(pl.lit(None, dtype=pl.String))
            .when(pl.col("override_action") == OVERRIDE_ACTION_MAP)
            .then(pl.col("override_cpt_code"))
            .otherwise(pl.col("selected_cpt_code"))
            .alias("cpt_code"),
            pl.when(pl.col("effective_dental_exclusion"))
            .then(pl.lit(None, dtype=pl.String))
            .when(pl.col("override_action") == OVERRIDE_ACTION_MAP)
            .then(pl.col("override_cpt_name"))
            .otherwise(pl.col("selected_cpt_name"))
            .alias("cpt_name"),
            pl.when(pl.col("effective_dental_exclusion"))
            .then(pl.lit(None, dtype=pl.Int64))
            .when(pl.col("override_action") == OVERRIDE_ACTION_MAP)
            .then(pl.lit(None, dtype=pl.Int64))
            .otherwise(pl.col("selected_cpt_concept_id"))
            .alias("cpt_concept_id"),
        )
        .with_columns(
            pl.when(pl.col("cpt_code").is_not_null())
            .then(
                pl.col("cpt_code").str.count_matches(r"\|") + 1
            )
            .otherwise(pl.lit(0))
            .cast(pl.Int64)
            .alias("cpt_component_count")
        )
        .with_columns(
            pl.when(pl.col("effective_dental_exclusion"))
            .then(pl.lit("excluded_dental"))
            .when(~pl.col("is_active_snomed_procedure"))
            .then(pl.lit("excluded_nonprocedure"))
            .when(
                (pl.col("override_action") == OVERRIDE_ACTION_MAP)
                & (pl.col("cpt_component_count") > 1)
            )
            .then(pl.lit("mapped_override_multi"))
            .when(pl.col("override_action") == OVERRIDE_ACTION_MAP)
            .then(pl.lit("mapped_override"))
            .when(pl.col("selected_cpt_code").is_null())
            .then(pl.lit("unmapped"))
            .when(pl.col("candidate_count") == 1)
            .then(pl.lit("mapped_unique"))
            .otherwise(pl.lit("mapped_fallback"))
            .alias("mapping_status"),
            pl.when(pl.col("effective_dental_exclusion"))
            .then(pl.lit("dental_exclusion"))
            .when(~pl.col("is_active_snomed_procedure"))
            .then(pl.lit("semantic_exclusion"))
            .when(
                (pl.col("override_action") == OVERRIDE_ACTION_MAP)
                & (pl.col("cpt_component_count") > 1)
            )
            .then(pl.lit("override_multi"))
            .when(pl.col("override_action") == OVERRIDE_ACTION_MAP)
            .then(pl.lit("override"))
            .when(pl.col("selected_cpt_code").is_not_null())
            .then(pl.col("selected_mapping_basis"))
            .otherwise(pl.lit("snomed_only_no_cpt_mapping"))
            .alias("mapping_method"),
        )
        .with_columns(
            (
                pl.col("eligible_for_cpt_mapping")
                & pl.col("cpt_code").is_not_null()
            ).alias("include_in_procedure_stream"),
            (
                pl.col("eligible_for_cpt_mapping")
                & pl.col("cpt_code").is_not_null()
            ).alias("include_in_model"),
        )
        .select(
            "snomed_code",
            "source_system",
            "synthea_description",
            "description_count",
            "procedure_event_count",
            "patient_count",
            "snomed_fsn",
            "semantic_tag",
            "snomed_active",
            "snomed_effective_time",
            "snomed_module_id",
            "event_family",
            "is_active_snomed_procedure",
            "is_dental_procedure",
            "eligible_for_cpt_mapping",
            "exclusion_reason",
            "cpt_code",
            "cpt_name",
            "cpt_concept_id",
            "cpt_component_count",
            "candidate_count",
            "mapping_status",
            "mapping_method",
            "selected_cpt_category_rank",
            "override_action",
            "override_note",
            "include_in_procedure_stream",
            "include_in_model",
        )
        .sort("procedure_event_count", descending=True)
    )

    return result


# ---------------------------------------------------------------------------
# Event alignment and reporting
# ---------------------------------------------------------------------------


def align_events(procedures: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    """Apply the shared SNOMED-to-CPT map and emit the final schema directly."""
    source_rows = procedures.height
    map_for_join = mapping.select(
        pl.col("snomed_code").alias("SOURCE_CODE"),
        pl.col("snomed_fsn").alias("SNOMED_FSN"),
        pl.col("semantic_tag").alias("SNOMED_SEMANTIC_TAG"),
        pl.col("snomed_active").alias("SNOMED_ACTIVE"),
        pl.col("event_family").alias("EVENT_FAMILY"),
        pl.col("is_dental_procedure").alias("IS_DENTAL_PROCEDURE"),
        pl.col("exclusion_reason").alias("EXCLUSION_REASON"),
        "cpt_code",
        "cpt_name",
        "cpt_concept_id",
        "cpt_component_count",
        "candidate_count",
        "mapping_status",
        "mapping_method",
        "override_action",
        "override_note",
        "include_in_procedure_stream",
        "include_in_model",
    )

    aligned = (
        procedures
        .with_row_index("_source_row_id")
        .with_columns(
            pl.col("CODE").cast(pl.String).str.strip_chars().alias("SOURCE_CODE"),
            pl.col("SYSTEM").cast(pl.String).alias("SOURCE_SYSTEM"),
            pl.col("DESCRIPTION").cast(pl.String).alias("SOURCE_DESCRIPTION"),
        )
        .join(map_for_join, on="SOURCE_CODE", how="left")
        .with_columns(
            pl.col("include_in_procedure_stream")
            .fill_null(False)
            .alias("INCLUDE_IN_PROCEDURE_STREAM"),
            pl.col("include_in_model").fill_null(False).alias("INCLUDE_IN_MODEL"),
        )
        .with_columns(
            pl.when(
                pl.col("INCLUDE_IN_PROCEDURE_STREAM")
                & (pl.col("cpt_component_count").fill_null(0) > 1)
            )
            .then(pl.lit("CPT_COMBO"))
            .when(pl.col("INCLUDE_IN_PROCEDURE_STREAM"))
            .then(pl.lit("CPT"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_SYSTEM"),
            pl.when(pl.col("INCLUDE_IN_PROCEDURE_STREAM"))
            .then(pl.col("cpt_code"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_CODE"),
            pl.when(pl.col("INCLUDE_IN_PROCEDURE_STREAM"))
            .then(pl.col("cpt_name"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_DESCRIPTION"),
            pl.col("mapping_status")
            .fill_null("unclassified_source_code")
            .alias("ALIGNMENT_STATUS"),
            pl.col("mapping_method")
            .fill_null("unclassified_source_code")
            .alias("ALIGNMENT_METHOD"),
            pl.col("override_note").alias("ALIGNMENT_NOTE"),
            pl.lit(ALIGNMENT_SCHEMA_VERSION).alias("ALIGNMENT_SCHEMA_VERSION"),
        )
        .with_columns(
            pl.col("NORMALIZED_SYSTEM").alias("SYSTEM"),
            pl.col("NORMALIZED_CODE").alias("CODE"),
            pl.col("NORMALIZED_DESCRIPTION").alias("DESCRIPTION"),
            pl.col("cpt_concept_id").alias("CPT_CONCEPT_ID"),
            pl.col("cpt_component_count").fill_null(0).alias("CPT_COMPONENT_COUNT"),
            pl.col("candidate_count").fill_null(0).alias("CPT_CANDIDATE_COUNT"),
            pl.col("override_action").alias("PROCEDURE_OVERRIDE_ACTION"),
        )
        .drop(
            "cpt_code",
            "cpt_name",
            "cpt_concept_id",
            "cpt_component_count",
            "candidate_count",
            "mapping_status",
            "mapping_method",
            "override_action",
            "override_note",
            "include_in_procedure_stream",
            "include_in_model",
        )
        .sort("_source_row_id")
        .drop("_source_row_id")
    )

    if aligned.height != source_rows:
        raise RuntimeError(
            "Procedure alignment changed the source row count: "
            f"{source_rows:,} -> {aligned.height:,}"
        )
    invalid_included = aligned.filter(
        pl.col("INCLUDE_IN_MODEL")
        & (
            ~pl.col("SYSTEM").is_in(["CPT", "CPT_COMBO"])
            | pl.col("CODE").is_null()
        )
    ).height
    if invalid_included:
        raise RuntimeError(
            f"Procedure alignment produced {invalid_included:,} invalid included rows"
        )
    exposed_excluded = aligned.filter(
        ~pl.col("INCLUDE_IN_MODEL")
        & (
            pl.col("SYSTEM").is_not_null()
            | pl.col("CODE").is_not_null()
            | pl.col("DESCRIPTION").is_not_null()
        )
    ).height
    if exposed_excluded:
        raise RuntimeError(
            f"Procedure alignment exposed active fields on {exposed_excluded:,} excluded rows"
        )
    return aligned

def summarize_by(
    mapping: pl.DataFrame,
    column: str,
) -> list[dict[str, Any]]:
    return (
        mapping
        .group_by(column)
        .agg(
            pl.len().alias("unique_source_codes"),
            pl.col("procedure_event_count").sum().alias("procedure_events"),
        )
        .sort("procedure_events", descending=True)
        .to_dicts()
    )


def build_report(
    *,
    dataset: str,
    procedures: pl.DataFrame,
    aligned: pl.DataFrame,
    mapping: pl.DataFrame,
    input_path: Path,
    output_path: Path,
    mapping_path: Path,
    candidates_path: Path,
    semantics_path: Path,
    report_path: Path,
    athena_dir: Path,
    snomed_root: Path,
    override_path: Path | None,
) -> dict[str, Any]:
    dataset_counts = (
        procedures
        .group_by("CODE")
        .agg(pl.len().alias("dataset_event_count"))
        .rename({"CODE": "snomed_code"})
    )

    dataset_mapping = (
        mapping
        .drop("procedure_event_count")
        .join(dataset_counts, on="snomed_code", how="inner")
        .rename({"dataset_event_count": "procedure_event_count"})
    )

    dental = dataset_mapping.filter(pl.col("event_family") == "dental_procedure")
    eligible = dataset_mapping.filter(pl.col("eligible_for_cpt_mapping"))
    mapped = eligible.filter(pl.col("include_in_procedure_stream"))

    dental_events = int(dental.get_column("procedure_event_count").sum() or 0)
    dental_codes = dental.height
    eligible_events = int(eligible.get_column("procedure_event_count").sum() or 0)
    mapped_events = int(mapped.get_column("procedure_event_count").sum() or 0)
    eligible_codes = eligible.height
    mapped_codes = mapped.height
    mapped_cpt_token_events = int(
        (
            mapped.get_column("procedure_event_count")
            * mapped.get_column("cpt_component_count")
        ).sum()
        or 0
    )

    return {
        "pipeline": "procedure_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "dataset": dataset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "athena_dir": str(athena_dir),
        "snomed_root": str(snomed_root),
        "override_file": str(override_path) if override_path else None,
        "input": str(input_path),
        "output": str(output_path),
        "mapping_output": str(mapping_path),
        "candidates_output": str(candidates_path),
        "semantics_output": str(semantics_path),
        "report_output": str(report_path),
        "total_events": procedures.height,
        "aligned_rows": aligned.height,
        "unique_source_codes": dataset_mapping.height,
        "excluded_dental_events": dental_events,
        "excluded_dental_codes": dental_codes,
        "eligible_procedure_events": eligible_events,
        "mapped_procedure_events": mapped_events,
        "mapped_cpt_token_events": mapped_cpt_token_events,
        "event_coverage": mapped_events / eligible_events if eligible_events else None,
        "eligible_procedure_codes": eligible_codes,
        "mapped_procedure_codes": mapped_codes,
        "unique_code_coverage": mapped_codes / eligible_codes if eligible_codes else None,
        "mapping_status_summary": summarize_by(dataset_mapping, "mapping_status"),
        "mapping_method_summary": summarize_by(dataset_mapping, "mapping_method"),
        "semantic_tag_summary": summarize_by(dataset_mapping, "semantic_tag"),
        "unmapped_sample": (
            dataset_mapping
            .filter(
                pl.col("eligible_for_cpt_mapping")
                & ~pl.col("include_in_procedure_stream")
            )
            .sort("procedure_event_count", descending=True)
            .select(
                "snomed_code",
                "synthea_description",
                "snomed_fsn",
                "procedure_event_count",
                "candidate_count",
                "mapping_status",
            )
            .head(50)
            .to_dicts()
        ),
        "excluded_dental_sample": (
            dental
            .sort("procedure_event_count", descending=True)
            .select(
                "snomed_code",
                "synthea_description",
                "snomed_fsn",
                "procedure_event_count",
                "override_action",
            )
            .head(50)
            .to_dicts()
        ),
        "excluded_nonprocedure_sample": (
            dataset_mapping
            .filter(
                (~pl.col("eligible_for_cpt_mapping"))
                & (pl.col("event_family") != "dental_procedure")
            )
            .sort("procedure_event_count", descending=True)
            .select(
                "snomed_code",
                "synthea_description",
                "snomed_fsn",
                "semantic_tag",
                "procedure_event_count",
            )
            .head(50)
            .to_dicts()
        ),
    }


def print_human_summary(
    report: dict[str, Any],
    *,
    unmapped_display_limit: int,
) -> None:
    total_events = int(report["total_events"])
    dental_events = int(report.get("excluded_dental_events", 0))
    dental_codes = int(report.get("excluded_dental_codes", 0))
    eligible_events = int(report["eligible_procedure_events"])
    mapped_events = int(report["mapped_procedure_events"])
    mapped_cpt_token_events = int(report.get("mapped_cpt_token_events", mapped_events))
    eligible_codes = int(report["eligible_procedure_codes"])
    mapped_codes = int(report["mapped_procedure_codes"])
    event_coverage = float(report["event_coverage"] or 0.0)
    code_coverage = float(report["unique_code_coverage"] or 0.0)

    print(f"\nProcedure alignment complete: {report['dataset']}")
    print(f"  Source events: {total_events:,}")
    print(
        f"  Dental skipped: {dental_events:,} events across "
        f"{dental_codes:,} codes (excluded from coverage denominator)"
    )
    print(
        f"  CPT events:    {mapped_events:,} / {eligible_events:,} "
        f"({event_coverage:.3%} of active non-dental procedure events)"
    )
    print(
        f"  CPT tokens:    {mapped_cpt_token_events:,} "
        "(multi-code mappings contribute more than one token)"
    )
    print(
        f"  SNOMED codes:  {mapped_codes:,} / {eligible_codes:,} "
        f"({code_coverage:.3%} of active non-dental procedure codes)"
    )
    print(f"  Output:        {report['output']}")
    print(f"  Mapping:       {report['mapping_output']}")
    print(f"  Report:        {report['report_output']}")

    unmapped_rows = list(report.get("unmapped_sample", []))
    if unmapped_display_limit <= 0 or not unmapped_rows:
        return

    print("\nUnmapped eligible procedures")
    for row in unmapped_rows[:unmapped_display_limit]:
        print(
            f"  {str(row['snomed_code']):>18}  "
            f"{int(row['procedure_event_count']):>10,} events  "
            f"{row['synthea_description']}"
        )


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------


def get_dataset_paths(
    *,
    input_root: Path,
    output_root: Path,
    report_root: Path,
    size: str,
) -> dict[str, Path]:
    return {
        "input": input_root / size / "procedures.parquet",
        "output": output_root / size / "procedures.parquet",
        "report": report_root / f"procedures_{size}.json",
    }


def write_vocab_artifacts(
    *,
    vocab_dir: Path,
    semantics: pl.DataFrame,
    candidates: pl.DataFrame,
    mapping: pl.DataFrame,
    manifest: dict[str, Any],
) -> dict[str, Path]:
    vocab_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "semantics": vocab_dir / "procedure_code_semantics.parquet",
        "candidates": vocab_dir / "snomed_to_cpt_candidates.parquet",
        "mapping": vocab_dir / "snomed_to_cpt_map.parquet",
        "summary": vocab_dir / "snomed_to_cpt_map_summary.csv",
        "manifest": vocab_dir / "manifest.json",
    }

    semantics.write_parquet(paths["semantics"], compression="zstd")
    candidates.write_parquet(paths["candidates"], compression="zstd")
    mapping.write_parquet(paths["mapping"], compression="zstd")

    (
        mapping
        .group_by("mapping_status", "mapping_method")
        .agg(
            pl.len().alias("unique_source_codes"),
            pl.col("procedure_event_count").sum().alias("procedure_events"),
        )
        .sort("procedure_events", descending=True)
        .write_csv(paths["summary"])
    )

    paths["manifest"].write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return paths


def build_shared_vocabulary(
    *,
    reference_procedures_path: Path,
    snomed_root: Path,
    athena_dir: Path,
    override_path: Path | None,
    vocab_dir: Path,
    reference_size: str,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    LOGGER.info("Reading reference procedure concepts (%s)", reference_size)
    reference_procedures = read_procedures(reference_procedures_path)
    source_codes = summarize_source_codes(reference_procedures)
    LOGGER.info(
        "Loaded %s procedure events across %s unique SNOMED codes",
        f"{reference_procedures.height:,}",
        f"{source_codes.height:,}",
    )

    LOGGER.info("Building SNOMED procedure semantics")
    semantics = build_procedure_semantics(source_codes, snomed_root)

    LOGGER.info("Reading Athena concepts and relationships")
    concepts = load_athena_concepts(athena_dir)
    relationships = load_athena_relationships(athena_dir)

    LOGGER.debug(
        "Athena concepts: %s; relationships: %s",
        f"{concepts.height:,}",
        f"{relationships.height:,}",
    )

    relevant_relationship_ids = [
        spec[0] for spec in ATHENA_CPT_SNOMED_RELATIONSHIPS
    ]
    relationship_counts = (
        relationships
        .filter(pl.col("relationship_id").is_in(relevant_relationship_ids))
        .group_by("relationship_id")
        .len()
        .sort("relationship_id")
    )
    relationship_count_text = ", ".join(
        f"{row['relationship_id']}={int(row['len']):,}"
        for row in relationship_counts.to_dicts()
    )
    LOGGER.info(
        "Relevant Athena relationship rows: %s",
        relationship_count_text or "none",
    )

    LOGGER.info("Building pragmatic SNOMED-to-CPT candidates")
    candidates = build_athena_candidates(semantics, concepts, relationships)
    candidate_code_count = (
        candidates.get_column("snomed_code").n_unique()
        if not candidates.is_empty()
        else 0
    )
    LOGGER.info(
        "Found %s CPT candidate rows across %s eligible SNOMED codes",
        f"{candidates.height:,}",
        f"{candidate_code_count:,}",
    )

    overrides = load_overrides(override_path)
    validate_overrides(overrides, semantics, concepts)
    LOGGER.info("Loaded %s explicit procedure overrides", f"{overrides.height:,}")

    mapping = build_selected_map(semantics, candidates, overrides)

    manifest = {
        "pipeline": "procedure_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_size": reference_size,
        "inputs": {
            "reference_procedures": str(reference_procedures_path),
            "snomed_root": str(snomed_root),
            "athena_dir": str(athena_dir),
            "override_file": str(override_path) if override_path else None,
        },
        "mapping_policy": {
            "semantic_requirement": "active SNOMED concept with semantic tag procedure",
            "dental_policy": (
                "classify conservative dental descriptions as dental_procedure; "
                "report separately from medical CPT coverage unless a reviewed "
                "action=map override is supplied"
            ),
            "denominator_policy": (
                "all active non-dental SNOMED procedures remain in the coverage "
                "denominator whether mapped or unmapped"
            ),
            "multi_code_policy": (
                "reviewed overrides may contain pipe-delimited CPT combinations; "
                "aligned rows use SYSTEM=CPT_COMBO and retain the component count"
            ),
            "candidate_relationships": [
                "CPT4 - SNOMED eq and reciprocal",
                "CPT4 - SNOMED cat and reciprocal",
                "generic Maps to and Mapped from fallback",
            ],
            "selection": [
                "explicit single- or multi-CPT override",
                "Athena equivalent relationship",
                "Athena categorical relationship",
                "generic mapping relationship",
                "CPT Category I numeric code within relationship tier",
                "Category II",
                "Category III",
                "PLA",
                "other valid five-character CPT4 code",
                "lexical CPT code tie-break",
            ],
        },
        "counts": {
            "reference_events": reference_procedures.height,
            "reference_source_codes": source_codes.height,
            "dental_source_codes": mapping.filter(
                pl.col("event_family") == "dental_procedure"
            ).height,
            "eligible_source_codes": mapping.filter(
                pl.col("eligible_for_cpt_mapping")
            ).height,
            "candidate_rows": candidates.height,
            "mapped_source_codes": mapping.filter(
                pl.col("include_in_procedure_stream")
            ).height,
            "override_count": overrides.height,
        },
    }

    paths = write_vocab_artifacts(
        vocab_dir=vocab_dir,
        semantics=semantics,
        candidates=candidates,
        mapping=mapping,
        manifest=manifest,
    )

    return semantics, candidates, mapping, paths


def run_alignment(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.unmapped_display_limit < 0:
        raise ValueError("--unmapped-display-limit must be nonnegative")

    sizes = list(dict.fromkeys(args.sizes))
    root = args.project_root.resolve()

    LOGGER.info("Procedure alignment pipeline version: %s", PIPELINE_VERSION)
    LOGGER.info("Procedure alignment build marker: %s", BUILD_MARKER)
    LOGGER.info("Procedure alignment script: %s", Path(__file__).resolve())

    input_root = root / args.input_root
    output_root = root / args.output_root
    vocab_dir = root / args.vocab_output_dir
    report_root = root / args.report_root
    snomed_root = root / args.snomed_root
    athena_dir = root / args.athena_dir
    override_path = root / args.override_file if args.override_file else None

    reference_path = input_root / args.reference_size / "procedures.parquet"

    _, _, mapping, vocab_paths = build_shared_vocabulary(
        reference_procedures_path=reference_path,
        snomed_root=snomed_root,
        athena_dir=athena_dir,
        override_path=override_path,
        vocab_dir=vocab_dir,
        reference_size=args.reference_size,
    )

    reports: list[dict[str, Any]] = []

    for size in sizes:
        paths = get_dataset_paths(
            input_root=input_root,
            output_root=output_root,
            report_root=report_root,
            size=size,
        )

        LOGGER.info("Aligning procedure events (%s)", size)
        procedures = read_procedures(paths["input"])
        aligned = align_events(procedures, mapping)

        paths["output"].parent.mkdir(parents=True, exist_ok=True)
        paths["report"].parent.mkdir(parents=True, exist_ok=True)
        aligned.write_parquet(paths["output"], compression="zstd")

        report = build_report(
            dataset=size,
            procedures=procedures,
            aligned=aligned,
            mapping=mapping,
            input_path=paths["input"],
            output_path=paths["output"],
            mapping_path=vocab_paths["mapping"],
            candidates_path=vocab_paths["candidates"],
            semantics_path=vocab_paths["semantics"],
            report_path=paths["report"],
            athena_dir=athena_dir,
            snomed_root=snomed_root,
            override_path=override_path,
        )
        paths["report"].write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        reports.append(report)

        if not args.quiet:
            print_human_summary(
                report,
                unmapped_display_limit=args.unmapped_display_limit,
            )

    if args.print_report:
        payload: Any = reports[0] if len(reports) == 1 else reports
        print(json.dumps(payload, indent=2))

    return reports


def run_build_map(args: argparse.Namespace) -> None:
    root = args.project_root.resolve()
    input_root = root / args.input_root
    build_shared_vocabulary(
        reference_procedures_path=(
            input_root / args.reference_size / "procedures.parquet"
        ),
        snomed_root=root / args.snomed_root,
        athena_dir=root / args.athena_dir,
        override_path=(root / args.override_file if args.override_file else None),
        vocab_dir=root / args.vocab_output_dir,
        reference_size=args.reference_size,
    )
    print(f"Procedure vocabulary complete: {root / args.vocab_output_dir}")


def run_align_one(args: argparse.Namespace) -> None:
    procedures = read_procedures(args.procedures)
    mapping = pl.read_parquet(args.mapping)
    aligned = align_events(procedures, mapping)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aligned.write_parquet(args.output, compression="zstd")
    print(f"Procedure alignment complete: {args.output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_shared_resource_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="SEEK repository root. Defaults to the current directory.",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/interim/synthea_parquet"),
        help="Source Synthea Parquet root, relative to project root.",
    )
    parser.add_argument(
        "--reference-size",
        default="full",
        help="Dataset used to define the shared procedure-code universe.",
    )
    parser.add_argument(
        "--snomed-root",
        type=Path,
        default=Path("resources/snomed_ct_us/20260301"),
        help="SNOMED CT US Edition release directory, relative to project root.",
    )
    parser.add_argument(
        "--athena-dir",
        type=Path,
        default=Path("resources/athena"),
        help="Athena vocabulary directory containing CONCEPT and relationship files.",
    )
    parser.add_argument(
        "--override-file",
        type=Path,
        default=Path("config/alignment/procedure_cpt_overrides.csv"),
        help="Optional reviewed SNOMED-to-CPT override CSV.",
    )
    parser.add_argument(
        "--vocab-output-dir",
        type=Path,
        default=Path("data/interim/vocab/procedures"),
        help="Reusable procedure vocabulary output directory.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Align Synthea SNOMED procedure events to pragmatic CPT codes "
            "using local SNOMED CT and Athena vocabulary files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Build the shared map and align one or more dataset sizes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_shared_resource_arguments(run_parser)
    run_parser.add_argument(
        "--sizes",
        nargs="+",
        required=True,
        help="One or more dataset sizes to align, for example: small full.",
    )
    run_parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/interim/EMR_aligned"),
        help="Aligned event output root, relative to project root.",
    )
    run_parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/alignment"),
        help="JSON report output root, relative to project root.",
    )
    run_parser.add_argument(
        "--unmapped-display-limit",
        type=int,
        default=25,
        help="Maximum unmapped eligible procedures printed per dataset.",
    )
    logging_group = run_parser.add_mutually_exclusive_group()
    logging_group.add_argument("--verbose", action="store_true")
    logging_group.add_argument("--quiet", action="store_true")
    run_parser.add_argument(
        "--print-report",
        action="store_true",
        help="Print the complete JSON report to stdout.",
    )

    map_parser = subparsers.add_parser(
        "build-map",
        help="Build reusable SNOMED-to-CPT vocabulary artifacts only.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_shared_resource_arguments(map_parser)
    logging_group = map_parser.add_mutually_exclusive_group()
    logging_group.add_argument("--verbose", action="store_true")
    logging_group.add_argument("--quiet", action="store_true")

    align_parser = subparsers.add_parser(
        "align",
        help="Apply an existing procedure map to one Parquet file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    align_parser.add_argument("--procedures", type=Path, required=True)
    align_parser.add_argument("--mapping", type=Path, required=True)
    align_parser.add_argument("--output", type=Path, required=True)
    logging_group = align_parser.add_mutually_exclusive_group()
    logging_group.add_argument("--verbose", action="store_true")
    logging_group.add_argument("--quiet", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    configure_logging(
        verbose=bool(getattr(args, "verbose", False)),
        quiet=bool(getattr(args, "quiet", False)),
    )

    if args.command == "run":
        run_alignment(args)
    elif args.command == "build-map":
        run_build_map(args)
    elif args.command == "align":
        run_align_one(args)
    else:
        parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()