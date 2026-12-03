from __future__ import annotations

"""Dataset-scoped Curiosity-style numeric-lab alignment for SEEK.

Normal use:
    python src/seek/alignment/observation_alignment.py run \
      --sizes small full

This stage retains every source observation row. Following Curiosity, only
finite numeric laboratory observations are eligible for the model stream;
categorical, presence/absence, organism, panel, and free-text laboratory results
remain available for audit but are excluded from model input. Eligible codes must resolve to active LOINC concepts using the local Athena CONCEPT.csv and CONCEPT_RELATIONSHIP.csv files. Active source codes are kept directly; deprecated or updated source codes with one unambiguous active successor are normalized to that successor. Unit strings
are normalized conservatively and a stable LOINC/unit quantile-group key is
created.

Curiosity selected the 1,000 most common numeric LOINC tests and represented each
result with a LOINC token followed by one of ten LOINC-unit-specific quantile
tokens. Frequency-based vocabulary selection and quantile cut points are deferred
here until after the MEDS subject split so they can be fit using training subjects
only and avoid leakage.

The implementation processes Parquet data in bounded Arrow batches so the full
Synthea observation table does not need to be materialized in memory.
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import polars as pl


LOGGER = logging.getLogger(__name__)
PIPELINE_VERSION = "2026-07-29-observation-curiosity-numeric-v6"
BUILD_MARKER = "SEEK_OBSERVATION_ALIGNMENT_CURIOSITY_NUMERIC_V6_20260729"
ALIGNMENT_SCHEMA_VERSION = "1.1"
REPORT_SCHEMA_VERSION = "3.0"
CURIOSITY_NUMERIC_LAB_VOCABULARY_LIMIT = 1_000

LOINC_PATTERN = re.compile(r"^[0-9]{1,7}-[0-9]$")
NUMERIC_TYPES = {
    "numeric",
    "number",
    "decimal",
    "integer",
    "float",
    "double",
}
NO_UNIT = "NO_UNIT"

REQUIRED_SOURCE_COLUMNS = {
    "DATE",
    "PATIENT",
    "ENCOUNTER",
    "CATEGORY",
    "CODE",
    "DESCRIPTION",
    "VALUE",
    "UNITS",
    "TYPE",
}

COMMON_OUTPUT_COLUMNS = {
    "SOURCE_CODE",
    "SOURCE_SYSTEM",
    "SOURCE_DESCRIPTION",
    "SOURCE_VALUE",
    "SOURCE_UNIT",
    "SOURCE_CATEGORY",
    "SOURCE_TYPE",
    "SOURCE_UNIT_KEY",
    "LOINC_REFERENCE_CONCEPT_ID",
    "LOINC_REFERENCE_NAME",
    "LOINC_REFERENCE_ACTIVE",
    "LOINC_REFERENCE_INVALID_REASON",
    "LOINC_RESOLUTION_STATUS",
    "LOINC_REPLACEMENT_CODE",
    "LOINC_REPLACEMENT_NAME",
    "LOINC_REPLACEMENT_RELATIONSHIP",
    "LOINC_REPLACEMENT_DEPTH",
    "LOINC_REPLACEMENT_CANDIDATE_COUNT",
    "LOINC_RESOLVED_CODE",
    "LOINC_RESOLVED_NAME",
    "NORMALIZED_CODE",
    "NORMALIZED_SYSTEM",
    "NORMALIZED_DESCRIPTION",
    "NORMALIZED_NUMERIC_VALUE",
    "NORMALIZED_UNIT",
    "CODE",
    "SYSTEM",
    "DESCRIPTION",
    "NUMERIC_VALUE",
    "UNIT",
    "UNIT_KEY",
    "QUANTILE_GROUP_KEY",
    "EVENT_FAMILY",
    "ALIGNMENT_STATUS",
    "ALIGNMENT_METHOD",
    "ALIGNMENT_NOTE",
    "INCLUDE_IN_NUMERIC_LAB_STREAM",
    "INCLUDE_IN_MODEL",
    "ALIGNMENT_SCHEMA_VERSION",
}

SUMMARY_KEY_COLUMNS = (
    "SOURCE_CODE",
    "SOURCE_DESCRIPTION",
    "SOURCE_CATEGORY",
    "SOURCE_TYPE",
    "SOURCE_UNIT_KEY",
    "LOINC_REFERENCE_ACTIVE",
    "LOINC_RESOLUTION_STATUS",
    "LOINC_REPLACEMENT_CODE",
    "ALIGNMENT_STATUS",
    "INCLUDE_IN_MODEL",
)


def require_columns(
    columns: Iterable[str],
    required: set[str],
    label: str,
) -> None:
    missing = required - set(columns)
    if missing:
        raise RuntimeError(
            f"{label} is missing required columns: {sorted(missing)}"
        )


def detect_separator(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        first_line = handle.readline()
    return "\t" if first_line.count("\t") > first_line.count(",") else ","


def configure_csv_field_size_limit() -> int:
    """Raise Python's CSV field limit to the largest supported value.

    Athena vocabulary exports can contain fields larger than the csv module's
    128 KiB default. ``sys.maxsize`` may overflow the platform C ``long`` used
    by ``csv.field_size_limit``, so reduce it until the runtime accepts it.
    """
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return limit
        except OverflowError:
            limit //= 10


def normalize_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    return text or None



def load_athena_loinc_reference(
    athena_dir: Path,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load LOINC concepts and resolve inactive codes to active successors.

    Athena ``CONCEPT.csv`` provides source code status and identifiers.
    ``CONCEPT_RELATIONSHIP.csv`` provides lifecycle replacement relationships.
    Active source LOINCs are retained directly. An inactive source LOINC is
    considered model-eligible only when the relationship graph resolves it to
    exactly one active LOINC successor.
    """
    concept_path = athena_dir / "CONCEPT.csv"
    relationship_path = athena_dir / "CONCEPT_RELATIONSHIP.csv"
    if not concept_path.exists():
        raise FileNotFoundError(
            f"Athena LOINC reference not found: {concept_path}"
        )
    if not relationship_path.exists():
        raise FileNotFoundError(
            f"Athena concept relationships not found: {relationship_path}"
        )

    configure_csv_field_size_limit()
    concept_separator = detect_separator(concept_path)

    concepts_by_id: dict[int, dict[str, Any]] = {}
    selected_by_code: dict[str, dict[str, Any]] = {}
    total_rows = 0

    with concept_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle, delimiter=concept_separator)
        fieldnames = reader.fieldnames or []
        lookup = {
            name.strip().lower(): name
            for name in fieldnames
            if name and name.strip()
        }
        required = {
            "concept_id",
            "concept_code",
            "concept_name",
            "vocabulary_id",
            "invalid_reason",
        }
        missing = required - set(lookup)
        if missing:
            raise RuntimeError(
                f"{concept_path} is missing Athena columns: {sorted(missing)}"
            )

        for row in reader:
            vocabulary = str(
                row.get(lookup["vocabulary_id"]) or ""
            ).strip()
            if vocabulary.upper() != "LOINC":
                continue

            raw_id = str(row.get(lookup["concept_id"]) or "").strip()
            code = str(row.get(lookup["concept_code"]) or "").strip()
            if not raw_id or not code:
                continue
            try:
                concept_id = int(raw_id)
            except ValueError:
                continue

            name = normalize_optional_string(
                row.get(lookup["concept_name"])
            )
            invalid_reason = normalize_optional_string(
                row.get(lookup["invalid_reason"])
            )
            active = invalid_reason is None

            concept = {
                "concept_id": concept_id,
                "code": code,
                "name": name,
                "active": active,
                "invalid_reason": invalid_reason,
            }
            concepts_by_id[concept_id] = concept
            total_rows += 1

            existing = selected_by_code.get(code)
            if existing is None:
                selected_by_code[code] = concept
                continue

            candidate_rank = (
                0 if active else 1,
                0 if name else 1,
                concept_id,
            )
            existing_rank = (
                0 if existing["active"] else 1,
                0 if existing["name"] else 1,
                existing["concept_id"],
            )
            if candidate_rank < existing_rank:
                selected_by_code[code] = concept

    if not selected_by_code:
        raise RuntimeError(
            f"No LOINC concepts were found in {concept_path}"
        )

    # Athena lifecycle relationships are directional. Handle both the direct
    # and reciprocal relationship names defensively.
    replacement_edges: dict[int, set[tuple[int, str]]] = defaultdict(set)
    relationship_separator = detect_separator(relationship_path)
    relationship_rows_considered = 0

    with relationship_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle, delimiter=relationship_separator)
        fieldnames = reader.fieldnames or []
        lookup = {
            name.strip().lower(): name
            for name in fieldnames
            if name and name.strip()
        }
        required = {
            "concept_id_1",
            "concept_id_2",
            "relationship_id",
            "invalid_reason",
        }
        missing = required - set(lookup)
        if missing:
            raise RuntimeError(
                f"{relationship_path} is missing Athena columns: "
                f"{sorted(missing)}"
            )

        for row in reader:
            if normalize_optional_string(
                row.get(lookup["invalid_reason"])
            ) is not None:
                continue

            relationship = str(
                row.get(lookup["relationship_id"]) or ""
            ).strip()
            try:
                concept_id_1 = int(
                    str(row.get(lookup["concept_id_1"]) or "").strip()
                )
                concept_id_2 = int(
                    str(row.get(lookup["concept_id_2"]) or "").strip()
                )
            except ValueError:
                continue

            if (
                concept_id_1 not in concepts_by_id
                or concept_id_2 not in concepts_by_id
            ):
                continue

            if relationship == "Concept replaced by":
                replacement_edges[concept_id_1].add(
                    (concept_id_2, relationship)
                )
                relationship_rows_considered += 1
            elif relationship == "Concept replaces":
                replacement_edges[concept_id_2].add(
                    (concept_id_1, "Concept replaced by")
                )
                relationship_rows_considered += 1

    def resolve_active_successors(
        source_id: int,
        max_depth: int = 10,
    ) -> list[tuple[int, int, str]]:
        frontier: list[tuple[int, int, str]] = [
            (source_id, 0, "source")
        ]
        visited: set[int] = set()
        resolved: dict[int, tuple[int, str]] = {}

        while frontier:
            current_id, depth, path_label = frontier.pop(0)
            if current_id in visited or depth > max_depth:
                continue
            visited.add(current_id)

            if current_id != source_id:
                concept = concepts_by_id.get(current_id)
                if concept and concept["active"]:
                    previous = resolved.get(current_id)
                    candidate = (depth, path_label)
                    if previous is None or candidate < previous:
                        resolved[current_id] = candidate
                    continue

            for target_id, relationship in sorted(
                replacement_edges.get(current_id, set())
            ):
                frontier.append(
                    (
                        target_id,
                        depth + 1,
                        (
                            relationship
                            if path_label == "source"
                            else f"{path_label}>{relationship}"
                        ),
                    )
                )

        return sorted(
            (
                target_id,
                depth,
                relationship,
            )
            for target_id, (depth, relationship) in resolved.items()
        )

    rows: list[dict[str, Any]] = []
    exact_active_codes = 0
    replaced_codes = 0
    ambiguous_codes = 0
    unresolved_inactive_codes = 0

    for code, concept in selected_by_code.items():
        replacement_code = None
        replacement_name = None
        replacement_relationship = None
        replacement_depth = None
        replacement_candidate_count = 0

        if concept["active"]:
            resolution_status = "exact_active"
            resolved_code = code
            resolved_name = concept["name"]
            exact_active_codes += 1
        else:
            successors = resolve_active_successors(concept["concept_id"])
            replacement_candidate_count = len(successors)
            if len(successors) == 1:
                target_id, replacement_depth, replacement_relationship = (
                    successors[0]
                )
                target = concepts_by_id[target_id]
                replacement_code = target["code"]
                replacement_name = target["name"]
                resolved_code = replacement_code
                resolved_name = replacement_name
                resolution_status = "replaced_by_active"
                replaced_codes += 1
            elif len(successors) > 1:
                resolved_code = None
                resolved_name = None
                resolution_status = "inactive_ambiguous_replacement"
                ambiguous_codes += 1
            else:
                resolved_code = None
                resolved_name = None
                resolution_status = "inactive_without_replacement"
                unresolved_inactive_codes += 1

        rows.append(
            {
                "SOURCE_CODE": code,
                "LOINC_REFERENCE_CONCEPT_ID": concept["concept_id"],
                "LOINC_REFERENCE_NAME": concept["name"],
                "LOINC_REFERENCE_ACTIVE": concept["active"],
                "LOINC_REFERENCE_INVALID_REASON": concept["invalid_reason"],
                "LOINC_RESOLUTION_STATUS": resolution_status,
                "LOINC_REPLACEMENT_CODE": replacement_code,
                "LOINC_REPLACEMENT_NAME": replacement_name,
                "LOINC_REPLACEMENT_RELATIONSHIP": replacement_relationship,
                "LOINC_REPLACEMENT_DEPTH": replacement_depth,
                "LOINC_REPLACEMENT_CANDIDATE_COUNT": (
                    replacement_candidate_count
                ),
                "LOINC_RESOLVED_CODE": resolved_code,
                "LOINC_RESOLVED_NAME": resolved_name,
            }
        )

    reference = pl.DataFrame(
        rows,
        schema={
            "SOURCE_CODE": pl.String,
            "LOINC_REFERENCE_CONCEPT_ID": pl.Int64,
            "LOINC_REFERENCE_NAME": pl.String,
            "LOINC_REFERENCE_ACTIVE": pl.Boolean,
            "LOINC_REFERENCE_INVALID_REASON": pl.String,
            "LOINC_RESOLUTION_STATUS": pl.String,
            "LOINC_REPLACEMENT_CODE": pl.String,
            "LOINC_REPLACEMENT_NAME": pl.String,
            "LOINC_REPLACEMENT_RELATIONSHIP": pl.String,
            "LOINC_REPLACEMENT_DEPTH": pl.Int64,
            "LOINC_REPLACEMENT_CANDIDATE_COUNT": pl.Int64,
            "LOINC_RESOLVED_CODE": pl.String,
            "LOINC_RESOLVED_NAME": pl.String,
        },
    )

    metadata = {
        "concept_path": str(concept_path),
        "relationship_path": str(relationship_path),
        "concept_separator": (
            "tab" if concept_separator == "\t" else "comma"
        ),
        "relationship_separator": (
            "tab" if relationship_separator == "\t" else "comma"
        ),
        "loinc_rows_read": total_rows,
        "unique_loinc_codes": reference.height,
        "active_loinc_codes": exact_active_codes,
        "inactive_loinc_codes": (
            reference.height - exact_active_codes
        ),
        "inactive_loinc_codes_resolved_to_active": replaced_codes,
        "inactive_loinc_codes_with_ambiguous_replacement": ambiguous_codes,
        "inactive_loinc_codes_without_replacement": (
            unresolved_inactive_codes
        ),
        "replacement_relationship_rows_considered": (
            relationship_rows_considered
        ),
    }
    return reference, metadata

def normalize_text_expr(column: str) -> pl.Expr:
    value = (
        pl.col(column)
        .cast(pl.String)
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
    )
    return (
        pl.when(value.is_not_null() & (value != ""))
        .then(value)
        .otherwise(pl.lit(None, dtype=pl.String))
    )


def normalized_unit_expr() -> pl.Expr:
    raw = pl.col("SOURCE_UNIT")
    cleaned = (
        raw
        .str.replace_all("µ", "u", literal=True)
        .str.replace_all("μ", "u", literal=True)
        .str.replace_all(r"\s+", "")
    )
    return (
        pl.when(cleaned.is_not_null() & (cleaned != ""))
        .then(cleaned)
        .otherwise(pl.lit(NO_UNIT))
    )



def align_observation_batch(
    source: pl.DataFrame,
    loinc_reference: pl.DataFrame,
) -> pl.DataFrame:
    require_columns(
        source.columns,
        REQUIRED_SOURCE_COLUMNS,
        "Synthea observation batch",
    )

    code_expr = (
        pl.col("CODE")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace(r"\.0$", "")
    )
    value_expr = (
        pl.col("VALUE")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
    )

    if "SYSTEM" in source.columns:
        source_system_expr = normalize_text_expr("SYSTEM")
    else:
        source_system_expr = pl.lit(None, dtype=pl.String)

    aligned = source.with_columns(
        pl.when(code_expr.is_not_null() & (code_expr != ""))
        .then(code_expr)
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("SOURCE_CODE"),
        source_system_expr.alias("SOURCE_SYSTEM"),
        normalize_text_expr("DESCRIPTION").alias("SOURCE_DESCRIPTION"),
        pl.when(value_expr.is_not_null() & (value_expr != ""))
        .then(value_expr)
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("SOURCE_VALUE"),
        normalize_text_expr("UNITS").alias("SOURCE_UNIT"),
        normalize_text_expr("CATEGORY").alias("SOURCE_CATEGORY"),
        normalize_text_expr("TYPE").alias("SOURCE_TYPE"),
    )

    aligned = aligned.join(
        loinc_reference,
        on="SOURCE_CODE",
        how="left",
    )

    aligned = aligned.with_columns(
        pl.col("SOURCE_CATEGORY")
        .str.to_lowercase()
        .alias("_category_normalized"),
        pl.col("SOURCE_TYPE")
        .str.to_lowercase()
        .alias("_type_normalized"),
        pl.col("SOURCE_VALUE")
        .cast(pl.Float64, strict=False)
        .alias("_numeric_value"),
        normalized_unit_expr().alias("SOURCE_UNIT_KEY"),
    )

    aligned = aligned.with_columns(
        pl.col("_category_normalized")
        .str.contains(r"\blaboratory\b")
        .fill_null(False)
        .alias("_is_laboratory"),
        pl.col("SOURCE_CODE")
        .str.contains(r"^[0-9]{1,7}-[0-9]$")
        .fill_null(False)
        .alias("_loinc_format_ok"),
        pl.col("LOINC_REFERENCE_CONCEPT_ID")
        .is_not_null()
        .alias("_loinc_found"),
        pl.col("LOINC_RESOLVED_CODE")
        .is_not_null()
        .alias("_loinc_resolved"),
        (
            pl.col("_type_normalized").is_null()
            | pl.col("_type_normalized").is_in(sorted(NUMERIC_TYPES))
        ).alias("_numeric_type_allowed"),
        pl.col("_numeric_value").is_not_null().alias("_numeric_parse_ok"),
        pl.col("_numeric_value")
        .is_finite()
        .fill_null(False)
        .alias("_numeric_is_finite"),
    )

    include_expr = (
        pl.col("_is_laboratory")
        & pl.col("_loinc_format_ok")
        & pl.col("_loinc_found")
        & pl.col("_loinc_resolved")
        & pl.col("_numeric_type_allowed")
        & pl.col("_numeric_parse_ok")
        & pl.col("_numeric_is_finite")
    )

    replaced_include_expr = (
        include_expr
        & (pl.col("LOINC_RESOLUTION_STATUS") == "replaced_by_active")
    )

    aligned = aligned.with_columns(
        include_expr.alias("INCLUDE_IN_MODEL"),
        include_expr.alias("INCLUDE_IN_NUMERIC_LAB_STREAM"),
        pl.when(include_expr)
        .then(pl.lit("numeric_laboratory"))
        .when(pl.col("_is_laboratory"))
        .then(pl.lit("excluded_laboratory_observation"))
        .otherwise(pl.lit("non_laboratory_observation"))
        .alias("EVENT_FAMILY"),
        pl.when(~pl.col("_is_laboratory"))
        .then(pl.lit("excluded_non_laboratory"))
        .when(~pl.col("_loinc_format_ok"))
        .then(pl.lit("excluded_invalid_loinc_format"))
        .when(~pl.col("_loinc_found"))
        .then(pl.lit("excluded_loinc_not_in_athena"))
        .when(
            pl.col("LOINC_RESOLUTION_STATUS")
            == "inactive_ambiguous_replacement"
        )
        .then(pl.lit("excluded_ambiguous_loinc_replacement"))
        .when(
            pl.col("LOINC_RESOLUTION_STATUS")
            == "inactive_without_replacement"
        )
        .then(pl.lit("excluded_inactive_loinc_without_replacement"))
        .when(~pl.col("_numeric_type_allowed"))
        .then(pl.lit("excluded_non_numeric_type"))
        .when(~pl.col("_numeric_parse_ok"))
        .then(pl.lit("excluded_non_numeric_value"))
        .when(~pl.col("_numeric_is_finite"))
        .then(pl.lit("excluded_non_finite_value"))
        .when(replaced_include_expr)
        .then(pl.lit("included_numeric_laboratory_replaced_loinc"))
        .otherwise(pl.lit("included_numeric_laboratory"))
        .alias("ALIGNMENT_STATUS"),
        pl.when(replaced_include_expr)
        .then(pl.lit("athena_loinc_replacement"))
        .when(include_expr)
        .then(pl.lit("athena_active_loinc_exact"))
        .otherwise(pl.lit("curiosity_numeric_lab_filter"))
        .alias("ALIGNMENT_METHOD"),
        pl.when(replaced_include_expr)
        .then(
            pl.concat_str(
                [
                    pl.lit("Inactive source LOINC normalized to unique active "
                           "Athena successor "),
                    pl.col("LOINC_REPLACEMENT_CODE"),
                    pl.lit(" via "),
                    pl.col("LOINC_REPLACEMENT_RELATIONSHIP"),
                    pl.lit("."),
                ]
            )
        )
        .when(include_expr & (pl.col("SOURCE_UNIT_KEY") == NO_UNIT))
        .then(
            pl.lit(
                "Source unit missing; retained in the explicit NO_UNIT "
                "quantile stratum."
            )
        )
        .when(~pl.col("_numeric_type_allowed") & pl.col("_is_laboratory"))
        .then(
            pl.lit(
                "Curiosity-style numeric-only laboratory policy; structured "
                "non-numeric result retained for audit but excluded from the "
                "model stream."
            )
        )
        .when(
            pl.col("_loinc_found")
            & ~pl.col("_loinc_resolved")
            & pl.col("LOINC_REFERENCE_INVALID_REASON").is_not_null()
        )
        .then(
            pl.concat_str(
                [
                    pl.lit("Athena invalid_reason="),
                    pl.col("LOINC_REFERENCE_INVALID_REASON"),
                    pl.lit("; no unique active successor resolved."),
                ]
            )
        )
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("ALIGNMENT_NOTE"),
    )

    aligned = aligned.with_columns(
        pl.when(pl.col("INCLUDE_IN_MODEL"))
        .then(pl.col("LOINC_RESOLVED_CODE"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("NORMALIZED_CODE"),
        pl.when(pl.col("INCLUDE_IN_MODEL"))
        .then(pl.lit("LOINC"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("NORMALIZED_SYSTEM"),
        pl.when(pl.col("INCLUDE_IN_MODEL"))
        .then(
            pl.coalesce(
                "LOINC_RESOLVED_NAME",
                "LOINC_REFERENCE_NAME",
                "SOURCE_DESCRIPTION",
            )
        )
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("NORMALIZED_DESCRIPTION"),
        pl.when(pl.col("INCLUDE_IN_MODEL"))
        .then(pl.col("_numeric_value"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("NORMALIZED_NUMERIC_VALUE"),
        pl.when(pl.col("INCLUDE_IN_MODEL"))
        .then(pl.col("SOURCE_UNIT_KEY"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("NORMALIZED_UNIT"),
        pl.lit(ALIGNMENT_SCHEMA_VERSION).alias("ALIGNMENT_SCHEMA_VERSION"),
    )

    aligned = aligned.with_columns(
        pl.col("NORMALIZED_CODE").alias("CODE"),
        pl.col("NORMALIZED_SYSTEM").alias("SYSTEM"),
        pl.col("NORMALIZED_DESCRIPTION").alias("DESCRIPTION"),
        pl.col("NORMALIZED_NUMERIC_VALUE").alias("NUMERIC_VALUE"),
        pl.col("NORMALIZED_UNIT").alias("UNIT"),
        pl.col("NORMALIZED_UNIT").alias("UNIT_KEY"),
        pl.when(pl.col("INCLUDE_IN_MODEL"))
        .then(
            pl.concat_str(
                [
                    pl.lit("LOINC:"),
                    pl.col("NORMALIZED_CODE"),
                    pl.lit("|UNIT:"),
                    pl.col("NORMALIZED_UNIT"),
                ]
            )
        )
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("QUANTILE_GROUP_KEY"),
    )

    return aligned.drop(
        "_category_normalized",
        "_type_normalized",
        "_numeric_value",
        "_is_laboratory",
        "_loinc_format_ok",
        "_loinc_found",
        "_loinc_resolved",
        "_numeric_type_allowed",
        "_numeric_parse_ok",
        "_numeric_is_finite",
    )

def require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Memory-bounded observation alignment requires pyarrow. "
            "Install it in the project environment with `pip install pyarrow` "
            "or the equivalent environment-manager command."
        ) from exc
    return pa, pq



def validate_aligned_batch(frame: pl.DataFrame) -> dict[str, int]:
    missing = COMMON_OUTPUT_COLUMNS - set(frame.columns)
    if missing:
        raise RuntimeError(
            "Aligned observation batch missing required columns: "
            f"{sorted(missing)}"
        )

    valid_resolution = pl.col("LOINC_RESOLUTION_STATUS").is_in(
        ["exact_active", "replaced_by_active"]
    )
    invalid_included = frame.filter(
        pl.col("INCLUDE_IN_MODEL")
        & (
            pl.col("CODE").is_null()
            | (pl.col("SYSTEM") != "LOINC")
            | pl.col("DESCRIPTION").is_null()
            | pl.col("NUMERIC_VALUE").is_null()
            | ~pl.col("NUMERIC_VALUE").is_finite()
            | pl.col("UNIT_KEY").is_null()
            | pl.col("QUANTILE_GROUP_KEY").is_null()
            | ~valid_resolution
            | ~pl.col("CODE").eq_missing(
                pl.col("LOINC_RESOLVED_CODE")
            )
        )
    ).height
    if invalid_included:
        raise RuntimeError(
            f"{invalid_included:,} included observation rows have an "
            "invalid strict-stream representation"
        )

    active_on_excluded = frame.filter(
        ~pl.col("INCLUDE_IN_MODEL")
        & (
            pl.col("CODE").is_not_null()
            | pl.col("SYSTEM").is_not_null()
            | pl.col("DESCRIPTION").is_not_null()
            | pl.col("NUMERIC_VALUE").is_not_null()
            | pl.col("UNIT").is_not_null()
            | pl.col("UNIT_KEY").is_not_null()
            | pl.col("QUANTILE_GROUP_KEY").is_not_null()
        )
    ).height
    if active_on_excluded:
        raise RuntimeError(
            f"{active_on_excluded:,} excluded observation rows still expose "
            "active model fields"
        )

    disagreement = frame.filter(
        ~pl.col("CODE").eq_missing(pl.col("NORMALIZED_CODE"))
        | ~pl.col("SYSTEM").eq_missing(pl.col("NORMALIZED_SYSTEM"))
        | ~pl.col("DESCRIPTION").eq_missing(
            pl.col("NORMALIZED_DESCRIPTION")
        )
        | ~pl.col("NUMERIC_VALUE").eq_missing(
            pl.col("NORMALIZED_NUMERIC_VALUE")
        )
        | ~pl.col("UNIT").eq_missing(pl.col("NORMALIZED_UNIT"))
    ).height
    if disagreement:
        raise RuntimeError(
            f"{disagreement:,} observation rows have active and normalized "
            "fields that disagree"
        )

    return {
        "rows": frame.height,
        "included_rows": int(frame.get_column("INCLUDE_IN_MODEL").sum()),
        "included_no_unit_rows": int(
            frame.select(
                (
                    pl.col("INCLUDE_IN_MODEL")
                    & (pl.col("UNIT_KEY") == NO_UNIT)
                ).sum()
            ).item()
        ),
        "included_replaced_loinc_rows": int(
            frame.select(
                (
                    pl.col("INCLUDE_IN_MODEL")
                    & (
                        pl.col("LOINC_RESOLUTION_STATUS")
                        == "replaced_by_active"
                    )
                ).sum()
            ).item()
        ),
    }

def update_summary(
    aggregate: dict[tuple[Any, ...], dict[str, Any]],
    frame: pl.DataFrame,
) -> None:
    grouped = (
        frame
        .group_by(list(SUMMARY_KEY_COLUMNS))
        .agg(
            pl.len().alias("observation_events"),
            pl.col("NUMERIC_VALUE").count().alias("numeric_event_count"),
            pl.col("NUMERIC_VALUE").min().alias("numeric_min"),
            pl.col("NUMERIC_VALUE").max().alias("numeric_max"),
        )
    )

    for row in grouped.iter_rows(named=True):
        key = tuple(row[column] for column in SUMMARY_KEY_COLUMNS)
        current = aggregate.get(key)
        if current is None:
            aggregate[key] = dict(row)
            continue

        current["observation_events"] += int(row["observation_events"])
        current["numeric_event_count"] += int(row["numeric_event_count"])

        candidate_min = row["numeric_min"]
        candidate_max = row["numeric_max"]
        if candidate_min is not None:
            if current["numeric_min"] is None:
                current["numeric_min"] = candidate_min
            else:
                current["numeric_min"] = min(
                    current["numeric_min"], candidate_min
                )
        if candidate_max is not None:
            if current["numeric_max"] is None:
                current["numeric_max"] = candidate_max
            else:
                current["numeric_max"] = max(
                    current["numeric_max"], candidate_max
                )


def summary_schema() -> dict[str, pl.DataType]:
    """Return the fixed schema for the incremental audit summary.

    Replacement-only fields are null for most rows and strings for legacy
    LOINC rows. Supplying the schema explicitly prevents Polars from inferring
    a Null dtype from early rows and then failing when a replacement code such
    as ``77147-7`` appears later.
    """
    return {
        "SOURCE_CODE": pl.String,
        "SOURCE_DESCRIPTION": pl.String,
        "SOURCE_CATEGORY": pl.String,
        "SOURCE_TYPE": pl.String,
        "SOURCE_UNIT_KEY": pl.String,
        "LOINC_REFERENCE_ACTIVE": pl.Boolean,
        "LOINC_RESOLUTION_STATUS": pl.String,
        "LOINC_REPLACEMENT_CODE": pl.String,
        "ALIGNMENT_STATUS": pl.String,
        "INCLUDE_IN_MODEL": pl.Boolean,
        "observation_events": pl.Int64,
        "numeric_event_count": pl.Int64,
        "numeric_min": pl.Float64,
        "numeric_max": pl.Float64,
    }


def summary_dataframe(
    aggregate: dict[tuple[Any, ...], dict[str, Any]],
) -> pl.DataFrame:
    schema = summary_schema()
    if not aggregate:
        return pl.DataFrame(schema=schema)

    return (
        pl.DataFrame(
            list(aggregate.values()),
            schema=schema,
            strict=False,
        )
        .sort(
            ["observation_events", "SOURCE_CODE", "SOURCE_UNIT_KEY"],
            descending=[True, False, False],
        )
    )


def write_summary_artifacts(
    *,
    summary: pl.DataFrame,
    vocab_dir: Path,
    review_display_limit: int,
) -> dict[str, list[dict[str, Any]]]:
    """Write compact audit tables for all, non-numeric, and terminology exclusions."""
    vocab_dir.mkdir(parents=True, exist_ok=True)
    summary.write_parquet(
        vocab_dir / "observation_code_unit_summary.parquet"
    )
    summary.write_csv(
        vocab_dir / "observation_code_unit_summary.csv"
    )

    laboratory_filter = (
        pl.col("SOURCE_CATEGORY")
        .str.to_lowercase()
        .str.contains(r"\blaboratory\b")
        .fill_null(False)
    )
    review = (
        summary
        .filter((~pl.col("INCLUDE_IN_MODEL")) & laboratory_filter)
        .sort("observation_events", descending=True)
    )
    review.write_csv(vocab_dir / "observation_review.csv")

    non_numeric_statuses = {
        "excluded_non_numeric_type",
        "excluded_non_numeric_value",
        "excluded_non_finite_value",
    }
    terminology_statuses = {
        "excluded_invalid_loinc_format",
        "excluded_loinc_not_in_athena",
        "excluded_ambiguous_loinc_replacement",
        "excluded_inactive_loinc_without_replacement",
    }

    non_numeric_review = (
        review
        .filter(pl.col("ALIGNMENT_STATUS").is_in(sorted(non_numeric_statuses)))
        .sort("observation_events", descending=True)
    )
    non_numeric_review.write_csv(
        vocab_dir / "observation_non_numeric_laboratory_review.csv"
    )

    terminology_review = (
        review
        .filter(pl.col("ALIGNMENT_STATUS").is_in(sorted(terminology_statuses)))
        .sort("observation_events", descending=True)
    )
    terminology_review.write_csv(
        vocab_dir / "observation_terminology_exclusion_review.csv"
    )

    return {
        "all_excluded_laboratory": review.head(
            review_display_limit
        ).to_dicts(),
        "non_numeric_laboratory": non_numeric_review.head(
            review_display_limit
        ).to_dicts(),
        "terminology_exclusions": terminology_review.head(
            review_display_limit
        ).to_dicts(),
    }


def summarize_by(
    summary: pl.DataFrame,
    column: str,
) -> list[dict[str, Any]]:
    return (
        summary
        .group_by(column)
        .agg(
            pl.col("observation_events").sum().alias("observation_events"),
            pl.len().alias("code_unit_rows"),
        )
        .sort("observation_events", descending=True)
        .to_dicts()
    )



def summary_count_map(
    summary: pl.DataFrame,
    column: str,
) -> dict[str, int]:
    return {
        str(row[column]): int(row["observation_events"])
        for row in summarize_by(summary, column)
    }



def build_reporting_metrics(
    *,
    summary: pl.DataFrame,
    total_rows: int,
    included_rows: int,
    included_no_unit_rows: int,
    included_codes: int,
    included_pairs: int,
) -> tuple[dict[str, int], dict[str, float | None]]:
    """Build explicit Curiosity-style laboratory denominators and rates."""
    status = summary_count_map(summary, "ALIGNMENT_STATUS")

    non_laboratory_rows = status.get("excluded_non_laboratory", 0)
    laboratory_rows = total_rows - non_laboratory_rows

    invalid_format_rows = status.get(
        "excluded_invalid_loinc_format", 0
    )
    missing_athena_rows = status.get(
        "excluded_loinc_not_in_athena", 0
    )
    ambiguous_replacement_rows = status.get(
        "excluded_ambiguous_loinc_replacement", 0
    )
    inactive_without_replacement_rows = status.get(
        "excluded_inactive_loinc_without_replacement", 0
    )
    replaced_loinc_rows = status.get(
        "included_numeric_laboratory_replaced_loinc", 0
    )
    non_numeric_type_rows = status.get(
        "excluded_non_numeric_type", 0
    )
    non_numeric_value_rows = status.get(
        "excluded_non_numeric_value", 0
    )
    non_finite_rows = status.get("excluded_non_finite_value", 0)

    terminology_excluded_rows = (
        invalid_format_rows
        + missing_athena_rows
        + ambiguous_replacement_rows
        + inactive_without_replacement_rows
    )
    terminology_resolved_rows = replaced_loinc_rows
    resolvable_loinc_laboratory_rows = (
        laboratory_rows - terminology_excluded_rows
    )
    non_numeric_laboratory_rows = (
        non_numeric_type_rows + non_numeric_value_rows + non_finite_rows
    )

    counts = {
        "total_rows": total_rows,
        "laboratory_rows": laboratory_rows,
        "non_laboratory_rows": non_laboratory_rows,
        "resolvable_loinc_laboratory_rows": resolvable_loinc_laboratory_rows,
        "numeric_lab_candidate_rows": included_rows,
        "included_rows": included_rows,
        "included_rows_with_exact_active_loinc": (
            included_rows - replaced_loinc_rows
        ),
        "included_rows_with_replaced_loinc": replaced_loinc_rows,
        "excluded_rows": total_rows - included_rows,
        "excluded_laboratory_rows": laboratory_rows - included_rows,
        "excluded_non_numeric_laboratory_rows": non_numeric_laboratory_rows,
        "excluded_non_numeric_type_rows": non_numeric_type_rows,
        "excluded_non_numeric_value_rows": non_numeric_value_rows,
        "excluded_non_finite_value_rows": non_finite_rows,
        "excluded_terminology_rows": terminology_excluded_rows,
        "resolved_legacy_terminology_rows": terminology_resolved_rows,
        "excluded_invalid_loinc_format_rows": invalid_format_rows,
        "excluded_loinc_not_in_athena_rows": missing_athena_rows,
        "excluded_ambiguous_loinc_replacement_rows": (
            ambiguous_replacement_rows
        ),
        "excluded_inactive_loinc_without_replacement_rows": (
            inactive_without_replacement_rows
        ),
        "included_no_unit_rows": included_no_unit_rows,
        "included_loinc_codes": included_codes,
        "included_code_unit_pairs": included_pairs,
    }

    rates: dict[str, float | None] = {
        "laboratory_share_of_all_observations": (
            laboratory_rows / total_rows if total_rows else None
        ),
        "numeric_lab_share_of_all_observations": (
            included_rows / total_rows if total_rows else None
        ),
        "numeric_lab_acceptance_among_laboratory_rows": (
            included_rows / laboratory_rows if laboratory_rows else None
        ),
        "non_numeric_share_among_laboratory_rows": (
            non_numeric_laboratory_rows / laboratory_rows
            if laboratory_rows
            else None
        ),
        "terminology_exclusion_share_among_laboratory_rows": (
            terminology_excluded_rows / laboratory_rows
            if laboratory_rows
            else None
        ),
        "legacy_loinc_remap_share_among_laboratory_rows": (
            replaced_loinc_rows / laboratory_rows
            if laboratory_rows
            else None
        ),
    }
    return counts, rates

def curiosity_policy_payload() -> dict[str, Any]:
    return {
        "reference_model": "Curiosity",
        "published_numeric_lab_vocabulary_limit": (
            CURIOSITY_NUMERIC_LAB_VOCABULARY_LIMIT
        ),
        "categorical_laboratory_results_tokenized": False,
        "alignment_stage_behavior": (
            "Retain all source rows; expose finite numeric results whose LOINC "
            "is active or resolves through Athena lifecycle relationships to "
            "one unique active successor."
        ),
        "frequency_based_loinc_selection": {
            "performed_in_alignment_stage": False,
            "deferred_until_subject_split": True,
            "fit_population": "MEDS training subjects only",
            "maximum_loinc_tests": CURIOSITY_NUMERIC_LAB_VOCABULARY_LIMIT,
            "reason": (
                "Avoid selecting the vocabulary using validation or test "
                "subjects."
            ),
        },
        "numeric_value_encoding": {
            "tokens_per_result": 2,
            "first_token": "LOINC test",
            "second_token": "generic quantile Q1-Q10",
            "quantile_stratification": "LOINC and normalized measurement unit",
            "quantiles_fit_in_alignment_stage": False,
            "quantiles_fit_population": "MEDS training subjects only",
        },
    }


def align_dataset(
    *,
    dataset: str,
    input_path: Path,
    output_path: Path,
    vocab_dir: Path,
    report_path: Path,
    loinc_reference: pl.DataFrame,
    reference_metadata: dict[str, Any],
    batch_size: int,
    review_display_limit: int,
) -> dict[str, Any]:
    pa, pq = require_pyarrow()

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    parquet_file = pq.ParquetFile(input_path)
    source_columns = parquet_file.schema_arrow.names
    require_columns(
        source_columns,
        REQUIRED_SOURCE_COLUMNS,
        "Synthea observations",
    )

    source_rows = int(parquet_file.metadata.num_rows)
    LOGGER.info(
        "Aligning Curiosity-style numeric observations (%s) in batches of %s rows",
        dataset,
        f"{batch_size:,}",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".parquet.tmp")
    temporary_path.unlink(missing_ok=True)

    writer = None
    writer_schema = None
    total_rows = 0
    included_rows = 0
    included_no_unit_rows = 0
    included_replaced_loinc_rows = 0
    included_codes: set[str] = set()
    included_pairs: set[str] = set()
    aggregate: dict[tuple[Any, ...], dict[str, Any]] = {}

    try:
        for batch_number, arrow_batch in enumerate(
            parquet_file.iter_batches(
                batch_size=batch_size,
                use_threads=False,
            ),
            start=1,
        ):
            source_batch = pl.from_arrow(arrow_batch)
            aligned_batch = align_observation_batch(
                source_batch,
                loinc_reference,
            )
            batch_counts = validate_aligned_batch(aligned_batch)

            total_rows += batch_counts["rows"]
            included_rows += batch_counts["included_rows"]
            included_no_unit_rows += batch_counts[
                "included_no_unit_rows"
            ]
            included_replaced_loinc_rows += batch_counts[
                "included_replaced_loinc_rows"
            ]

            included = aligned_batch.filter(
                pl.col("INCLUDE_IN_MODEL")
            )
            if included.height:
                included_codes.update(
                    included.get_column("CODE")
                    .drop_nulls()
                    .unique()
                    .to_list()
                )
                included_pairs.update(
                    included.get_column("QUANTILE_GROUP_KEY")
                    .drop_nulls()
                    .unique()
                    .to_list()
                )

            update_summary(aggregate, aligned_batch)

            arrow_table = aligned_batch.to_arrow()
            if writer is None:
                writer_schema = arrow_table.schema
                writer = pq.ParquetWriter(
                    temporary_path,
                    writer_schema,
                    compression="zstd",
                    use_dictionary=True,
                )
            elif arrow_table.schema != writer_schema:
                arrow_table = arrow_table.cast(
                    writer_schema,
                    safe=False,
                )

            writer.write_table(
                arrow_table,
                row_group_size=aligned_batch.height,
            )

            if batch_number % 10 == 0:
                LOGGER.info(
                    "%s: processed %s / %s observation rows",
                    dataset,
                    f"{total_rows:,}",
                    f"{source_rows:,}",
                )

        if writer is None:
            empty_source = pl.from_arrow(
                pa.Table.from_batches([], schema=parquet_file.schema_arrow)
            )
            empty_aligned = align_observation_batch(
                empty_source,
                loinc_reference,
            )
            empty_table = empty_aligned.to_arrow()
            writer_schema = empty_table.schema
            writer = pq.ParquetWriter(
                temporary_path,
                writer_schema,
                compression="zstd",
                use_dictionary=True,
            )
            writer.write_table(empty_table)

        writer.close()
        writer = None

        if total_rows != source_rows:
            raise RuntimeError(
                "Observation alignment changed row count: "
                f"source={source_rows:,}, aligned={total_rows:,}"
            )

        os.replace(temporary_path, output_path)
    except Exception:
        if writer is not None:
            writer.close()
        temporary_path.unlink(missing_ok=True)
        raise

    summary = summary_dataframe(aggregate)
    review_samples = write_summary_artifacts(
        summary=summary,
        vocab_dir=vocab_dir,
        review_display_limit=review_display_limit,
    )

    counts, rates = build_reporting_metrics(
        summary=summary,
        total_rows=total_rows,
        included_rows=included_rows,
        included_no_unit_rows=included_no_unit_rows,
        included_codes=len(included_codes),
        included_pairs=len(included_pairs),
    )

    report = {
        "pipeline": "observation_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "build_marker": BUILD_MARKER,
        "alignment_schema_version": ALIGNMENT_SCHEMA_VERSION,
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "dataset": dataset,
        "dataset_scope": "one requested Synthea dataset partition",
        "other_dataset_partitions_scanned": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(input_path),
        "output": str(output_path),
        "vocab_dir": str(vocab_dir),
        "report_output": str(report_path),
        "batch_size": batch_size,
        "loinc_reference": {
            "source": "Athena CONCEPT.csv + CONCEPT_RELATIONSHIP.csv",
            **reference_metadata,
        },
        "counts": counts,
        "rates": rates,
        "included_event_coverage": rates[
            "numeric_lab_share_of_all_observations"
        ],
        "alignment_status_summary": summarize_by(
            summary, "ALIGNMENT_STATUS"
        ),
        "source_category_summary": summarize_by(
            summary, "SOURCE_CATEGORY"
        ),
        "excluded_laboratory_sample": review_samples[
            "all_excluded_laboratory"
        ],
        "excluded_non_numeric_laboratory_sample": review_samples[
            "non_numeric_laboratory"
        ],
        "terminology_exclusion_sample": review_samples[
            "terminology_exclusions"
        ],
        "curiosity_lab_policy": curiosity_policy_payload(),
        "unit_policy": {
            "conversion_performed": False,
            "whitespace_removed": True,
            "unicode_micro_normalized_to_ascii_u": True,
            "missing_unit_key": NO_UNIT,
        },
        "quantile_policy": {
            "fit_in_alignment_stage": False,
            "fit_after_subject_split": True,
            "fit_population": "MEDS training subjects only",
            "group_key": "QUANTILE_GROUP_KEY",
            "group_definition": "resolved active LOINC code and conservative unit key",
            "number_of_bins": 10,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "pipeline": "observation_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "build_marker": BUILD_MARKER,
        "alignment_schema_version": ALIGNMENT_SCHEMA_VERSION,
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "dataset": dataset,
        "dataset_scope": "one requested Synthea dataset partition",
        "other_dataset_partitions_scanned": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(input_path),
            "bytes": input_path.stat().st_size,
            "modified_ns": input_path.stat().st_mtime_ns,
            "rows": source_rows,
        },
        "loinc_reference": {
            "source": "Athena CONCEPT.csv + CONCEPT_RELATIONSHIP.csv",
            **reference_metadata,
        },
        "output": str(output_path),
        "report": str(report_path),
        "batch_size": batch_size,
        "counts": counts,
        "rates": rates,
        "curiosity_lab_policy": curiosity_policy_payload(),
        "frequency_based_loinc_selection_included": False,
        "quantile_cut_points_included": False,
    }
    vocab_dir.mkdir(parents=True, exist_ok=True)
    (vocab_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return report


def print_human_summary(
    report: dict[str, Any],
    *,
    review_display_limit: int,
) -> None:
    counts = report["counts"]
    rates = report["rates"]
    total = int(counts["total_rows"])
    laboratory = int(counts["laboratory_rows"])
    included = int(counts["included_rows"])
    excluded_labs = int(counts["excluded_laboratory_rows"])
    non_numeric = int(counts["excluded_non_numeric_laboratory_rows"])
    terminology = int(counts["excluded_terminology_rows"])

    print(f"\nObservation alignment complete: {report['dataset']}")
    print(f"  Rows retained:       {total:,} / {total:,}")
    print(
        f"  Laboratory rows:     {laboratory:,} / {total:,} "
        f"({rates['laboratory_share_of_all_observations']:.3%} of all)"
    )
    print(
        f"  Accepted numeric:    {included:,} / {laboratory:,} labs "
        f"({rates['numeric_lab_acceptance_among_laboratory_rows']:.3%})"
    )
    print(
        f"  Accepted / all rows: {included:,} / {total:,} "
        f"({rates['numeric_lab_share_of_all_observations']:.3%})"
    )
    print(f"  Excluded lab rows:   {excluded_labs:,}")
    print(f"    Non-numeric:       {non_numeric:,}")
    print(f"    Terminology:       {terminology:,}")
    print(
        "  Legacy LOINC remap: "
        f"{int(counts.get('included_rows_with_replaced_loinc', 0)):,} "
        "included rows"
    )
    print(
        "  Numeric LOINCs:      "
        f"{int(counts['included_loinc_codes']):,} candidates"
    )
    print(
        "  LOINC/unit pairs:    "
        f"{int(counts['included_code_unit_pairs']):,}"
    )
    print(
        "  NO_UNIT events:      "
        f"{int(counts['included_no_unit_rows']):,}"
    )
    print("  LOINC reference:     Athena LOINC concepts with active-successor resolution")
    print(
        "  Curiosity policy:    numeric labs only; top 1,000 and "
        "Q1-Q10 fit after training-subject split"
    )
    print(f"  Batch size:          {int(report['batch_size']):,}")
    print(f"  Output:              {report['output']}")
    print(f"  Vocabulary:          {report['vocab_dir']}")
    print(f"  Report:              {report['report_output']}")

    sample = list(report.get("excluded_laboratory_sample", []))
    if not sample or review_display_limit == 0:
        return

    print("\nMost common excluded laboratory observations")
    for row in sample[:review_display_limit]:
        code = str(row.get("SOURCE_CODE") or "<missing>")
        count = int(row.get("observation_events") or 0)
        description = row.get("SOURCE_DESCRIPTION") or "<no description>"
        status = row.get("ALIGNMENT_STATUS") or "unknown"
        print(
            f"  {code:>16}  {count:>10,} events  "
            f"{status}: {description}"
        )


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sizes",
        nargs="+",
        required=True,
        choices=("small", "full"),
        help="One or more Synthea dataset partitions to process independently.",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/interim/synthea_parquet"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/interim/EMR_aligned"),
    )
    parser.add_argument(
        "--vocab-output-root",
        type=Path,
        default=Path("data/interim/vocab/observations"),
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/alignment"),
    )
    parser.add_argument(
        "--athena-dir",
        type=Path,
        default=Path("resources/athena"),
        help="Directory containing Athena CONCEPT.csv.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100_000,
        help=(
            "Maximum source rows processed in memory at once. Reduce this "
            "value if the operating system still terminates the full run."
        ),
    )
    parser.add_argument(
        "--review-display-limit",
        type=int,
        default=25,
        help="Maximum excluded laboratory concepts printed per dataset.",
    )
    logging_group = parser.add_mutually_exclusive_group()
    logging_group.add_argument("--verbose", action="store_true")
    logging_group.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--print-report",
        action="store_true",
        help="Print the complete JSON report to stdout.",
    )



def add_report_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sizes",
        nargs="+",
        required=True,
        choices=("small", "full"),
        help="Existing dataset-scoped observation reports to refresh.",
    )
    parser.add_argument(
        "--vocab-output-root",
        type=Path,
        default=Path("data/interim/vocab/observations"),
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/alignment"),
    )
    parser.add_argument(
        "--review-display-limit",
        type=int,
        default=25,
    )
    logging_group = parser.add_mutually_exclusive_group()
    logging_group.add_argument("--verbose", action="store_true")
    logging_group.add_argument("--quiet", action="store_true")
    parser.add_argument("--print-report", action="store_true")


def refresh_existing_report(
    *,
    dataset: str,
    vocab_dir: Path,
    report_path: Path,
    review_display_limit: int,
) -> dict[str, Any]:
    """Refresh reports from artifacts created by this pipeline version.

    Outputs from earlier versions cannot be upgraded by report-only refresh
    when normalization or inclusion behavior has changed.
    """
    summary_path = vocab_dir / "observation_code_unit_summary.parquet"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    if not report_path.exists():
        raise FileNotFoundError(report_path)

    summary = pl.read_parquet(summary_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("pipeline_version") != PIPELINE_VERSION:
        raise RuntimeError(
            "The report command cannot convert pre-v5 aligned observation "
            "files because v5 changes LOINC normalization and inclusion. "
            "Rerun the observation alignment with the v5 code."
        )
    old_counts = report.get("counts", {})
    total_rows = int(old_counts.get("total_rows", 0))
    if not total_rows:
        total_rows = int(summary.get_column("observation_events").sum())

    included_rows = int(
        summary.filter(pl.col("INCLUDE_IN_MODEL"))
        .get_column("observation_events")
        .sum()
    )
    included_no_unit_rows = int(
        summary.filter(
            pl.col("INCLUDE_IN_MODEL")
            & (pl.col("SOURCE_UNIT_KEY") == NO_UNIT)
        )
        .get_column("observation_events")
        .sum()
    )
    included_codes = int(
        summary.filter(pl.col("INCLUDE_IN_MODEL"))
        .get_column("SOURCE_CODE")
        .drop_nulls()
        .n_unique()
    )
    included_pairs = int(
        summary.filter(pl.col("INCLUDE_IN_MODEL"))
        .select(["SOURCE_CODE", "SOURCE_UNIT_KEY"])
        .unique()
        .height
    )

    review_samples = write_summary_artifacts(
        summary=summary,
        vocab_dir=vocab_dir,
        review_display_limit=review_display_limit,
    )
    counts, rates = build_reporting_metrics(
        summary=summary,
        total_rows=total_rows,
        included_rows=included_rows,
        included_no_unit_rows=included_no_unit_rows,
        included_codes=included_codes,
        included_pairs=included_pairs,
    )

    report.update(
        {
            "report_schema_version": REPORT_SCHEMA_VERSION,
            "report_refreshed_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "report_generated_by_pipeline_version": PIPELINE_VERSION,
            "counts": counts,
            "rates": rates,
            "included_event_coverage": rates[
                "numeric_lab_share_of_all_observations"
            ],
            "alignment_status_summary": summarize_by(
                summary, "ALIGNMENT_STATUS"
            ),
            "source_category_summary": summarize_by(
                summary, "SOURCE_CATEGORY"
            ),
            "excluded_laboratory_sample": review_samples[
                "all_excluded_laboratory"
            ],
            "excluded_non_numeric_laboratory_sample": review_samples[
                "non_numeric_laboratory"
            ],
            "terminology_exclusion_sample": review_samples[
                "terminology_exclusions"
            ],
            "curiosity_lab_policy": curiosity_policy_payload(),
        }
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest_path = vocab_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(
            {
                "report_schema_version": REPORT_SCHEMA_VERSION,
                "report_refreshed_at_utc": report[
                    "report_refreshed_at_utc"
                ],
                "counts": counts,
                "rates": rates,
                "curiosity_lab_policy": curiosity_policy_payload(),
                "frequency_based_loinc_selection_included": False,
                "quantile_cut_points_included": False,
            }
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

    return report


def refresh_reports(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.review_display_limit < 0:
        raise ValueError("--review-display-limit must be nonnegative")

    reports: list[dict[str, Any]] = []
    for dataset in list(dict.fromkeys(args.sizes)):
        report = refresh_existing_report(
            dataset=dataset,
            vocab_dir=args.vocab_output_root / dataset,
            report_path=args.report_root / f"observations_{dataset}.json",
            review_display_limit=args.review_display_limit,
        )
        reports.append(report)
        if not args.quiet:
            print_human_summary(
                report,
                review_display_limit=args.review_display_limit,
            )

    if args.print_report:
        payload: Any = reports[0] if len(reports) == 1 else reports
        print(json.dumps(payload, indent=2))
    return reports


def parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Align Synthea observations to the Curiosity-style numeric LOINC "
            "laboratory candidate stream using local Athena validation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser(
        "run",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_run_arguments(run)
    report = subparsers.add_parser(
        "report",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        help=(
            "Refresh Curiosity-style reporting from existing compact summary "
            "artifacts without rescanning the full observation table."
        ),
    )
    add_report_arguments(report)
    return parser.parse_args(sys.argv[1:] if argv is None else argv)


def configure_logging(*, verbose: bool, quiet: bool) -> None:
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def run_alignment(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.review_display_limit < 0:
        raise ValueError("--review-display-limit must be nonnegative")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    LOGGER.info("Observation alignment pipeline version: %s", PIPELINE_VERSION)
    LOGGER.info("Observation alignment build marker: %s", BUILD_MARKER)
    LOGGER.info("Observation alignment script: %s", Path(__file__).resolve())
    LOGGER.info("Loading Athena LOINC concepts and replacement relationships")

    loinc_reference, reference_metadata = load_athena_loinc_reference(
        args.athena_dir
    )
    LOGGER.info(
        "Loaded %s unique LOINC codes from Athena (%s active, %s inactive)",
        f"{reference_metadata['unique_loinc_codes']:,}",
        f"{reference_metadata['active_loinc_codes']:,}",
        f"{reference_metadata['inactive_loinc_codes']:,}",
    )

    reports: list[dict[str, Any]] = []
    for dataset in list(dict.fromkeys(args.sizes)):
        report = align_dataset(
            dataset=dataset,
            input_path=args.input_root / dataset / "observations.parquet",
            output_path=args.output_root / dataset / "observations.parquet",
            vocab_dir=args.vocab_output_root / dataset,
            report_path=args.report_root / f"observations_{dataset}.json",
            loinc_reference=loinc_reference,
            reference_metadata=reference_metadata,
            batch_size=args.batch_size,
            review_display_limit=args.review_display_limit,
        )
        reports.append(report)
        if not args.quiet:
            print_human_summary(
                report,
                review_display_limit=args.review_display_limit,
            )

    if args.print_report:
        payload: Any = reports[0] if len(reports) == 1 else reports
        print(json.dumps(payload, indent=2))
    return reports


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose, quiet=args.quiet)
    if args.command == "run":
        run_alignment(args)
        return
    if args.command == "report":
        refresh_reports(args)
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
