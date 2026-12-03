from __future__ import annotations

"""Pragmatic Synthea encounter alignment pipeline.

Normal use:
    python src/seek/alignment/encounter_alignment.py run \
      --sizes small full

This stage prepares the encounter-header attributes used by Curiosity-style
serialization:

* encounter type, from ENCOUNTERCLASS
* raw provider specialty, from encounters.PROVIDER joined to providers.Id
* model-facing department specialty, from encounter setting, reviewed overrides, and source provider specialty
* audit-only clinical service-line suggestion, derived from chief complaint
* encounter reason, from REASONCODE / REASONDESCRIPTION
* Curiosity-style chief-complaint analogue fields derived from that reason
* optional body location, derived conservatively from reason text

The stage preserves the original encounter columns and does not emit final
model tokens. Synthea encounter reasons are not literal patient-stated chief
complaints; they are retained as the closest available structured analogue. Missing
reasons are expected absence. Raw provider specialty is retained for provenance. The model-facing department
specialty is derived deterministically from encounter class, reviewed overrides,
and finally the source provider specialty. Chief-complaint rules are retained only
as audit-only clinical service-line suggestions. Missing values resolve
to UNSPECIFIED so each encounter can still receive a department-specialty token.
"""

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import polars as pl


LOGGER = logging.getLogger(__name__)
PIPELINE_VERSION = "2026-07-28-encounter-header-v9-direct-schema"
ALIGNMENT_SCHEMA_VERSION = "1.0"
BUILD_MARKER = "SEEK_ENCOUNTER_ALIGNMENT_V9_DIRECT_SCHEMA_20260728"

UNSPECIFIED = "UNSPECIFIED"

BODY_LOCATION_OVERRIDE_ACTION_MAP = "map"
BODY_LOCATION_OVERRIDE_ACTION_NO_LOCATION = "no_location"
VALID_BODY_LOCATION_OVERRIDE_ACTIONS = {
    BODY_LOCATION_OVERRIDE_ACTION_MAP,
    BODY_LOCATION_OVERRIDE_ACTION_NO_LOCATION,
}
BODY_LOCATION_CODE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")


DEPARTMENT_SPECIALTY_OVERRIDE_ACTION_MAP = "map"
DEPARTMENT_SPECIALTY_OVERRIDE_ACTION_USE_SOURCE = "use_source"
VALID_DEPARTMENT_SPECIALTY_OVERRIDE_ACTIONS = {
    DEPARTMENT_SPECIALTY_OVERRIDE_ACTION_MAP,
    DEPARTMENT_SPECIALTY_OVERRIDE_ACTION_USE_SOURCE,
}
DEPARTMENT_SPECIALTY_CODE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")

# Encounter classes that strongly imply the department responsible for the
# encounter. These take precedence over wildcard complaint rules, while an
# exact class-specific reviewed override can still supersede them.
if __package__:
    from ._local_rules import load_rule as _load_private_rule
else:
    from _local_rules import load_rule as _load_private_rule

DEPARTMENT_SPECIALTY_CLASS_RULES: dict[str, tuple[str, str]] = _load_private_rule("encounter_alignment", "DEPARTMENT_SPECIALTY_CLASS_RULES")

# High-confidence complaint-to-service-line suggestions. These do not populate
# the model-facing department specialty. The order is intentional: specific
# clinical families appear before broader catch-all families.
DEPARTMENT_SPECIALTY_COMPLAINT_RULES: tuple[
    tuple[str, str, str, str], ...
] = _load_private_rule("encounter_alignment", "DEPARTMENT_SPECIALTY_COMPLAINT_RULES")

DEPARTMENT_SPECIALTY_REGRESSION_CASES: dict[str, str] = _load_private_rule("encounter_alignment", "DEPARTMENT_SPECIALTY_REGRESSION_CASES")

# Known Synthea encounter classes. Unknown nonempty values are retained through
# a deterministic uppercase slug rather than excluded.
ENCOUNTER_CLASS_MAP: dict[str, tuple[str, str]] = _load_private_rule("encounter_alignment", "ENCOUNTER_CLASS_MAP")

# Curiosity uses a chief-complaint name token followed by an optional body-
# location token. Synthea does not generate a true patient-stated chief complaint;
# its encounter.reason field can be a disorder, finding, procedure, or care purpose.
# SEEK therefore preserves it as an encounter reason and exposes it as the closest
# available Curiosity-style chief-complaint analogue. Body location is inferred
# conservatively from explicit anatomical morphology in the reason description.
BODY_LOCATION_RULES: tuple[tuple[str, str], ...] = _load_private_rule("encounter_alignment", "BODY_LOCATION_RULES")

LATERALITY_RULES: tuple[tuple[str, str], ...] = _load_private_rule("encounter_alignment", "LATERALITY_RULES")

BODY_LOCATION_REGRESSION_CASES: dict[str, str] = _load_private_rule("encounter_alignment", "BODY_LOCATION_REGRESSION_CASES")

NON_LATERAL_LOCATIONS = _load_private_rule("encounter_alignment", "NON_LATERAL_LOCATIONS")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def require_columns(
    columns: Iterable[str],
    required: set[str],
    label: str,
) -> None:
    missing = required - set(columns)
    if missing:
        raise RuntimeError(f"{label} is missing required columns: {sorted(missing)}")


def configure_logging(*, verbose: bool, quiet: bool) -> None:
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def normalize_text_value(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    return text or None


def normalize_code_value(value: Any) -> str | None:
    text = normalize_text_value(value)
    if text is None:
        return None
    return re.sub(r"\.0$", "", text)


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Z0-9]+", "_", value.upper()).strip("_")
    return slug or UNSPECIFIED


def description_reason_key(description: str) -> str:
    digest = hashlib.sha256(description.casefold().encode("utf-8")).hexdigest()[:16]
    return f"TEXT:{digest}"


def body_location_name(code: str | None) -> str | None:
    return code.replace("_", " ").title() if code else None



def specialty_context_key_expr() -> pl.Expr:
    return pl.concat_str(
        [
            pl.col("_encounter_class").fill_null("<NULL>"),
            pl.col("_reason_key").fill_null("<NULL>"),
            pl.col("source_provider_speciality").fill_null("<NULL>"),
            pl.col("_source_provider_speciality_status").fill_null("<NULL>"),
        ],
        separator="||",
    )


def specialty_display_name(value: str) -> str:
    return value.replace("_", " ").strip().title()


def extract_department_specialty(
    description: str | None,
) -> tuple[str | None, str | None, str | None]:
    if not description:
        return None, None, None
    normalized = description.lower()
    for code, name, pattern, rule_id in DEPARTMENT_SPECIALTY_COMPLAINT_RULES:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return code, name, rule_id
    return None, None, None


def validate_department_specialty_rules() -> None:
    failures: list[str] = []
    for description, expected_code in DEPARTMENT_SPECIALTY_REGRESSION_CASES.items():
        actual_code, _name, _rule = extract_department_specialty(description)
        if actual_code != expected_code:
            failures.append(
                f"{description!r}: expected {expected_code}, got {actual_code}"
            )
    if failures:
        raise RuntimeError(
            "Department-specialty regression checks failed:\n  "
            + "\n  ".join(failures)
        )


def empty_department_specialty_overrides() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "encounter_class": pl.String,
            "chief_complaint_system": pl.String,
            "chief_complaint_code": pl.String,
            "action": pl.String,
            "department_specialty_code": pl.String,
            "department_specialty_name": pl.String,
            "note": pl.String,
        }
    )


def load_department_specialty_overrides(path: Path | None) -> pl.DataFrame:
    if path is None:
        return empty_department_specialty_overrides()
    if not path.exists():
        raise FileNotFoundError(
            f"Department-specialty override file not found: {path}"
        )

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "encounter_class",
            "chief_complaint_system",
            "chief_complaint_code",
            "action",
            "department_specialty_code",
            "department_specialty_name",
            "note",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Department-specialty override file missing columns: "
                f"{sorted(missing)}"
            )

        rows: list[dict[str, str | None]] = []
        seen: set[tuple[str, str, str]] = set()
        for row_number, row in enumerate(reader, start=2):
            action = str(row.get("action") or "").strip().lower()
            if not action:
                continue
            if action not in VALID_DEPARTMENT_SPECIALTY_OVERRIDE_ACTIONS:
                raise ValueError(
                    f"Invalid department-specialty action {action!r} at row "
                    f"{row_number}; expected one of "
                    f"{sorted(VALID_DEPARTMENT_SPECIALTY_OVERRIDE_ACTIONS)}"
                )

            encounter_class = str(row.get("encounter_class") or "").strip().lower()
            encounter_class = re.sub(r"[^a-z0-9]+", "_", encounter_class).strip("_")
            encounter_class = encounter_class or "*"
            system = str(row.get("chief_complaint_system") or "").strip().upper()
            code = normalize_code_value(row.get("chief_complaint_code"))
            specialty_code = str(
                row.get("department_specialty_code") or ""
            ).strip().upper()
            specialty_name = normalize_text_value(
                row.get("department_specialty_name")
            )
            note = normalize_text_value(row.get("note"))

            if not system or not code:
                raise ValueError(
                    "Department-specialty overrides require chief complaint "
                    f"system and code at row {row_number}."
                )
            if action == DEPARTMENT_SPECIALTY_OVERRIDE_ACTION_MAP:
                if not DEPARTMENT_SPECIALTY_CODE_PATTERN.fullmatch(specialty_code):
                    raise ValueError(
                        f"Invalid department specialty code {specialty_code!r} "
                        f"at row {row_number}."
                    )
                if not specialty_name:
                    raise ValueError(
                        f"Missing department_specialty_name at row {row_number}."
                    )
            else:
                specialty_code = ""
                specialty_name = None

            key = (encounter_class, system, code)
            if key in seen:
                raise ValueError(
                    "Duplicate department-specialty override for "
                    f"{encounter_class}/{system}/{code}."
                )
            seen.add(key)
            rows.append(
                {
                    "encounter_class": encounter_class,
                    "chief_complaint_system": system,
                    "chief_complaint_code": code,
                    "action": action,
                    "department_specialty_code": specialty_code or None,
                    "department_specialty_name": specialty_name,
                    "note": note,
                }
            )

    if not rows:
        return empty_department_specialty_overrides()
    return pl.DataFrame(rows, schema=empty_department_specialty_overrides().schema)


def empty_body_location_overrides() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "chief_complaint_system": pl.String,
            "chief_complaint_code": pl.String,
            "action": pl.String,
            "body_location_code": pl.String,
            "body_location_name": pl.String,
            "note": pl.String,
        }
    )


def load_body_location_overrides(path: Path | None) -> pl.DataFrame:
    """Load reviewed chief-complaint body-location decisions."""
    if path is None:
        return empty_body_location_overrides()
    if not path.exists():
        raise FileNotFoundError(
            f"Chief-complaint body-location override file not found: {path}"
        )

    required = {
        "chief_complaint_system",
        "chief_complaint_code",
        "action",
        "body_location_code",
        "body_location_name",
        "note",
    }
    rows: list[dict[str, str | None]] = []
    seen: set[tuple[str, str]] = set()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Body-location override file is missing columns: "
                f"{sorted(missing)}"
            )

        for row_number, row in enumerate(reader, start=2):
            system = str(row.get("chief_complaint_system") or "").strip().upper()
            code = normalize_code_value(row.get("chief_complaint_code"))
            action = str(row.get("action") or "").strip().lower()
            location_code = str(row.get("body_location_code") or "").strip().upper()
            location_name = normalize_text_value(row.get("body_location_name"))
            note = normalize_text_value(row.get("note"))

            if not any([system, code, action, location_code, location_name, note]):
                continue
            if not system:
                raise ValueError(
                    f"Missing chief_complaint_system at override row {row_number}"
                )
            if not code:
                raise ValueError(
                    f"Missing chief_complaint_code at override row {row_number}"
                )
            if not action:
                # Pending review rows are intentionally ignored. This allows the
                # generated review CSV to be copied to the config directory and
                # completed incrementally.
                continue
            if action not in VALID_BODY_LOCATION_OVERRIDE_ACTIONS:
                raise ValueError(
                    f"Invalid action {action!r} at override row {row_number}; "
                    f"expected one of {sorted(VALID_BODY_LOCATION_OVERRIDE_ACTIONS)}"
                )

            if action == BODY_LOCATION_OVERRIDE_ACTION_MAP:
                if not BODY_LOCATION_CODE_PATTERN.fullmatch(location_code):
                    raise ValueError(
                        f"Invalid body_location_code {location_code!r} "
                        f"at override row {row_number}"
                    )
                location_name = location_name or body_location_name(location_code)
            else:
                if location_code or location_name:
                    raise ValueError(
                        "no_location overrides must leave body_location_code and "
                        f"body_location_name blank at row {row_number}"
                    )
                location_code = ""
                location_name = None

            key = (system, code)
            if key in seen:
                raise ValueError(
                    "Duplicate body-location override for "
                    f"{system}/{code}"
                )
            seen.add(key)
            rows.append(
                {
                    "chief_complaint_system": system,
                    "chief_complaint_code": code,
                    "action": action,
                    "body_location_code": location_code or None,
                    "body_location_name": location_name,
                    "note": note,
                }
            )

    if not rows:
        return empty_body_location_overrides()

    return pl.DataFrame(
        rows,
        schema={
            "chief_complaint_system": pl.String,
            "chief_complaint_code": pl.String,
            "action": pl.String,
            "body_location_code": pl.String,
            "body_location_name": pl.String,
            "note": pl.String,
        },
    )


def extract_reason_semantic_tag(description: str | None) -> str | None:
    """Extract the trailing SNOMED-style semantic tag when present."""
    if not description:
        return None
    match = re.search(r"\(([^()]*)\)\s*$", description)
    return match.group(1).strip().casefold() if match else None


def classify_reason_role(semantic_tag: str | None) -> str:
    """Assign a broad audit category without filtering the reason stream."""
    if semantic_tag in {"disorder", "finding"}:
        return "clinical_problem"
    if semantic_tag in {"procedure", "regime/therapy"}:
        return "care_purpose"
    if semantic_tag in {
        "situation",
        "situation with explicit context",
        "context-dependent category",
    }:
        return "care_context"
    return "other"


def extract_body_location(description: str | None) -> tuple[str | None, str | None]:
    """Return one conservative body-location code and its derivation method."""
    if not description:
        return None, None

    text = description.casefold()
    location: str | None = None

    for candidate, pattern in BODY_LOCATION_RULES:
        if re.search(pattern, text, flags=re.IGNORECASE):
            location = candidate
            break

    if location is None:
        return None, None

    if location not in NON_LATERAL_LOCATIONS:
        for side, pattern in LATERALITY_RULES:
            if re.search(pattern, text, flags=re.IGNORECASE):
                location = f"{side}_{location}"
                break

    return location, "description_regex"


def extract_body_location_code(description: str | None) -> str | None:
    return extract_body_location(description)[0]


def validate_body_location_rules() -> None:
    """Fail fast if core morphology-aware location rules regress."""
    failures = {
        description: {
            "expected": expected,
            "observed": extract_body_location_code(description),
        }
        for description, expected in BODY_LOCATION_REGRESSION_CASES.items()
        if extract_body_location_code(description) != expected
    }
    if failures:
        raise RuntimeError(f"Body-location regression checks failed: {failures}")


def detect_provider_id_column(columns: Iterable[str]) -> str:
    candidates = ("Id", "ID", "id")
    available = set(columns)
    matches = [candidate for candidate in candidates if candidate in available]
    if len(matches) != 1:
        raise RuntimeError(
            "Could not identify exactly one provider ID column. Expected one of "
            f"{list(candidates)}, found {matches}."
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Source readers and preparation
# ---------------------------------------------------------------------------


def read_encounters(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    encounters = pl.read_parquet(path)
    require_columns(
        encounters.columns,
        {
            "START",
            "STOP",
            "PATIENT",
            "PROVIDER",
            "ENCOUNTERCLASS",
            "CODE",
            "DESCRIPTION",
            "REASONCODE",
            "REASONDESCRIPTION",
        },
        "Synthea encounters",
    )
    return encounters


def read_providers(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    providers = pl.read_parquet(path)
    provider_id_column = detect_provider_id_column(providers.columns)
    require_columns(
        providers.columns,
        {provider_id_column, "SPECIALITY"},
        "Synthea providers",
    )

    normalized = providers.select(
        pl.col(provider_id_column)
        .cast(pl.String)
        .str.strip_chars()
        .alias("provider_id"),
        pl.col("SPECIALITY")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
        .alias("source_provider_speciality"),
    ).with_columns(
        pl.when(pl.col("provider_id") == "")
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.col("provider_id"))
        .alias("provider_id"),
        pl.when(pl.col("source_provider_speciality") == "")
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.col("source_provider_speciality"))
        .alias("source_provider_speciality"),
    )

    missing_ids = normalized.filter(pl.col("provider_id").is_null()).height
    if missing_ids:
        raise RuntimeError(
            f"Synthea providers contains {missing_ids:,} rows without a provider ID."
        )

    conflicts = (
        normalized
        .group_by("provider_id")
        .agg(
            pl.col("source_provider_speciality")
            .drop_nulls()
            .n_unique()
            .alias("speciality_count")
        )
        .filter(pl.col("speciality_count") > 1)
    )
    if conflicts.height:
        examples = conflicts.get_column("provider_id").head(10).to_list()
        raise RuntimeError(
            "Provider IDs have conflicting SPECIALITY values; examples: "
            f"{examples}"
        )

    return (
        normalized
        .sort(["provider_id", "source_provider_speciality"], nulls_last=True)
        .unique(subset=["provider_id"], keep="first")
    )


def prepare_encounters(encounters: pl.DataFrame) -> pl.DataFrame:
    """Add normalized internal fields used by the encounter vocabularies."""
    encounter_class_expr = (
        pl.col("ENCOUNTERCLASS")
        .cast(pl.String)
        .str.strip_chars()
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9]+", "_")
        .str.strip_chars("_")
    )
    provider_expr = pl.col("PROVIDER").cast(pl.String).str.strip_chars()
    reason_code_expr = (
        pl.col("REASONCODE")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace(r"\.0$", "")
    )
    reason_description_expr = (
        pl.col("REASONDESCRIPTION")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
    )

    prepared = encounters.with_columns(
        pl.when(encounter_class_expr.is_not_null() & (encounter_class_expr != ""))
        .then(encounter_class_expr)
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("_encounter_class"),
        pl.when(provider_expr.is_not_null() & (provider_expr != ""))
        .then(provider_expr)
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("_provider_id"),
        pl.when(reason_code_expr.is_not_null() & (reason_code_expr != ""))
        .then(reason_code_expr)
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("_reason_code"),
        pl.when(
            reason_description_expr.is_not_null()
            & (reason_description_expr != "")
        )
        .then(reason_description_expr)
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("_reason_description"),
    )

    return prepared.with_columns(
        pl.when(pl.col("_reason_code").is_not_null())
        .then(pl.concat_str([pl.lit("SNOMED:"), pl.col("_reason_code")]))
        .when(pl.col("_reason_description").is_not_null())
        .then(
            pl.col("_reason_description").map_elements(
                description_reason_key,
                return_dtype=pl.String,
            )
        )
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("_reason_key"),
        pl.when(pl.col("_reason_code").is_not_null())
        .then(pl.lit("SNOMED"))
        .when(pl.col("_reason_description").is_not_null())
        .then(pl.lit("SEEK_TEXT"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("_reason_system"),
        pl.when(
            pl.col("_reason_code").is_not_null()
            & pl.col("_reason_description").is_not_null()
        )
        .then(pl.lit("coded_reason"))
        .when(pl.col("_reason_code").is_not_null())
        .then(pl.lit("coded_reason_no_description"))
        .when(pl.col("_reason_description").is_not_null())
        .then(pl.lit("description_only"))
        .otherwise(pl.lit("no_reason"))
        .alias("_reason_status"),
    )


# ---------------------------------------------------------------------------
# Shared vocabulary construction
# ---------------------------------------------------------------------------


def build_encounter_type_map(encounters: pl.DataFrame) -> pl.DataFrame:
    prepared = prepare_encounters(encounters)
    stats = (
        prepared
        .group_by("_encounter_class")
        .agg(
            pl.len().alias("encounter_count"),
            pl.col("PATIENT").n_unique().alias("patient_count"),
        )
        .sort("encounter_count", descending=True)
    )

    rows: list[dict[str, Any]] = []
    for row in stats.iter_rows(named=True):
        source_class = normalize_text_value(row.get("_encounter_class"))
        if source_class is None:
            code = UNSPECIFIED
            name = "Unspecified"
            status = "missing_encounter_class"
        elif source_class in ENCOUNTER_CLASS_MAP:
            code, name = ENCOUNTER_CLASS_MAP[source_class]
            status = "mapped_explicit"
        else:
            code = slugify(source_class)
            name = source_class.replace("_", " ").title()
            status = "mapped_fallback"

        rows.append(
            {
                "source_encounter_class": source_class,
                "encounter_type_code": code,
                "encounter_type": name,
                "mapping_status": status,
                "encounter_count": int(row["encounter_count"]),
                "patient_count": int(row["patient_count"]),
            }
        )

    return pl.DataFrame(
        rows,
        schema={
            "source_encounter_class": pl.String,
            "encounter_type_code": pl.String,
            "encounter_type": pl.String,
            "mapping_status": pl.String,
            "encounter_count": pl.Int64,
            "patient_count": pl.Int64,
        },
    ).sort("encounter_count", descending=True)


def build_department_specialty_map(
    encounters: pl.DataFrame,
    providers: pl.DataFrame,
    complaint_map: pl.DataFrame,
    specialty_overrides: pl.DataFrame,
) -> pl.DataFrame:
    """Build one model-facing specialty decision per encounter context.

    Department specialty is intentionally conservative. Chief-complaint rules
    produce audit-only clinical service-line suggestions and never overwrite the
    source provider specialty unless a reviewed override explicitly does so.
    """
    prepared = prepare_encounters(encounters)
    complaint_lookup = complaint_map.select(
        pl.col("reason_key").alias("_reason_key"),
        "chief_complaint_system",
        "chief_complaint_code",
        "chief_complaint_name",
    )
    linked = (
        prepared
        .join(
            providers.with_columns(pl.lit(True).alias("_provider_found")),
            left_on="_provider_id",
            right_on="provider_id",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("_provider_id").is_null())
            .then(pl.lit("missing_provider_id"))
            .when(~pl.col("_provider_found").fill_null(False))
            .then(pl.lit("provider_not_found"))
            .when(pl.col("source_provider_speciality").is_null())
            .then(pl.lit("missing_speciality"))
            .otherwise(pl.lit("mapped_speciality"))
            .alias("_source_provider_speciality_status")
        )
        .join(complaint_lookup, on="_reason_key", how="left")
        .with_columns(specialty_context_key_expr().alias("specialty_context_key"))
    )

    if linked.height != encounters.height:
        raise RuntimeError(
            "Encounter row count changed while building the specialty map: "
            f"{encounters.height:,} -> {linked.height:,}"
        )

    stats = (
        linked
        .group_by(
            "specialty_context_key",
            "_encounter_class",
            "_reason_key",
            "chief_complaint_system",
            "chief_complaint_code",
            "chief_complaint_name",
            "source_provider_speciality",
            "_source_provider_speciality_status",
        )
        .agg(
            pl.len().alias("encounter_count"),
            pl.col("PATIENT").n_unique().alias("patient_count"),
            pl.col("_provider_id").drop_nulls().n_unique().alias("provider_count"),
        )
        .sort("encounter_count", descending=True)
    )

    override_lookup = {
        (
            str(row["encounter_class"]),
            str(row["chief_complaint_system"]),
            str(row["chief_complaint_code"]),
        ): row
        for row in specialty_overrides.to_dicts()
    }
    used_override_keys: set[tuple[str, str, str]] = set()

    rows: list[dict[str, Any]] = []
    for row in stats.iter_rows(named=True):
        source_class = normalize_text_value(row.get("_encounter_class"))
        reason_key = normalize_text_value(row.get("_reason_key"))
        complaint_system = normalize_text_value(
            row.get("chief_complaint_system")
        )
        complaint_code = normalize_code_value(row.get("chief_complaint_code"))
        complaint_name = normalize_text_value(row.get("chief_complaint_name"))
        source_specialty = normalize_text_value(
            row.get("source_provider_speciality")
        )
        source_status = str(row["_source_provider_speciality_status"])

        (
            suggested_service_line_code,
            suggested_service_line_name,
            suggested_service_line_rule,
        ) = extract_department_specialty(complaint_name)
        suggested_service_line_method = (
            "chief_complaint_rule"
            if suggested_service_line_code is not None
            else None
        )

        exact_key = (
            source_class or "*",
            complaint_system or "",
            complaint_code or "",
        )
        wildcard_key = (
            "*",
            complaint_system or "",
            complaint_code or "",
        )
        exact_override = override_lookup.get(exact_key)
        wildcard_override = override_lookup.get(wildcard_key)

        override = exact_override
        override_scope = "exact_class" if exact_override is not None else None
        if override is None and source_class not in DEPARTMENT_SPECIALTY_CLASS_RULES:
            override = wildcard_override
            if override is not None:
                override_scope = "all_classes"

        specialty_code: str | None = None
        specialty_name: str | None = None
        mapping_status: str
        mapping_method: str
        mapping_rule: str | None = None
        override_action: str | None = None
        override_note: str | None = None

        if override is not None:
            override_key = (
                str(override["encounter_class"]),
                str(override["chief_complaint_system"]),
                str(override["chief_complaint_code"]),
            )
            used_override_keys.add(override_key)
            override_action = str(override["action"])
            override_note = normalize_text_value(override.get("note"))
            if override_action == DEPARTMENT_SPECIALTY_OVERRIDE_ACTION_MAP:
                specialty_code = str(override["department_specialty_code"])
                specialty_name = str(override["department_specialty_name"])
                mapping_status = "mapped_override"
                mapping_method = "reviewed_override"
                mapping_rule = f"override:{override_scope}"
            elif source_specialty:
                specialty_code = slugify(source_specialty)
                specialty_name = specialty_display_name(source_specialty)
                mapping_status = "mapped_source_provider"
                mapping_method = "reviewed_use_source"
                mapping_rule = f"override:{override_scope}"
            else:
                specialty_code = UNSPECIFIED
                specialty_name = "Unspecified"
                mapping_status = "unspecified"
                mapping_method = "reviewed_use_source_unavailable"
                mapping_rule = f"override:{override_scope}"
        elif source_class in DEPARTMENT_SPECIALTY_CLASS_RULES:
            specialty_code, specialty_name = DEPARTMENT_SPECIALTY_CLASS_RULES[
                source_class
            ]
            mapping_status = "mapped_derived"
            mapping_method = "encounter_class"
            mapping_rule = f"class:{source_class}"
        elif source_specialty:
            specialty_code = slugify(source_specialty)
            specialty_name = specialty_display_name(source_specialty)
            mapping_status = "mapped_source_provider"
            mapping_method = "source_provider"
            mapping_rule = None
        else:
            specialty_code = UNSPECIFIED
            specialty_name = "Unspecified"
            mapping_status = "unspecified"
            mapping_method = "unspecified"
            mapping_rule = None

        rows.append(
            {
                "specialty_context_key": str(row["specialty_context_key"]),
                "source_encounter_class": source_class,
                "reason_key": reason_key,
                "chief_complaint_system": complaint_system,
                "chief_complaint_code": complaint_code,
                "chief_complaint_name": complaint_name,
                "source_provider_speciality": source_specialty,
                "source_provider_speciality_status": source_status,
                "department_specialty_code": specialty_code,
                "department_specialty": specialty_name,
                "mapping_status": mapping_status,
                "mapping_method": mapping_method,
                "mapping_rule": mapping_rule,
                "override_action": override_action,
                "override_note": override_note,
                "suggested_clinical_service_line_code": (
                    suggested_service_line_code
                ),
                "suggested_clinical_service_line": (
                    suggested_service_line_name
                ),
                "suggested_clinical_service_line_method": (
                    suggested_service_line_method
                ),
                "suggested_clinical_service_line_rule": (
                    suggested_service_line_rule
                ),
                "encounter_count": int(row["encounter_count"]),
                "patient_count": int(row["patient_count"]),
                "provider_count": int(row["provider_count"]),
            }
        )

    unused_override_keys = sorted(set(override_lookup) - used_override_keys)
    if unused_override_keys:
        LOGGER.warning(
            "Department-specialty overrides not present in the reference "
            "encounter contexts: %s",
            ", ".join(
                f"{encounter_class}/{system}/{code}"
                for encounter_class, system, code in unused_override_keys
            ),
        )

    schema = {
        "specialty_context_key": pl.String,
        "source_encounter_class": pl.String,
        "reason_key": pl.String,
        "chief_complaint_system": pl.String,
        "chief_complaint_code": pl.String,
        "chief_complaint_name": pl.String,
        "source_provider_speciality": pl.String,
        "source_provider_speciality_status": pl.String,
        "department_specialty_code": pl.String,
        "department_specialty": pl.String,
        "mapping_status": pl.String,
        "mapping_method": pl.String,
        "mapping_rule": pl.String,
        "override_action": pl.String,
        "override_note": pl.String,
        "suggested_clinical_service_line_code": pl.String,
        "suggested_clinical_service_line": pl.String,
        "suggested_clinical_service_line_method": pl.String,
        "suggested_clinical_service_line_rule": pl.String,
        "encounter_count": pl.Int64,
        "patient_count": pl.Int64,
        "provider_count": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema).sort(
        "encounter_count", descending=True
    )

def build_chief_complaint_map(
    encounters: pl.DataFrame,
    body_location_overrides: pl.DataFrame,
) -> pl.DataFrame:
    prepared = prepare_encounters(encounters)
    complaints = prepared.filter(pl.col("_reason_key").is_not_null())

    empty_schema = {
        "reason_key": pl.String,
        "source_reason_system": pl.String,
        "source_reason_code": pl.String,
        "canonical_reason_description": pl.String,
        "reason_status": pl.String,
        "reason_semantic_tag": pl.String,
        "reason_role": pl.String,
        "analogue_policy": pl.String,
        "reason_event_count": pl.Int64,
        "patient_count": pl.Int64,
        "description_count": pl.Int64,
        "chief_complaint_system": pl.String,
        "chief_complaint_code": pl.String,
        "chief_complaint_name": pl.String,
        "body_location_code": pl.String,
        "body_location_name": pl.String,
        "body_location_method": pl.String,
        "body_location_mapping_status": pl.String,
        "body_location_override_action": pl.String,
        "body_location_override_note": pl.String,
        "include_chief_complaint": pl.Boolean,
    }
    if complaints.is_empty():
        return pl.DataFrame(schema=empty_schema)

    description_counts = (
        complaints
        .filter(pl.col("_reason_description").is_not_null())
        .group_by("_reason_key", "_reason_description")
        .agg(pl.len().alias("_description_event_count"))
        .sort(
            ["_reason_key", "_description_event_count", "_reason_description"],
            descending=[False, True, False],
        )
        .unique(subset=["_reason_key"], keep="first")
        .select(
            "_reason_key",
            pl.col("_reason_description").alias("canonical_reason_description"),
        )
    )

    stats = (
        complaints
        .group_by("_reason_key")
        .agg(
            pl.col("_reason_system").drop_nulls().first().alias("source_reason_system"),
            pl.col("_reason_code").drop_nulls().first().alias("source_reason_code"),
            pl.col("_reason_status").first().alias("reason_status"),
            pl.len().alias("reason_event_count"),
            pl.col("PATIENT").n_unique().alias("patient_count"),
            pl.col("_reason_description")
            .drop_nulls()
            .n_unique()
            .alias("description_count"),
        )
        .join(description_counts, on="_reason_key", how="left")
        .rename({"_reason_key": "reason_key"})
        .sort("reason_event_count", descending=True)
    )

    override_lookup = {
        (str(row["chief_complaint_system"]), str(row["chief_complaint_code"])): row
        for row in body_location_overrides.to_dicts()
    }
    used_override_keys: set[tuple[str, str]] = set()

    rows: list[dict[str, Any]] = []
    for row in stats.iter_rows(named=True):
        description = normalize_text_value(row.get("canonical_reason_description"))
        source_code = normalize_code_value(row.get("source_reason_code"))
        source_system = str(row.get("source_reason_system") or "SEEK_TEXT").upper()
        reason_key = str(row["reason_key"])
        reason_semantic_tag = extract_reason_semantic_tag(description)
        reason_role = classify_reason_role(reason_semantic_tag)

        complaint_name = (
            description
            or (f"SNOMED {source_code}" if source_code else reason_key)
        )
        complaint_code = source_code or reason_key.removeprefix("TEXT:")
        override_key = (source_system, complaint_code)
        override = override_lookup.get(override_key)

        if override is not None:
            used_override_keys.add(override_key)
            override_action = str(override["action"])
            override_note = normalize_text_value(override.get("note"))
            if override_action == BODY_LOCATION_OVERRIDE_ACTION_MAP:
                body_location = str(override["body_location_code"])
                location_name = normalize_text_value(
                    override.get("body_location_name")
                ) or body_location_name(body_location)
                location_method = "override"
                location_status = "mapped_override"
            else:
                body_location = None
                location_name = None
                location_method = "reviewed_no_location"
                location_status = "reviewed_no_location"
        else:
            body_location, location_method = extract_body_location(description)
            location_name = body_location_name(body_location)
            override_action = None
            override_note = None
            location_status = (
                "mapped_regex" if body_location is not None else "unmapped"
            )

        if source_code and description:
            reason_status = "coded_reason"
        elif source_code:
            reason_status = "coded_reason_no_description"
        else:
            reason_status = "description_only"

        rows.append(
            {
                **row,
                "reason_status": reason_status,
                "reason_semantic_tag": reason_semantic_tag,
                "reason_role": reason_role,
                "analogue_policy": "all_synthea_encounter_reasons",
                "chief_complaint_system": source_system,
                "chief_complaint_code": complaint_code,
                "chief_complaint_name": complaint_name,
                "body_location_code": body_location,
                "body_location_name": location_name,
                "body_location_method": location_method,
                "body_location_mapping_status": location_status,
                "body_location_override_action": override_action,
                "body_location_override_note": override_note,
                "include_chief_complaint": True,
            }
        )

    unused_override_keys = sorted(set(override_lookup) - used_override_keys)
    if unused_override_keys:
        LOGGER.warning(
            "Body-location overrides not present in the reference complaint "
            "vocabulary: %s",
            ", ".join(f"{system}/{code}" for system, code in unused_override_keys),
        )

    return pl.DataFrame(rows, schema=empty_schema).sort(
        "reason_event_count", descending=True
    )


# ---------------------------------------------------------------------------
# Event alignment
# ---------------------------------------------------------------------------


def align_encounters(
    encounters: pl.DataFrame,
    providers: pl.DataFrame,
    encounter_type_map: pl.DataFrame,
    specialty_map: pl.DataFrame,
    chief_complaint_map: pl.DataFrame,
) -> pl.DataFrame:
    prepared = prepare_encounters(encounters).with_row_index("_source_row_id")

    provider_lookup = providers.with_columns(pl.lit(True).alias("_provider_found"))
    encounter_type_lookup = encounter_type_map.select(
        pl.col("source_encounter_class").alias("_encounter_class"),
        "encounter_type_code",
        "encounter_type",
        pl.col("mapping_status").alias("encounter_type_mapping_status"),
    )
    specialty_lookup = specialty_map.select(
        "specialty_context_key",
        "department_specialty_code",
        "department_specialty",
        pl.col("mapping_status").alias("department_specialty_mapping_status"),
        pl.col("mapping_method").alias("department_specialty_mapping_method"),
        pl.col("mapping_rule").alias("department_specialty_mapping_rule"),
        pl.col("override_action").alias("department_specialty_override_action"),
        pl.col("override_note").alias("department_specialty_override_note"),
        "suggested_clinical_service_line_code",
        "suggested_clinical_service_line",
        "suggested_clinical_service_line_method",
        "suggested_clinical_service_line_rule",
    ).unique(subset=["specialty_context_key"], keep="first")
    complaint_lookup = chief_complaint_map.select(
        pl.col("reason_key").alias("_reason_key"),
        "chief_complaint_system",
        "chief_complaint_code",
        "chief_complaint_name",
        "reason_semantic_tag",
        "reason_role",
        "analogue_policy",
        "body_location_code",
        "body_location_name",
        "body_location_method",
        "body_location_mapping_status",
        "body_location_override_action",
        "body_location_override_note",
    )

    aligned = (
        prepared
        .join(
            provider_lookup,
            left_on="_provider_id",
            right_on="provider_id",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("_provider_id").is_null())
            .then(pl.lit("missing_provider_id"))
            .when(~pl.col("_provider_found").fill_null(False))
            .then(pl.lit("provider_not_found"))
            .when(pl.col("source_provider_speciality").is_null())
            .then(pl.lit("missing_speciality"))
            .otherwise(pl.lit("mapped_speciality"))
            .alias("_source_provider_speciality_status")
        )
        .with_columns(
            specialty_context_key_expr().alias("_specialty_context_key")
        )
        .join(encounter_type_lookup, on="_encounter_class", how="left")
        .join(
            specialty_lookup,
            left_on="_specialty_context_key",
            right_on="specialty_context_key",
            how="left",
        )
        .join(complaint_lookup, on="_reason_key", how="left")
        .with_columns(
            pl.when(pl.col("_reason_code").is_not_null())
            .then(pl.col("_reason_code"))
            .otherwise(pl.col("_reason_key").str.replace(r"^TEXT:", ""))
            .alias("_fallback_complaint_code"),
            pl.when(pl.col("_reason_description").is_not_null())
            .then(pl.col("_reason_description"))
            .when(pl.col("_reason_code").is_not_null())
            .then(pl.concat_str([pl.lit("SNOMED "), pl.col("_reason_code")]))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("_fallback_complaint_name"),
            pl.col("_reason_description")
            .map_elements(extract_body_location_code, return_dtype=pl.String)
            .alias("_fallback_body_location_code"),
        )
        .with_columns(
            pl.col("_fallback_body_location_code")
            .map_elements(body_location_name, return_dtype=pl.String)
            .alias("_fallback_body_location_name")
        )
        .with_columns(
            pl.when(
                pl.col("body_location_mapping_status") == "reviewed_no_location"
            )
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(
                pl.coalesce(
                    [
                        pl.col("body_location_code"),
                        pl.col("_fallback_body_location_code"),
                    ]
                )
            )
            .alias("_effective_body_location_code"),
            pl.when(
                pl.col("body_location_mapping_status") == "reviewed_no_location"
            )
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(
                pl.coalesce(
                    [
                        pl.col("body_location_name"),
                        pl.col("_fallback_body_location_name"),
                    ]
                )
            )
            .alias("_effective_body_location_name"),
            pl.when(pl.col("_reason_key").is_null())
            .then(pl.lit("no_complaint"))
            .when(pl.col("body_location_mapping_status").is_not_null())
            .then(pl.col("body_location_mapping_status"))
            .when(pl.col("_fallback_body_location_code").is_not_null())
            .then(pl.lit("mapped_regex_fallback"))
            .otherwise(pl.lit("unmapped"))
            .alias("_effective_body_location_status"),
            pl.when(
                pl.col("body_location_mapping_status") == "reviewed_no_location"
            )
            .then(pl.lit("reviewed_no_location"))
            .when(pl.col("body_location_method").is_not_null())
            .then(pl.col("body_location_method"))
            .when(pl.col("_fallback_body_location_code").is_not_null())
            .then(pl.lit("description_regex"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("_effective_body_location_method"),
        )
        .with_columns(
            pl.lit(ALIGNMENT_SCHEMA_VERSION).alias("ALIGNMENT_SCHEMA_VERSION"),
            pl.lit(True).alias("INCLUDE_IN_MODEL"),
            pl.col("ENCOUNTERCLASS")
            .cast(pl.String)
            .alias("SOURCE_ENCOUNTERCLASS"),
            pl.coalesce([pl.col("encounter_type_code"), pl.lit(UNSPECIFIED)])
            .alias("ENCOUNTER_TYPE_CODE"),
            pl.coalesce([pl.col("encounter_type"), pl.lit("Unspecified")])
            .alias("ENCOUNTER_TYPE"),
            pl.coalesce(
                [
                    pl.col("encounter_type_mapping_status"),
                    pl.lit("missing_encounter_class"),
                ]
            ).alias("ENCOUNTER_TYPE_MAPPING_STATUS"),
            pl.lit(True).alias("INCLUDE_ENCOUNTER_TYPE"),
            pl.col("_provider_id").alias("SOURCE_PROVIDER_ID"),
            pl.col("source_provider_speciality").alias(
                "SOURCE_PROVIDER_SPECIALITY"
            ),
            pl.col("_source_provider_speciality_status").alias(
                "SOURCE_PROVIDER_SPECIALITY_STATUS"
            ),
            pl.when(pl.col("department_specialty_code").is_not_null())
            .then(pl.col("department_specialty_code"))
            .when(pl.col("source_provider_speciality").is_not_null())
            .then(
                pl.col("source_provider_speciality")
                .str.to_uppercase()
                .str.replace_all(r"[^A-Z0-9]+", "_")
                .str.strip_chars("_")
            )
            .otherwise(pl.lit(UNSPECIFIED))
            .alias("DEPARTMENT_SPECIALTY_CODE"),
            pl.when(pl.col("department_specialty").is_not_null())
            .then(pl.col("department_specialty"))
            .when(pl.col("source_provider_speciality").is_not_null())
            .then(
                pl.col("source_provider_speciality")
                .str.replace_all("_", " ", literal=True)
                .str.strip_chars()
                .str.to_titlecase()
            )
            .otherwise(pl.lit("Unspecified"))
            .alias("DEPARTMENT_SPECIALTY"),
            pl.when(pl.col("department_specialty_mapping_status").is_not_null())
            .then(pl.col("department_specialty_mapping_status"))
            .when(pl.col("source_provider_speciality").is_not_null())
            .then(pl.lit("mapped_source_provider_unseen_context"))
            .otherwise(pl.lit("unspecified_unseen_context"))
            .alias("DEPARTMENT_SPECIALTY_MAPPING_STATUS"),
            pl.when(pl.col("department_specialty_mapping_method").is_not_null())
            .then(pl.col("department_specialty_mapping_method"))
            .when(pl.col("source_provider_speciality").is_not_null())
            .then(pl.lit("source_provider_unseen_context"))
            .otherwise(pl.lit("unspecified_unseen_context"))
            .alias("DEPARTMENT_SPECIALTY_MAPPING_METHOD"),
            pl.col("department_specialty_mapping_rule").alias(
                "DEPARTMENT_SPECIALTY_MAPPING_RULE"
            ),
            pl.col("department_specialty_override_action").alias(
                "DEPARTMENT_SPECIALTY_OVERRIDE_ACTION"
            ),
            pl.col("department_specialty_override_note").alias(
                "DEPARTMENT_SPECIALTY_OVERRIDE_NOTE"
            ),
            pl.col("suggested_clinical_service_line_code").alias(
                "SUGGESTED_CLINICAL_SERVICE_LINE_CODE"
            ),
            pl.col("suggested_clinical_service_line").alias(
                "SUGGESTED_CLINICAL_SERVICE_LINE"
            ),
            pl.col("suggested_clinical_service_line_method").alias(
                "SUGGESTED_CLINICAL_SERVICE_LINE_METHOD"
            ),
            pl.col("suggested_clinical_service_line_rule").alias(
                "SUGGESTED_CLINICAL_SERVICE_LINE_RULE"
            ),
            pl.lit(False).alias("INCLUDE_SUGGESTED_CLINICAL_SERVICE_LINE"),
            pl.lit(True).alias("INCLUDE_DEPARTMENT_SPECIALTY"),
            pl.col("_reason_code").alias("SOURCE_REASON_CODE"),
            pl.col("_reason_description").alias("SOURCE_REASON_DESCRIPTION"),
            pl.col("_reason_system").alias("SOURCE_REASON_SYSTEM"),
            pl.coalesce(
                [pl.col("chief_complaint_system"), pl.col("_reason_system")]
            ).alias("ENCOUNTER_REASON_SYSTEM"),
            pl.coalesce(
                [
                    pl.col("chief_complaint_code"),
                    pl.col("_fallback_complaint_code"),
                ]
            ).alias("ENCOUNTER_REASON_CODE"),
            pl.coalesce(
                [
                    pl.col("chief_complaint_name"),
                    pl.col("_fallback_complaint_name"),
                ]
            ).alias("ENCOUNTER_REASON_NAME"),
            pl.col("reason_semantic_tag").alias("ENCOUNTER_REASON_SEMANTIC_TAG"),
            pl.when(pl.col("_reason_key").is_not_null())
            .then(pl.coalesce([pl.col("reason_role"), pl.lit("other")]))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("ENCOUNTER_REASON_ROLE"),
            pl.when(pl.col("_reason_key").is_not_null())
            .then(
                pl.coalesce(
                    [
                        pl.col("analogue_policy"),
                        pl.lit("all_synthea_encounter_reasons"),
                    ]
                )
            )
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("CHIEF_COMPLAINT_ANALOGUE_POLICY"),
            pl.coalesce(
                [pl.col("chief_complaint_system"), pl.col("_reason_system")]
            ).alias("CHIEF_COMPLAINT_SYSTEM"),
            pl.coalesce(
                [
                    pl.col("chief_complaint_code"),
                    pl.col("_fallback_complaint_code"),
                ]
            ).alias("CHIEF_COMPLAINT_CODE"),
            pl.coalesce(
                [
                    pl.col("chief_complaint_name"),
                    pl.col("_fallback_complaint_name"),
                ]
            ).alias("CHIEF_COMPLAINT_NAME"),
            pl.col("_effective_body_location_code")
            .alias("CHIEF_COMPLAINT_BODY_LOCATION_CODE"),
            pl.col("_effective_body_location_name")
            .alias("CHIEF_COMPLAINT_BODY_LOCATION"),
            pl.col("_effective_body_location_method")
            .alias("CHIEF_COMPLAINT_BODY_LOCATION_METHOD"),
            pl.col("_effective_body_location_status")
            .alias("CHIEF_COMPLAINT_BODY_LOCATION_MAPPING_STATUS"),
            pl.col("body_location_override_action")
            .alias("CHIEF_COMPLAINT_BODY_LOCATION_OVERRIDE_ACTION"),
            pl.col("body_location_override_note")
            .alias("CHIEF_COMPLAINT_BODY_LOCATION_OVERRIDE_NOTE"),
            pl.col("_effective_body_location_code")
            .alias("ENCOUNTER_REASON_BODY_LOCATION_CODE"),
            pl.col("_effective_body_location_name")
            .alias("ENCOUNTER_REASON_BODY_LOCATION"),
            pl.col("_effective_body_location_method")
            .alias("ENCOUNTER_REASON_BODY_LOCATION_METHOD"),
            pl.col("_effective_body_location_status")
            .alias("ENCOUNTER_REASON_BODY_LOCATION_MAPPING_STATUS"),
            pl.col("body_location_override_action")
            .alias("ENCOUNTER_REASON_BODY_LOCATION_OVERRIDE_ACTION"),
            pl.col("body_location_override_note")
            .alias("ENCOUNTER_REASON_BODY_LOCATION_OVERRIDE_NOTE"),
            pl.col("_reason_status").alias("ENCOUNTER_REASON_MAPPING_STATUS"),
            pl.col("_reason_status").alias("CHIEF_COMPLAINT_MAPPING_STATUS"),
            pl.col("_reason_key").is_not_null().alias("INCLUDE_ENCOUNTER_REASON"),
            pl.col("_reason_key")
            .is_not_null()
            .alias("INCLUDE_AS_CHIEF_COMPLAINT_ANALOGUE"),
            pl.col("_reason_key").is_not_null().alias("INCLUDE_CHIEF_COMPLAINT"),
        )
        .sort("_source_row_id")
        .drop(
            "_source_row_id",
            "_encounter_class",
            "_provider_id",
            "_provider_found",
            "_source_provider_speciality_status",
            "_specialty_context_key",
            "_reason_code",
            "_reason_description",
            "_reason_key",
            "_reason_system",
            "_reason_status",
            "source_provider_speciality",
            "encounter_type_code",
            "encounter_type",
            "encounter_type_mapping_status",
            "department_specialty_code",
            "department_specialty",
            "department_specialty_mapping_status",
            "department_specialty_mapping_method",
            "department_specialty_mapping_rule",
            "department_specialty_override_action",
            "department_specialty_override_note",
            "suggested_clinical_service_line_code",
            "suggested_clinical_service_line",
            "suggested_clinical_service_line_method",
            "suggested_clinical_service_line_rule",
            "chief_complaint_system",
            "chief_complaint_code",
            "chief_complaint_name",
            "reason_semantic_tag",
            "reason_role",
            "analogue_policy",
            "body_location_code",
            "body_location_name",
            "body_location_method",
            "body_location_mapping_status",
            "body_location_override_action",
            "body_location_override_note",
            "_effective_body_location_code",
            "_effective_body_location_name",
            "_effective_body_location_status",
            "_effective_body_location_method",
            "_fallback_complaint_code",
            "_fallback_complaint_name",
            "_fallback_body_location_code",
            "_fallback_body_location_name",
        )
    )

    if aligned.height != encounters.height:
        raise RuntimeError(
            "Encounter row count changed during encounter alignment: "
            f"{encounters.height:,} -> {aligned.height:,}"
        )

    null_specialty_tokens = aligned.filter(
        pl.col("DEPARTMENT_SPECIALTY_CODE").is_null()
        | pl.col("DEPARTMENT_SPECIALTY").is_null()
    ).height
    if null_specialty_tokens:
        raise RuntimeError(
            f"{null_specialty_tokens:,} encounters lack a department specialty token."
        )

    null_encounter_type_tokens = aligned.filter(
        pl.col("ENCOUNTER_TYPE_CODE").is_null()
        | pl.col("ENCOUNTER_TYPE").is_null()
    ).height
    if null_encounter_type_tokens:
        raise RuntimeError(
            f"{null_encounter_type_tokens:,} encounters lack an encounter type token."
        )

    return aligned


# ---------------------------------------------------------------------------
# Reporting and artifacts
# ---------------------------------------------------------------------------


def grouped_event_summary(
    frame: pl.DataFrame,
    column: str,
) -> list[dict[str, Any]]:
    return (
        frame
        .group_by(column)
        .agg(pl.len().alias("encounters"))
        .sort("encounters", descending=True)
        .to_dicts()
    )


def dataset_complaint_vocabulary(aligned: pl.DataFrame) -> pl.DataFrame:
    complaints = aligned.filter(pl.col("INCLUDE_CHIEF_COMPLAINT"))
    if complaints.is_empty():
        return pl.DataFrame(
            schema={
                "chief_complaint_system": pl.String,
                "chief_complaint_code": pl.String,
                "chief_complaint_name": pl.String,
                "reason_semantic_tag": pl.String,
                "reason_role": pl.String,
                "body_location_code": pl.String,
                "body_location_name": pl.String,
                "body_location_method": pl.String,
                "body_location_mapping_status": pl.String,
                "body_location_override_action": pl.String,
                "body_location_override_note": pl.String,
                "reason_event_count": pl.Int64,
                "patient_count": pl.Int64,
            }
        )

    return (
        complaints
        .group_by(
            pl.col("CHIEF_COMPLAINT_SYSTEM").alias("chief_complaint_system"),
            pl.col("CHIEF_COMPLAINT_CODE").alias("chief_complaint_code"),
            pl.col("CHIEF_COMPLAINT_NAME").alias("chief_complaint_name"),
            pl.col("ENCOUNTER_REASON_SEMANTIC_TAG").alias("reason_semantic_tag"),
            pl.col("ENCOUNTER_REASON_ROLE").alias("reason_role"),
            pl.col("CHIEF_COMPLAINT_BODY_LOCATION_CODE").alias(
                "body_location_code"
            ),
            pl.col("CHIEF_COMPLAINT_BODY_LOCATION").alias("body_location_name"),
            pl.col("CHIEF_COMPLAINT_BODY_LOCATION_METHOD").alias(
                "body_location_method"
            ),
            pl.col("CHIEF_COMPLAINT_BODY_LOCATION_MAPPING_STATUS").alias(
                "body_location_mapping_status"
            ),
            pl.col("CHIEF_COMPLAINT_BODY_LOCATION_OVERRIDE_ACTION").alias(
                "body_location_override_action"
            ),
            pl.col("CHIEF_COMPLAINT_BODY_LOCATION_OVERRIDE_NOTE").alias(
                "body_location_override_note"
            ),
        )
        .agg(
            pl.len().alias("reason_event_count"),
            pl.col("PATIENT").n_unique().alias("patient_count"),
        )
        .sort("reason_event_count", descending=True)
    )


def build_report(
    *,
    dataset: str,
    encounters: pl.DataFrame,
    providers: pl.DataFrame,
    aligned: pl.DataFrame,
    reference_encounter_type_map: pl.DataFrame,
    reference_specialty_map: pl.DataFrame,
    reference_complaint_map: pl.DataFrame,
    input_encounters_path: Path,
    input_providers_path: Path,
    output_path: Path,
    vocab_paths: dict[str, Path],
    report_path: Path,
) -> dict[str, Any]:
    total = encounters.height
    complaints = aligned.filter(pl.col("INCLUDE_CHIEF_COMPLAINT")).height
    locations = aligned.filter(
        pl.col("INCLUDE_CHIEF_COMPLAINT")
        & pl.col("CHIEF_COMPLAINT_BODY_LOCATION_CODE").is_not_null()
    ).height
    unspecified_specialty = aligned.filter(
        pl.col("DEPARTMENT_SPECIALTY_CODE") == UNSPECIFIED
    ).height
    unspecified_type = aligned.filter(
        pl.col("ENCOUNTER_TYPE_CODE") == UNSPECIFIED
    ).height
    dataset_complaints = dataset_complaint_vocabulary(aligned)
    unresolved_locations = dataset_complaints.filter(
        pl.col("body_location_mapping_status") == "unmapped"
    )
    override_locations = dataset_complaints.filter(
        pl.col("body_location_mapping_status") == "mapped_override"
    )
    reviewed_no_location = dataset_complaints.filter(
        pl.col("body_location_mapping_status") == "reviewed_no_location"
    )
    resolved_location_encounters = complaints - int(
        unresolved_locations.get_column("reason_event_count").sum() or 0
    )
    source_provider_fallback = aligned.filter(
        pl.col("DEPARTMENT_SPECIALTY_MAPPING_METHOD").is_in(
            ["source_provider", "source_provider_unseen_context"]
        )
    )
    source_provider_fallback_without_complaint = source_provider_fallback.filter(
        ~pl.col("INCLUDE_CHIEF_COMPLAINT")
    ).height
    source_provider_fallback_with_complaint = source_provider_fallback.filter(
        pl.col("INCLUDE_CHIEF_COMPLAINT")
    ).height

    return {
        "pipeline": "encounter_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "build_marker": BUILD_MARKER,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "inputs": {
            "encounters": str(input_encounters_path),
            "providers": str(input_providers_path),
        },
        "output": str(output_path),
        "vocabulary_outputs": {key: str(value) for key, value in vocab_paths.items()},
        "report_output": str(report_path),
        "total_encounters": total,
        "aligned_rows": aligned.height,
        "provider_rows": providers.height,
        "encounter_type": {
            "unspecified_encounters": unspecified_type,
            "unspecified_prevalence": unspecified_type / total if total else None,
            "unique_dataset_types": aligned.get_column("ENCOUNTER_TYPE_CODE").n_unique(),
            "unique_reference_types": reference_encounter_type_map.height,
            "mapping_status_summary": grouped_event_summary(
                aligned, "ENCOUNTER_TYPE_MAPPING_STATUS"
            ),
            "type_summary": grouped_event_summary(aligned, "ENCOUNTER_TYPE_CODE"),
        },
        "department_specialty": {
            "source_interpretation": (
                "Raw Synthea provider SPECIALITY is retained as provenance; "
                "the model-facing specialty is derived from encounter class, "
                "reviewed overrides, and source specialty. Chief-complaint "
                "rules are retained only as audit-only service-line suggestions."
            ),
            "unspecified_encounters": unspecified_specialty,
            "unspecified_prevalence": (
                unspecified_specialty / total if total else None
            ),
            "unique_raw_provider_specialties": aligned.get_column(
                "SOURCE_PROVIDER_SPECIALITY"
            ).drop_nulls().n_unique(),
            "raw_provider_specialty_summary": grouped_event_summary(
                aligned, "SOURCE_PROVIDER_SPECIALITY"
            ),
            "source_provider_status_summary": grouped_event_summary(
                aligned, "SOURCE_PROVIDER_SPECIALITY_STATUS"
            ),
            "unique_dataset_specialties": aligned.get_column(
                "DEPARTMENT_SPECIALTY_CODE"
            ).n_unique(),
            "unique_reference_mapping_rows": reference_specialty_map.height,
            "mapping_status_summary": grouped_event_summary(
                aligned, "DEPARTMENT_SPECIALTY_MAPPING_STATUS"
            ),
            "mapping_method_summary": grouped_event_summary(
                aligned, "DEPARTMENT_SPECIALTY_MAPPING_METHOD"
            ),
            "specialty_summary": grouped_event_summary(
                aligned, "DEPARTMENT_SPECIALTY_CODE"
            ),
            "clinical_service_line_suggestion_encounters": aligned.filter(
                pl.col("SUGGESTED_CLINICAL_SERVICE_LINE_CODE").is_not_null()
            ).height,
            "clinical_service_line_suggestion_summary": grouped_event_summary(
                aligned, "SUGGESTED_CLINICAL_SERVICE_LINE_CODE"
            ),
            "clinical_service_line_suggestions_are_model_input": False,
            "source_provider_fallback_encounters": source_provider_fallback.height,
            "source_provider_fallback_without_complaint": (
                source_provider_fallback_without_complaint
            ),
            "source_provider_fallback_with_complaint": (
                source_provider_fallback_with_complaint
            ),
            "source_provider_fallback_policy": (
                "Accepted as general-practice fallback for ambulatory, outpatient, "
                "and virtual contexts not assigned by a stronger class or reviewed "
                "override. Chief complaints do not change the model-facing "
                "specialty. Complaint-free fallback contexts are not "
                "included in the specialty review CSV."
            ),
        },
        "chief_complaint": {
            "source_interpretation": (
                "Synthea encounter.reason used as the structured chief complaint "
                "for SEEK; source values may be diagnoses, findings, procedures, "
                "or care purposes rather than patient-stated symptom text"
            ),
            "is_literal_patient_stated_chief_complaint": False,
            "analogue_inclusion_policy": "all_synthea_encounter_reasons",
            "encounters_with_complaint": complaints,
            "complaint_prevalence": complaints / total if total else None,
            "encounters_with_body_location": locations,
            "body_location_prevalence_among_complaints": (
                locations / complaints if complaints else None
            ),
            "body_location_resolved_encounters": resolved_location_encounters,
            "body_location_resolution_prevalence_among_complaints": (
                resolved_location_encounters / complaints if complaints else None
            ),
            "body_location_resolution_policy": (
                "Resolved means an anatomic location was mapped or the complaint "
                "was explicitly reviewed as having no useful location. The pipeline "
                "does not attempt to force a location for every complaint."
            ),
            "unique_dataset_complaints": dataset_complaints.height,
            "unique_reference_complaints": reference_complaint_map.height,
            "body_location_mapping_status_summary": grouped_event_summary(
                aligned.filter(pl.col("INCLUDE_CHIEF_COMPLAINT")),
                "CHIEF_COMPLAINT_BODY_LOCATION_MAPPING_STATUS",
            ),
            "unmapped_body_location_codes": unresolved_locations.height,
            "unmapped_body_location_encounters": int(
                unresolved_locations.get_column("reason_event_count").sum() or 0
            ),
            "mapped_override_codes": override_locations.height,
            "mapped_override_encounters": int(
                override_locations.get_column("reason_event_count").sum() or 0
            ),
            "reviewed_no_location_codes": reviewed_no_location.height,
            "reviewed_no_location_encounters": int(
                reviewed_no_location.get_column("reason_event_count").sum() or 0
            ),
            "mapping_status_summary": grouped_event_summary(
                aligned, "CHIEF_COMPLAINT_MAPPING_STATUS"
            ),
            "semantic_tag_summary": grouped_event_summary(
                aligned.filter(pl.col("INCLUDE_ENCOUNTER_REASON")),
                "ENCOUNTER_REASON_SEMANTIC_TAG",
            ),
            "reason_role_summary": grouped_event_summary(
                aligned.filter(pl.col("INCLUDE_ENCOUNTER_REASON")),
                "ENCOUNTER_REASON_ROLE",
            ),
            "top_reasons_without_body_location": (
                dataset_complaints
                .filter(pl.col("body_location_mapping_status") == "unmapped")
                .select(
                    "chief_complaint_system",
                    "chief_complaint_code",
                    "chief_complaint_name",
                    "reason_semantic_tag",
                    "reason_role",
                    "body_location_mapping_status",
                    "reason_event_count",
                    "patient_count",
                )
                .head(50)
                .to_dicts()
            ),
            "top_complaints": (
                dataset_complaints
                .select(
                    "chief_complaint_system",
                    "chief_complaint_code",
                    "chief_complaint_name",
                    "body_location_code",
                    "body_location_mapping_status",
                    "body_location_method",
                    "reason_event_count",
                    "patient_count",
                )
                .head(50)
                .to_dicts()
            ),
        },
    }


def print_human_summary(
    report: dict[str, Any],
    *,
    top_display_limit: int,
    unmapped_location_display_limit: int,
) -> None:
    total = int(report["total_encounters"])
    encounter_type = report["encounter_type"]
    specialty = report["department_specialty"]
    complaint = report["chief_complaint"]

    print(f"\nEncounter alignment complete: {report['dataset']}")
    print(f"  Encounters:          {total:,}")
    print(
        "  Encounter type:     "
        f"{total - int(encounter_type['unspecified_encounters']):,} / {total:,} "
        f"specified ({1.0 - float(encounter_type['unspecified_prevalence'] or 0.0):.3%})"
    )
    print(
        "  Derived specialty:  "
        f"{total - int(specialty['unspecified_encounters']):,} / {total:,} "
        f"specified ({1.0 - float(specialty['unspecified_prevalence'] or 0.0):.3%}); "
        f"{int(specialty['unique_dataset_specialties']):,} categories"
    )
    raw_rows = list(specialty.get("raw_provider_specialty_summary", []))
    raw_text = ", ".join(
        f"{row.get('SOURCE_PROVIDER_SPECIALITY') or 'missing'}="
        f"{int(row['encounters']):,}"
        for row in raw_rows[:5]
    )
    if raw_text:
        print(f"  Raw specialties:     {raw_text}")
    method_rows = list(specialty.get("mapping_method_summary", []))
    if method_rows:
        method_text = ", ".join(
            f"{row.get('DEPARTMENT_SPECIALTY_MAPPING_METHOD') or 'unknown'}="
            f"{int(row['encounters']):,}"
            for row in method_rows
        )
        print(f"  Specialty methods:   {method_text}")
    fallback_total = int(specialty.get("source_provider_fallback_encounters", 0))
    if fallback_total:
        print(
            "  Source specialty:  "
            f"{fallback_total:,} encounters; "
            f"{int(specialty.get('source_provider_fallback_without_complaint', 0)):,} "
            "without complaint, "
            f"{int(specialty.get('source_provider_fallback_with_complaint', 0)):,} "
            "with complaint"
        )
    suggestion_total = int(
        specialty.get("clinical_service_line_suggestion_encounters", 0)
    )
    if suggestion_total:
        print(
            "  Service-line hints: "
            f"{suggestion_total:,} encounters (audit only, not model input)"
        )
    print(
        "  With complaint:     "
        f"{int(complaint['encounters_with_complaint']):,} / {total:,} "
        f"({float(complaint['complaint_prevalence'] or 0.0):.3%})"
    )
    complaint_count = int(complaint["encounters_with_complaint"])
    print(
        "  With location:      "
        f"{int(complaint['encounters_with_body_location']):,} / "
        f"{complaint_count:,} "
        f"({float(complaint['body_location_prevalence_among_complaints'] or 0.0):.3%} "
        "of complaint encounters)"
    )
    print(
        "  Location resolved:  "
        f"{int(complaint.get('body_location_resolved_encounters', 0)):,} / "
        f"{complaint_count:,} "
        f"({float(complaint.get('body_location_resolution_prevalence_among_complaints') or 0.0):.3%} "
        "mapped or reviewed as none)"
    )
    print(
        "  Unmapped locations: "
        f"{int(complaint.get('unmapped_body_location_codes', 0)):,} codes, "
        f"{int(complaint.get('unmapped_body_location_encounters', 0)):,} encounters"
    )
    print(
        "  Location overrides:"
        f" {int(complaint.get('mapped_override_codes', 0)):,} mapped codes; "
        f"{int(complaint.get('reviewed_no_location_codes', 0)):,} reviewed as none"
    )
    role_rows = list(complaint.get("reason_role_summary", []))
    if role_rows:
        role_text = ", ".join(
            f"{row.get('ENCOUNTER_REASON_ROLE') or 'unknown'}="
            f"{int(row['encounters']):,}"
            for row in role_rows
        )
        print(f"  Complaint roles:     {role_text}")
    print(f"  Output:              {report['output']}")
    print(f"  Report:              {report['report_output']}")
    review_output = report.get("vocabulary_outputs", {}).get(
        "body_location_review"
    )
    if review_output:
        print(f"  Location review:     {review_output}")
    specialty_review_output = report.get("vocabulary_outputs", {}).get(
        "department_specialty_review"
    )
    if specialty_review_output:
        print(f"  Specialty review:    {specialty_review_output}")

    top_rows = list(complaint.get("top_complaints", []))[:top_display_limit]
    if top_display_limit > 0 and top_rows:
        print("\nMost common chief complaints")
        for row in top_rows:
            location = row.get("body_location_code") or ""
            location_text = f" [{location}]" if location else ""
            print(
                f"  {str(row['chief_complaint_code']):>18}  "
                f"{int(row['reason_event_count']):>10,} encounters  "
                f"{row['chief_complaint_name']}{location_text}"
            )

    unmapped_rows = list(
        complaint.get("top_reasons_without_body_location", [])
    )[:unmapped_location_display_limit]
    if unmapped_location_display_limit > 0 and unmapped_rows:
        print("\nUnmapped chief-complaint body locations")
        for row in unmapped_rows:
            print(
                f"  {str(row['chief_complaint_code']):>18}  "
                f"{int(row['reason_event_count']):>10,} encounters  "
                f"{row['chief_complaint_name']}"
            )


def write_vocab_artifacts(
    *,
    vocab_dir: Path,
    encounter_type_map: pl.DataFrame,
    specialty_map: pl.DataFrame,
    complaint_map: pl.DataFrame,
    reference_size: str,
    reference_encounters_path: Path,
    reference_providers_path: Path,
    body_location_override_path: Path,
    body_location_overrides: pl.DataFrame,
    department_specialty_override_path: Path,
    department_specialty_overrides: pl.DataFrame,
) -> dict[str, Path]:
    vocab_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "encounter_type_map": vocab_dir / "encounter_type_map.parquet",
        "encounter_type_summary": vocab_dir / "encounter_type_map_summary.csv",
        "department_specialty_map": vocab_dir / "department_specialty_map.parquet",
        "department_specialty_summary": (
            vocab_dir / "department_specialty_map_summary.csv"
        ),
        "department_specialty_review": (
            vocab_dir / "department_specialty_review.csv"
        ),
        "chief_complaint_map": vocab_dir / "chief_complaint_map.parquet",
        "chief_complaint_summary": vocab_dir / "chief_complaint_map_summary.csv",
        "body_location_summary": (
            vocab_dir / "chief_complaint_body_location_summary.csv"
        ),
        "body_location_review": (
            vocab_dir / "chief_complaint_body_location_review.csv"
        ),
        "manifest": vocab_dir / "manifest.json",
    }

    encounter_type_map.write_parquet(paths["encounter_type_map"], compression="zstd")
    specialty_map.write_parquet(
        paths["department_specialty_map"], compression="zstd"
    )
    complaint_map.write_parquet(paths["chief_complaint_map"], compression="zstd")

    (
        encounter_type_map
        .group_by("mapping_status")
        .agg(
            pl.len().alias("unique_source_classes"),
            pl.col("encounter_count").sum().alias("encounters"),
        )
        .sort("encounters", descending=True)
        .write_csv(paths["encounter_type_summary"])
    )
    (
        specialty_map
        .group_by(
            "mapping_status",
            "mapping_method",
            "department_specialty_code",
        )
        .agg(
            pl.len().alias("mapping_rows"),
            pl.col("encounter_count").sum().alias("encounters"),
            pl.col("provider_count").sum().alias("summed_provider_counts"),
        )
        .sort("encounters", descending=True)
        .write_csv(paths["department_specialty_summary"])
    )
    (
        specialty_map
        .filter(
            pl.col("mapping_method").is_in(
                [
                    "source_provider",
                    "reviewed_use_source",
                    "reviewed_use_source_unavailable",
                    "unspecified",
                ]
            )
            & pl.col("chief_complaint_code").is_not_null()
        )
        .select(
            pl.lit("").alias("encounter_class"),
            "chief_complaint_system",
            "chief_complaint_code",
            pl.lit("").alias("action"),
            pl.lit("").alias("department_specialty_code"),
            pl.lit("").alias("department_specialty_name"),
            pl.lit("").alias("note"),
            "source_encounter_class",
            "chief_complaint_name",
            "source_provider_speciality",
            "source_provider_speciality_status",
            pl.col("department_specialty_code").alias(
                "current_department_specialty_code"
            ),
            pl.col("department_specialty").alias(
                "current_department_specialty"
            ),
            "suggested_clinical_service_line_code",
            "suggested_clinical_service_line",
            "suggested_clinical_service_line_rule",
            "mapping_method",
            "encounter_count",
            "patient_count",
        )
        .sort("encounter_count", descending=True)
        .write_csv(paths["department_specialty_review"])
    )
    (
        complaint_map
        .group_by(
            "reason_status",
            "body_location_mapping_status",
            "body_location_method",
        )
        .agg(
            pl.len().alias("unique_complaint_codes"),
            pl.col("reason_event_count").sum().alias("encounters"),
        )
        .sort("encounters", descending=True)
        .write_csv(paths["chief_complaint_summary"])
    )
    (
        complaint_map
        .group_by("body_location_mapping_status", "body_location_method")
        .agg(
            pl.len().alias("unique_complaint_codes"),
            pl.col("reason_event_count").sum().alias("encounters"),
        )
        .sort("encounters", descending=True)
        .write_csv(paths["body_location_summary"])
    )
    (
        complaint_map
        .filter(pl.col("body_location_mapping_status") == "unmapped")
        .select(
            "chief_complaint_system",
            "chief_complaint_code",
            "chief_complaint_name",
            "reason_semantic_tag",
            "reason_role",
            "reason_event_count",
            "patient_count",
            pl.lit("").alias("action"),
            pl.lit("").alias("body_location_code"),
            pl.lit("").alias("body_location_name"),
            pl.lit("").alias("note"),
        )
        .sort("reason_event_count", descending=True)
        .write_csv(paths["body_location_review"])
    )

    manifest = {
        "pipeline": "encounter_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "build_marker": BUILD_MARKER,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_size": reference_size,
        "inputs": {
            "reference_encounters": str(reference_encounters_path),
            "reference_providers": str(reference_providers_path),
            "body_location_overrides": str(body_location_override_path),
            "department_specialty_overrides": str(
                department_specialty_override_path
            ),
        },
        "representation": {
            "encounter_type": (
                "Known Synthea ENCOUNTERCLASS values use an explicit deterministic "
                "map; unknown nonempty classes use a stable uppercase slug; missing "
                "classes use UNSPECIFIED."
            ),
            "department_specialty": (
                "The raw providers.SPECIALITY value is retained for provenance. "
                "The model-facing specialty uses exact reviewed overrides, strongly "
                "department-defining encounter classes, wildcard reviewed overrides, "
                "and finally the source provider specialty or UNSPECIFIED. Chief-"
                "complaint rules produce audit-only clinical service-line suggestions "
                "and do not change the department-specialty token."
            ),
            "encounter_reason": (
                "REASONCODE is the categorical identity when available; a stable "
                "description hash is used only for description-only reasons. "
                "These values are Synthea encounter reasons, not literal patient-"
                "stated chief complaints, and are used as the closest available "
                "Curiosity-style chief-complaint analogue."
            ),
            "body_location": (
                "Reviewed code-level overrides take precedence, followed by a "
                "conservative description-regex classifier. Reviewed no_location "
                "decisions suppress automatic fallback mapping."
            ),
        },
        "counts": {
            "encounter_type_mapping_rows": encounter_type_map.height,
            "department_specialty_mapping_rows": specialty_map.height,
            "loaded_department_specialty_overrides": (
                department_specialty_overrides.height
            ),
            "used_department_specialty_overrides": specialty_map.filter(
                pl.col("override_action").is_not_null()
            ).height,
            "derived_department_specialty_codes": specialty_map.get_column(
                "department_specialty_code"
            ).n_unique(),
            "chief_complaint_codes": complaint_map.height,
            "loaded_body_location_overrides": body_location_overrides.height,
            "used_body_location_overrides": complaint_map.filter(
                pl.col("body_location_override_action").is_not_null()
            ).height,
            "unmapped_body_location_codes": complaint_map.filter(
                pl.col("body_location_mapping_status") == "unmapped"
            ).height,
        },
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    return paths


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
        "encounters": input_root / size / "encounters.parquet",
        "providers": input_root / size / "providers.parquet",
        "output": output_root / size / "encounters.parquet",
        "report": report_root / f"encounters_{size}.json",
    }


def build_shared_vocabularies(
    *,
    encounters_path: Path,
    providers_path: Path,
    body_location_override_path: Path,
    department_specialty_override_path: Path,
) -> tuple[
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
]:
    encounters = read_encounters(encounters_path)
    providers = read_providers(providers_path)
    body_location_overrides = load_body_location_overrides(
        body_location_override_path
    )
    LOGGER.info(
        "Loaded %s chief-complaint body-location overrides",
        f"{body_location_overrides.height:,}",
    )

    department_specialty_overrides = load_department_specialty_overrides(
        department_specialty_override_path
    )
    LOGGER.info(
        "Loaded %s department-specialty overrides",
        f"{department_specialty_overrides.height:,}",
    )

    encounter_type_map = build_encounter_type_map(encounters)
    complaint_map = build_chief_complaint_map(
        encounters,
        body_location_overrides,
    )
    specialty_map = build_department_specialty_map(
        encounters,
        providers,
        complaint_map,
        department_specialty_overrides,
    )

    return (
        encounters,
        providers,
        encounter_type_map,
        specialty_map,
        complaint_map,
        body_location_overrides,
        department_specialty_overrides,
    )


def run_alignment(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.top_display_limit < 0:
        raise ValueError("--top-display-limit must be nonnegative")
    if args.unmapped_location_display_limit < 0:
        raise ValueError(
            "--unmapped-location-display-limit must be nonnegative"
        )

    sizes = list(dict.fromkeys(args.sizes))
    root = args.project_root.resolve()
    input_root = root / args.input_root
    output_root = root / args.output_root
    vocab_dir = root / args.vocab_output_dir
    report_root = root / args.report_root
    body_location_override_path = (
        args.body_location_override_file
        if args.body_location_override_file.is_absolute()
        else root / args.body_location_override_file
    )
    department_specialty_override_path = (
        args.department_specialty_override_file
        if args.department_specialty_override_file.is_absolute()
        else root / args.department_specialty_override_file
    )

    LOGGER.info("Encounter alignment pipeline version: %s", PIPELINE_VERSION)
    LOGGER.info("Encounter alignment build marker: %s", BUILD_MARKER)
    LOGGER.info("Encounter alignment script: %s", Path(__file__).resolve())

    reference_paths = get_dataset_paths(
        input_root=input_root,
        output_root=output_root,
        report_root=report_root,
        size=args.reference_size,
    )

    LOGGER.info("Reading reference encounter and provider concepts (%s)", args.reference_size)
    (
        reference_encounters,
        reference_providers,
        encounter_type_map,
        specialty_map,
        complaint_map,
        body_location_overrides,
        department_specialty_overrides,
    ) = build_shared_vocabularies(
        encounters_path=reference_paths["encounters"],
        providers_path=reference_paths["providers"],
        body_location_override_path=body_location_override_path,
        department_specialty_override_path=(
            department_specialty_override_path
        ),
    )
    LOGGER.info(
        "Built %s encounter types, %s specialty mapping rows, and %s chief-complaint codes",
        f"{encounter_type_map.height:,}",
        f"{specialty_map.height:,}",
        f"{complaint_map.height:,}",
    )

    vocab_paths = write_vocab_artifacts(
        vocab_dir=vocab_dir,
        encounter_type_map=encounter_type_map,
        specialty_map=specialty_map,
        complaint_map=complaint_map,
        reference_size=args.reference_size,
        reference_encounters_path=reference_paths["encounters"],
        reference_providers_path=reference_paths["providers"],
        body_location_override_path=body_location_override_path,
        body_location_overrides=body_location_overrides,
        department_specialty_override_path=(
            department_specialty_override_path
        ),
        department_specialty_overrides=department_specialty_overrides,
    )

    reports: list[dict[str, Any]] = []
    for size in sizes:
        paths = get_dataset_paths(
            input_root=input_root,
            output_root=output_root,
            report_root=report_root,
            size=size,
        )

        LOGGER.info("Aligning encounter headers (%s)", size)
        encounters = (
            reference_encounters
            if size == args.reference_size
            else read_encounters(paths["encounters"])
        )
        providers = (
            reference_providers
            if size == args.reference_size
            else read_providers(paths["providers"])
        )
        aligned = align_encounters(
            encounters,
            providers,
            encounter_type_map,
            specialty_map,
            complaint_map,
        )

        paths["output"].parent.mkdir(parents=True, exist_ok=True)
        paths["report"].parent.mkdir(parents=True, exist_ok=True)
        aligned.write_parquet(paths["output"], compression="zstd")

        report = build_report(
            dataset=size,
            encounters=encounters,
            providers=providers,
            aligned=aligned,
            reference_encounter_type_map=encounter_type_map,
            reference_specialty_map=specialty_map,
            reference_complaint_map=complaint_map,
            input_encounters_path=paths["encounters"],
            input_providers_path=paths["providers"],
            output_path=paths["output"],
            vocab_paths=vocab_paths,
            report_path=paths["report"],
        )
        paths["report"].write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        reports.append(report)

        if not args.quiet:
            print_human_summary(
                report,
                top_display_limit=args.top_display_limit,
                unmapped_location_display_limit=(
                    args.unmapped_location_display_limit
                ),
            )

    if args.print_report:
        payload: Any = reports[0] if len(reports) == 1 else reports
        print(json.dumps(payload, indent=2))

    return reports


def run_build_vocab(args: argparse.Namespace) -> None:
    root = args.project_root.resolve()
    input_root = root / args.input_root
    encounters_path = input_root / args.reference_size / "encounters.parquet"
    providers_path = input_root / args.reference_size / "providers.parquet"
    body_location_override_path = (
        args.body_location_override_file
        if args.body_location_override_file.is_absolute()
        else root / args.body_location_override_file
    )
    department_specialty_override_path = (
        args.department_specialty_override_file
        if args.department_specialty_override_file.is_absolute()
        else root / args.department_specialty_override_file
    )

    (
        _encounters,
        _providers,
        encounter_type_map,
        specialty_map,
        complaint_map,
        body_location_overrides,
        department_specialty_overrides,
    ) = build_shared_vocabularies(
        encounters_path=encounters_path,
        providers_path=providers_path,
        body_location_override_path=body_location_override_path,
        department_specialty_override_path=(
            department_specialty_override_path
        ),
    )
    paths = write_vocab_artifacts(
        vocab_dir=root / args.vocab_output_dir,
        encounter_type_map=encounter_type_map,
        specialty_map=specialty_map,
        complaint_map=complaint_map,
        reference_size=args.reference_size,
        reference_encounters_path=encounters_path,
        reference_providers_path=providers_path,
        body_location_override_path=body_location_override_path,
        body_location_overrides=body_location_overrides,
        department_specialty_override_path=(
            department_specialty_override_path
        ),
        department_specialty_overrides=department_specialty_overrides,
    )
    print(f"Encounter vocabularies complete: {paths['manifest']}")


def run_align_one(args: argparse.Namespace) -> None:
    encounters = read_encounters(args.encounters)
    providers = read_providers(args.providers)
    aligned = align_encounters(
        encounters,
        providers,
        pl.read_parquet(args.encounter_type_map),
        pl.read_parquet(args.department_specialty_map),
        pl.read_parquet(args.chief_complaint_map),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aligned.write_parquet(args.output, compression="zstd")
    print(f"Encounter alignment complete: {args.output}")


def add_shared_arguments(parser: argparse.ArgumentParser) -> None:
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
        help="Dataset used to define the shared encounter vocabularies.",
    )
    parser.add_argument(
        "--vocab-output-dir",
        type=Path,
        default=Path("data/interim/vocab/encounters"),
        help="Reusable encounter vocabulary output directory.",
    )
    parser.add_argument(
        "--body-location-override-file",
        type=Path,
        default=Path(
            "config/alignment/chief_complaint_body_location_overrides.csv"
        ),
        help=(
            "Reviewed chief-complaint body-location mappings and explicit "
            "no_location decisions, relative to project root."
        ),
    )
    parser.add_argument(
        "--department-specialty-override-file",
        type=Path,
        default=Path(
            "config/alignment/department_specialty_overrides.csv"
        ),
        help=(
            "Reviewed complaint-level department-specialty mappings or "
            "use_source decisions, relative to project root."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Align Synthea encounter class, contextual department specialty, and structured "
            "chief-complaint fields for Curiosity-style encounter headers."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Build shared encounter vocabularies and align dataset sizes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_shared_arguments(run_parser)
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
        help="Aligned encounter output root, relative to project root.",
    )
    run_parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/alignment"),
        help="JSON report output root, relative to project root.",
    )
    run_parser.add_argument(
        "--top-display-limit",
        type=int,
        default=20,
        help="Maximum common chief complaints printed per dataset.",
    )
    run_parser.add_argument(
        "--unmapped-location-display-limit",
        type=int,
        default=25,
        help=(
            "Maximum high-frequency unmapped chief-complaint body locations "
            "printed per dataset."
        ),
    )
    logging_group = run_parser.add_mutually_exclusive_group()
    logging_group.add_argument("--verbose", action="store_true")
    logging_group.add_argument("--quiet", action="store_true")
    run_parser.add_argument(
        "--print-report",
        action="store_true",
        help="Print the complete JSON report to stdout.",
    )

    vocab_parser = subparsers.add_parser(
        "build-vocab",
        help="Build reusable encounter vocabularies only.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_shared_arguments(vocab_parser)
    logging_group = vocab_parser.add_mutually_exclusive_group()
    logging_group.add_argument("--verbose", action="store_true")
    logging_group.add_argument("--quiet", action="store_true")

    align_parser = subparsers.add_parser(
        "align",
        help="Apply existing encounter vocabularies to one dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    align_parser.add_argument("--encounters", type=Path, required=True)
    align_parser.add_argument("--providers", type=Path, required=True)
    align_parser.add_argument("--encounter-type-map", type=Path, required=True)
    align_parser.add_argument(
        "--department-specialty-map", type=Path, required=True
    )
    align_parser.add_argument("--chief-complaint-map", type=Path, required=True)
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
    validate_body_location_rules()
    validate_department_specialty_rules()

    if args.command == "run":
        run_alignment(args)
    elif args.command == "build-vocab":
        run_build_vocab(args)
    elif args.command == "align":
        run_align_one(args)
    else:
        parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
