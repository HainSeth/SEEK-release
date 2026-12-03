#!/usr/bin/env python3
"""Prepare aligned SEEK Parquet tables for MEDS-Extract.

This stage is intentionally narrow. It applies the final alignment inclusion
flags, constructs SEEK/MEDS event codes, normalizes timestamps and identifiers,
and writes one event per row into staging Parquet files. It does not split
subjects, shard the cohort, fit laboratory quantiles, or tokenize records.
"""

from __future__ import annotations

import argparse
import sys
import hashlib
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# DIRECT_SCRIPT_BOOTSTRAP
# Permit direct execution from the repository without
# requiring an editable install or a manually configured PYTHONPATH.
if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import polars as pl
import pyarrow.parquet as pq

from seek.meds import MEDS_EVENT_CONTRACT_VERSION, MEDS_ETL_VERSION

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
TIME_DTYPE = pl.Datetime("us")

EVENT_COLUMNS = [
    "subject_id",
    "time",
    "code",
    "meds_code",
    "numeric_value",
    "unit",
    "quantile_group_key",
    "event_priority",
    "encounter_id",
    "source_row_id",
    "event_family",
    "source_table",
    "source_code",
    "source_system",
    "timestamp_basis",
]

EVENT_PRIORITIES = {
    "birth": 0,
    "death": 100,
    "sex": 0,
    "race": 1,
    "encounter_start": 10,
    "department_specialty": 20,
    "chief_complaint": 30,
    "chief_complaint_body_location": 31,
    "diagnosis": 40,
    "procedure": 50,
    "medication": 60,
    "numeric_lab": 70,
    "encounter_end": 90,
}


@dataclass(frozen=True)
class SizePaths:
    size: str
    project_root: Path = PROJECT_ROOT

    @property
    def patients(self) -> Path:
        return self.project_root / "data" / "interim" / "synthea_parquet" / self.size / "patients.parquet"

    @property
    def aligned(self) -> Path:
        return self.project_root / "data" / "interim" / "EMR_aligned" / self.size

    @property
    def staging_root(self) -> Path:
        return self.project_root / "data" / "interim" / "meds_staging" / self.size

    @property
    def input_dir(self) -> Path:
        return self.staging_root / "input"

    @property
    def support_dir(self) -> Path:
        return self.staging_root / "support"

    @property
    def report_dir(self) -> Path:
        return self.project_root / "reports" / "meds" / self.size


def _stable_int64(value: str, namespace: bytes) -> int:
    """Create a deterministic positive int64 from a source identifier."""
    digest = hashlib.blake2b(
        value.encode("utf-8"),
        digest_size=8,
        person=namespace,
    ).digest()
    result = int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)
    return result or 1


def _build_id_map(values: Iterable[str], *, source_col: str, target_col: str, namespace: bytes) -> pl.DataFrame:
    clean_values = sorted({str(value) for value in values if value is not None and str(value).strip()})
    target_values = [_stable_int64(value, namespace) for value in clean_values]
    if len(target_values) != len(set(target_values)):
        raise RuntimeError(f"Collision detected while constructing {target_col}")
    return pl.DataFrame({source_col: clean_values, target_col: target_values}).with_columns(
        pl.col(target_col).cast(pl.Int64)
    )


def _iso_datetime(column: str) -> pl.Expr:
    """Parse Synthea ISO-8601 timestamps and remove the timezone annotation."""
    return (
        pl.col(column)
        .cast(pl.String)
        .str.strip_chars()
        .str.to_datetime(time_unit="us", time_zone="UTC", strict=True)
        .dt.replace_time_zone(None)
    )


def _date_midnight(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .cast(pl.String)
        .str.strip_chars()
        .str.to_date(format="%Y-%m-%d", strict=True)
        .cast(TIME_DTYPE)
    )


def _date_end_of_day(column: str) -> pl.Expr:
    """Represent a date-only endpoint at the final microsecond of that day.

    Synthea exposes DEATHDATE as a date without an exact time. Using the end of
    that date keeps same-day clinical events before the death token while making
    the imputation explicit in ``timestamp_basis``.
    """
    return _date_midnight(column) + pl.duration(days=1) - pl.duration(microseconds=1)


def _normalized_token(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .cast(pl.String)
        .str.strip_chars()
        .str.to_uppercase()
        .str.replace_all(r"[^A-Z0-9]+", "_")
        .str.strip_chars("_")
    )


def _nonempty(column: str) -> pl.Expr:
    return pl.col(column).is_not_null() & (pl.col(column).cast(pl.String).str.strip_chars().str.len_chars() > 0)


def _bool(column: str) -> pl.Expr:
    return pl.col(column).fill_null(False).cast(pl.Boolean)


def _empty_string() -> pl.Expr:
    return pl.lit(None, dtype=pl.String)


def _empty_float() -> pl.Expr:
    return pl.lit(None, dtype=pl.Float32)


def _empty_int64() -> pl.Expr:
    return pl.lit(None, dtype=pl.Int64)


def _event_frame(
    lf: pl.LazyFrame,
    *,
    time: pl.Expr,
    code: pl.Expr,
    priority: int,
    family: str,
    source_table: str,
    timestamp_basis: pl.Expr | str,
    numeric_value: pl.Expr | None = None,
    unit: pl.Expr | None = None,
    quantile_group_key: pl.Expr | None = None,
    encounter_id: pl.Expr | None = None,
    source_code: pl.Expr | None = None,
    source_system: pl.Expr | None = None,
) -> pl.LazyFrame:
    timestamp_expr = pl.lit(timestamp_basis) if isinstance(timestamp_basis, str) else timestamp_basis
    result = lf.select(
        pl.col("subject_id").cast(pl.Int64),
        time.cast(TIME_DTYPE).alias("time"),
        code.cast(pl.String).alias("code"),
        # MEDS-Extract records referenced code columns in ``code_components``.
        # Using a source column also named ``code`` creates a duplicate when the
        # metadata stage unnests that struct beside the final MEDS ``code``.
        # Keep ``code`` for staging auditability and use this collision-free alias
        # as the MESSY code expression source.
        code.cast(pl.String).alias("meds_code"),
        (numeric_value if numeric_value is not None else _empty_float()).cast(pl.Float32).alias("numeric_value"),
        (unit if unit is not None else _empty_string()).cast(pl.String).alias("unit"),
        (quantile_group_key if quantile_group_key is not None else _empty_string())
        .cast(pl.String)
        .alias("quantile_group_key"),
        pl.lit(priority, dtype=pl.Int16).alias("event_priority"),
        (encounter_id if encounter_id is not None else _empty_int64()).cast(pl.Int64).alias("encounter_id"),
        pl.col("_row_nr").cast(pl.Int64).alias("source_row_id"),
        pl.lit(family, dtype=pl.String).alias("event_family"),
        pl.lit(source_table, dtype=pl.String).alias("source_table"),
        (source_code if source_code is not None else _empty_string()).cast(pl.String).alias("source_code"),
        (source_system if source_system is not None else _empty_string()).cast(pl.String).alias("source_system"),
        timestamp_expr.cast(pl.String).alias("timestamp_basis"),
    ).filter(
        pl.col("subject_id").is_not_null()
        & pl.col("code").is_not_null()
        & (pl.col("code").str.len_chars() > 0)
    )
    return result.select(EVENT_COLUMNS)


def _metadata_frame(
    lf: pl.LazyFrame,
    *,
    code: pl.Expr,
    description: pl.Expr,
    family: str,
    ontology: str | None = None,
    ontology_code: pl.Expr | None = None,
) -> pl.LazyFrame:
    if ontology and ontology_code is not None:
        parents = pl.concat_list(
            [pl.concat_str([pl.lit(f"{ontology}/"), ontology_code.cast(pl.String)])]
        ).alias("parent_codes")
    else:
        parents = pl.lit([], dtype=pl.List(pl.String)).alias("parent_codes")

    return (
        lf.select(
            code.cast(pl.String).alias("code"),
            description.cast(pl.String).alias("description"),
            parents,
            pl.lit(family, dtype=pl.String).alias("event_family"),
        )
        .filter(pl.col("code").is_not_null() & (pl.col("code").str.len_chars() > 0))
        .unique(subset=["code"], maintain_order=False)
    )


def _assert_source_ids_resolve(
    lf: pl.LazyFrame,
    *,
    source_column: str,
    mapping: pl.DataFrame,
    mapping_column: str,
    label: str,
) -> None:
    missing = (
        lf.select(pl.col(source_column).cast(pl.String).alias(mapping_column))
        .filter(_nonempty(mapping_column))
        .unique()
        .join(mapping.lazy().select(mapping_column), on=mapping_column, how="anti")
        .limit(10)
        .collect()
    )
    if missing.height:
        raise ValueError(f"{label} contains source identifiers absent from the mapping: {missing.to_dicts()}")


def _write_lazy_parquet(lf: pl.LazyFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lf.sink_parquet(path, compression="zstd", statistics=True)
    return int(pq.ParquetFile(path).metadata.num_rows)


def _prepare_size(
    size: str,
    *,
    force: bool,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, object]:
    paths = SizePaths(size=size, project_root=project_root.resolve())
    required = [
        paths.patients,
        paths.aligned / "encounters.parquet",
        paths.aligned / "conditions.parquet",
        paths.aligned / "medications.parquet",
        paths.aligned / "observations.parquet",
        paths.aligned / "procedures.parquet",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required input files for {size}: {missing}")

    if paths.staging_root.exists():
        if not force:
            raise FileExistsError(
                f"Staging directory already exists: {paths.staging_root}. Use --force to rebuild it."
            )
        shutil.rmtree(paths.staging_root)

    paths.input_dir.mkdir(parents=True, exist_ok=True)
    paths.support_dir.mkdir(parents=True, exist_ok=True)
    paths.report_dir.mkdir(parents=True, exist_ok=True)

    patients_df = pl.read_parquet(paths.patients, columns=["Id"])
    subject_map = _build_id_map(
        patients_df["Id"].to_list(),
        source_col="source_subject_id",
        target_col="subject_id",
        namespace=b"seek-subject-v1",
    )
    subject_map.write_parquet(paths.support_dir / "subject_id_map.parquet", compression="zstd")

    encounters_path = paths.aligned / "encounters.parquet"
    encounter_ids = pl.read_parquet(encounters_path, columns=["Id", "PATIENT"])
    encounter_map = _build_id_map(
        encounter_ids["Id"].to_list(),
        source_col="source_encounter_id",
        target_col="encounter_id",
        namespace=b"seek-enc-v1",
    ).join(
        encounter_ids.rename({"Id": "source_encounter_id", "PATIENT": "source_subject_id"}),
        on="source_encounter_id",
        how="left",
        validate="1:1",
    ).join(
        subject_map,
        on="source_subject_id",
        how="left",
        validate="m:1",
    ).select("source_encounter_id", "encounter_id", "source_subject_id", "subject_id")

    if encounter_map["subject_id"].null_count():
        raise ValueError("Some encounter patient IDs were not found in patients.parquet")
    encounter_map.write_parquet(paths.support_dir / "encounter_id_map.parquet", compression="zstd")

    # Source frames with stable source-row identifiers.
    patients = (
        pl.scan_parquet(paths.patients)
        .with_row_index("_row_nr")
        .join(subject_map.lazy(), left_on="Id", right_on="source_subject_id", how="left")
    )

    encounters = (
        pl.scan_parquet(encounters_path)
        .with_row_index("_row_nr")
        .join(subject_map.lazy(), left_on="PATIENT", right_on="source_subject_id", how="left")
        .join(
            encounter_map.lazy().select("source_encounter_id", "encounter_id"),
            left_on="Id",
            right_on="source_encounter_id",
            how="left",
        )
    )

    encounter_lookup = pl.scan_parquet(encounters_path).select(
        pl.col("Id").alias("_lookup_encounter"),
        _iso_datetime("START").alias("_encounter_start_time"),
    )
    encounter_id_lookup = encounter_map.lazy().select("source_encounter_id", "encounter_id")

    conditions_raw = pl.scan_parquet(paths.aligned / "conditions.parquet").with_row_index("_row_nr")
    medications_raw = pl.scan_parquet(paths.aligned / "medications.parquet").with_row_index("_row_nr")
    observations_raw = pl.scan_parquet(paths.aligned / "observations.parquet").with_row_index("_row_nr")
    procedures_raw = pl.scan_parquet(paths.aligned / "procedures.parquet").with_row_index("_row_nr")

    for label, lf in (
        ("conditions", conditions_raw),
        ("medications", medications_raw),
        ("observations", observations_raw),
        ("procedures", procedures_raw),
    ):
        _assert_source_ids_resolve(
            lf,
            source_column="PATIENT",
            mapping=subject_map,
            mapping_column="source_subject_id",
            label=label,
        )

    def attach_ids(lf: pl.LazyFrame) -> pl.LazyFrame:
        return (
            lf.join(subject_map.lazy(), left_on="PATIENT", right_on="source_subject_id", how="left")
            .join(
                encounter_id_lookup,
                left_on="ENCOUNTER",
                right_on="source_encounter_id",
                how="left",
            )
        )

    conditions = attach_ids(conditions_raw).join(
        encounter_lookup,
        left_on="ENCOUNTER",
        right_on="_lookup_encounter",
        how="left",
    )
    medications = attach_ids(medications_raw)
    observations = attach_ids(observations_raw)
    procedures = attach_ids(procedures_raw)

    event_frames: dict[str, pl.LazyFrame] = {}
    metadata_frames: list[pl.LazyFrame] = []

    birth_source = patients.filter(_nonempty("BIRTHDATE"))
    event_frames["birth"] = _event_frame(
        birth_source,
        time=_date_midnight("BIRTHDATE"),
        code=pl.lit("MEDS_BIRTH"),
        priority=EVENT_PRIORITIES["birth"],
        family="birth",
        source_table="patients",
        timestamp_basis="birth_date_midnight",
        source_code=pl.lit("MEDS_BIRTH"),
        source_system=pl.lit("MEDS"),
    )
    metadata_frames.append(
        _metadata_frame(
            birth_source,
            code=pl.lit("MEDS_BIRTH"),
            description=pl.lit("Birth"),
            family="birth",
        )
    )

    death_source = patients.filter(_nonempty("DEATHDATE"))
    event_frames["death"] = _event_frame(
        death_source,
        time=_date_end_of_day("DEATHDATE"),
        code=pl.lit("MEDS_DEATH"),
        priority=EVENT_PRIORITIES["death"],
        family="death",
        source_table="patients",
        timestamp_basis="death_date_end_of_day",
        source_code=pl.lit("MEDS_DEATH"),
        source_system=pl.lit("MEDS"),
    )
    metadata_frames.append(
        _metadata_frame(
            death_source,
            code=pl.lit("MEDS_DEATH"),
            description=pl.lit("Death"),
            family="death",
        )
    )

    sex_source = patients.filter(_nonempty("GENDER"))
    sex_code = pl.concat_str([pl.lit("SEX//"), _normalized_token("GENDER")])
    event_frames["sex"] = _event_frame(
        sex_source,
        time=pl.lit(None, dtype=TIME_DTYPE),
        code=sex_code,
        priority=EVENT_PRIORITIES["sex"],
        family="sex",
        source_table="patients",
        timestamp_basis="static",
        source_code=pl.col("GENDER"),
        source_system=pl.lit("SYNTHEA"),
    )
    metadata_frames.append(
        _metadata_frame(
            sex_source,
            code=sex_code,
            description=pl.concat_str([pl.lit("Sex: "), pl.col("GENDER")]),
            family="sex",
        )
    )

    race_source = patients.filter(_nonempty("RACE"))
    race_code = pl.concat_str([pl.lit("RACE//"), _normalized_token("RACE")])
    event_frames["race"] = _event_frame(
        race_source,
        time=pl.lit(None, dtype=TIME_DTYPE),
        code=race_code,
        priority=EVENT_PRIORITIES["race"],
        family="race",
        source_table="patients",
        timestamp_basis="static",
        source_code=pl.col("RACE"),
        source_system=pl.lit("SYNTHEA"),
    )
    metadata_frames.append(
        _metadata_frame(
            race_source,
            code=race_code,
            description=pl.concat_str([pl.lit("Race: "), pl.col("RACE")]),
            family="race",
        )
    )

    encounter_base = encounters.filter(_bool("INCLUDE_IN_MODEL"))
    encounter_type_source = encounter_base.filter(
        _bool("INCLUDE_ENCOUNTER_TYPE") & _nonempty("ENCOUNTER_TYPE_CODE") & _nonempty("START")
    )
    encounter_type_code = _normalized_token("ENCOUNTER_TYPE_CODE")
    encounter_start_code = pl.concat_str([pl.lit("ENCOUNTER_START//"), encounter_type_code])
    event_frames["encounter_start"] = _event_frame(
        encounter_type_source,
        time=_iso_datetime("START"),
        code=encounter_start_code,
        priority=EVENT_PRIORITIES["encounter_start"],
        family="encounter_start",
        source_table="encounters",
        timestamp_basis="source_timestamp",
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_ENCOUNTERCLASS"),
        source_system=pl.lit("SYNTHEA_ENCOUNTERCLASS"),
    )
    metadata_frames.append(
        _metadata_frame(
            encounter_type_source,
            code=encounter_start_code,
            description=pl.concat_str([pl.lit("Encounter start: "), pl.col("ENCOUNTER_TYPE")]),
            family="encounter_start",
        )
    )

    specialty_source = encounter_base.filter(
        _bool("INCLUDE_DEPARTMENT_SPECIALTY")
        & _nonempty("DEPARTMENT_SPECIALTY_CODE")
        & _nonempty("START")
    )
    specialty_code = pl.concat_str(
        [pl.lit("DEPARTMENT_SPECIALTY//"), _normalized_token("DEPARTMENT_SPECIALTY_CODE")]
    )
    event_frames["department_specialty"] = _event_frame(
        specialty_source,
        time=_iso_datetime("START"),
        code=specialty_code,
        priority=EVENT_PRIORITIES["department_specialty"],
        family="department_specialty",
        source_table="encounters",
        timestamp_basis="encounter_start",
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_PROVIDER_SPECIALITY"),
        source_system=pl.lit("SYNTHEA_PROVIDER_SPECIALITY"),
    )
    metadata_frames.append(
        _metadata_frame(
            specialty_source,
            code=specialty_code,
            description=pl.concat_str([pl.lit("Department specialty: "), pl.col("DEPARTMENT_SPECIALTY")]),
            family="department_specialty",
        )
    )

    complaint_source = encounter_base.filter(
        _bool("INCLUDE_CHIEF_COMPLAINT") & _nonempty("CHIEF_COMPLAINT_CODE") & _nonempty("START")
    )
    complaint_code = pl.concat_str([pl.lit("CHIEF_COMPLAINT//"), _normalized_token("CHIEF_COMPLAINT_CODE")])
    event_frames["chief_complaint"] = _event_frame(
        complaint_source,
        time=_iso_datetime("START"),
        code=complaint_code,
        priority=EVENT_PRIORITIES["chief_complaint"],
        family="chief_complaint",
        source_table="encounters",
        timestamp_basis="encounter_start",
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_REASON_CODE"),
        source_system=pl.col("SOURCE_REASON_SYSTEM"),
    )
    metadata_frames.append(
        _metadata_frame(
            complaint_source,
            code=complaint_code,
            description=pl.col("CHIEF_COMPLAINT_NAME"),
            family="chief_complaint",
        )
    )

    body_location_source = complaint_source.filter(_nonempty("CHIEF_COMPLAINT_BODY_LOCATION_CODE"))
    body_location_code = pl.concat_str(
        [
            pl.lit("CHIEF_COMPLAINT_BODY_LOCATION//"),
            _normalized_token("CHIEF_COMPLAINT_BODY_LOCATION_CODE"),
        ]
    )
    event_frames["chief_complaint_body_location"] = _event_frame(
        body_location_source,
        time=_iso_datetime("START"),
        code=body_location_code,
        priority=EVENT_PRIORITIES["chief_complaint_body_location"],
        family="chief_complaint_body_location",
        source_table="encounters",
        timestamp_basis="encounter_start",
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("CHIEF_COMPLAINT_BODY_LOCATION_CODE"),
        source_system=pl.lit("SEEK_BODY_LOCATION"),
    )
    metadata_frames.append(
        _metadata_frame(
            body_location_source,
            code=body_location_code,
            description=pl.col("CHIEF_COMPLAINT_BODY_LOCATION"),
            family="chief_complaint_body_location",
        )
    )

    condition_source = conditions.filter(
        _bool("INCLUDE_IN_MODEL")
        & _bool("INCLUDE_IN_DIAGNOSIS_STREAM")
        & _nonempty("NORMALIZED_CODE")
        & _nonempty("START")
    )
    diagnosis_code = pl.concat_str([pl.lit("ICD10CM//"), pl.col("NORMALIZED_CODE").cast(pl.String).str.strip_chars()])
    diagnosis_time = pl.coalesce([pl.col("_encounter_start_time"), _date_midnight("START")])
    diagnosis_basis = (
        pl.when(pl.col("_encounter_start_time").is_not_null())
        .then(pl.lit("encounter_start"))
        .otherwise(pl.lit("source_date_midnight"))
    )
    event_frames["diagnosis"] = _event_frame(
        condition_source,
        time=diagnosis_time,
        code=diagnosis_code,
        priority=EVENT_PRIORITIES["diagnosis"],
        family="diagnosis",
        source_table="conditions",
        timestamp_basis=diagnosis_basis,
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_CODE"),
        source_system=pl.col("SOURCE_SYSTEM"),
    )
    metadata_frames.append(
        _metadata_frame(
            condition_source,
            code=diagnosis_code,
            description=pl.col("NORMALIZED_DESCRIPTION"),
            family="diagnosis",
            ontology="ICD10CM",
            ontology_code=pl.col("NORMALIZED_CODE"),
        )
    )

    procedure_source = procedures.filter(
        _bool("INCLUDE_IN_MODEL")
        & _bool("INCLUDE_IN_PROCEDURE_STREAM")
        & _nonempty("NORMALIZED_CODE")
        & _nonempty("START")
    )
    procedure_code = pl.concat_str([pl.lit("CPT//"), pl.col("NORMALIZED_CODE").cast(pl.String).str.strip_chars()])
    event_frames["procedure"] = _event_frame(
        procedure_source,
        time=_iso_datetime("START"),
        code=procedure_code,
        priority=EVENT_PRIORITIES["procedure"],
        family="procedure",
        source_table="procedures",
        timestamp_basis="source_timestamp",
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_CODE"),
        source_system=pl.col("SOURCE_SYSTEM"),
    )
    metadata_frames.append(
        _metadata_frame(
            procedure_source,
            code=procedure_code,
            description=pl.col("NORMALIZED_DESCRIPTION"),
            family="procedure",
            ontology="CPT4",
            ontology_code=pl.col("NORMALIZED_CODE"),
        )
    )

    medication_source = medications.filter(
        _bool("INCLUDE_IN_MODEL") & _nonempty("NORMALIZED_CODE") & _nonempty("START")
    )
    medication_code = pl.concat_str([pl.lit("ATC//"), pl.col("NORMALIZED_CODE").cast(pl.String).str.strip_chars()])
    event_frames["medication"] = _event_frame(
        medication_source,
        time=_iso_datetime("START"),
        code=medication_code,
        priority=EVENT_PRIORITIES["medication"],
        family="medication",
        source_table="medications",
        timestamp_basis="source_timestamp",
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_CODE"),
        source_system=pl.col("SOURCE_SYSTEM"),
    )
    metadata_frames.append(
        _metadata_frame(
            medication_source,
            code=medication_code,
            description=pl.col("NORMALIZED_DESCRIPTION"),
            family="medication",
            ontology="ATC",
            ontology_code=pl.col("NORMALIZED_CODE"),
        )
    )

    lab_source = observations.filter(
        _bool("INCLUDE_IN_MODEL")
        & _bool("INCLUDE_IN_NUMERIC_LAB_STREAM")
        & _nonempty("NORMALIZED_CODE")
        & _nonempty("DATE")
        & pl.col("NUMERIC_VALUE").is_not_null()
    )
    lab_code = pl.concat_str([pl.lit("LOINC//"), pl.col("NORMALIZED_CODE").cast(pl.String).str.strip_chars()])
    event_frames["numeric_lab"] = _event_frame(
        lab_source,
        time=_iso_datetime("DATE"),
        code=lab_code,
        priority=EVENT_PRIORITIES["numeric_lab"],
        family="numeric_lab",
        source_table="observations",
        timestamp_basis="source_timestamp",
        numeric_value=pl.col("NUMERIC_VALUE"),
        unit=pl.col("UNIT"),
        quantile_group_key=pl.col("QUANTILE_GROUP_KEY"),
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_CODE"),
        source_system=pl.col("SOURCE_SYSTEM"),
    )
    metadata_frames.append(
        _metadata_frame(
            lab_source,
            code=lab_code,
            description=pl.col("NORMALIZED_DESCRIPTION"),
            family="numeric_lab",
            ontology="LOINC",
            ontology_code=pl.col("NORMALIZED_CODE"),
        )
    )

    encounter_end_source = encounter_base.filter(
        _bool("INCLUDE_ENCOUNTER_TYPE")
        & _nonempty("ENCOUNTER_TYPE_CODE")
        & _nonempty("STOP")
    )
    encounter_end_code = pl.concat_str([pl.lit("ENCOUNTER_END//"), encounter_type_code])
    event_frames["encounter_end"] = _event_frame(
        encounter_end_source,
        time=_iso_datetime("STOP"),
        code=encounter_end_code,
        priority=EVENT_PRIORITIES["encounter_end"],
        family="encounter_end",
        source_table="encounters",
        timestamp_basis="source_timestamp",
        encounter_id=pl.col("encounter_id"),
        source_code=pl.col("SOURCE_ENCOUNTERCLASS"),
        source_system=pl.lit("SYNTHEA_ENCOUNTERCLASS"),
    )
    metadata_frames.append(
        _metadata_frame(
            encounter_end_source,
            code=encounter_end_code,
            description=pl.concat_str([pl.lit("Encounter end: "), pl.col("ENCOUNTER_TYPE")]),
            family="encounter_end",
        )
    )

    event_counts: dict[str, int] = {}
    for name, frame in event_frames.items():
        output_path = paths.input_dir / f"{name}.parquet"
        LOGGER.info("Writing %s", output_path)
        event_counts[name] = _write_lazy_parquet(frame, output_path)

    code_metadata = (
        pl.concat(metadata_frames, how="diagonal_relaxed")
        .group_by("code")
        .agg(
            pl.col("description").drop_nulls().first().alias("description"),
            pl.col("parent_codes").drop_nulls().first().alias("parent_codes"),
            pl.col("event_family").drop_nulls().first().alias("event_family"),
        )
        .sort("code")
        .rename({"code": "meds_code"})
    )
    code_metadata_path = paths.input_dir / "code_metadata.parquet"
    LOGGER.info("Writing %s", code_metadata_path)
    code_metadata_rows = _write_lazy_parquet(code_metadata, code_metadata_path)

    manifest = {
        "size": size,
        "meds_etl_version": MEDS_ETL_VERSION,
        "event_contract_version": MEDS_EVENT_CONTRACT_VERSION,
        "subject_count": subject_map.height,
        "encounter_count": encounter_map.height,
        "event_counts": event_counts,
        "total_events": sum(event_counts.values()),
        "code_metadata_rows": code_metadata_rows,
        "code_metadata_input": str(code_metadata_path.relative_to(paths.project_root)),
        "event_priorities": EVENT_PRIORITIES,
        "input_dir": str(paths.input_dir.relative_to(paths.project_root)),
        "support_dir": str(paths.support_dir.relative_to(paths.project_root)),
        "excluded_from_v0": [
            "medication_stop",
            "condition_resolved",
            "procedure_end",
            "immunization",
            "generic_text_observation",
        ],
    }
    (paths.support_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (paths.report_dir / "preparation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    LOGGER.info(
        "Prepared %s: %s subjects, %s events, %s codes",
        size,
        f"{subject_map.height:,}",
        f"{manifest['total_events']:,}",
        f"{code_metadata_rows:,}",
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare aligned SEEK data for MEDS-Extract.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Prepare one or more dataset sizes")
    run_parser.add_argument("--sizes", nargs="+", choices=("small", "full"), default=["small"])
    run_parser.add_argument("--force", action="store_true", help="Replace existing staging outputs")
    run_parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="SEEK project root (defaults to the repository containing this module)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.command == "run":
        for size in args.sizes:
            _prepare_size(size, force=args.force, project_root=args.project_root)


if __name__ == "__main__":
    main()
