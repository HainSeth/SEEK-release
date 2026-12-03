#!/usr/bin/env python3
"""Build SEEK event-token sequences from validated SEEK MEDS datasets.

The tokenizer is deliberately split into a train-only fitting pass and a frozen
application pass:

1. select retained LOINC and CPT codes from train frequencies;
2. fit LOINC/unit quantile breaks using train only;
3. tokenize train subjects to fit the vocabulary;
4. freeze the vocabulary;
5. encode train, tuning, and held_out subjects with the same artifacts;
6. validate the tokenized dataset;
7. generate deterministic qualitative QA and a Curiosity-style vocabulary table;
8. publish the tokenized dataset and QA reports;
9. write machine-readable and human-readable run timing reports.

Birth remains in MEDS as derivation metadata but is not serialized. Death is
serialized as a dated clinical event when present; later documentation remains in
chronological order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import polars as pl
import yaml

from seek.tokenization.core import (
    DEATH_TOKEN,
    PAD_TOKEN,
    PATIENT_SEPARATOR_TOKEN,
    QUANTILE_TOKENS,
    TIMELINE_END_TOKEN,
    TIMELINE_START_TOKEN,
    UNKNOWN_TOKEN,
    adaptive_quantile_definition,
    age_start_fallback_token,
    age_start_token,
    predefined_age_start_tokens,
    predefined_tokens,
)

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_SPLITS = ("train", "tuning", "held_out")
AGE_START_UNSEEN_POLICIES = ("fallback", "error", "keep")
PROGRESS_MODES = ("stage", "quiet")
TOKENIZER_VERSION = "0.6.0"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_duration(seconds: float) -> str:
    """Format elapsed wall time compactly for logs and reports."""

    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    whole_seconds = int(round(seconds))
    minutes, second = divmod(whole_seconds, 60)
    if minutes < 60:
        return f"{minutes}m {second:02d}s"
    hours, minute = divmod(minutes, 60)
    return f"{hours}h {minute:02d}m {second:02d}s"


def _format_bytes(value: int) -> str:
    size = float(max(0, int(value)))
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    raise AssertionError("unreachable")


def _estimate_remaining_seconds(
    *,
    elapsed_seconds: float,
    completed_weight: int,
    total_weight: int,
) -> float | None:
    """Estimate remaining time from completed input weight.

    File bytes are used as a transparent, inexpensive proxy for shard work. The
    estimate is intentionally reported as approximate because event density and
    sequence complexity can differ between shards.
    """

    if elapsed_seconds < 0 or completed_weight <= 0 or total_weight <= completed_weight:
        return None
    fraction = completed_weight / total_weight
    if not 0 < fraction < 1:
        return None
    return elapsed_seconds * (1.0 - fraction) / fraction


@dataclass
class _ProgressReporter:
    """Stage-oriented progress and wall-time accounting for one dataset size."""

    size: str
    mode: str = "stage"
    started_at_utc: str = field(default_factory=_utc_now_iso)
    started_monotonic: float = field(default_factory=time.perf_counter)
    stage_durations_seconds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in PROGRESS_MODES:
            raise ValueError(f"progress mode must be one of {PROGRESS_MODES}: {self.mode}")

    def info(self, message: str, *args: object) -> None:
        if self.mode == "stage":
            LOGGER.info("[%s] " + message, self.size, *args)

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started_monotonic

    def add_stage(self, name: str, duration_seconds: float) -> None:
        self.stage_durations_seconds[name] = round(
            self.stage_durations_seconds.get(name, 0.0) + float(duration_seconds),
            6,
        )

    def complete_stage(self, name: str, started: float, label: str) -> float:
        duration = time.perf_counter() - started
        self.add_stage(name, duration)
        self.info("%s complete in %s", label, _format_duration(duration))
        return duration

    def log_pass_progress(
        self,
        *,
        label: str,
        completed_shards: int,
        total_shards: int,
        completed_bytes: int,
        total_bytes: int,
        pass_started: float,
    ) -> None:
        elapsed = time.perf_counter() - pass_started
        percent = 100.0 if total_bytes <= 0 else 100.0 * completed_bytes / total_bytes
        remaining = _estimate_remaining_seconds(
            elapsed_seconds=elapsed,
            completed_weight=completed_bytes,
            total_weight=total_bytes,
        )
        eta_text = (
            f"; estimated remaining {_format_duration(remaining)}"
            if remaining is not None
            else ""
        )
        self.info(
            "%s progress: %s/%s shards, %.1f%% by input bytes; elapsed %s%s",
            label,
            completed_shards,
            total_shards,
            percent,
            _format_duration(elapsed),
            eta_text,
        )

    def run_summary(self) -> dict[str, Any]:
        completed_at_utc = _utc_now_iso()
        total_duration = self.elapsed_seconds()
        accounted = sum(self.stage_durations_seconds.values())
        return {
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": completed_at_utc,
            "total_duration_seconds": round(total_duration, 6),
            "accounted_stage_duration_seconds": round(accounted, 6),
            "unaccounted_overhead_seconds": round(max(0.0, total_duration - accounted), 6),
            "progress_mode": self.mode,
            "stage_durations_seconds": dict(self.stage_durations_seconds),
        }


def _load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing tokenizer configuration: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Tokenizer configuration must be a mapping: {path}")

    expected_special = {
        "pad": PAD_TOKEN,
        "unknown": UNKNOWN_TOKEN,
        "patient_separator": PATIENT_SEPARATOR_TOKEN,
        "timeline_start": TIMELINE_START_TOKEN,
        "timeline_end": TIMELINE_END_TOKEN,
        "death": DEATH_TOKEN,
    }
    if config.get("special_tokens") != expected_special:
        raise ValueError(
            "config.special_tokens must match SEEK's fixed reserved-token contract: "
            f"{expected_special}"
        )

    intervals = config.get("time_intervals", [])
    if len(intervals) != 13:
        raise ValueError("Curiosity configuration must define exactly 13 time intervals")
    for left, right in zip(intervals, intervals[1:]):
        if int(left["upper_seconds"]) != int(right["lower_seconds"]):
            raise ValueError("Time intervals must be contiguous and ordered")
    if int(intervals[0]["lower_seconds"]) != 60:
        raise ValueError("Curiosity time intervals must begin at one minute")
    if int(intervals[-1]["upper_seconds"]) != 180 * 24 * 60 * 60:
        raise ValueError("Curiosity time intervals must end at 180 days")
    if config.get("trajectory", {}).get("post_death_policy") != "retain":
        raise ValueError(
            "config.trajectory.post_death_policy must be 'retain' so dated events "
            "after death remain in the trajectory"
        )

    age_start = config.get("age_start", {})
    for key in ("age_edges", "start_year_edges"):
        values = [int(value) for value in age_start.get(key, [])]
        if not values or any(left >= right for left, right in zip(values, values[1:])):
            raise ValueError(f"config.age_start.{key} must be strictly increasing")
    if not str(age_start.get("token_prefix", "")).strip():
        raise ValueError("config.age_start.token_prefix must be nonempty")
    fallback_suffix = str(age_start.get("fallback_token_suffix", "")).strip()
    if not fallback_suffix:
        raise ValueError("config.age_start.fallback_token_suffix must be nonempty")
    age_start_fallback_token(
        token_prefix=str(age_start["token_prefix"]),
        fallback_suffix=fallback_suffix,
    )

    labs = config.get("numeric_labs", {})
    maximum_quantiles = int(labs.get("maximum_quantiles", 0))
    if not 1 <= maximum_quantiles <= 10:
        raise ValueError("numeric_labs.maximum_quantiles must be between 1 and 10")
    if labs.get("adaptive_quantiles") is not True:
        raise ValueError("numeric_labs.adaptive_quantiles must be true")

    qa = config.get("qualitative_qa", {})
    for key in ("maximum_tokens_per_sample", "source_events_per_sample"):
        if int(qa.get(key, 0)) <= 0:
            raise ValueError(f"qualitative_qa.{key} must be positive")
    return config


def _input_root(project_root: Path, size: str, config: dict[str, Any]) -> Path:
    return project_root / config["input_root"] / size


def _output_root(project_root: Path, size: str, config: dict[str, Any]) -> Path:
    return project_root / config["output_root"] / size


def _report_root(project_root: Path, size: str, config: dict[str, Any]) -> Path:
    return project_root / config["report_root"] / size


def _split_shards(meds_root: Path, split: str) -> list[Path]:
    shards = sorted((meds_root / "data" / split).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No MEDS shards found for split {split}: {meds_root}")
    return shards


def _scan(paths: Iterable[Path]) -> pl.LazyFrame:
    path_list = [str(path) for path in paths]
    if not path_list:
        raise ValueError("At least one Parquet path is required")
    return pl.scan_parquet(path_list)


def _death_times(df: pl.LazyFrame) -> pl.LazyFrame:
    """Return one recorded death timestamp per subject."""
    return (
        df.filter(pl.col("code") == "MEDS_DEATH")
        .group_by("subject_id")
        .agg(
            pl.col("time").min().alias("_death_time"),
            pl.len().alias("_death_event_count"),
        )
    )



def _quantile_key_expr() -> pl.Expr:
    fallback = pl.concat_str(
        [
            pl.col("code"),
            pl.lit("||"),
            pl.col("unit").fill_null("NO_UNIT"),
        ]
    )
    return (
        pl.when(
            pl.col("quantile_group_key").is_not_null()
            & (pl.col("quantile_group_key").str.len_chars() > 0)
        )
        .then(pl.col("quantile_group_key"))
        .otherwise(fallback)
        .alias("quantile_group_key")
    )


def _fit_retained_codes(
    train_scan: pl.LazyFrame,
    *,
    prefix: str,
    maximum: int,
) -> pl.DataFrame:
    if maximum <= 0:
        raise ValueError("Retained-code maximum must be positive")
    return (
        train_scan.filter(pl.col("code").str.starts_with(prefix))
        .group_by("code")
        .agg(pl.len().alias("train_count"))
        .sort(["train_count", "code"], descending=[True, False])
        .head(maximum)
        .collect()
        .with_row_index("rank", offset=1)
        .with_columns(pl.col("rank").cast(pl.UInt32))
        .select("code", "train_count", "rank")
    )


def _fit_lab_quantiles(
    train_scan: pl.LazyFrame,
    *,
    retained_loinc: set[str],
    maximum_quantiles: int,
) -> pl.DataFrame:
    """Fit train-only adaptive quantile metadata by LOINC/unit group."""

    if not 1 <= maximum_quantiles <= 10:
        raise ValueError("maximum_quantiles must be between 1 and 10")
    if not retained_loinc:
        raise ValueError("No retained LOINC codes were found in train")

    raw_quantile_exprs = [
        pl.col("numeric_value")
        .quantile(index / maximum_quantiles, interpolation="lower")
        .alias(f"raw_q{index * 10}")
        for index in range(1, maximum_quantiles)
    ]
    fitted = (
        train_scan.filter(
            pl.col("code").is_in(sorted(retained_loinc))
            & pl.col("numeric_value").is_not_null()
            & pl.col("numeric_value").is_finite()
        )
        .with_columns(_quantile_key_expr())
        .group_by("quantile_group_key")
        .agg(
            pl.col("code").first().alias("code"),
            pl.col("unit").drop_nulls().first().alias("unit"),
            pl.len().alias("train_count"),
            pl.col("numeric_value").n_unique().alias("train_unique_values"),
            pl.col("numeric_value").max().alias("maximum_value"),
            *raw_quantile_exprs,
        )
        .sort("quantile_group_key")
        .collect()
    )

    return _finish_lab_quantiles(fitted, maximum_quantiles)


def _finish_lab_quantiles(fitted: pl.DataFrame, maximum_quantiles: int) -> pl.DataFrame:
    output_rows: list[dict[str, Any]] = []
    raw_columns = [f"raw_q{index * 10}" for index in range(1, maximum_quantiles)]
    for row in fitted.iter_rows(named=True):
        breaks, bin_tokens = adaptive_quantile_definition(
            [row.get(column) for column in raw_columns],
            maximum_value=float(row["maximum_value"]),
            maximum_bins=maximum_quantiles,
        )
        output: dict[str, Any] = dict(row)
        output["effective_bins"] = len(bin_tokens)
        for index in range(1, maximum_quantiles):
            output[f"break_{index}"] = (
                float(breaks[index - 1]) if index <= len(breaks) else None
            )
        for index in range(1, maximum_quantiles + 1):
            output[f"bin_token_{index}"] = (
                bin_tokens[index - 1] if index <= len(bin_tokens) else None
            )
        output_rows.append(output)

    return pl.DataFrame(output_rows).sort("quantile_group_key")

def _empty_string_list() -> pl.Expr:
    return pl.lit([], dtype=pl.List(pl.String))


def _factorized_code_expr(
    *,
    source_prefix: str,
    token_prefix: str,
) -> pl.Expr:
    compact = (
        pl.col("code")
        .str.strip_prefix(source_prefix)
        .str.replace_all(r"[^A-Za-z0-9]", "")
        .str.to_uppercase()
    )
    part_1 = compact.str.slice(0, 3)
    part_2 = compact.str.slice(3, 2)
    part_3 = compact.str.slice(5, 2)
    return (
        pl.concat_list(
            [
                pl.when(part_1.str.len_chars() > 0)
                .then(pl.lit(f"{token_prefix}//1-3//") + part_1)
                .otherwise(None),
                pl.when(part_2.str.len_chars() > 0)
                .then(pl.lit(f"{token_prefix}//4-5//") + part_2)
                .otherwise(None),
                pl.when(part_3.str.len_chars() > 0)
                .then(pl.lit(f"{token_prefix}//6-7//") + part_3)
                .otherwise(None),
            ]
        )
        .list.drop_nulls()
    )


def _lab_event_tokens_expr(*, maximum_quantiles: int) -> pl.Expr:
    comparisons = [
        (
            pl.col(f"break_{index}").is_not_null()
            & (pl.col("numeric_value") > pl.col(f"break_{index}"))
        )
        .fill_null(False)
        .cast(pl.UInt8)
        for index in range(1, maximum_quantiles)
    ]
    bin_index = pl.sum_horizontal(*comparisons) + 1

    quantile: pl.Expr = pl.lit(UNKNOWN_TOKEN)
    for index in reversed(range(1, maximum_quantiles + 1)):
        quantile = (
            pl.when(bin_index == index)
            .then(pl.col(f"bin_token_{index}"))
            .otherwise(quantile)
        )
    quantile = (
        pl.when(pl.col("bin_token_1").is_not_null())
        .then(quantile)
        .otherwise(pl.lit(UNKNOWN_TOKEN))
    )
    return pl.concat_list([pl.col("code"), quantile])

def _event_tokens_expr(config: dict[str, Any]) -> pl.Expr:
    direct = pl.concat_list(pl.col("code"))
    return (
        pl.when(pl.col("code") == "MEDS_DEATH")
        .then(pl.lit([DEATH_TOKEN], dtype=pl.List(pl.String)))
        .when(pl.col("code").str.starts_with("ICD10CM//"))
        .then(
            _factorized_code_expr(
                source_prefix="ICD10CM//",
                token_prefix="ICD10CM",
            )
        )
        .when(pl.col("code").str.starts_with("ATC//"))
        .then(
            _factorized_code_expr(
                source_prefix="ATC//",
                token_prefix="ATC",
            )
        )
        .when(pl.col("code").str.starts_with("LOINC//"))
        .then(
            _lab_event_tokens_expr(
                maximum_quantiles=int(config["numeric_labs"]["maximum_quantiles"])
            )
        )
        .otherwise(direct)
        .alias("_event_tokens")
    )


def _time_gap_tokens_expr(config: dict[str, Any]) -> pl.Expr:
    intervals = config["time_intervals"]
    if len(intervals) != 13:
        raise ValueError("Curiosity configuration must define exactly 13 time intervals")

    seconds = pl.col("_time_gap").dt.total_seconds()
    largest = intervals[-1]
    largest_width = int(largest["upper_seconds"])
    repeat_count = (
        (seconds.cast(pl.Float64) / float(largest_width) + 0.5)
        .floor()
        .clip(lower_bound=1)
        .cast(pl.UInt32)
    )

    expression = (
        pl.when(seconds >= largest_width)
        .then(pl.lit(largest["token"]).repeat_by(repeat_count))
        .otherwise(_empty_string_list())
    )
    for interval in reversed(intervals):
        condition = (seconds >= int(interval["lower_seconds"])) & (
            seconds < int(interval["upper_seconds"])
        )
        expression = (
            pl.when(condition)
            .then(pl.lit([interval["token"]], dtype=pl.List(pl.String)))
            .otherwise(expression)
        )

    minimum = int(intervals[0]["lower_seconds"])
    return (
        pl.when(seconds.is_null() | (seconds < minimum))
        .then(_empty_string_list())
        .otherwise(expression)
        .alias("_time_tokens")
    )


def _subject_context(df: pl.LazyFrame, config: dict[str, Any]) -> pl.DataFrame:
    age_start_config = config["age_start"]

    context = (
        df.group_by("subject_id")
        .agg(
            pl.col("code")
            .filter(pl.col("code").str.starts_with("SEX//"))
            .first()
            .alias("_sex"),
            pl.col("code")
            .filter(pl.col("code").str.starts_with("RACE//"))
            .first()
            .alias("_race"),
            pl.col("time")
            .filter(pl.col("code") == "MEDS_BIRTH")
            .first()
            .alias("_birth_time"),
            pl.col("time")
            .filter(pl.col("code").str.starts_with("ENCOUNTER_START//"))
            .min()
            .alias("_first_encounter_time"),
        )
        .collect()
    )

    invalid = context.filter(
        pl.any_horizontal(
            pl.col("_sex").is_null(),
            pl.col("_race").is_null(),
            pl.col("_birth_time").is_null(),
            pl.col("_first_encounter_time").is_null(),
        )
    )
    if invalid.height:
        raise ValueError(
            "Subjects are missing sex, race, birth, or first encounter metadata: "
            f"{invalid.head(10).to_dicts()}"
        )

    age_edges = tuple(int(value) for value in age_start_config["age_edges"])
    start_year_edges = tuple(
        int(value) for value in age_start_config["start_year_edges"]
    )
    token_prefix = str(age_start_config["token_prefix"])
    joint_tokens: list[str] = []
    chronology_errors: list[int] = []
    for row in context.iter_rows(named=True):
        try:
            joint_tokens.append(
                age_start_token(
                    row["_birth_time"],
                    row["_first_encounter_time"],
                    age_edges=age_edges,
                    start_year_edges=start_year_edges,
                    token_prefix=token_prefix,
                )
            )
        except ValueError:
            chronology_errors.append(int(row["subject_id"]))
            joint_tokens.append(UNKNOWN_TOKEN)
    if chronology_errors:
        raise ValueError(
            "Encounter chronology precedes birth for subjects: "
            f"{chronology_errors[:10]}"
        )

    context = context.with_columns(
        pl.Series("_age_start_token", joint_tokens, dtype=pl.String)
    )
    return (
        context.with_columns(
            pl.concat_list(
                [
                    pl.col("_sex"),
                    pl.col("_race"),
                    pl.col("_age_start_token"),
                    pl.lit(TIMELINE_START_TOKEN),
                ]
            ).alias("_static_tokens")
        )
        .select(
            "subject_id",
            "_static_tokens",
            "_birth_time",
            "_first_encounter_time",
        )
    )

def _tokenize_shard_to_strings(
    input_path: Path,
    output_path: Path,
    *,
    split: str,
    config: dict[str, Any],
    quantiles: pl.DataFrame,
    retained_loinc: set[str],
    retained_cpt: set[str],
    progress: _ProgressReporter | None = None,
) -> dict[str, Any]:
    ordering = list(config["ordering"])
    shard_label = f"{split}/{input_path.name}"
    total_started = time.perf_counter()
    input_bytes = input_path.stat().st_size
    df = pl.scan_parquet(input_path)
    columns = set(df.collect_schema().names())
    required = {
        "subject_id",
        "time",
        "code",
        "numeric_value",
        "unit",
        "quantile_group_key",
        "event_priority",
        "source_table",
        "source_row_id",
    }
    missing = required - columns
    if missing:
        raise ValueError(f"{input_path} is missing tokenizer columns: {sorted(missing)}")

    if progress is not None:
        progress.info(
            "%s: auditing source rows and post-death events (%s)",
            shard_label,
            _format_bytes(input_bytes),
        )
    audit_started = time.perf_counter()
    # Death metadata is small relative to the event shard. Materialize it once so
    # duplicate-death validation and the post-death audit do not independently
    # recompute the same source aggregation.
    death_times = _death_times(df).collect()
    duplicate_deaths = (
        death_times.filter(pl.col("_death_event_count") > 1)
        .select("subject_id", "_death_event_count")
        .head(10)
    )
    if duplicate_deaths.height:
        raise ValueError(
            f"Subjects contain multiple MEDS_DEATH events in {input_path}: "
            f"{duplicate_deaths.to_dicts()}"
        )

    source_with_death = df.join(
        death_times.lazy().select("subject_id", "_death_time"),
        on="subject_id",
        how="left",
    )
    post_death_condition = (
        pl.col("_death_time").is_not_null()
        & pl.col("time").is_not_null()
        & (pl.col("time") > pl.col("_death_time"))
    )
    audit = (
        source_with_death.select(
            pl.len().alias("input_rows"),
            post_death_condition.cast(pl.UInt64).sum().alias("events"),
            pl.col("subject_id")
            .filter(post_death_condition)
            .n_unique()
            .alias("subjects"),
        )
        .collect()
        .row(0, named=True)
    )
    audit_seconds = time.perf_counter() - audit_started
    if progress is not None:
        progress.info(
            "%s: source audit complete in %s (%s rows; %s post-death events across %s subjects)",
            shard_label,
            _format_duration(audit_seconds),
            f"{int(audit['input_rows']):,}",
            f"{int(audit['events']):,}",
            f"{int(audit['subjects']):,}",
        )
    elif int(audit["events"]):
        LOGGER.info(
            "Retaining %s post-death events across %s subjects in %s",
            f"{int(audit['events']):,}",
            f"{int(audit['subjects']):,}",
            input_path,
        )

    trajectory = df
    if progress is not None:
        progress.info("%s: deriving subject context", shard_label)
    context_started = time.perf_counter()
    context = _subject_context(trajectory, config)
    context_seconds = time.perf_counter() - context_started
    if progress is not None:
        progress.info(
            "%s: subject context complete in %s (%s subjects)",
            shard_label,
            _format_duration(context_seconds),
            f"{context.height:,}",
        )

    dynamic = (
        trajectory.filter(
            pl.col("time").is_not_null()
            & (pl.col("code") != "MEDS_BIRTH")
            & ~pl.col("code").str.starts_with("SEX//")
            & ~pl.col("code").str.starts_with("RACE//")
        )
        .filter(
            (~pl.col("code").str.starts_with("LOINC//"))
            | pl.col("code").is_in(sorted(retained_loinc))
        )
        .filter(
            (~pl.col("code").str.starts_with("CPT//"))
            | pl.col("code").is_in(sorted(retained_cpt))
        )
        .with_columns(_quantile_key_expr())
        .join(quantiles.lazy(), on="quantile_group_key", how="left")
        .sort(ordering)
        .with_columns(
            (pl.col("time") - pl.col("time").shift(1).over("subject_id")).alias(
                "_time_gap"
            )
        )
        .with_columns(
            _time_gap_tokens_expr(config),
            _event_tokens_expr(config),
        )
        .with_columns(
            pl.concat_list([pl.col("_time_tokens"), pl.col("_event_tokens")]).alias(
                "_tokens"
            )
        )
        .select("subject_id", "time", "_tokens")
        .explode("_tokens", empty_as_null=True)
        .filter(pl.col("_tokens").is_not_null())
    )

    if progress is not None:
        progress.info("%s: tokenizing events and assembling subject sequences", shard_label)
    tokenization_started = time.perf_counter()
    sequences = (
        dynamic.group_by("subject_id", maintain_order=True)
        .agg(
            pl.col("_tokens").alias("tokens"),
            pl.col("time").min().alias("timeline_start_time"),
            pl.col("time").max().alias("timeline_end_time"),
        )
        .join(context.lazy(), on="subject_id", how="left", validate="1:1")
        .with_columns(
            pl.concat_list(
                [
                    pl.col("_static_tokens"),
                    pl.col("tokens"),
                    pl.lit([TIMELINE_END_TOKEN], dtype=pl.List(pl.String)),
                ]
            ).alias("tokens")
        )
        .with_columns(
            pl.lit(split).alias("split"),
            pl.col("tokens").list.len().cast(pl.UInt32).alias("sequence_length"),
        )
        .select(
            "subject_id",
            "split",
            "timeline_start_time",
            "timeline_end_time",
            "sequence_length",
            "tokens",
        )
        .sort("subject_id")
        .collect()
    )
    tokenization_seconds = time.perf_counter() - tokenization_started
    if progress is not None:
        progress.info(
            "%s: event tokenization complete in %s (%s tokens)",
            shard_label,
            _format_duration(tokenization_seconds),
            f"{int(sequences['sequence_length'].cast(pl.UInt64).sum()):,}",
        )

    if sequences.height != context.height:
        raise ValueError(
            f"Subject accounting failed for {input_path}: "
            f"context={context.height:,}, sequences={sequences.height:,}"
        )

    if progress is not None:
        progress.info("%s: writing string sequences", shard_label)
    write_started = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sequences.write_parquet(
        output_path,
        compression=config["output"].get("compression", "zstd"),
        statistics=True,
    )
    write_seconds = time.perf_counter() - write_started
    total_seconds = time.perf_counter() - total_started
    output_bytes = output_path.stat().st_size
    token_count = int(sequences["sequence_length"].cast(pl.UInt64).sum())
    if progress is not None:
        progress.info(
            "%s: write complete in %s (%s); shard complete in %s",
            shard_label,
            _format_duration(write_seconds),
            _format_bytes(output_bytes),
            _format_duration(total_seconds),
        )
    return {
        "input_rows": int(audit["input_rows"]),
        "input_bytes": input_bytes,
        "subjects": sequences.height,
        "tokens": token_count,
        "output_bytes": output_bytes,
        "post_death_events_retained": int(audit["events"]),
        "post_death_subjects_affected": int(audit["subjects"]),
        "timings_seconds": {
            "source_audit": round(audit_seconds, 6),
            "subject_context": round(context_seconds, 6),
            "event_tokenization_and_sequence_assembly": round(tokenization_seconds, 6),
            "write": round(write_seconds, 6),
            "total": round(total_seconds, 6),
        },
    }



def _age_start_counts(
    paths: list[Path],
    *,
    token_prefix: str,
) -> dict[str, int]:
    """Count the one joint age/start token carried by each subject."""

    counts = (
        _scan(paths)
        .select(
            pl.col("tokens")
            .list.get(2, null_on_oob=True)
            .alias("age_start_token")
        )
        .group_by("age_start_token")
        .agg(pl.len().alias("subjects"))
        .collect()
    )
    invalid = counts.filter(
        pl.col("age_start_token").is_null()
        | ~pl.col("age_start_token").str.starts_with(f"{token_prefix}//")
    )
    if invalid.height:
        raise ValueError(
            "Every sequence must carry a joint age/start token at position 2: "
            f"{invalid.head(10).to_dicts()}"
        )
    return {
        str(token): int(subjects)
        for token, subjects in counts.iter_rows()
    }


def _rewrite_age_start_tokens(
    path: Path,
    *,
    unseen_tokens: set[str],
    fallback_token: str,
    compression: str,
) -> int:
    """Replace nontraining-only joint tokens in one string-sequence shard."""

    if not unseen_tokens:
        return 0
    unseen = sorted(unseen_tokens)
    scan = pl.scan_parquet(path)
    mapped_subjects = int(
        scan.filter(
            pl.col("tokens")
            .list.get(2, null_on_oob=True)
            .is_in(unseen)
        )
        .select(pl.len().alias("subjects"))
        .collect()["subjects"][0]
    )
    if not mapped_subjects:
        return 0

    rewritten = (
        scan.with_columns(
            pl.col("tokens")
            .list.eval(
                pl.when(pl.element().is_in(unseen))
                .then(pl.lit(fallback_token))
                .otherwise(pl.element())
            )
            .alias("tokens")
        )
        .collect()
    )
    temporary = path.with_name(f".{path.name}.age_start.tmp")
    rewritten.write_parquet(
        temporary,
        compression=compression,
        statistics=True,
    )
    os.replace(temporary, path)
    return mapped_subjects


def _apply_age_start_coverage_policy(
    string_paths: dict[str, list[Path]],
    *,
    config: dict[str, Any],
    policy: str,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Audit train coverage and handle combinations seen only outside train.

    ``fallback`` rewrites nontraining-only combinations to one dedicated token,
    ``error`` fails the build, and ``keep`` preserves their predefined but
    untrained token IDs.
    """

    if policy not in AGE_START_UNSEEN_POLICIES:
        raise ValueError(
            f"age/start unseen policy must be one of {AGE_START_UNSEEN_POLICIES}, "
            f"found {policy!r}"
        )
    age_start = config["age_start"]
    token_prefix = str(age_start["token_prefix"])
    fallback_token = age_start_fallback_token(
        token_prefix=token_prefix,
        fallback_suffix=str(age_start["fallback_token_suffix"]),
    )
    combinations = predefined_age_start_tokens(
        age_edges=tuple(int(value) for value in age_start["age_edges"]),
        start_year_edges=tuple(
            int(value) for value in age_start["start_year_edges"]
        ),
        token_prefix=token_prefix,
    )
    combination_set = set(combinations)
    counts = {
        split: _age_start_counts(paths, token_prefix=token_prefix)
        for split, paths in string_paths.items()
    }
    observed_tokens = set().union(*(set(values) for values in counts.values()))
    unexpected = observed_tokens - combination_set - {fallback_token}
    if unexpected:
        raise ValueError(
            "Observed age/start tokens outside the configured Cartesian vocabulary: "
            f"{sorted(unexpected)[:20]}"
        )

    train_observed = {
        token for token, count in counts["train"].items() if int(count) > 0
    }
    nontrain_observed = {
        token
        for split in ("tuning", "held_out")
        for token, count in counts[split].items()
        if int(count) > 0
    }
    nontrain_only = sorted(nontrain_observed - train_observed - {fallback_token})
    LOGGER.info(
        "Age/start coverage: %s/%s combinations observed in train; %s "
        "combination(s) observed only outside train; policy=%s",
        f"{len(train_observed & combination_set):,}",
        f"{len(combinations):,}",
        f"{len(nontrain_only):,}",
        policy,
    )

    if policy == "error" and nontrain_only:
        details = [
            {
                "token": token,
                "tuning_subjects": int(counts["tuning"].get(token, 0)),
                "held_out_subjects": int(counts["held_out"].get(token, 0)),
            }
            for token in nontrain_only[:20]
        ]
        raise ValueError(
            "Age/start combinations occur outside train but have no train support. "
            "Use --age-start-unseen-policy fallback to map them or keep to retain "
            f"their predefined IDs: {details}"
        )

    mapped_by_split = {split: 0 for split in EXPECTED_SPLITS}
    if policy == "fallback" and nontrain_only:
        unseen_set = set(nontrain_only)
        compression = str(config["output"].get("compression", "zstd"))
        for split in ("tuning", "held_out"):
            for path in string_paths[split]:
                mapped_by_split[split] += _rewrite_age_start_tokens(
                    path,
                    unseen_tokens=unseen_set,
                    fallback_token=fallback_token,
                    compression=compression,
                )
        LOGGER.info(
            "Mapped %s tuning/held-out subjects across %s age/start combinations "
            "unseen in train to %s",
            f"{sum(mapped_by_split.values()):,}",
            f"{len(nontrain_only):,}",
            fallback_token,
        )

    rows: list[dict[str, Any]] = []
    for token in [*combinations, fallback_token]:
        train_count = int(counts["train"].get(token, 0))
        tuning_count = int(counts["tuning"].get(token, 0))
        held_out_count = int(counts["held_out"].get(token, 0))
        if token == fallback_token:
            status = "dedicated_fallback"
        elif train_count:
            status = "observed_in_train"
        elif tuning_count or held_out_count:
            status = "nontrain_only"
        else:
            status = "unused"
        rows.append(
            {
                "token": token,
                "train_subjects": train_count,
                "tuning_subjects_before_policy": tuning_count,
                "held_out_subjects_before_policy": held_out_count,
                "status_before_policy": status,
                "mapped_to": (
                    fallback_token
                    if policy == "fallback" and status == "nontrain_only"
                    else None
                ),
            }
        )
    coverage = (
        pl.DataFrame(rows)
        .with_columns(pl.col("mapped_to").cast(pl.String))
        .sort("token")
    )
    summary = {
        "policy": policy,
        "fallback_token": fallback_token,
        "predefined_combinations": len(combinations),
        "train_observed_combinations": len(train_observed & combination_set),
        "nontrain_only_combinations": len(nontrain_only),
        "nontrain_only_tokens": nontrain_only,
        "fallback_subjects_by_split": mapped_by_split,
        "fallback_subjects_total": sum(mapped_by_split.values()),
    }
    return coverage, summary

def _token_category(token: str) -> str:
    if token in {
        PAD_TOKEN,
        UNKNOWN_TOKEN,
        PATIENT_SEPARATOR_TOKEN,
        TIMELINE_START_TOKEN,
        TIMELINE_END_TOKEN,
        DEATH_TOKEN,
    }:
        return "special"
    if token.startswith("TIME//"):
        return "time"
    if token in QUANTILE_TOKENS:
        return "quantile"
    if token.startswith("AGEBIN_STARTYEARBIN//"):
        return "age_start"
    if token.startswith("ICD10CM//"):
        return "diagnosis"
    if token.startswith("ATC//"):
        return "medication"
    if token.startswith("LOINC//"):
        return "numeric_lab"
    if token.startswith("CPT//"):
        return "procedure"
    if token.startswith("ENCOUNTER_START//"):
        return "encounter_start"
    if token.startswith("ENCOUNTER_END//"):
        return "encounter_end"
    if token.startswith("DEPARTMENT_SPECIALTY//"):
        return "department_specialty"
    if token.startswith("CHIEF_COMPLAINT_BODY_LOCATION//"):
        return "chief_complaint_body_location"
    if token.startswith("CHIEF_COMPLAINT//"):
        return "chief_complaint"
    if token.startswith("SEX//"):
        return "sex"
    if token.startswith("RACE//"):
        return "race"
    return "other"


def _build_vocabulary(
    train_string_paths: list[Path],
    *,
    config: dict[str, Any],
) -> pl.DataFrame:
    counts_df = (
        _scan(train_string_paths)
        .select(pl.col("tokens").explode(empty_as_null=True).alias("token"))
        .group_by("token")
        .agg(pl.len().alias("train_count"))
        .collect()
    )
    counts = Counter(dict(zip(counts_df["token"], counts_df["train_count"])))

    return _vocabulary_from_counts(counts, config=config)


def _vocabulary_from_counts(counts: Counter, *, config: dict[str, Any]) -> pl.DataFrame:
    age_start = config["age_start"]
    deterministic = predefined_tokens(
        age_edges=tuple(int(value) for value in age_start["age_edges"]),
        start_year_edges=tuple(
            int(value) for value in age_start["start_year_edges"]
        ),
        age_start_token_prefix=str(age_start["token_prefix"]),
        age_start_fallback_suffix=str(age_start["fallback_token_suffix"]),
    )
    deterministic_without_separator = [
        token for token in deterministic if token != PATIENT_SEPARATOR_TOKEN
    ]
    if PATIENT_SEPARATOR_TOKEN in counts:
        raise ValueError(
            "[PATIENT_SEPARATOR] must not be serialized inside patient sequences"
        )

    ordered: list[str] = []
    seen: set[str] = set()
    for token in deterministic_without_separator:
        if token not in seen:
            ordered.append(token)
            seen.add(token)

    learned = sorted(
        (token for token in counts if token not in seen),
        key=lambda token: (-counts[token], token),
    )
    ordered.extend(learned)

    # Append the nonserialized separator after all existing deterministic and
    # learned tokens. With unchanged source data, every pre-existing token ID
    # therefore remains stable and only the new final ID is added.
    ordered.append(PATIENT_SEPARATOR_TOKEN)
    seen.add(PATIENT_SEPARATOR_TOKEN)

    return pl.DataFrame(
        {
            "token_id": pl.Series(range(len(ordered)), dtype=pl.UInt32),
            "token": ordered,
            "category": [_token_category(token) for token in ordered],
            "train_count": [int(counts.get(token, 0)) for token in ordered],
            "is_predefined": [token in seen for token in ordered],
        }
    )


def _encode_string_sequences(
    string_path: Path,
    output_path: Path,
    *,
    vocabulary: pl.DataFrame,
    config: dict[str, Any],
    split: str | None = None,
    progress: _ProgressReporter | None = None,
) -> dict[str, Any]:
    shard_label = f"{split}/{string_path.name}" if split else string_path.name
    total_started = time.perf_counter()
    input_bytes = string_path.stat().st_size
    mapping = dict(zip(vocabulary["token"], vocabulary["token_id"]))
    unknown_id = int(mapping[UNKNOWN_TOKEN])
    if progress is not None:
        progress.info(
            "%s: encoding frozen token IDs (%s string-sequence input)",
            shard_label,
            _format_bytes(input_bytes),
        )
    encode_started = time.perf_counter()
    encoded = (
        pl.scan_parquet(string_path)
        .with_columns(
            pl.col("tokens")
            .list.eval(
                pl.element().replace_strict(
                    mapping,
                    default=unknown_id,
                    return_dtype=pl.UInt32,
                )
            )
            .alias("token_ids")
        )
        .select(
            "subject_id",
            "split",
            "timeline_start_time",
            "timeline_end_time",
            "sequence_length",
            "token_ids",
            *(
                [pl.col("tokens")]
                if config["output"].get("retain_string_sequences", False)
                else []
            ),
        )
        .collect()
    )
    encode_seconds = time.perf_counter() - encode_started
    unknown_tokens = int(
        encoded.select(
            pl.col("token_ids")
            .list.eval((pl.element() == unknown_id).cast(pl.UInt64))
            .list.sum()
            .sum()
            .alias("n")
        )["n"][0]
    )
    if progress is not None:
        progress.info(
            "%s: ID encoding complete in %s (%s unknown tokens)",
            shard_label,
            _format_duration(encode_seconds),
            f"{unknown_tokens:,}",
        )

    if progress is not None:
        progress.info("%s: writing encoded sequences", shard_label)
    write_started = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded.write_parquet(
        output_path,
        compression=config["output"].get("compression", "zstd"),
        statistics=True,
    )
    write_seconds = time.perf_counter() - write_started
    total_seconds = time.perf_counter() - total_started
    output_bytes = output_path.stat().st_size
    if progress is not None:
        progress.info(
            "%s: encoded write complete in %s (%s); shard complete in %s",
            shard_label,
            _format_duration(write_seconds),
            _format_bytes(output_bytes),
            _format_duration(total_seconds),
        )
    return {
        "input_bytes": input_bytes,
        "subjects": encoded.height,
        "tokens": int(encoded["sequence_length"].cast(pl.UInt64).sum()),
        "unknown_tokens": unknown_tokens,
        "output_bytes": output_bytes,
        "timings_seconds": {
            "encode": round(encode_seconds, 6),
            "write": round(write_seconds, 6),
            "total": round(total_seconds, 6),
        },
    }



def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



def _write_build_report(
    path: Path,
    *,
    report: dict[str, Any],
) -> None:
    """Write a concise, human-readable run and timing report."""

    run = report["run"]
    validation = report["validation"]
    raw_stats = report["raw_sequence_stats"]
    encoded_stats = report["encoded_sequence_stats"]

    lines = [
        "# SEEK event tokenization build report",
        "",
        f"Generated: `{run['completed_at_utc']}`",
        "",
        "## Run summary",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| status | {report['status']} |",
        f"| dataset size | {report['size']} |",
        f"| started (UTC) | {run['started_at_utc']} |",
        f"| completed (UTC) | {run['completed_at_utc']} |",
        f"| total runtime | {_format_duration(run['total_duration_seconds'])} |",
        f"| progress mode | {run['progress_mode']} |",
        f"| subjects | {int(validation['subject_count']):,} |",
        f"| tokens | {int(validation['token_count']):,} |",
        f"| vocabulary size | {int(report['vocabulary_size']):,} |",
        "",
        "## Stage timings",
        "",
        "| stage | duration | seconds |",
        "| --- | ---: | ---: |",
    ]
    for stage, seconds in run["stage_durations_seconds"].items():
        lines.append(f"| {stage.replace('_', ' ')} | {_format_duration(seconds)} | {seconds:.3f} |")

    lines.extend(
        [
            "",
            "## String-tokenization shard timings",
            "",
            "ETA messages during the run are approximate and are weighted by input file bytes.",
            "",
            "| shard | input rows | subjects | tokens | source audit | subject context | event tokenization and assembly | write | total | output size |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for shard, stats in raw_stats.items():
        timings = stats["timings_seconds"]
        lines.append(
            "| {shard} | {input_rows:,} | {subjects:,} | {tokens:,} | {audit} | "
            "{context} | {tokenize} | {write} | {total} | {output} |".format(
                shard=shard,
                input_rows=int(stats["input_rows"]),
                subjects=int(stats["subjects"]),
                tokens=int(stats["tokens"]),
                audit=_format_duration(timings["source_audit"]),
                context=_format_duration(timings["subject_context"]),
                tokenize=_format_duration(
                    timings["event_tokenization_and_sequence_assembly"]
                ),
                write=_format_duration(timings["write"]),
                total=_format_duration(timings["total"]),
                output=_format_bytes(int(stats["output_bytes"])),
            )
        )

    lines.extend(
        [
            "",
            "## Frozen-vocabulary encoding shard timings",
            "",
            "| shard | subjects | tokens | unknown tokens | encode | write | total | output size |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for shard, stats in encoded_stats.items():
        timings = stats["timings_seconds"]
        lines.append(
            "| {shard} | {subjects:,} | {tokens:,} | {unknown:,} | {encode} | "
            "{write} | {total} | {output} |".format(
                shard=shard,
                subjects=int(stats["subjects"]),
                tokens=int(stats["tokens"]),
                unknown=int(stats["unknown_tokens"]),
                encode=_format_duration(timings["encode"]),
                write=_format_duration(timings["write"]),
                total=_format_duration(timings["total"]),
                output=_format_bytes(int(stats["output_bytes"])),
            )
        )

    lines.extend(
        [
            "",
            "## Coverage and retained events",
            "",
            "| metric | value |",
            "| --- | ---: |",
            f"| retained LOINC codes | {int(report['retained_loinc_codes']):,} |",
            f"| retained CPT codes | {int(report['retained_cpt_codes']):,} |",
            f"| lab quantile groups | {int(report['lab_quantile_groups']):,} |",
            f"| age/start combinations observed in train | {int(report['age_start_train_observed_combinations']):,} |",
            f"| age/start nontraining-only combinations | {int(report['age_start_nontrain_only_combinations']):,} |",
            f"| age/start fallback subjects | {int(report['age_start_fallback_subjects_total']):,} |",
            f"| post-death events retained | {int(report['post_death_events_retained']):,} |",
            f"| post-death subjects affected | {int(report['post_death_subjects_affected']):,} |",
            "",
            "## Outputs",
            "",
            f"- Tokenized dataset: `{report['output_root']}`",
            f"- Machine-readable build report: `reports/tokenization/{report['size']}/build.json`",
            f"- Qualitative QA: `reports/tokenization/{report['size']}/qualitative_qa.md`",
            f"- Vocabulary summary: `reports/tokenization/{report['size']}/vocabulary_summary.csv`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")

def _build_size(
    size: str,
    *,
    project_root: Path,
    config_path: Path,
    force: bool,
    age_start_unseen_policy: str = "fallback",
    progress_mode: str = "stage",
) -> dict[str, Any]:
    progress = _ProgressReporter(size=size, mode=progress_mode)
    setup_started = time.perf_counter()
    project_root = project_root.resolve()
    config_path = config_path.resolve()
    config = _load_config(config_path)
    meds_root = _input_root(project_root, size, config)
    output_root = _output_root(project_root, size, config)
    report_root = _report_root(project_root, size, config)

    if not meds_root.exists():
        raise FileNotFoundError(f"Missing MEDS dataset: {meds_root}")
    if output_root.exists():
        if not force:
            raise FileExistsError(
                f"Tokenized output already exists: {output_root}. Use --force to replace it."
            )
        shutil.rmtree(output_root)

    work_root = output_root.with_name(f".{output_root.name}.tokenizing")
    if work_root.exists():
        shutil.rmtree(work_root)
    string_root = work_root / "string_sequences"
    encoded_root = work_root / "published"
    metadata_root = encoded_root / "metadata"
    metadata_root.mkdir(parents=True, exist_ok=True)

    shards_by_split = {split: _split_shards(meds_root, split) for split in EXPECTED_SPLITS}
    all_source_shards = [
        (split, shard)
        for split in EXPECTED_SPLITS
        for shard in shards_by_split[split]
    ]
    progress.complete_stage("setup_and_shard_discovery", setup_started, "Setup and shard discovery")
    progress.info(
        "Starting tokenization build with %s source shards (%s train, %s tuning, %s held_out)",
        len(all_source_shards),
        len(shards_by_split["train"]),
        len(shards_by_split["tuning"]),
        len(shards_by_split["held_out"]),
    )

    train_scan = _scan(shards_by_split["train"])
    retained_started = time.perf_counter()
    progress.info("Selecting retained train-only LOINC and CPT codes")
    retained_loinc_df = _fit_retained_codes(
        train_scan,
        prefix="LOINC//",
        maximum=int(config["numeric_labs"]["max_loinc_codes"]),
    )
    retained_cpt_df = _fit_retained_codes(
        train_scan,
        prefix="CPT//",
        maximum=int(config["procedures"]["max_cpt_codes"]),
    )
    retained_loinc = set(retained_loinc_df["code"].to_list())
    retained_cpt = set(retained_cpt_df["code"].to_list())
    progress.complete_stage(
        "fit_retained_codes",
        retained_started,
        f"Retained-code fitting ({len(retained_loinc):,} LOINC; {len(retained_cpt):,} CPT)",
    )

    quantile_started = time.perf_counter()
    progress.info(
        "Fitting train-only quantiles for %s retained LOINC codes",
        f"{len(retained_loinc):,}",
    )
    quantiles = _fit_lab_quantiles(
        train_scan,
        retained_loinc=retained_loinc,
        maximum_quantiles=int(config["numeric_labs"]["maximum_quantiles"]),
    )
    progress.complete_stage(
        "fit_lab_quantiles",
        quantile_started,
        f"Lab-quantile fitting ({quantiles.height:,} LOINC/unit groups)",
    )

    fitted_metadata_started = time.perf_counter()
    retained_codes = pl.concat(
        [
            retained_loinc_df.with_columns(pl.lit("numeric_lab").alias("family")),
            retained_cpt_df.with_columns(pl.lit("procedure").alias("family")),
        ],
        how="vertical_relaxed",
    ).select("family", "code", "train_count", "rank")
    retained_codes.write_parquet(metadata_root / "retained_codes.parquet", compression="zstd")
    quantiles.write_parquet(metadata_root / "lab_quantiles.parquet", compression="zstd")
    progress.complete_stage(
        "write_fitted_metadata",
        fitted_metadata_started,
        "Fitted-artifact write",
    )

    string_paths: dict[str, list[Path]] = {split: [] for split in EXPECTED_SPLITS}
    raw_stats: dict[str, dict[str, Any]] = {}
    source_total_bytes = sum(shard.stat().st_size for _, shard in all_source_shards)
    source_completed_bytes = 0
    tokenization_pass_started = time.perf_counter()
    for shard_index, (split, shard) in enumerate(all_source_shards, start=1):
        relative_name = shard.name
        out = string_root / split / relative_name
        progress.info(
            "Processing %s/%s to string tokens [%s/%s]",
            split,
            relative_name,
            shard_index,
            len(all_source_shards),
        )
        stats = _tokenize_shard_to_strings(
            shard,
            out,
            split=split,
            config=config,
            quantiles=quantiles,
            retained_loinc=retained_loinc,
            retained_cpt=retained_cpt,
            progress=progress,
        )
        string_paths[split].append(out)
        raw_stats[f"{split}/{relative_name}"] = stats
        source_completed_bytes += shard.stat().st_size
        progress.log_pass_progress(
            label="String tokenization",
            completed_shards=shard_index,
            total_shards=len(all_source_shards),
            completed_bytes=source_completed_bytes,
            total_bytes=source_total_bytes,
            pass_started=tokenization_pass_started,
        )
    progress.add_stage(
        "tokenize_string_sequences",
        time.perf_counter() - tokenization_pass_started,
    )

    age_coverage_started = time.perf_counter()
    progress.info("Auditing train coverage of joint age/start tokens")
    age_start_coverage, age_start_coverage_summary = (
        _apply_age_start_coverage_policy(
            string_paths,
            config=config,
            policy=age_start_unseen_policy,
        )
    )
    age_start_coverage.write_parquet(
        metadata_root / "age_start_coverage.parquet",
        compression="zstd",
    )
    progress.complete_stage(
        "age_start_coverage",
        age_coverage_started,
        "Age/start coverage audit",
    )
    progress.info(
        "Age/start coverage: %s/%s combinations observed in train; %s observed only outside train; policy=%s",
        age_start_coverage_summary["train_observed_combinations"],
        age_start_coverage_summary["predefined_combinations"],
        age_start_coverage_summary["nontrain_only_combinations"],
        age_start_coverage_summary["policy"],
    )

    vocabulary_started = time.perf_counter()
    progress.info("Building and freezing the train vocabulary")
    vocabulary = _build_vocabulary(string_paths["train"], config=config)
    vocabulary.write_parquet(metadata_root / "vocabulary.parquet", compression="zstd")
    progress.complete_stage(
        "build_vocabulary",
        vocabulary_started,
        f"Vocabulary build ({vocabulary.height:,} entries)",
    )

    encoded_stats: dict[str, dict[str, Any]] = {}
    all_string_shards = [
        (split, string_path)
        for split in EXPECTED_SPLITS
        for string_path in string_paths[split]
    ]
    string_total_bytes = sum(path.stat().st_size for _, path in all_string_shards)
    string_completed_bytes = 0
    encoding_pass_started = time.perf_counter()
    for shard_index, (split, string_path) in enumerate(all_string_shards, start=1):
        out = encoded_root / "data" / split / string_path.name
        progress.info(
            "Encoding %s/%s with frozen vocabulary [%s/%s]",
            split,
            string_path.name,
            shard_index,
            len(all_string_shards),
        )
        encoded_stats[f"{split}/{string_path.name}"] = _encode_string_sequences(
            string_path,
            out,
            vocabulary=vocabulary,
            config=config,
            split=split,
            progress=progress,
        )
        string_completed_bytes += string_path.stat().st_size
        progress.log_pass_progress(
            label="Frozen-vocabulary encoding",
            completed_shards=shard_index,
            total_shards=len(all_string_shards),
            completed_bytes=string_completed_bytes,
            total_bytes=string_total_bytes,
            pass_started=encoding_pass_started,
        )
    progress.add_stage(
        "encode_frozen_vocabulary",
        time.perf_counter() - encoding_pass_started,
    )

    post_death_events_retained = sum(
        int(stats.get("post_death_events_retained", 0))
        for stats in raw_stats.values()
    )
    post_death_subjects_affected = sum(
        int(stats.get("post_death_subjects_affected", 0))
        for stats in raw_stats.values()
    )

    manifest_started = time.perf_counter()
    source_dataset_path = meds_root / "metadata" / "dataset.json"
    source_dataset = json.loads(source_dataset_path.read_text(encoding="utf-8"))
    tokenizer_metadata = {
        "tokenizer_name": config["tokenizer_name"],
        "tokenizer_version": TOKENIZER_VERSION,
        "config_version": config["config_version"],
        "config_sha256": _sha256(config_path),
        "source_dataset": source_dataset,
        "source_meds_root": str(meds_root.relative_to(project_root)),
        "vocabulary_size": vocabulary.height,
        "retained_loinc_codes": len(retained_loinc),
        "retained_cpt_codes": len(retained_cpt),
        "lab_quantile_groups": quantiles.height,
        "lab_quantile_groups_with_fewer_than_10_bins": int(
            quantiles.filter(pl.col("effective_bins") < 10).height
        ),
        "age_start_representation": "joint_cartesian",
        "predefined_age_start_tokens": len(
            predefined_age_start_tokens(
                age_edges=tuple(
                    int(value) for value in config["age_start"]["age_edges"]
                ),
                start_year_edges=tuple(
                    int(value) for value in config["age_start"]["start_year_edges"]
                ),
                token_prefix=str(config["age_start"]["token_prefix"]),
            )
        ),
        "age_start_unseen_policy": age_start_coverage_summary["policy"],
        "age_start_fallback_token": age_start_coverage_summary["fallback_token"],
        "age_start_train_observed_combinations": age_start_coverage_summary[
            "train_observed_combinations"
        ],
        "age_start_nontrain_only_combinations": age_start_coverage_summary[
            "nontrain_only_combinations"
        ],
        "age_start_fallback_subjects_by_split": age_start_coverage_summary[
            "fallback_subjects_by_split"
        ],
        "age_start_fallback_subjects_total": age_start_coverage_summary[
            "fallback_subjects_total"
        ],
        "lab_quantile_policy": "adaptive_lower_interpolation",
        "birth_serialized": False,
        "patient_separator_token": PATIENT_SEPARATOR_TOKEN,
        "patient_separator_token_id": int(
            vocabulary.filter(pl.col("token") == PATIENT_SEPARATOR_TOKEN)["token_id"][0]
        ),
        "patient_separator_serialized": False,
        "death_serialized": True,
        "post_death_policy": "retain",
        "post_death_events_retained": post_death_events_retained,
        "post_death_subjects_affected": post_death_subjects_affected,
        "splits": list(EXPECTED_SPLITS),
    }
    (metadata_root / "tokenizer_manifest.json").write_text(
        json.dumps(tokenizer_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    progress.complete_stage("write_manifest", manifest_started, "Tokenizer manifest write")

    from seek.tokenization.validate_tokenized_dataset import validate_dataset

    validation_started = time.perf_counter()
    progress.info("Validating the complete encoded dataset")
    validation = validate_dataset(
        encoded_root,
        meds_root=meds_root,
        report_dir=None,
    )
    progress.complete_stage("validation", validation_started, "Dataset validation")

    from seek.tokenization.qualitative_qa import generate_qualitative_qa

    qa_config = config["qualitative_qa"]
    qa_work_root = work_root / "qa_reports"
    qa_started = time.perf_counter()
    progress.info("Generating deterministic qualitative QA")
    qualitative_qa = generate_qualitative_qa(
        tokenized_root=encoded_root,
        meds_root=meds_root,
        report_root=qa_work_root,
        maximum_tokens_per_sample=int(qa_config["maximum_tokens_per_sample"]),
        source_events_per_sample=int(qa_config["source_events_per_sample"]),
        force=True,
        reported_tokenized_root=output_root,
        reported_meds_root=meds_root,
        log_outputs=False,
    )
    progress.complete_stage("qualitative_qa", qa_started, "Qualitative QA")

    qa_report_files = (
        "qualitative_qa.md",
        "qualitative_qa.json",
        "vocabulary_summary.csv",
    )
    missing_qa_outputs = [
        qa_work_root / filename
        for filename in qa_report_files
        if not (qa_work_root / filename).exists()
    ]
    if missing_qa_outputs:
        raise FileNotFoundError(
            f"Expected QA outputs were not generated: {missing_qa_outputs}"
        )

    publish_started = time.perf_counter()
    progress.info("Publishing tokenized data and QA artifacts")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(encoded_root, output_root)

    report_root.mkdir(parents=True, exist_ok=True)
    for filename in qa_report_files:
        os.replace(qa_work_root / filename, report_root / filename)
    progress.complete_stage("publish", publish_started, "Dataset publication")

    run_summary = progress.run_summary()
    report = {
        "status": "passed",
        "size": size,
        **tokenizer_metadata,
        "run": run_summary,
        "raw_sequence_stats": raw_stats,
        "encoded_sequence_stats": encoded_stats,
        "validation": validation,
        "qualitative_qa": {
            "status": qualitative_qa["status"],
            "sample_count": len(qualitative_qa["samples"]),
            "vocabulary_total": qualitative_qa["curiosity_style_vocabulary"][-1][
                "number_of_unique_tokens"
            ],
            "report_files": [
                str((report_root / filename).relative_to(project_root))
                for filename in qa_report_files
            ],
        },
        "output_root": str(output_root.relative_to(project_root)),
        "build_report": str((report_root / "build_report.md").relative_to(project_root)),
    }
    (report_root / "build.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    _write_build_report(report_root / "build_report.md", report=report)
    shutil.rmtree(work_root, ignore_errors=True)

    LOGGER.info(
        "Built %s tokenized dataset in %s: %s subjects, %s tokens, vocabulary %s",
        size,
        _format_duration(run_summary["total_duration_seconds"]),
        f"{validation['subject_count']:,}",
        f"{validation['token_count']:,}",
        f"{vocabulary.height:,}",
    )
    LOGGER.info("Output: %s", output_root)
    LOGGER.info("Build report: %s", report_root / "build_report.md")
    LOGGER.info("Qualitative QA: %s", report_root / "qualitative_qa.md")
    LOGGER.info("Vocabulary summary: %s", report_root / "vocabulary_summary.csv")
    return report



def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SEEK event-tokenized datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run",
        help="Fit on train, tokenize all splits, validate, and publish.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_parser.add_argument(
        "--sizes",
        nargs="+",
        required=True,
        choices=("small", "full"),
    )
    run_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    run_parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "tokenization" / "seek.yaml",
    )
    run_parser.add_argument(
        "--age-start-unseen-policy",
        choices=AGE_START_UNSEEN_POLICIES,
        default="fallback",
        help=(
            "How to handle tuning/held-out age/start combinations absent from "
            "train: map to a dedicated fallback token, fail, or keep the "
            "predefined but untrained combination token."
        ),
    )
    run_parser.add_argument(
        "--progress",
        choices=PROGRESS_MODES,
        default="stage",
        help=(
            "Emit stage boundaries, shard-level progress, elapsed times, and "
            "byte-weighted approximate ETAs, or suppress progress-only messages."
        ),
    )
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    for size in args.sizes:
        _build_size(
            size,
            project_root=args.project_root,
            config_path=args.config,
            force=args.force,
            age_start_unseen_policy=args.age_start_unseen_policy,
            progress_mode=args.progress,
        )


if __name__ == "__main__":
    main()
