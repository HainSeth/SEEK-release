#!/usr/bin/env python3
"""Generate deterministic qualitative QA for SEEK tokenized trajectories.

The report combines aggregate checks with representative decoded trajectories
and their source MEDS events. Selection is deterministic so repeated builds can
be compared without hand-picking favorable examples.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import polars as pl

from seek.tokenization.core import (
    DEATH_TOKEN,
    PAD_TOKEN,
    TIMELINE_END_TOKEN,
    TIMELINE_START_TOKEN,
    UNKNOWN_TOKEN,
)

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_SPLITS = ("train", "tuning", "held_out")


def _scan_parquet(root: Path) -> pl.LazyFrame:
    paths = sorted(root.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet files found under {root}")
    return pl.scan_parquet(paths)


def _markdown_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> str:
    if not rows:
        return "_None._"
    if columns is None:
        columns = list(rows[0])
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_markdown_cell(row.get(column)) for column in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])



def _curiosity_style_vocabulary_summary(
    vocabulary: pl.DataFrame,
) -> list[dict[str, Any]]:
    """Summarize unique token types using Curiosity Table 2 groupings.

    The counts are vocabulary entries, not token occurrences. Numeric lab codes
    and generic quantile tokens are deliberately separate rows because the same
    Q1 through Q10 tokens are shared across all LOINC/unit groups.
    """

    required_columns = {"token_id", "token", "category"}
    missing = required_columns - set(vocabulary.columns)
    if missing:
        raise ValueError(
            "Vocabulary is missing columns required for summary: "
            f"{sorted(missing)}"
        )
    if vocabulary["token_id"].n_unique() != vocabulary.height:
        raise ValueError("Vocabulary token_id values must be unique")
    if vocabulary["token"].n_unique() != vocabulary.height:
        raise ValueError("Vocabulary token strings must be unique")

    token_ids_by_category: dict[str, set[int]] = defaultdict(set)
    token_id_by_token: dict[str, int] = {}
    for row in vocabulary.iter_rows(named=True):
        token_id = int(row["token_id"])
        token = str(row["token"])
        category = str(row["category"])
        token_ids_by_category[category].add(token_id)
        token_id_by_token[token] = token_id

    assigned: set[int] = set()
    rows: list[dict[str, Any]] = []

    def add_row(
        event_type: str,
        tokens_per_event: str,
        *,
        categories: Sequence[str] = (),
        tokens: Sequence[str] = (),
    ) -> None:
        ids: set[int] = set()
        for category in categories:
            ids.update(token_ids_by_category.get(category, set()))
        for token in tokens:
            token_id = token_id_by_token.get(token)
            if token_id is not None:
                ids.add(token_id)
        overlap = assigned & ids
        if overlap:
            raise ValueError(
                f"Vocabulary summary assigns token IDs more than once: {sorted(overlap)}"
            )
        assigned.update(ids)
        rows.append(
            {
                "event_type": event_type,
                "tokens_per_event": tokens_per_event,
                "number_of_unique_tokens": len(ids),
            }
        )

    add_row("Sex", "1", categories=("sex",))
    add_row("Race", "1", categories=("race",))
    add_row("Age and Start Year", "1", categories=("age_start",))
    add_row("Beginning of Sequence", "1", tokens=(TIMELINE_START_TOKEN,))
    add_row(
        "Encounter Starts & Ends",
        "1",
        categories=("encounter_start", "encounter_end"),
    )
    add_row("Department Specialties", "1", categories=("department_specialty",))
    add_row("Chief Complaint (Name)", "1", categories=("chief_complaint",))
    add_row(
        "Chief Complaint (Body Location)",
        "1",
        categories=("chief_complaint_body_location",),
    )
    add_row("Diagnoses", "1-3", categories=("diagnosis",))
    add_row("Lab Results", "1", categories=("numeric_lab",))
    add_row("Lab Quantiles", "1", categories=("quantile",))
    add_row("Medication Orders", "1-3", categories=("medication",))
    add_row("Procedures", "1", categories=("procedure",))
    add_row("Time", ">=1", categories=("time",))
    add_row("Death", "1", tokens=(DEATH_TOKEN,))
    add_row("End of Sequence", "1", tokens=(TIMELINE_END_TOKEN,))
    add_row(
        "Padding and Unknown",
        "n/a",
        tokens=(PAD_TOKEN, UNKNOWN_TOKEN),
    )

    all_ids = {int(value) for value in vocabulary["token_id"].to_list()}
    remaining = all_ids - assigned
    if remaining:
        assigned.update(remaining)
        rows.append(
            {
                "event_type": "Other Tokens",
                "tokens_per_event": "varies",
                "number_of_unique_tokens": len(remaining),
            }
        )

    total = sum(int(row["number_of_unique_tokens"]) for row in rows)
    if assigned != all_ids or total != vocabulary.height:
        raise ValueError(
            "Curiosity-style vocabulary summary does not reconcile with the "
            f"vocabulary: summarized={total}, vocabulary={vocabulary.height}"
        )
    rows.append(
        {
            "event_type": "Total Vocabulary",
            "tokens_per_event": "",
            "number_of_unique_tokens": total,
        }
    )
    return rows


def _count_ids_expr(ids: Sequence[int], alias: str) -> pl.Expr:
    if not ids:
        return pl.lit(0, dtype=pl.UInt32).alias(alias)
    return (
        pl.col("token_ids")
        .list.eval(pl.element().is_in(list(ids)).cast(pl.UInt32))
        .list.sum()
        .fill_null(0)
        .cast(pl.UInt32)
        .alias(alias)
    )


def _token_position(token_ids: Sequence[int], token_id: int) -> int | None:
    try:
        return token_ids.index(token_id)
    except ValueError:
        return None


def _merged_windows(
    centers: Iterable[int],
    *,
    sequence_length: int,
    radius: int,
    maximum_tokens: int,
) -> list[tuple[int, int]]:
    """Return merged half-open token windows around centers within a token budget."""

    if sequence_length <= 0 or maximum_tokens <= 0:
        return []
    ranges: list[tuple[int, int]] = []
    for center in centers:
        start = max(0, int(center) - radius)
        end = min(sequence_length, int(center) + radius + 1)
        if start < end:
            ranges.append((start, end))
    if not ranges:
        ranges = [(0, min(sequence_length, maximum_tokens))]
    ranges.sort()
    merged: list[list[int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    budgeted: list[tuple[int, int]] = []
    remaining = maximum_tokens
    for start, end in merged:
        if remaining <= 0:
            break
        kept_end = min(end, start + remaining)
        budgeted.append((start, kept_end))
        remaining -= kept_end - start
    return budgeted


def _decode_excerpt(
    token_ids: Sequence[int],
    id_to_token: dict[int, str],
    token_to_category: dict[str, str],
    *,
    centers: Iterable[int],
    maximum_tokens: int,
) -> list[dict[str, Any]]:
    radius = max(6, min(25, maximum_tokens // 4))
    windows = _merged_windows(
        centers,
        sequence_length=len(token_ids),
        radius=radius,
        maximum_tokens=maximum_tokens,
    )
    rows: list[dict[str, Any]] = []
    previous_end: int | None = None
    for start, end in windows:
        if previous_end is not None and start > previous_end:
            rows.append({"index": "…", "token": "…", "category": "…"})
        for index in range(start, end):
            token = id_to_token.get(int(token_ids[index]), f"[INVALID_ID:{token_ids[index]}]")
            rows.append(
                {
                    "index": index,
                    "token": token,
                    "category": token_to_category.get(token, "unknown"),
                }
            )
        previous_end = end
    return rows


def _candidate_rows(
    enriched: pl.LazyFrame,
    *,
    median_length: float,
    death_id: int,
    unknown_id: int,
) -> dict[str, pl.DataFrame]:
    """Return ranked candidate pools for each deterministic sample criterion."""

    no_death = pl.col("token_ids").list.contains(death_id).not_()
    candidates = {
        "typical": (
            enriched.filter(no_death & (pl.col("encounter_count") > 0))
            .with_columns(
                (pl.col("sequence_length").cast(pl.Float64) - median_length)
                .abs()
                .alias("criterion_score")
            )
            .sort(["criterion_score", "subject_id"])
        ),
        "lab_rich": (
            enriched.filter(pl.col("lab_count") > 0)
            .with_columns(pl.col("lab_count").alias("criterion_score"))
            .sort(["criterion_score", "subject_id"], descending=[True, False])
        ),
        "diagnosis_and_medication": (
            enriched.filter((pl.col("diagnosis_count") > 0) & (pl.col("medication_count") > 0))
            .with_columns(
                (pl.col("diagnosis_count") + pl.col("medication_count")).alias(
                    "criterion_score"
                )
            )
            .sort(["criterion_score", "subject_id"], descending=[True, False])
        ),
        "longest": (
            enriched.with_columns(pl.col("sequence_length").alias("criterion_score"))
            .sort(["criterion_score", "subject_id"], descending=[True, False])
        ),
        "unknown_nontrain": (
            enriched.filter((pl.col("split") != "train") & (pl.col("unknown_count") > 0))
            .with_columns(pl.col("unknown_count").alias("criterion_score"))
            .sort(["criterion_score", "subject_id"], descending=[True, False])
        ),
    }
    return {name: frame.limit(25).collect() for name, frame in candidates.items()}


def _choose_unique_candidates(
    pools: dict[str, pl.DataFrame],
    death_rows: pl.DataFrame,
) -> list[dict[str, Any]]:
    """Choose the first unused subject from each candidate pool."""

    selected: list[dict[str, Any]] = []
    used: set[int] = set()

    def add_from_pool(label: str, pool: pl.DataFrame) -> None:
        for row in pool.iter_rows(named=True):
            subject_id = int(row["subject_id"])
            if subject_id not in used:
                row = dict(row)
                row["sample_type"] = label
                selected.append(row)
                used.add(subject_id)
                return

    add_from_pool("typical", pools["typical"])
    add_from_pool("lab_rich", pools["lab_rich"])
    add_from_pool("diagnosis_and_medication", pools["diagnosis_and_medication"])

    # Rank death cases by number of tokens after death. This cannot be expressed
    # portably in all supported Polars versions, so compute it on death subjects.
    ranked_deaths: list[dict[str, Any]] = []
    for row in death_rows.iter_rows(named=True):
        token_ids = [int(value) for value in row["token_ids"]]
        death_id = int(row["death_id"])
        position = _token_position(token_ids, death_id)
        if position is None:
            continue
        item = dict(row)
        item["death_position"] = position
        item["tokens_after_death"] = max(0, len(token_ids) - position - 2)
        item["criterion_score"] = item["tokens_after_death"]
        ranked_deaths.append(item)
    ranked_deaths.sort(key=lambda row: (-int(row["tokens_after_death"]), int(row["subject_id"])))
    add_from_pool("death_with_later_events", pl.DataFrame(ranked_deaths) if ranked_deaths else pl.DataFrame())

    add_from_pool("longest", pools["longest"])
    add_from_pool("unknown_nontrain", pools["unknown_nontrain"])
    return selected


def _source_event_excerpt(events: pl.DataFrame, *, death_focus: bool, maximum_rows: int) -> pl.DataFrame:
    if events.is_empty() or maximum_rows <= 0:
        return events.head(0)
    events = events.sort(
        ["time", "event_priority", "source_table", "source_row_id", "code"],
        nulls_last=False,
    )
    if death_focus:
        death_rows = events.filter(pl.col("code") == "MEDS_DEATH")
        if death_rows.height:
            death_time = death_rows["time"][0]
            timed = events.filter(pl.col("time").is_not_null())
            before = timed.filter(pl.col("time") <= death_time).tail(maximum_rows // 2)
            after = timed.filter(pl.col("time") > death_time).head(maximum_rows - before.height)
            static = events.filter(pl.col("time").is_null()).head(2)
            return pl.concat([static, before, after], how="vertical_relaxed").unique(
                subset=["subject_id", "time", "code", "source_row_id"], maintain_order=True
            ).head(maximum_rows)
    if events.height <= maximum_rows:
        return events
    head_count = max(1, maximum_rows // 2)
    tail_count = maximum_rows - head_count
    return pl.concat([events.head(head_count), events.tail(tail_count)], how="vertical_relaxed")


def _distribution_rows(
    token_scan: pl.LazyFrame,
    vocabulary: pl.DataFrame,
    *,
    category: str,
) -> list[dict[str, Any]]:
    subset = vocabulary.filter(pl.col("category") == category).select("token_id", "token")
    if subset.is_empty():
        return []
    id_to_token = dict(zip(subset["token_id"], subset["token"]))
    ids = list(id_to_token)
    counts = (
        token_scan.select(pl.col("token_ids").explode(empty_as_null=True).alias("token_id"))
        .filter(pl.col("token_id").is_in(ids))
        .group_by("token_id")
        .agg(pl.len().alias("count"))
        .sort(["count", "token_id"], descending=[True, False])
        .collect()
    )
    return [
        {"token": id_to_token[int(row["token_id"])], "count": int(row["count"])}
        for row in counts.iter_rows(named=True)
    ]


def _quantile_summary(quantiles: pl.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if quantiles.is_empty():
        return {
            "groups": 0,
            "groups_with_fewer_than_10_bins": 0,
            "single_bin_groups": 0,
            "constant_groups": 0,
        }, []

    adaptive = "effective_bins" in quantiles.columns
    rows: list[dict[str, Any]] = []
    if adaptive:
        token_columns = sorted(
            (column for column in quantiles.columns if column.startswith("bin_token_")),
            key=lambda column: int(column.rsplit("_", 1)[1]),
        )
        for row in quantiles.iter_rows(named=True):
            active_tokens = [
                str(row[column]) for column in token_columns if row.get(column) is not None
            ]
            rows.append(
                {
                    "quantile_group_key": row["quantile_group_key"],
                    "code": row["code"],
                    "unit": row.get("unit"),
                    "train_count": int(row["train_count"]),
                    "train_unique_values": int(row["train_unique_values"]),
                    "effective_bins": int(row["effective_bins"]),
                    "active_quantile_tokens": ", ".join(active_tokens),
                }
            )
        effective = quantiles["effective_bins"]
        unique_values = quantiles["train_unique_values"]
        summary = {
            "groups": quantiles.height,
            "minimum_train_count": int(quantiles["train_count"].min()),
            "median_train_count": float(quantiles["train_count"].median()),
            "maximum_train_count": int(quantiles["train_count"].max()),
            "minimum_effective_bins": int(effective.min()),
            "median_effective_bins": float(effective.median()),
            "maximum_effective_bins": int(effective.max()),
            "groups_with_fewer_than_10_bins": int((effective < 10).sum()),
            "single_bin_groups": int((effective == 1).sum()),
            "constant_groups": int((unique_values == 1).sum()),
        }
    else:
        # Backward-compatible support for reports generated from tokenizer v0.1.x.
        q_columns = [f"q{index}" for index in range(10, 100, 10)]
        duplicate_groups = 0
        constant_groups = 0
        for row in quantiles.iter_rows(named=True):
            breaks = [row[column] for column in q_columns if row.get(column) is not None]
            distinct = len(set(float(value) for value in breaks))
            duplicate_groups += int(distinct < len(breaks))
            constant_groups += int(distinct <= 1)
            rows.append(
                {
                    "quantile_group_key": row["quantile_group_key"],
                    "code": row["code"],
                    "unit": row.get("unit"),
                    "train_count": int(row["train_count"]),
                    "distinct_breaks": distinct,
                }
            )
        summary = {
            "groups": quantiles.height,
            "minimum_train_count": int(quantiles["train_count"].min()),
            "median_train_count": float(quantiles["train_count"].median()),
            "maximum_train_count": int(quantiles["train_count"].max()),
            "groups_with_duplicate_breaks": duplicate_groups,
            "constant_groups": constant_groups,
        }

    rows.sort(key=lambda row: (row["train_count"], str(row["quantile_group_key"])))
    return summary, rows[:10]

def generate_qualitative_qa(
    *,
    tokenized_root: Path,
    meds_root: Path,
    report_root: Path,
    maximum_tokens_per_sample: int = 120,
    source_events_per_sample: int = 30,
    force: bool = False,
    reported_tokenized_root: Path | None = None,
    reported_meds_root: Path | None = None,
    log_outputs: bool = True,
) -> dict[str, Any]:
    tokenized_root = tokenized_root.resolve()
    meds_root = meds_root.resolve()
    report_root = report_root.resolve()
    if maximum_tokens_per_sample <= 0:
        raise ValueError("maximum_tokens_per_sample must be positive")
    if source_events_per_sample <= 0:
        raise ValueError("source_events_per_sample must be positive")
    markdown_path = report_root / "qualitative_qa.md"
    json_path = report_root / "qualitative_qa.json"
    vocabulary_csv_path = report_root / "vocabulary_summary.csv"
    if not force and (
        markdown_path.exists()
        or json_path.exists()
        or vocabulary_csv_path.exists()
    ):
        raise FileExistsError(
            f"Qualitative QA report already exists under {report_root}. Use --force to replace it."
        )

    vocabulary_path = tokenized_root / "metadata" / "vocabulary.parquet"
    quantiles_path = tokenized_root / "metadata" / "lab_quantiles.parquet"
    retained_path = tokenized_root / "metadata" / "retained_codes.parquet"
    age_start_coverage_path = (
        tokenized_root / "metadata" / "age_start_coverage.parquet"
    )
    manifest_path = tokenized_root / "metadata" / "tokenizer_manifest.json"
    for path in (
        vocabulary_path,
        quantiles_path,
        retained_path,
        age_start_coverage_path,
        manifest_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    vocabulary = pl.read_parquet(vocabulary_path).sort("token_id")
    quantiles = pl.read_parquet(quantiles_path)
    retained_codes = pl.read_parquet(retained_path)
    age_start_coverage = pl.read_parquet(age_start_coverage_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    id_to_token = {
        int(token_id): token for token_id, token in zip(vocabulary["token_id"], vocabulary["token"])
    }
    token_to_id = {token: token_id for token_id, token in id_to_token.items()}
    token_to_category = dict(zip(vocabulary["token"], vocabulary["category"]))
    required_tokens = (
        PAD_TOKEN,
        UNKNOWN_TOKEN,
        TIMELINE_START_TOKEN,
        TIMELINE_END_TOKEN,
        DEATH_TOKEN,
    )
    missing = [token for token in required_tokens if token not in token_to_id]
    if missing:
        raise ValueError(f"Vocabulary is missing required tokens: {missing}")

    category_ids: dict[str, list[int]] = defaultdict(list)
    for row in vocabulary.iter_rows(named=True):
        category_ids[str(row["category"])].append(int(row["token_id"]))

    token_scan = _scan_parquet(tokenized_root / "data")
    enriched = token_scan.with_columns(
        _count_ids_expr(category_ids["numeric_lab"], "lab_count"),
        _count_ids_expr(category_ids["diagnosis"], "diagnosis_count"),
        _count_ids_expr(category_ids["medication"], "medication_count"),
        _count_ids_expr(
            category_ids["encounter_start"] + category_ids["encounter_end"],
            "encounter_count",
        ),
        _count_ids_expr([int(token_to_id[UNKNOWN_TOKEN])], "unknown_count"),
    )

    overall = token_scan.select(
        pl.len().alias("subjects"),
        pl.col("sequence_length").cast(pl.UInt64).sum().alias("tokens"),
        pl.col("sequence_length").min().alias("minimum_length"),
        pl.col("sequence_length").median().alias("median_length"),
        pl.col("sequence_length").max().alias("maximum_length"),
    ).collect().row(0, named=True)
    median_length = float(overall["median_length"])

    length_summary = (
        token_scan.group_by("split")
        .agg(
            pl.len().alias("subjects"),
            pl.col("sequence_length").min().alias("minimum"),
            pl.col("sequence_length").quantile(0.25, interpolation="nearest").alias("p25"),
            pl.col("sequence_length").median().alias("median"),
            pl.col("sequence_length").quantile(0.75, interpolation="nearest").alias("p75"),
            pl.col("sequence_length").quantile(0.95, interpolation="nearest").alias("p95"),
            pl.col("sequence_length").quantile(0.99, interpolation="nearest").alias("p99"),
            pl.col("sequence_length").max().alias("maximum"),
        )
        .sort("split")
        .collect()
        .to_dicts()
    )

    unknown_summary = (
        enriched.group_by("split")
        .agg(
            pl.len().alias("subjects"),
            pl.col("unknown_count").sum().alias("unknown_tokens"),
            (pl.col("unknown_count") > 0).sum().alias("subjects_with_unknown"),
            pl.col("sequence_length").cast(pl.UInt64).sum().alias("tokens"),
        )
        .with_columns(
            (pl.col("unknown_tokens") / pl.col("tokens")).alias("unknown_fraction")
        )
        .sort("split")
        .collect()
        .to_dicts()
    )

    vocab_summary = (
        vocabulary.group_by("category")
        .agg(
            pl.len().alias("vocabulary_entries"),
            pl.col("train_count").cast(pl.UInt64).sum().alias("train_occurrences"),
            (pl.col("train_count") == 0).sum().alias("unused_predefined_entries"),
        )
        .sort(["vocabulary_entries", "category"], descending=[True, False])
        .to_dicts()
    )
    curiosity_vocabulary_summary = _curiosity_style_vocabulary_summary(vocabulary)

    age_start_summary = {
        "policy": manifest.get("age_start_unseen_policy", "unknown"),
        "predefined_combinations": int(
            manifest.get("predefined_age_start_tokens", 0)
        ),
        "train_observed_combinations": int(
            manifest.get("age_start_train_observed_combinations", 0)
        ),
        "nontrain_only_combinations": int(
            manifest.get("age_start_nontrain_only_combinations", 0)
        ),
        "fallback_token": manifest.get("age_start_fallback_token"),
        "fallback_subjects_total": int(
            manifest.get("age_start_fallback_subjects_total", 0)
        ),
    }
    age_start_nontrain_only = (
        age_start_coverage.filter(
            pl.col("status_before_policy") == "nontrain_only"
        )
        .select(
            "token",
            "tuning_subjects_before_policy",
            "held_out_subjects_before_policy",
            "mapped_to",
        )
        .sort("token")
        .to_dicts()
    )

    pools = _candidate_rows(
        enriched,
        median_length=median_length,
        death_id=int(token_to_id[DEATH_TOKEN]),
        unknown_id=int(token_to_id[UNKNOWN_TOKEN]),
    )
    death_rows = (
        enriched.filter(pl.col("token_ids").list.contains(int(token_to_id[DEATH_TOKEN])))
        .with_columns(pl.lit(int(token_to_id[DEATH_TOKEN])).alias("death_id"))
        .collect()
    )
    selected = _choose_unique_candidates(pools, death_rows)
    selected_ids = [int(row["subject_id"]) for row in selected]

    source_events = (
        _scan_parquet(meds_root / "data")
        .filter(pl.col("subject_id").is_in(selected_ids))
        .select(
            "subject_id",
            "time",
            "code",
            "numeric_value",
            "unit",
            "event_priority",
            "event_family",
            "source_table",
            "source_row_id",
        )
        .collect()
    ) if selected_ids else pl.DataFrame()

    source_by_subject: dict[int, pl.DataFrame] = {}
    if not source_events.is_empty():
        for partition in source_events.partition_by("subject_id", maintain_order=False):
            source_by_subject[int(partition["subject_id"][0])] = partition

    time_distribution = _distribution_rows(token_scan, vocabulary, category="time")
    quantile_distribution = _distribution_rows(token_scan, vocabulary, category="quantile")
    quantile_summary, sparse_quantile_groups = _quantile_summary(quantiles)

    retained_summary = (
        retained_codes.group_by("family")
        .agg(
            pl.len().alias("codes"),
            pl.col("train_count").cast(pl.UInt64).sum().alias("train_events"),
        )
        .sort("family")
        .to_dicts()
    )

    sample_payloads: list[dict[str, Any]] = []
    sample_sections: list[str] = []
    for sample in selected:
        subject_id = int(sample["subject_id"])
        token_ids = [int(value) for value in sample["token_ids"]]
        sample_type = str(sample["sample_type"])
        centers = [0, len(token_ids) - 1]
        if sample_type == "lab_rich":
            positions = [
                index
                for index, token_id in enumerate(token_ids)
                if token_id in category_ids["numeric_lab"]
            ]
            if positions:
                centers.extend([positions[0], positions[len(positions) // 2], positions[-1]])
        elif sample_type == "diagnosis_and_medication":
            diagnosis_positions = [
                index
                for index, token_id in enumerate(token_ids)
                if token_id in category_ids["diagnosis"]
            ]
            medication_positions = [
                index
                for index, token_id in enumerate(token_ids)
                if token_id in category_ids["medication"]
            ]
            if diagnosis_positions:
                centers.extend([diagnosis_positions[0], diagnosis_positions[-1]])
            if medication_positions:
                centers.extend([medication_positions[0], medication_positions[-1]])
        elif sample_type == "death_with_later_events":
            position = _token_position(token_ids, int(token_to_id[DEATH_TOKEN]))
            if position is not None:
                centers.append(position)
        elif sample_type == "unknown_nontrain":
            positions = [
                index
                for index, token_id in enumerate(token_ids)
                if token_id == int(token_to_id[UNKNOWN_TOKEN])
            ]
            if positions:
                centers.extend([positions[0], positions[len(positions) // 2], positions[-1]])
        elif sample_type == "longest":
            centers.append(len(token_ids) // 2)
        else:
            centers.append(min(len(token_ids) - 1, 20))

        decoded_rows = _decode_excerpt(
            token_ids,
            id_to_token,
            token_to_category,
            centers=centers,
            maximum_tokens=maximum_tokens_per_sample,
        )
        subject_events = source_by_subject.get(subject_id, pl.DataFrame())
        event_excerpt = _source_event_excerpt(
            subject_events,
            death_focus=sample_type == "death_with_later_events",
            maximum_rows=source_events_per_sample,
        )
        event_rows = []
        if not event_excerpt.is_empty():
            event_rows = (
                event_excerpt.select(
                    pl.col("time").cast(pl.String),
                    "code",
                    "numeric_value",
                    "unit",
                    "event_family",
                    "source_table",
                ).to_dicts()
            )

        death_position = _token_position(token_ids, int(token_to_id[DEATH_TOKEN]))
        metrics = {
            "sample_type": sample_type,
            "subject_id": subject_id,
            "split": sample["split"],
            "sequence_length": int(sample["sequence_length"]),
            "lab_tokens": int(sample.get("lab_count", 0)),
            "diagnosis_tokens": int(sample.get("diagnosis_count", 0)),
            "medication_tokens": int(sample.get("medication_count", 0)),
            "unknown_tokens": int(sample.get("unknown_count", 0)),
            "death_position": death_position,
            "tokens_after_death": (
                max(0, len(token_ids) - death_position - 2)
                if death_position is not None
                else 0
            ),
        }
        sample_payloads.append({**metrics, "decoded_excerpt": decoded_rows, "source_events": event_rows})
        sample_sections.extend(
            [
                f"## Sample: `{sample_type}`",
                "",
                _markdown_table([metrics]),
                "",
                "### Decoded token excerpt",
                "",
                _markdown_table(decoded_rows, columns=("index", "token", "category")),
                "",
                "### Source MEDS event excerpt",
                "",
                _markdown_table(
                    event_rows,
                    columns=("time", "code", "numeric_value", "unit", "event_family", "source_table"),
                ),
                "",
            ]
        )

    generated_at = datetime.now(timezone.utc).isoformat()
    report = {
        "status": "generated",
        "generated_at_utc": generated_at,
        "tokenized_root": str((reported_tokenized_root or tokenized_root).resolve()),
        "meds_root": str((reported_meds_root or meds_root).resolve()),
        "manifest": manifest,
        "dataset_summary": {
            "subjects": int(overall["subjects"]),
            "tokens": int(overall["tokens"]),
            "vocabulary_size": vocabulary.height,
            "minimum_sequence_length": int(overall["minimum_length"]),
            "median_sequence_length": median_length,
            "maximum_sequence_length": int(overall["maximum_length"]),
            "age_start_fallback_subjects": int(
                manifest.get("age_start_fallback_subjects_total", 0)
            ),
        },
        "sequence_lengths_by_split": length_summary,
        "unknowns_by_split": unknown_summary,
        "curiosity_style_vocabulary": curiosity_vocabulary_summary,
        "vocabulary_by_category": vocab_summary,
        "age_start_coverage": {
            "summary": age_start_summary,
            "nontrain_only_combinations": age_start_nontrain_only,
        },
        "retained_codes": retained_summary,
        "lab_quantiles": quantile_summary,
        "time_token_distribution": time_distribution,
        "quantile_token_distribution": quantile_distribution,
        "samples": sample_payloads,
    }

    dataset_rows = [
        {"metric": key, "value": value}
        for key, value in report["dataset_summary"].items()
    ]
    markdown = "\n".join(
        [
            "# SEEK tokenization qualitative QA",
            "",
            f"Generated: `{generated_at}`",
            "",
            "This report uses deterministic selection criteria. It is intended for human review, not as a substitute for validation.",
            "",
            "## Dataset summary",
            "",
            _markdown_table(dataset_rows),
            "",
            "## Sequence lengths by split",
            "",
            _markdown_table(length_summary),
            "",
            "## Unknown tokens by split",
            "",
            _markdown_table(unknown_summary),
            "",
            "## Vocabulary summary comparable to Curiosity Table 2",
            "",
            "Counts in this table are unique vocabulary entries, not corpus occurrences. Lab-result tokens and the shared Q1 through Q10 quantile tokens are listed separately; quantile cutoffs remain specific to each LOINC/unit group.",
            "",
            _markdown_table(curiosity_vocabulary_summary),
            "",
            "## Vocabulary usage by internal category",
            "",
            _markdown_table(vocab_summary),
            "",
            "## Age/start train coverage",
            "",
            "Combinations seen only in tuning or held-out are reported using their original joint token. Under the default fallback policy, those subjects are serialized with the dedicated fallback token.",
            "",
            _markdown_table([age_start_summary]),
            "",
            "### Combinations absent from train",
            "",
            _markdown_table(age_start_nontrain_only),
            "",
            "## Retained train codes",
            "",
            _markdown_table(retained_summary),
            "",
            "## Lab quantile fitting",
            "",
            _markdown_table([quantile_summary]),
            "",
            "### Sparsest quantile groups",
            "",
            _markdown_table(sparse_quantile_groups),
            "",
            "## Time-token distribution",
            "",
            _markdown_table(time_distribution),
            "",
            "## Quantile-token distribution",
            "",
            _markdown_table(quantile_distribution),
            "",
            *sample_sections,
        ]
    ).rstrip() + "\n"

    report_root.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pl.DataFrame(curiosity_vocabulary_summary).write_csv(vocabulary_csv_path)
    if log_outputs:
        LOGGER.info(
            "Qualitative QA summary: %s subjects, %s tokens, vocabulary %s, samples %s",
            f"{int(overall['subjects']):,}",
            f"{int(overall['tokens']):,}",
            f"{vocabulary.height:,}",
            f"{len(sample_payloads):,}",
        )
        LOGGER.info("Markdown report: %s", markdown_path)
        LOGGER.info("JSON report: %s", json_path)
        LOGGER.info("Vocabulary summary: %s", vocabulary_csv_path)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate qualitative QA reports for SEEK tokenized datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run",
        help="Decode representative trajectories and write Markdown and JSON reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_parser.add_argument("--sizes", nargs="+", required=True, choices=("small", "full"))
    run_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    run_parser.add_argument("--maximum-tokens-per-sample", type=int, default=120)
    run_parser.add_argument("--source-events-per-sample", type=int, default=30)
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    project_root = args.project_root.resolve()
    for size in args.sizes:
        generate_qualitative_qa(
            tokenized_root=project_root / "data" / "processed" / "tokenized" / size,
            meds_root=project_root / "data" / "interim" / "meds" / size,
            report_root=project_root / "reports" / "tokenization" / size,
            maximum_tokens_per_sample=args.maximum_tokens_per_sample,
            source_events_per_sample=args.source_events_per_sample,
            force=args.force,
        )


if __name__ == "__main__":
    main()
