#!/usr/bin/env python3
"""Validate a completed SEEK tokenized dataset."""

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

from seek.tokenization.core import (
    DEATH_TOKEN,
    PAD_TOKEN,
    TIMELINE_END_TOKEN,
    TIMELINE_START_TOKEN,
    UNKNOWN_TOKEN,
)

LOGGER = logging.getLogger(__name__)
EXPECTED_SPLITS = {"train", "tuning", "held_out"}


def validate_dataset(
    tokenized_root: Path,
    *,
    meds_root: Path,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    tokenized_root = tokenized_root.resolve()
    meds_root = meds_root.resolve()

    required_metadata = (
        tokenized_root / "metadata" / "vocabulary.parquet",
        tokenized_root / "metadata" / "lab_quantiles.parquet",
        tokenized_root / "metadata" / "retained_codes.parquet",
        tokenized_root / "metadata" / "age_start_coverage.parquet",
        tokenized_root / "metadata" / "tokenizer_manifest.json",
    )
    missing = [str(path) for path in required_metadata if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing tokenization metadata: {missing}")

    vocabulary = pl.read_parquet(tokenized_root / "metadata" / "vocabulary.parquet")
    manifest = json.loads(
        (tokenized_root / "metadata" / "tokenizer_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    required_vocab_columns = {
        "token_id",
        "token",
        "category",
        "train_count",
        "is_predefined",
    }
    if missing_columns := required_vocab_columns - set(vocabulary.columns):
        raise ValueError(f"Vocabulary is missing columns: {sorted(missing_columns)}")
    if vocabulary["token_id"].n_unique() != vocabulary.height:
        raise ValueError("Vocabulary contains duplicate token IDs")
    if vocabulary["token"].n_unique() != vocabulary.height:
        raise ValueError("Vocabulary contains duplicate token strings")
    expected_ids = list(range(vocabulary.height))
    if vocabulary.sort("token_id")["token_id"].to_list() != expected_ids:
        raise ValueError("Vocabulary token IDs must be contiguous from zero")

    token_to_id = dict(zip(vocabulary["token"], vocabulary["token_id"]))
    expected_reserved = {
        PAD_TOKEN: 0,
        UNKNOWN_TOKEN: 1,
        TIMELINE_START_TOKEN: 2,
        TIMELINE_END_TOKEN: 3,
        DEATH_TOKEN: 4,
    }
    for token, expected_id in expected_reserved.items():
        if int(token_to_id.get(token, -1)) != expected_id:
            raise ValueError(
                f"Reserved token {token} must have ID {expected_id}, "
                f"found {token_to_id.get(token)}"
            )
    if "MEDS_BIRTH" in token_to_id:
        raise ValueError("MEDS_BIRTH must not be serialized into the tokenizer vocabulary")

    shards = sorted((tokenized_root / "data").rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No tokenized shards under {tokenized_root / 'data'}")
    scan = pl.scan_parquet(shards)
    columns = set(scan.collect_schema().names())
    required_columns = {
        "subject_id",
        "split",
        "timeline_start_time",
        "timeline_end_time",
        "sequence_length",
        "token_ids",
    }
    if missing_columns := required_columns - columns:
        raise ValueError(f"Tokenized shards are missing columns: {sorted(missing_columns)}")

    summary = scan.select(
        pl.len().alias("subjects"),
        pl.col("subject_id").n_unique().alias("unique_subjects"),
        pl.col("sequence_length").cast(pl.UInt64).sum().alias("tokens"),
        pl.col("subject_id").null_count().alias("null_subject_ids"),
        (pl.col("sequence_length") != pl.col("token_ids").list.len())
        .sum()
        .alias("bad_lengths"),
        pl.col("token_ids").list.min().min().alias("minimum_token_id"),
        pl.col("token_ids").list.max().max().alias("maximum_token_id"),
    ).collect().row(0, named=True)

    if int(summary["subjects"]) != int(summary["unique_subjects"]):
        raise ValueError("Each subject must appear exactly once in tokenized output")
    if int(summary["null_subject_ids"]):
        raise ValueError("Tokenized output contains null subject IDs")
    if int(summary["bad_lengths"]):
        raise ValueError("sequence_length does not match token_ids list length")
    if int(summary["minimum_token_id"]) < 0:
        raise ValueError("Token IDs cannot be negative")
    if int(summary["maximum_token_id"]) >= vocabulary.height:
        raise ValueError("Tokenized output references IDs outside the vocabulary")

    boundary_errors = (
        scan.with_columns(
            pl.col("token_ids").list.get(3, null_on_oob=True).alias("timeline_start_id"),
            pl.col("token_ids").list.last().alias("timeline_end_id"),
        )
        .filter(
            (pl.col("timeline_start_id") != token_to_id[TIMELINE_START_TOKEN])
            | (pl.col("timeline_end_id") != token_to_id[TIMELINE_END_TOKEN])
        )
        .select(
            "subject_id",
            "split",
            "sequence_length",
            "timeline_start_id",
            "timeline_end_id",
        )
        .limit(10)
        .collect()
    )
    if boundary_errors.height:
        raise ValueError(
            "Sequences must place TIMELINE_START after sex, race, and the joint age/start-year token, "
            f"and end with TIMELINE_END: {boundary_errors.to_dicts()}"
        )

    age_start_usage = (
        scan.select(
            "split",
            pl.col("token_ids")
            .list.get(2, null_on_oob=True)
            .alias("age_start_token_id"),
        )
        .group_by("split", "age_start_token_id")
        .agg(pl.len().alias("subjects"))
        .collect()
        .join(
            vocabulary.select(
                pl.col("token_id").alias("age_start_token_id"),
                "token",
                "category",
                "train_count",
            ),
            on="age_start_token_id",
            how="left",
            validate="m:1",
        )
    )
    invalid_age_start = age_start_usage.filter(
        pl.col("token").is_null() | (pl.col("category") != "age_start")
    )
    if invalid_age_start.height:
        raise ValueError(
            "Static position 2 must contain an age/start token: "
            f"{invalid_age_start.head(10).to_dicts()}"
        )

    age_start_policy = str(manifest.get("age_start_unseen_policy", "keep"))
    fallback_token = manifest.get("age_start_fallback_token")
    if age_start_policy not in {"fallback", "error", "keep"}:
        raise ValueError(
            f"Unknown age_start_unseen_policy in manifest: {age_start_policy!r}"
        )
    if age_start_policy == "fallback" and fallback_token not in token_to_id:
        raise ValueError(
            "Fallback age/start policy requires age_start_fallback_token in vocabulary"
        )
    if age_start_policy in {"fallback", "error"}:
        unsupported = age_start_usage.filter(
            (pl.col("split") != "train")
            & (pl.col("train_count") == 0)
            & (
                pl.lit(age_start_policy != "fallback")
                | (pl.col("token") != pl.lit(fallback_token))
            )
        )
        if unsupported.height:
            raise ValueError(
                "Nontraining sequences use age/start tokens without train support "
                f"under policy {age_start_policy!r}: "
                f"{unsupported.head(10).to_dicts()}"
            )

    fallback_usage_by_split: list[dict[str, Any]] = []
    if fallback_token in token_to_id:
        fallback_usage_by_split = (
            age_start_usage.filter(pl.col("token") == fallback_token)
            .select("split", "subjects")
            .sort("split")
            .to_dicts()
        )

    death_id = int(token_to_id[DEATH_TOKEN])
    death_count = (
        pl.col("token_ids")
        .list.eval((pl.element() == death_id).cast(pl.UInt8))
        .list.sum()
    )
    death_errors = (
        scan.with_columns(death_count.alias("death_count"))
        .filter(pl.col("death_count") > 1)
        .select(
            "subject_id",
            "split",
            "sequence_length",
            "death_count",
        )
        .limit(10)
        .collect()
    )
    if death_errors.height:
        raise ValueError(
            "Death may appear at most once in a trajectory: "
            f"{death_errors.to_dicts()}"
        )

    split_names = set(scan.select("split").unique().collect()["split"].to_list())
    if split_names != EXPECTED_SPLITS:
        raise ValueError(
            f"Expected splits {sorted(EXPECTED_SPLITS)}, found {sorted(split_names)}"
        )

    source_splits = pl.read_parquet(meds_root / "metadata" / "subject_splits.parquet")
    tokenized_subjects = scan.select("subject_id", "split").collect()
    comparison = source_splits.join(
        tokenized_subjects,
        on="subject_id",
        how="full",
        coalesce=True,
        suffix="_tokenized",
    )
    split_mismatches = comparison.filter(
        pl.col("split").is_null()
        | pl.col("split_tokenized").is_null()
        | (pl.col("split") != pl.col("split_tokenized"))
    )
    if split_mismatches.height:
        raise ValueError(
            "Tokenized subjects or splits do not match MEDS metadata: "
            f"{split_mismatches.head(10).to_dicts()}"
        )

    death_subject_count = int(
        scan.select((death_count > 0).sum().alias("subjects_with_death"))
        .collect()["subjects_with_death"][0]
    )

    unknown_id = int(token_to_id[UNKNOWN_TOKEN])
    unknown_per_sequence = (
        pl.col("token_ids")
        .list.eval((pl.element() == unknown_id).cast(pl.UInt64))
        .list.sum()
    )
    unknown_count = int(
        scan.select(unknown_per_sequence.sum().alias("unknowns")).collect()["unknowns"][0]
    )
    train_unknowns = int(
        scan.filter(pl.col("split") == "train")
        .select(unknown_per_sequence.sum().alias("unknowns"))
        .collect()["unknowns"][0]
    )
    if train_unknowns:
        raise ValueError(
            f"Frozen train vocabulary produced {train_unknowns:,} unknown train tokens"
        )
    token_count = int(summary["tokens"])
    report: dict[str, Any] = {
        "status": "passed",
        "tokenized_root": str(tokenized_root),
        "meds_root": str(meds_root),
        "subject_count": int(summary["subjects"]),
        "token_count": token_count,
        "vocabulary_size": vocabulary.height,
        "shard_count": len(shards),
        "subjects_with_death": death_subject_count,
        "unknown_token_count": unknown_count,
        "unknown_token_fraction": unknown_count / token_count if token_count else 0.0,
        "age_start_unseen_policy": age_start_policy,
        "age_start_fallback_token": fallback_token,
        "age_start_fallback_usage_by_split": fallback_usage_by_split,
        "split_subject_counts": (
            tokenized_subjects.group_by("split")
            .agg(pl.len().alias("subjects"))
            .sort("split")
            .to_dicts()
        ),
    }

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "validation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    LOGGER.info(
        "Validated tokenized dataset: %s subjects, %s tokens, vocabulary %s",
        f"{report['subject_count']:,}",
        f"{report['token_count']:,}",
        f"{report['vocabulary_size']:,}",
    )
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a SEEK tokenized dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("tokenized_root", type=Path)
    parser.add_argument("--meds-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    validate_dataset(
        args.tokenized_root,
        meds_root=args.meds_root,
        report_dir=args.report_dir,
    )


if __name__ == "__main__":
    main()
