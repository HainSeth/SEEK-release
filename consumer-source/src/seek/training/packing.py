"""Create deterministic dense-packing token streams for SEEK pretraining."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import polars as pl

from seek.training.core import (
    EXPECTED_SPLITS,
    sha256_file,
    sha256_json,
    utc_now_iso,
    write_json,
)

STREAM_DTYPE = "<u4"
STREAM_FORMAT_VERSION = "0.1"


def load_vocabulary(path: Path) -> tuple[pl.DataFrame, dict[str, int]]:
    vocabulary = pl.read_parquet(path)
    required = {"token_id", "token"}
    missing = required - set(vocabulary.columns)
    if missing:
        raise ValueError(f"Vocabulary is missing columns: {sorted(missing)}")
    vocabulary = vocabulary.sort("token_id")
    ids = [int(value) for value in vocabulary["token_id"].to_list()]
    if ids != list(range(len(ids))):
        raise ValueError("Vocabulary token IDs must be contiguous and start at zero")
    tokens = [str(value) for value in vocabulary["token"].to_list()]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Vocabulary contains duplicate token strings")
    return vocabulary, dict(zip(tokens, ids))


def _tokenized_shards(tokenized_root: Path, split: str) -> list[Path]:
    paths = sorted((tokenized_root / "data" / split).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No tokenized Parquet shards found for {split}: {tokenized_root}"
        )
    return paths


def _source_description(
    *,
    tokenized_root: Path,
    vocabulary_path: Path,
    tokenizer_manifest_path: Path,
) -> dict[str, Any]:
    split_files: dict[str, list[dict[str, Any]]] = {}
    for split in EXPECTED_SPLITS:
        split_files[split] = [
            {
                "path": str(path.relative_to(tokenized_root)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in _tokenized_shards(tokenized_root, split)
        ]
    return {
        "vocabulary": {
            "path": str(vocabulary_path.relative_to(tokenized_root)),
            "sha256": sha256_file(vocabulary_path),
        },
        "tokenizer_manifest": {
            "path": str(tokenizer_manifest_path.relative_to(tokenized_root)),
            "sha256": sha256_file(tokenizer_manifest_path),
        },
        "split_files": split_files,
    }


def _stream_payload_write(
    handle: Any,
    digest: "hashlib._Hash",
    values: Iterable[int] | np.ndarray,
) -> int:
    array = np.asarray(values, dtype=STREAM_DTYPE)
    payload = array.tobytes(order="C")
    handle.write(payload)
    digest.update(payload)
    return int(array.size)


def _build_split_stream(
    *,
    split: str,
    shards: list[Path],
    output_root: Path,
    token_ids: Mapping[str, int],
    vocabulary_size: int,
) -> dict[str, Any]:
    separator_id = int(token_ids["[PATIENT_SEPARATOR]"])
    timeline_start_id = int(token_ids["[TIMELINE_START]"])
    timeline_end_id = int(token_ids["[TIMELINE_END]"])

    binary_path = output_root / f"{split}.uint32.bin"
    boundaries_path = output_root / f"{split}_subjects.parquet"
    digest = hashlib.sha256()
    boundaries: list[dict[str, Any]] = []
    observed_subjects: set[int] = set()
    token_offset = 0
    source_token_count = 0
    separator_count = 0
    first_subject = True

    with binary_path.open("wb") as handle:
        for shard in shards:
            frame = pl.read_parquet(
                shard,
                columns=["subject_id", "split", "sequence_length", "token_ids"],
            )
            invalid_splits = frame.filter(pl.col("split") != split)
            if invalid_splits.height:
                raise ValueError(f"Shard contains rows from another split: {shard}")

            for row in frame.iter_rows(named=True):
                subject_id = int(row["subject_id"])
                if subject_id in observed_subjects:
                    raise ValueError(
                        f"Duplicate subject_id {subject_id} in tokenized split {split}"
                    )
                observed_subjects.add(subject_id)

                values = [int(value) for value in row["token_ids"]]
                sequence_length = int(row["sequence_length"])
                if sequence_length != len(values):
                    raise ValueError(
                        f"sequence_length mismatch for subject {subject_id}: "
                        f"{sequence_length} != {len(values)}"
                    )
                if len(values) < 5:
                    raise ValueError(f"Sequence is unexpectedly short: subject {subject_id}")
                if values[3] != timeline_start_id:
                    raise ValueError(
                        f"Subject {subject_id} does not have [TIMELINE_START] at position 3"
                    )
                if values[-1] != timeline_end_id:
                    raise ValueError(
                        f"Subject {subject_id} does not end with [TIMELINE_END]"
                    )
                if separator_id in values:
                    raise ValueError(
                        f"Patient separator is serialized inside subject {subject_id}"
                    )
                if min(values) < 0 or max(values) >= vocabulary_size:
                    raise ValueError(
                        f"Subject {subject_id} contains an out-of-vocabulary token ID"
                    )

                separator_offset_before: int | None = None
                if not first_subject:
                    separator_offset_before = token_offset
                    token_offset += _stream_payload_write(
                        handle,
                        digest,
                        [separator_id],
                    )
                    separator_count += 1

                start_offset = token_offset
                written = _stream_payload_write(handle, digest, values)
                token_offset += written
                source_token_count += written
                boundaries.append(
                    {
                        "subject_id": subject_id,
                        "split": split,
                        "separator_offset_before": separator_offset_before,
                        "start_offset": start_offset,
                        "end_offset_exclusive": token_offset,
                        "sequence_length": sequence_length,
                    }
                )
                first_subject = False

        handle.flush()
        os.fsync(handle.fileno())

    boundary_frame = pl.DataFrame(boundaries).with_columns(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("separator_offset_before").cast(pl.Int64),
        pl.col("start_offset").cast(pl.UInt64),
        pl.col("end_offset_exclusive").cast(pl.UInt64),
        pl.col("sequence_length").cast(pl.UInt32),
    )
    boundary_frame.write_parquet(boundaries_path, compression="zstd", statistics=True)

    expected_bytes = token_offset * np.dtype(STREAM_DTYPE).itemsize
    if binary_path.stat().st_size != expected_bytes:
        raise ValueError(
            f"Binary stream size mismatch for {split}: "
            f"{binary_path.stat().st_size} != {expected_bytes}"
        )
    expected_separators = max(0, len(boundaries) - 1)
    if separator_count != expected_separators:
        raise AssertionError("Separator accounting failed")

    return {
        "split": split,
        "subject_count": len(boundaries),
        "source_token_count": source_token_count,
        "separator_count": separator_count,
        "stream_token_count": token_offset,
        "dtype": STREAM_DTYPE,
        "stream_path": binary_path.name,
        "stream_size_bytes": binary_path.stat().st_size,
        "stream_sha256": digest.hexdigest(),
        "subject_boundaries_path": boundaries_path.name,
        "subject_boundaries_sha256": sha256_file(boundaries_path),
    }


def prepare_streams(
    *,
    tokenized_root: Path,
    output_root: Path,
    separator_token: str,
    force: bool = False,
) -> dict[str, Any]:
    """Build one explicit-separator uint32 token stream per dataset split."""

    tokenized_root = tokenized_root.resolve()
    output_root = output_root.resolve()
    vocabulary_path = tokenized_root / "metadata" / "vocabulary.parquet"
    tokenizer_manifest_path = tokenized_root / "metadata" / "tokenizer_manifest.json"
    if not tokenizer_manifest_path.exists():
        raise FileNotFoundError(f"Missing tokenizer manifest: {tokenizer_manifest_path}")

    vocabulary, token_ids = load_vocabulary(vocabulary_path)
    required_tokens = {
        "[PAD]",
        "[UNK]",
        separator_token,
        "[TIMELINE_START]",
        "[TIMELINE_END]",
    }
    missing = required_tokens - set(token_ids)
    if missing:
        raise ValueError(
            "The tokenized dataset must be rebuilt with the explicit patient "
            f"separator before training. Missing tokens: {sorted(missing)}"
        )
    if separator_token != "[PATIENT_SEPARATOR]":
        raise ValueError(
            "This training implementation currently requires [PATIENT_SEPARATOR]"
        )

    source = _source_description(
        tokenized_root=tokenized_root,
        vocabulary_path=vocabulary_path,
        tokenizer_manifest_path=tokenizer_manifest_path,
    )
    source_fingerprint = sha256_json(source)
    existing_manifest_path = output_root / "stream_manifest.json"
    if existing_manifest_path.exists() and not force:
        existing = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        if existing.get("source_fingerprint") == source_fingerprint:
            return existing
        raise FileExistsError(
            f"Packed stream cache is stale: {output_root}. Use --force to replace it."
        )
    if output_root.exists() and not force:
        raise FileExistsError(f"Output already exists: {output_root}")

    temporary = output_root.with_name(f".{output_root.name}.preparing")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)

    try:
        split_manifests = {
            split: _build_split_stream(
                split=split,
                shards=_tokenized_shards(tokenized_root, split),
                output_root=temporary,
                token_ids=token_ids,
                vocabulary_size=vocabulary.height,
            )
            for split in EXPECTED_SPLITS
        }
        manifest = {
            "status": "passed",
            "stream_format_version": STREAM_FORMAT_VERSION,
            "created_at_utc": utc_now_iso(),
            "source_tokenized_root": str(tokenized_root),
            "source_fingerprint": source_fingerprint,
            "source": source,
            "vocabulary_size": vocabulary.height,
            "pad_token_id": int(token_ids["[PAD]"]),
            "unknown_token_id": int(token_ids["[UNK]"]),
            "patient_separator_token": separator_token,
            "patient_separator_token_id": int(token_ids[separator_token]),
            "timeline_start_token_id": int(token_ids["[TIMELINE_START]"]),
            "timeline_end_token_id": int(token_ids["[TIMELINE_END]"]),
            "splits": split_manifests,
        }
        write_json(temporary / "stream_manifest.json", manifest)
        if output_root.exists():
            shutil.rmtree(output_root)
        output_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, output_root)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
