"""Streaming, resumable cohort construction for Curiosity-aligned risk baselines.

The in-memory multi-history builder is scientifically correct but its resident
memory grows with the number of retained histories. Large ambulatory panels can
therefore exhaust modest EFabric workspaces long before model fitting starts.

This module keeps the same SEEK task/eligibility/label semantics while changing
only the storage/execution strategy:

* train subjects are deterministically ranked exactly once;
* a worker owns a deterministic stride of that ranked subject list;
* one bounded subject batch is loaded at a time;
* each completed batch is durably written as Parquet before memory is released;
* completed batches are reusable after interruption;
* multiple workers/pods may build one panel concurrently because their output
  paths are disjoint;
* a top-level manifest is finalized once every worker manifest is present.

No fit/validation split is performed here. The resulting cohort is a durable
training-pool dataset to be consumed by the supervised fitting stage.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from seek.evaluation import supervised_risk_baseline as _base
from seek.evaluation.supervised_risk_batched import (
    _eligible_subject_cases,
    _history_rank,
    _ranked_subject_ids,
)
from seek.inference.cases import load_subject_sequences
from seek.evaluation.future_cohort import _load_meds_events
from seek.inference.vocabulary import SeekVocabulary

STREAMING_FORMAT_VERSION = "seek-supervised-risk-streaming-v1"
HISTORY_POLICY = "all_eligible"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def worker_name(shard_index: int, shard_count: int) -> str:
    if int(shard_count) < 1:
        raise ValueError("shard_count must be >= 1")
    if not 0 <= int(shard_index) < int(shard_count):
        raise ValueError("shard_index must satisfy 0 <= shard_index < shard_count")
    width = max(3, len(str(int(shard_count) - 1)))
    return f"worker-{int(shard_index):0{width}d}-of-{int(shard_count):0{width}d}"


def partition_ranked_subject_ids(
    subject_ids: tuple[int, ...], *, shard_index: int, shard_count: int
) -> tuple[int, ...]:
    """Deterministically stride-partition globally ranked subjects across workers."""
    worker_name(int(shard_index), int(shard_count))  # validate
    return tuple(subject_ids[int(shard_index) :: int(shard_count)])


def _json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _batch_paths(worker_root: Path, batch_index: int) -> dict[str, Path]:
    stem = f"batch-{int(batch_index):05d}"
    return {
        "cases": worker_root / "cases" / f"{stem}.parquet",
        "outcomes": worker_root / "outcomes" / f"{stem}.parquet",
        "manifest": worker_root / "batches" / f"{stem}.json",
    }


def _load_batch_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if str(payload.get("status")) != "complete":
        return None
    for key in ("cases_file", "outcomes_file"):
        value = payload.get(key)
        if value and not (path.parents[1] / str(value)).exists():
            return None
    return payload


def _merge_counter(target: Counter[str], values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        target[str(key)] += int(value)


def build_streamed_panel_worker(
    *,
    panel: str,
    tokenized_root: Path,
    meds_root: Path,
    vocabulary: SeekVocabulary,
    output_root: Path,
    candidate_subjects: int,
    max_cases: int,
    seed: int,
    shard_index: int,
    shard_count: int,
    subject_batch_size: int = 1000,
    minimum_prior_encounters: int = 3,
    transition_grace_hours: float = 24.0,
    resume: bool = True,
) -> dict[str, Any]:
    """Build one deterministic worker shard and persist each subject batch.

    ``max_cases`` is a global panel ceiling matching the reference protocol. It
    is not applied independently per worker. ``finalize_streamed_panel`` checks
    the combined total and refuses to silently apply a worker-local cap.
    """
    import polars as pl

    tokenized_root = Path(tokenized_root).resolve()
    meds_root = Path(meds_root).resolve()
    output_root = Path(output_root).resolve()
    name = worker_name(int(shard_index), int(shard_count))
    worker_root = output_root / "shards" / name
    worker_root.mkdir(parents=True, exist_ok=True)

    ranked = _ranked_subject_ids(
        tokenized_root,
        split="train",
        candidate_subjects=int(candidate_subjects),
        seed=int(seed),
    )
    assigned = partition_ranked_subject_ids(
        ranked,
        shard_index=int(shard_index),
        shard_count=int(shard_count),
    )
    batch_size = max(1, int(subject_batch_size))
    total_batches = (len(assigned) + batch_size - 1) // batch_size

    print(
        f"[streaming-cohort] {panel} {name}: {len(assigned):,} assigned train subjects "
        f"in {total_batches:,} batches of <= {batch_size:,}",
        flush=True,
    )

    total_cases = 0
    total_outcomes = 0
    eligible_subject_count = 0
    eligible_history_count = 0
    exclusion_counts: Counter[str] = Counter()
    case_files: list[str] = []
    outcome_files: list[str] = []

    for batch_number, start in enumerate(range(0, len(assigned), batch_size)):
        paths = _batch_paths(worker_root, batch_number)
        cached = _load_batch_manifest(paths["manifest"]) if resume else None
        if cached is not None:
            total_cases += int(cached.get("case_count", 0))
            total_outcomes += int(cached.get("outcome_count", 0))
            eligible_subject_count += int(cached.get("eligible_subject_count", 0))
            eligible_history_count += int(cached.get("eligible_history_count", 0))
            _merge_counter(exclusion_counts, cached.get("exclusion_counts") or {})
            if cached.get("cases_file"):
                case_files.append(str(cached["cases_file"]))
            if cached.get("outcomes_file"):
                outcome_files.append(str(cached["outcomes_file"]))
            print(
                f"[streaming-cohort] {panel} {name}: batch {batch_number + 1:,}/{total_batches:,} "
                f"reused; retained_histories_so_far={total_cases:,}",
                flush=True,
            )
            continue

        batch_ids = assigned[start : start + batch_size]
        sequences = load_subject_sequences(
            tokenized_root,
            subject_ids=batch_ids,
            split="train",
        )
        meds = _load_meds_events(meds_root, split="train", subject_ids=batch_ids)
        sequence_by_subject = {int(sequence.subject_id): sequence for sequence in sequences}
        batch_exclusions: Counter[str] = Counter()
        batch_cases: list[dict[str, Any]] = []
        batch_eligible_subjects = 0
        batch_eligible_histories = 0

        for sequence in sequences:
            subject_id = int(sequence.subject_id)
            rows = list(meds.get(subject_id, ()))
            eligible = _eligible_subject_cases(
                panel=panel,
                sequence=sequence,
                rows=rows,
                vocabulary=vocabulary,
                minimum_prior_encounters=int(minimum_prior_encounters),
                transition_grace_hours=float(transition_grace_hours),
                exclusions=batch_exclusions,
            )
            if not eligible:
                continue
            batch_eligible_subjects += 1
            batch_eligible_histories += len(eligible)
            for case in eligible:
                case["prompt_token_ids"] = list(
                    sequence.token_ids[: int(case["index_end_token_index"]) + 1]
                )
                case["prompt_token_count"] = len(case["prompt_token_ids"])
                rank = _history_rank(case, panel=panel, seed=int(seed))
                case["history_rank"] = str(rank[0])
                batch_cases.append(case)

        batch_outcomes: list[dict[str, Any]] = []
        if batch_cases:
            batch_outcomes = _base._label_cases(
                panel=panel,
                cases=batch_cases,
                sequence_by_subject=sequence_by_subject,
                meds=meds,
            )
            paths["cases"].parent.mkdir(parents=True, exist_ok=True)
            paths["outcomes"].parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(batch_cases, infer_schema_length=None).write_parquet(
                paths["cases"], compression="zstd", statistics=True
            )
            pl.DataFrame(batch_outcomes, infer_schema_length=None).write_parquet(
                paths["outcomes"], compression="zstd", statistics=True
            )
            cases_file = str(paths["cases"].relative_to(worker_root))
            outcomes_file = str(paths["outcomes"].relative_to(worker_root))
            case_files.append(cases_file)
            outcome_files.append(outcomes_file)
        else:
            cases_file = None
            outcomes_file = None

        batch_manifest = {
            "format_version": STREAMING_FORMAT_VERSION,
            "status": "complete",
            "panel": panel,
            "worker": name,
            "batch_index": int(batch_number),
            "subject_count": len(batch_ids),
            "eligible_subject_count": int(batch_eligible_subjects),
            "eligible_history_count": int(batch_eligible_histories),
            "case_count": len(batch_cases),
            "outcome_count": len(batch_outcomes),
            "exclusion_counts": dict(sorted(batch_exclusions.items())),
            "cases_file": cases_file,
            "outcomes_file": outcomes_file,
            "completed_at_utc": _utc_now(),
        }
        _json_write(paths["manifest"], batch_manifest)

        total_cases += len(batch_cases)
        total_outcomes += len(batch_outcomes)
        eligible_subject_count += int(batch_eligible_subjects)
        eligible_history_count += int(batch_eligible_histories)
        _merge_counter(exclusion_counts, batch_exclusions)

        print(
            f"[streaming-cohort] {panel} {name}: batch {batch_number + 1:,}/{total_batches:,} "
            f"subjects={len(batch_ids):,} batch_histories={len(batch_cases):,} "
            f"retained_histories_so_far={total_cases:,}",
            flush=True,
        )
        del sequences, meds, sequence_by_subject, batch_cases, batch_outcomes

    worker_manifest = {
        "format_version": STREAMING_FORMAT_VERSION,
        "status": "complete",
        "panel": panel,
        "split": "train",
        "worker": name,
        "shard_index": int(shard_index),
        "shard_count": int(shard_count),
        "candidate_subject_count_global": len(ranked),
        "assigned_subject_count": len(assigned),
        "subject_batch_size": int(batch_size),
        "batch_count": int(total_batches),
        "history_policy": HISTORY_POLICY,
        "case_count": int(total_cases),
        "outcome_count": int(total_outcomes),
        "eligible_subject_count": int(eligible_subject_count),
        "eligible_history_count": int(eligible_history_count),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "case_files": case_files,
        "outcome_files": outcome_files,
        "max_cases_global": int(max_cases),
        "seed": int(seed),
        "minimum_prior_encounters": int(minimum_prior_encounters),
        "transition_grace_hours": float(transition_grace_hours),
        "completed_at_utc": _utc_now(),
    }
    _json_write(worker_root / "manifest.json", worker_manifest)
    print(
        f"[streaming-cohort] {panel} {name}: COMPLETE; {total_cases:,} histories, "
        f"{eligible_subject_count:,} eligible subjects",
        flush=True,
    )
    return worker_manifest


def finalize_streamed_panel(
    *, output_root: Path, panel: str, shard_count: int, max_cases: int
) -> dict[str, Any] | None:
    """Finalize a panel manifest once all deterministic worker shards exist."""
    output_root = Path(output_root).resolve()
    workers: list[dict[str, Any]] = []
    for shard_index in range(int(shard_count)):
        name = worker_name(shard_index, int(shard_count))
        manifest_path = output_root / "shards" / name / "manifest.json"
        if not manifest_path.exists():
            return None
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(payload.get("status")) != "complete":
            return None
        workers.append(payload)

    total_cases = sum(int(row.get("case_count", 0)) for row in workers)
    if total_cases > int(max_cases):
        raise RuntimeError(
            f"Streamed {panel} cohort contains {total_cases:,} histories, exceeding the "
            f"global cap of {int(max_cases):,}. A deterministic global history-rank cap "
            "must be applied before fitting; refusing to apply independent worker caps."
        )

    exclusions: Counter[str] = Counter()
    for row in workers:
        _merge_counter(exclusions, row.get("exclusion_counts") or {})

    manifest = {
        "format_version": STREAMING_FORMAT_VERSION,
        "status": "complete",
        "storage_format": "sharded_parquet_v1",
        "panel": panel,
        "split": "train",
        "history_policy": HISTORY_POLICY,
        "shard_count": int(shard_count),
        "case_count": int(total_cases),
        "outcome_count": int(sum(int(row.get("outcome_count", 0)) for row in workers)),
        "eligible_subject_count": int(
            sum(int(row.get("eligible_subject_count", 0)) for row in workers)
        ),
        "eligible_history_count": int(
            sum(int(row.get("eligible_history_count", 0)) for row in workers)
        ),
        "candidate_subject_count": int(
            workers[0].get("candidate_subject_count_global", 0) if workers else 0
        ),
        "max_cases_global": int(max_cases),
        "exclusion_counts": dict(sorted(exclusions.items())),
        "workers": [str(row["worker"]) for row in workers],
        "worker_manifests": [
            str((output_root / "shards" / str(row["worker"]) / "manifest.json").relative_to(output_root))
            for row in workers
        ],
        "completed_at_utc": _utc_now(),
    }
    _json_write(output_root / "manifest.json", manifest)
    print(
        f"[streaming-cohort] {panel}: FINALIZED {total_cases:,} histories across "
        f"{int(shard_count)} workers",
        flush=True,
    )
    return manifest
