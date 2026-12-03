"""Robust supervised-risk cohort construction with packed-stream fallback.

The canonical tokenized patient parquet remains the preferred source.  Training
workspaces may retain only the deterministic dense-packing cache, however.  That
cache is lossless at the patient level because ``*_subjects.parquet`` records
exact token offsets into ``*.uint32.bin``.  This module therefore reconstructs
``SubjectSequence`` objects from the packed stream when canonical split parquet
is absent, while retaining the exact v1.1 eligibility/label logic from
``supervised_risk_baseline``.

No split substitution is allowed: ``train`` remains train and ``tuning`` remains
tuning.  The stream manifest vocabulary fingerprint must match the frozen
vocabulary used by the supervised experiment.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Re-export the public baseline API; only cohort source resolution is replaced.
from seek.evaluation.supervised_risk_baseline import *  # noqa: F401,F403
from seek.evaluation import supervised_risk_baseline as _base
from seek.evaluation.future_cohort import (
    _attach_case_times,
    _candidate_subject_ids,
    _load_meds_events,
    _stable_hex,
)
from seek.evaluation.shared_future_panel import (
    LONG_HORIZONS_DAYS,
    SHORT_HORIZONS_DAYS,
    SHORT_PANEL_TYPES,
    _death_time_v1_1,
    _encounter_start_times,
    _has_ascertainment,
    _prior_completed_count,
    _select_one_index_per_subject_unbiased,
)
from seek.inference.cases import find_encounter_cases, load_subject_sequences
from seek.inference.schemas import SubjectSequence
from seek.inference.vocabulary import SeekVocabulary, sha256_file


def _project_root(tokenized_root: Path) -> Path:
    root = Path(tokenized_root).resolve()
    # Canonical layout: <project>/data/processed/tokenized/<size>.
    if len(root.parents) >= 4 and root.parents[2].name == "data":
        return root.parents[3]
    for parent in root.parents:
        if (parent / "config/training/seek.yaml").exists():
            return parent
    raise ValueError(f"Could not infer SEEK project root from tokenized root: {root}")


def _stream_root(tokenized_root: Path) -> Path:
    root = Path(tokenized_root).resolve()
    return _project_root(root) / "data/cache/training/streams" / root.name


def _raw_split_available(tokenized_root: Path, split: str) -> bool:
    return bool(list((Path(tokenized_root).resolve() / "data" / split).glob("*.parquet")))


def _stream_paths(tokenized_root: Path, split: str) -> tuple[Path, Path, Path]:
    root = _stream_root(tokenized_root)
    return (
        root / f"{split}.uint32.bin",
        root / f"{split}_subjects.parquet",
        root / "stream_manifest.json",
    )


def _meds_split_available(meds_root: Path, split: str) -> bool:
    return bool(list((Path(meds_root).resolve() / "data" / split).glob("*.parquet")))


def supervised_source_status(
    *, tokenized_root: Path, meds_root: Path, split: str
) -> dict[str, Any]:
    """Return preflight status for one supervised data split."""
    binary, boundaries, manifest = _stream_paths(tokenized_root, split)
    return {
        "split": str(split),
        "tokenized_parquet": _raw_split_available(tokenized_root, split),
        "packed_stream": binary.exists() and boundaries.exists() and manifest.exists(),
        "packed_stream_root": str(binary.parent),
        "meds_parquet": _meds_split_available(meds_root, split),
    }


def _validate_stream_manifest(
    *, manifest_path: Path, vocabulary: SeekVocabulary, split: str
) -> Mapping[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if str(manifest.get("status")) != "passed":
        raise ValueError(f"Packed stream manifest is not qualified: {manifest_path}")
    if split not in (manifest.get("splits") or {}):
        raise ValueError(f"Packed stream manifest does not contain split {split!r}: {manifest_path}")
    source_vocab = ((manifest.get("source") or {}).get("vocabulary") or {}).get("sha256")
    current_path = getattr(vocabulary, "source_path", None)
    if source_vocab and current_path is not None:
        current_sha = sha256_file(Path(current_path))
        if str(source_vocab) != str(current_sha):
            raise ValueError(
                "Packed stream vocabulary fingerprint does not match the frozen "
                f"supervised-baseline vocabulary: {source_vocab} != {current_sha}"
            )
    return manifest


def _candidate_ids_from_boundaries(
    boundaries_path: Path, *, candidate_subjects: int, seed: int
) -> tuple[int, ...]:
    import polars as pl

    frame = pl.read_parquet(boundaries_path, columns=["subject_id"])
    ids = [int(value) for value in frame.get_column("subject_id").to_list()]
    ranked = sorted(ids, key=lambda value: (_stable_hex(value, seed=int(seed)), value))
    return tuple(ranked[: int(candidate_subjects)])


def _stream_sequences(
    *,
    tokenized_root: Path,
    meds_root: Path,
    split: str,
    vocabulary: SeekVocabulary,
    candidate_subjects: int,
    seed: int,
) -> tuple[tuple[SubjectSequence, ...], dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Recover exact per-subject token sequences from the deterministic stream."""
    import polars as pl

    binary_path, boundaries_path, manifest_path = _stream_paths(tokenized_root, split)
    missing = [str(path) for path in (binary_path, boundaries_path, manifest_path) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing packed-stream fallback files: " + ", ".join(missing))
    if not _meds_split_available(meds_root, split):
        raise FileNotFoundError(
            f"Missing MEDS {split} shards at {Path(meds_root).resolve() / 'data' / split}; "
            "supervised outcome labels cannot be reconstructed without the original split."
        )

    manifest = _validate_stream_manifest(
        manifest_path=manifest_path, vocabulary=vocabulary, split=split
    )
    subject_ids = _candidate_ids_from_boundaries(
        boundaries_path, candidate_subjects=int(candidate_subjects), seed=int(seed)
    )
    meds = _load_meds_events(meds_root, split=split, subject_ids=subject_ids)

    boundaries = (
        pl.read_parquet(boundaries_path)
        .filter(pl.col("subject_id").is_in(subject_ids))
        .sort("subject_id")
    )
    by_id = {int(row["subject_id"]): row for row in boundaries.iter_rows(named=True)}
    stream = np.memmap(binary_path, dtype="<u4", mode="r")
    timeline_start_id = int(manifest["timeline_start_token_id"])
    timeline_end_id = int(manifest["timeline_end_token_id"])

    sequences: list[SubjectSequence] = []
    for subject_id in sorted(subject_ids):
        boundary = by_id.get(int(subject_id))
        if boundary is None:
            raise ValueError(f"Packed stream is missing requested subject {subject_id}")
        start = int(boundary["start_offset"])
        end = int(boundary["end_offset_exclusive"])
        values = tuple(int(value) for value in np.asarray(stream[start:end], dtype=np.uint32))
        expected = int(boundary["sequence_length"])
        if len(values) != expected:
            raise ValueError(
                f"Packed sequence length mismatch for subject {subject_id}: {len(values)} != {expected}"
            )
        if len(values) < 5 or values[3] != timeline_start_id or values[-1] != timeline_end_id:
            raise ValueError(f"Packed sequence structural contract failed for subject {subject_id}")
        rows = meds.get(int(subject_id), ())
        times = [row.get("time") for row in rows if row.get("time") is not None]
        if not times:
            # The existing selector will count this as missing MEDS and exclude it.
            timeline_start = None
            timeline_end = None
        else:
            timeline_start = min(times)
            timeline_end = max(times)
        sequences.append(
            SubjectSequence(
                subject_id=int(subject_id),
                split=str(split),
                token_ids=values,
                timeline_start_time=timeline_start,
                timeline_end_time=timeline_end,
            )
        )

    return tuple(sequences), meds, {
        "kind": "packed_stream",
        "stream_path": str(binary_path),
        "boundaries_path": str(boundaries_path),
        "manifest_path": str(manifest_path),
        "subject_count_loaded": len(sequences),
    }


def _resolved_sequences(
    *,
    tokenized_root: Path,
    meds_root: Path,
    split: str,
    vocabulary: SeekVocabulary,
    candidate_subjects: int,
    seed: int,
) -> tuple[tuple[SubjectSequence, ...], dict[int, list[dict[str, Any]]], dict[str, Any]]:
    if not _meds_split_available(meds_root, split):
        raise FileNotFoundError(
            f"Missing MEDS {split} shards: {Path(meds_root).resolve() / 'data' / split}"
        )

    if _raw_split_available(tokenized_root, split):
        subject_ids = _candidate_subject_ids(
            tokenized_root,
            split=split,
            candidate_subjects=int(candidate_subjects),
            seed=int(seed),
        )
        sequences = load_subject_sequences(
            tokenized_root, subject_ids=subject_ids, split=split
        )
        meds = _load_meds_events(meds_root, split=split, subject_ids=subject_ids)
        return sequences, meds, {
            "kind": "tokenized_parquet",
            "root": str(Path(tokenized_root).resolve() / "data" / split),
            "subject_count_loaded": len(sequences),
        }

    binary, boundaries, manifest = _stream_paths(tokenized_root, split)
    if binary.exists() and boundaries.exists() and manifest.exists():
        return _stream_sequences(
            tokenized_root=tokenized_root,
            meds_root=meds_root,
            split=split,
            vocabulary=vocabulary,
            candidate_subjects=int(candidate_subjects),
            seed=int(seed),
        )

    raise FileNotFoundError(
        f"No canonical patient-sequence source is available for split {split!r}. "
        f"Expected tokenized parquet under {Path(tokenized_root).resolve() / 'data' / split}, "
        f"or the lossless packed stream pair {binary} and {boundaries} with {manifest}. "
        "Do not substitute tuning/held_out for train; restore the missing train-side artifacts."
    )


def _select_split_cases_v2(
    *,
    panel: str,
    split: str,
    tokenized_root: Path,
    meds_root: Path,
    vocabulary: SeekVocabulary,
    max_cases: int,
    candidate_subjects: int,
    seed: int,
    minimum_prior_encounters: int,
    transition_grace_hours: float,
) -> tuple[list[dict[str, Any]], dict[int, Any], dict[int, list[dict[str, Any]]], Counter[str], int, dict[str, Any]]:
    if split not in {"train", "tuning"}:
        raise ValueError(f"Supervised baseline construction supports train/tuning, got {split!r}")
    is_long = panel == "long_term_shared"
    if panel not in {*SHORT_PANEL_TYPES, "long_term_shared"}:
        raise ValueError(f"Unsupported panel: {panel}")
    allowed = SHORT_PANEL_TYPES["ambulatory"] if is_long else SHORT_PANEL_TYPES[panel]
    max_horizon = max(LONG_HORIZONS_DAYS if is_long else SHORT_HORIZONS_DAYS)

    sequences, meds, source = _resolved_sequences(
        tokenized_root=tokenized_root,
        meds_root=meds_root,
        split=split,
        vocabulary=vocabulary,
        candidate_subjects=int(candidate_subjects),
        seed=int(seed),
    )
    eligible: dict[int, list[dict[str, Any]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()

    for sequence in sequences:
        subject_id = int(sequence.subject_id)
        rows = meds.get(subject_id, ())
        if not rows:
            exclusions["missing_meds"] += 1
            continue
        try:
            encounters = _attach_case_times(
                find_encounter_cases(sequence, vocabulary=vocabulary), meds_rows=rows
            )
        except ValueError:
            exclusions["encounter_alignment"] += 1
            continue
        death_time = _death_time_v1_1(rows)
        for index_case in encounters:
            if str(index_case.encounter_type).upper() not in allowed:
                continue
            if _prior_completed_count(encounters, index_case=index_case) < int(minimum_prior_encounters):
                exclusions["candidate_insufficient_prior_encounters"] += 1
                continue
            if index_case.target_end_time is None:
                exclusions["candidate_missing_index_end"] += 1
                continue
            index_time = index_case.target_end_time
            if death_time is not None and death_time <= index_time:
                exclusions["candidate_at_or_after_death"] += 1
                continue
            if not _has_ascertainment(
                index_time=index_time,
                timeline_end_time=sequence.timeline_end_time,
                death_time=death_time,
                horizon_days=max_horizon,
            ):
                exclusions["candidate_insufficient_future_ascertainment"] += 1
                continue
            if panel == "ed_discharge":
                transition_end = index_time + timedelta(hours=float(transition_grace_hours))
                if _encounter_start_times(
                    rows,
                    encounter_type="INPATIENT",
                    after=index_time,
                    through=transition_end,
                ):
                    exclusions["candidate_ed_to_inpatient_transition"] += 1
                    continue
            case_id = f"{split}:{subject_id}:future:supervised_v1:{panel}:{int(index_case.encounter_index):05d}"
            eligible[subject_id].append(
                {
                    "evaluation_case_id": case_id,
                    "subject_id": subject_id,
                    "split": split,
                    "panel": panel,
                    "index_encounter_index": int(index_case.encounter_index),
                    "index_encounter_id": index_case.encounter_id,
                    "index_encounter_type": str(index_case.encounter_type),
                    "index_time": index_time,
                    "index_end_token_index": int(index_case.target_end_token_index),
                    "timeline_start_time": sequence.timeline_start_time,
                    "timeline_end_time": sequence.timeline_end_time,
                    "death_time": death_time,
                }
            )

    selected = _select_one_index_per_subject_unbiased(
        eligible,
        panel=panel,
        target_size=int(max_cases),
        seed=int(seed),
    )
    sequence_by_subject = {int(row.subject_id): row for row in sequences}
    for selection_order, case in enumerate(selected):
        sequence = sequence_by_subject[int(case["subject_id"])]
        case["selection_order"] = int(selection_order)
        case["prompt_token_ids"] = list(
            sequence.token_ids[: int(case["index_end_token_index"]) + 1]
        )
        case["prompt_token_count"] = len(case["prompt_token_ids"])
    return selected, sequence_by_subject, meds, exclusions, len(eligible), source


def build_supervised_panel_split(
    *,
    panel: str,
    split: str,
    tokenized_root: Path,
    meds_root: Path,
    vocabulary: SeekVocabulary,
    max_cases: int,
    candidate_subjects: int = _base.DEFAULT_CANDIDATE_SUBJECTS,
    seed: int = _base.DEFAULT_SEED,
    minimum_prior_encounters: int = 3,
    transition_grace_hours: float = 24.0,
) -> dict[str, Any]:
    cases, sequences, meds, exclusions, eligible_subjects, source = _select_split_cases_v2(
        panel=panel,
        split=split,
        tokenized_root=Path(tokenized_root).resolve(),
        meds_root=Path(meds_root).resolve(),
        vocabulary=vocabulary,
        max_cases=int(max_cases),
        candidate_subjects=int(candidate_subjects),
        seed=int(seed),
        minimum_prior_encounters=int(minimum_prior_encounters),
        transition_grace_hours=float(transition_grace_hours),
    )
    outcomes = _base._label_cases(
        panel=panel, cases=cases, sequence_by_subject=sequences, meds=meds
    )
    return {
        "format_version": _base.BASELINE_FORMAT_VERSION,
        "panel": panel,
        "split": split,
        "case_count": len(cases),
        "eligible_subject_count": int(eligible_subjects),
        "candidate_subject_count": min(int(candidate_subjects), len(sequences)),
        "sequence_source": source,
        "exclusion_counts": dict(sorted(exclusions.items())),
        "cases": cases,
        "outcomes": outcomes,
    }
