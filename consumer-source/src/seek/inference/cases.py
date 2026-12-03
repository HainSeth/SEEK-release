"""Build reproducible held-out prompt cases from tokenized and MEDS data."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

from seek.inference.schemas import EncounterCase, SubjectSequence
from seek.inference.vocabulary import SeekVocabulary

DEFAULT_HEADER_CATEGORIES = (
    "department_specialty",
    "chief_complaint",
    "chief_complaint_body_location",
)


def _parquet_paths(root_or_path: Path, *, split: str) -> list[Path]:
    root_or_path = Path(root_or_path)
    if root_or_path.is_file():
        return [root_or_path]
    split_root = root_or_path / "data" / split
    paths = sorted(split_root.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No Parquet shards found for split {split}: {split_root}"
        )
    return paths



def list_subjects(
    tokenized_root_or_path: Path,
    *,
    split: str,
    limit: int = 20,
) -> list[dict[str, object]]:
    """Return a compact subject list for CLI and interactive selection."""

    if limit < 1:
        raise ValueError("limit must be at least one")
    import polars as pl

    paths = _parquet_paths(tokenized_root_or_path, split=split)
    frame = (
        pl.scan_parquet(paths)
        .select(
            "subject_id",
            "split",
            "timeline_start_time",
            "timeline_end_time",
            "sequence_length",
        )
        .sort("subject_id")
        .head(limit)
        .collect()
    )
    return [dict(row) for row in frame.iter_rows(named=True)]



def list_subject_ids(
    tokenized_root_or_path: Path,
    *,
    split: str,
) -> tuple[int, ...]:
    """Return all subject IDs in one tokenized split without loading sequences."""

    import polars as pl

    paths = _parquet_paths(tokenized_root_or_path, split=split)
    frame = (
        pl.scan_parquet(paths)
        .select("subject_id")
        .unique()
        .sort("subject_id")
        .collect()
    )
    return tuple(int(value) for value in frame.get_column("subject_id").to_list())


def sample_subject_ids(root_or_path: Path, *, split: str, limit: int, seed: int) -> tuple[int, ...]:
    """Keep the same seeded SHA-256 order as historical cohorts with bounded memory."""
    import hashlib
    import heapq
    import pyarrow.parquet as pq

    if limit < 1:
        raise ValueError("limit must be positive")
    winners = {}
    for path in _parquet_paths(root_or_path, split=split):
        for batch in pq.ParquetFile(path).iter_batches(columns=["subject_id"], batch_size=65536):
            for subject_id in batch.column(0).to_pylist():
                value = int(subject_id)
                winners[value] = hashlib.sha256(f"{seed}|{value}".encode("utf-8")).digest()
            if len(winners) > limit:
                smallest = heapq.nsmallest(limit, winners, key=lambda x: (winners[x], x))
                winners = {x: winners[x] for x in smallest}
    return tuple(sorted(winners, key=lambda x: (winners[x], x)))


def load_subject_sequences(
    tokenized_root_or_path: Path,
    *,
    subject_ids: Iterable[int],
    split: str,
) -> tuple[SubjectSequence, ...]:
    """Load a deterministic subset of subject sequences in one Parquet scan."""

    import polars as pl

    requested = tuple(sorted({int(value) for value in subject_ids}))
    if not requested:
        return tuple()
    paths = _parquet_paths(tokenized_root_or_path, split=split)
    frame = (
        pl.scan_parquet(paths)
        .filter(pl.col("subject_id").is_in(requested))
        .select(
            "subject_id",
            "split",
            "timeline_start_time",
            "timeline_end_time",
            "sequence_length",
            "token_ids",
        )
        .sort("subject_id")
        .collect()
    )
    found = {int(value) for value in frame.get_column("subject_id").to_list()}
    missing = sorted(set(requested) - found)
    if missing:
        preview = missing[:10]
        raise ValueError(
            f"Missing {len(missing)} requested subject sequences; first values: {preview}"
        )

    sequences: list[SubjectSequence] = []
    for row in frame.iter_rows(named=True):
        token_ids = tuple(int(value) for value in row["token_ids"])
        if int(row["sequence_length"]) != len(token_ids):
            raise ValueError(
                f"sequence_length mismatch for subject {row['subject_id']}: "
                f"{row['sequence_length']} != {len(token_ids)}"
            )
        if str(row["split"]) != split:
            raise ValueError(
                f"Subject {row['subject_id']} belongs to split {row['split']}, not {split}"
            )
        sequences.append(
            SubjectSequence(
                subject_id=int(row["subject_id"]),
                split=str(row["split"]),
                token_ids=token_ids,
                timeline_start_time=row["timeline_start_time"],
                timeline_end_time=row["timeline_end_time"],
            )
        )
    return tuple(sequences)

def load_subject_sequence(
    tokenized_root_or_path: Path,
    *,
    subject_id: int,
    split: str,
) -> SubjectSequence:
    import polars as pl

    paths = _parquet_paths(tokenized_root_or_path, split=split)
    frame = (
        pl.scan_parquet(paths)
        .filter(pl.col("subject_id") == int(subject_id))
        .select(
            "subject_id",
            "split",
            "timeline_start_time",
            "timeline_end_time",
            "sequence_length",
            "token_ids",
        )
        .collect()
    )
    if frame.height != 1:
        raise ValueError(
            f"Expected one tokenized row for subject {subject_id}, found {frame.height}"
        )
    row = frame.row(0, named=True)
    token_ids = tuple(int(value) for value in row["token_ids"])
    if int(row["sequence_length"]) != len(token_ids):
        raise ValueError(
            f"sequence_length mismatch for subject {subject_id}: "
            f"{row['sequence_length']} != {len(token_ids)}"
        )
    if str(row["split"]) != split:
        raise ValueError(f"Subject row belongs to split {row['split']}, not {split}")
    return SubjectSequence(
        subject_id=int(row["subject_id"]),
        split=str(row["split"]),
        token_ids=token_ids,
        timeline_start_time=row["timeline_start_time"],
        timeline_end_time=row["timeline_end_time"],
    )


def _encounter_type(token: str, *, start: bool) -> str:
    prefix = "ENCOUNTER_START//" if start else "ENCOUNTER_END//"
    if not token.startswith(prefix):
        raise ValueError(f"Not a typed encounter token: {token}")
    return token.removeprefix(prefix)


def _matching_end_index(
    token_ids: Sequence[int],
    *,
    start_index: int,
    start_token: str,
    vocabulary: SeekVocabulary,
) -> int | None:
    encounter_type = _encounter_type(start_token, start=True)
    matching_end = f"ENCOUNTER_END//{encounter_type}"
    depth = 1
    for index in range(start_index + 1, len(token_ids)):
        token = vocabulary.token(token_ids[index])
        if token == start_token:
            depth += 1
        elif token == matching_end:
            depth -= 1
            if depth == 0:
                return index
    return None


def find_encounter_cases(
    sequence: SubjectSequence,
    *,
    vocabulary: SeekVocabulary,
    header_categories: Iterable[str] = DEFAULT_HEADER_CATEGORIES,
    require_matching_end: bool = True,
) -> tuple[EncounterCase, ...]:
    allowed_header = set(header_categories)
    cases: list[EncounterCase] = []
    encounter_index = 0

    for start_index, token_id in enumerate(sequence.token_ids):
        if vocabulary.category(token_id) != "encounter_start":
            continue
        start_token = vocabulary.token(token_id)
        encounter_type = _encounter_type(start_token, start=True)
        cutoff = start_index + 1
        while (
            cutoff < len(sequence.token_ids)
            and vocabulary.category(sequence.token_ids[cutoff]) in allowed_header
        ):
            cutoff += 1

        end_index = _matching_end_index(
            sequence.token_ids,
            start_index=start_index,
            start_token=start_token,
            vocabulary=vocabulary,
        )
        if end_index is None:
            if require_matching_end:
                encounter_index += 1
                continue
            end_index = len(sequence.token_ids) - 1

        case_id = (
            f"{sequence.split}:{sequence.subject_id}:encounter:{encounter_index:05d}"
        )
        cases.append(
            EncounterCase(
                evaluation_case_id=case_id,
                subject_id=sequence.subject_id,
                split=sequence.split,
                encounter_index=encounter_index,
                encounter_type=encounter_type,
                encounter_start_token_index=start_index,
                cutoff_token_index_exclusive=cutoff,
                target_end_token_index=end_index,
                prompt_token_ids=tuple(sequence.token_ids[:cutoff]),
                observed_target_token_ids=tuple(sequence.token_ids[cutoff : end_index + 1]),
                timeline_start_time=sequence.timeline_start_time,
                timeline_end_time=sequence.timeline_end_time,
            )
        )
        encounter_index += 1
    return tuple(cases)


def _meds_paths(root_or_path: Path, *, split: str) -> list[Path]:
    root_or_path = Path(root_or_path)
    if root_or_path.is_file():
        return [root_or_path]
    paths = sorted((root_or_path / "data" / split).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No MEDS Parquet shards found for split {split}: {root_or_path}"
        )
    return paths


def attach_meds_encounter_provenance(
    cases: Sequence[EncounterCase],
    *,
    meds_root_or_path: Path,
    strict: bool = True,
) -> tuple[EncounterCase, ...]:
    """Attach exact cutoff/end times and encounter IDs from sorted MEDS rows."""

    if not cases:
        return tuple()
    import polars as pl

    subject_ids = {case.subject_id for case in cases}
    splits = {case.split for case in cases}
    if len(subject_ids) != 1 or len(splits) != 1:
        raise ValueError("MEDS attachment currently expects cases from one subject/split")
    subject_id = next(iter(subject_ids))
    split = next(iter(splits))
    paths = _meds_paths(meds_root_or_path, split=split)
    frame = (
        pl.scan_parquet(paths)
        .filter(pl.col("subject_id") == subject_id)
        .select(
            "subject_id",
            "time",
            "code",
            "event_priority",
            "encounter_id",
            "source_table",
            "source_row_id",
        )
        .sort(
            [
                "time",
                "event_priority",
                "source_table",
                "source_row_id",
                "code",
            ]
        )
        .collect()
    )
    starts = frame.filter(pl.col("code").str.starts_with("ENCOUNTER_START//"))
    if strict and starts.height != len(cases):
        raise ValueError(
            "Tokenized and MEDS encounter counts disagree for subject "
            f"{subject_id}: {len(cases)} != {starts.height}"
        )

    attached: list[EncounterCase] = []
    for case in cases:
        if case.encounter_index >= starts.height:
            if strict:
                raise ValueError(
                    f"No MEDS encounter row for case {case.evaluation_case_id}"
                )
            attached.append(case)
            continue
        start = starts.row(case.encounter_index, named=True)
        expected_code = f"ENCOUNTER_START//{case.encounter_type}"
        if str(start["code"]) != expected_code:
            if strict:
                raise ValueError(
                    "Tokenized and MEDS encounter order disagree for case "
                    f"{case.evaluation_case_id}: {expected_code} != {start['code']}"
                )
            attached.append(case)
            continue

        encounter_id = start["encounter_id"]
        end_code = f"ENCOUNTER_END//{case.encounter_type}"
        ends = frame.filter(
            (pl.col("encounter_id") == encounter_id) & (pl.col("code") == end_code)
        )
        target_end_time = None
        if ends.height:
            target_end_time = ends["time"].min()
        elif strict:
            raise ValueError(
                f"No matching MEDS encounter end for case {case.evaluation_case_id}"
            )

        attached.append(
            replace(
                case,
                encounter_id=(None if encounter_id is None else int(encounter_id)),
                cutoff_time=start["time"],
                target_end_time=target_end_time,
            )
        )
    return tuple(attached)


def load_encounter_cases(
    *,
    tokenized_root_or_path: Path,
    vocabulary: SeekVocabulary,
    subject_id: int,
    split: str,
    meds_root_or_path: Path | None = None,
    strict_meds_alignment: bool = True,
) -> tuple[EncounterCase, ...]:
    sequence = load_subject_sequence(
        tokenized_root_or_path,
        subject_id=subject_id,
        split=split,
    )
    cases = find_encounter_cases(sequence, vocabulary=vocabulary)
    if meds_root_or_path is not None:
        cases = attach_meds_encounter_provenance(
            cases,
            meds_root_or_path=meds_root_or_path,
            strict=strict_meds_alignment,
        )
    return cases


def filter_encounter_cases(
    cases: Sequence[EncounterCase],
    *,
    encounter_types: Iterable[str] | None = None,
    minimum_target_tokens: int | None = None,
    maximum_target_tokens: int | None = None,
) -> tuple[EncounterCase, ...]:
    """Filter encounter cases for CLI selection or evaluation cohort building."""

    allowed_types = None
    if encounter_types is not None:
        allowed_types = {str(value).upper() for value in encounter_types}
    if minimum_target_tokens is not None and minimum_target_tokens < 0:
        raise ValueError("minimum_target_tokens cannot be negative")
    if maximum_target_tokens is not None and maximum_target_tokens < 0:
        raise ValueError("maximum_target_tokens cannot be negative")
    if (
        minimum_target_tokens is not None
        and maximum_target_tokens is not None
        and minimum_target_tokens > maximum_target_tokens
    ):
        raise ValueError(
            "minimum_target_tokens cannot exceed maximum_target_tokens"
        )

    selected: list[EncounterCase] = []
    for case in cases:
        target_tokens = len(case.observed_target_token_ids)
        if allowed_types is not None and case.encounter_type.upper() not in allowed_types:
            continue
        if minimum_target_tokens is not None and target_tokens < minimum_target_tokens:
            continue
        if maximum_target_tokens is not None and target_tokens > maximum_target_tokens:
            continue
        selected.append(case)
    return tuple(selected)


def select_encounter_case(
    cases: Sequence[EncounterCase],
    *,
    encounter_index: int | None = None,
    encounter_id: int | None = None,
) -> EncounterCase:
    """Select one case by patient-relative index or source encounter ID."""

    if (encounter_index is None) == (encounter_id is None):
        raise ValueError(
            "Specify exactly one of encounter_index or encounter_id"
        )

    if encounter_index is not None:
        selected = [
            case for case in cases if case.encounter_index == int(encounter_index)
        ]
        label = f"encounter index {encounter_index}"
        available = [case.encounter_index for case in cases]
    else:
        selected = [
            case for case in cases if case.encounter_id == int(encounter_id)
        ]
        label = f"encounter ID {encounter_id}"
        available = [
            case.encounter_id for case in cases if case.encounter_id is not None
        ]

    if len(selected) == 1:
        return selected[0]
    if not selected:
        raise ValueError(f"No case found for {label}. Available values: {available}")
    raise ValueError(f"Multiple cases unexpectedly matched {label}")
