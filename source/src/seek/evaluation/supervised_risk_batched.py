"""Memory-bounded train-split cohort construction for supervised risk baselines.

The qualification builder loads all requested tokenized sequences and MEDS rows
at once. This module instead scans train subjects in bounded batches. It supports
both the historical one-index-per-subject policy and a Curiosity-aligned
``all_eligible`` policy that retains every eligible prediction boundary before a
deterministic global history cap is applied.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

from seek.evaluation import supervised_risk_baseline as _base
from seek.evaluation.future_cohort import _attach_case_times, _load_meds_events, _stable_hex
from seek.evaluation.shared_future_panel import (
    LONG_HORIZONS_DAYS,
    SHORT_HORIZONS_DAYS,
    SHORT_PANEL_TYPES,
    _death_time_v1_1,
    _encounter_start_times,
    _has_ascertainment,
    _prior_completed_count,
)
from seek.inference.cases import find_encounter_cases, list_subject_ids, load_subject_sequences
from seek.inference.vocabulary import SeekVocabulary

HISTORY_POLICIES = ("one_per_subject", "all_eligible")


def _ranked_subject_ids(
    tokenized_root: Path,
    *,
    split: str,
    candidate_subjects: int,
    seed: int,
) -> tuple[int, ...]:
    ids = list_subject_ids(tokenized_root, split=split)
    ranked = sorted(
        (int(value) for value in ids),
        key=lambda value: (_stable_hex(value, seed=int(seed)), value),
    )
    return tuple(ranked[: int(candidate_subjects)])


def _eligible_subject_cases(
    *,
    panel: str,
    sequence: Any,
    rows: list[dict[str, Any]],
    vocabulary: SeekVocabulary,
    minimum_prior_encounters: int,
    transition_grace_hours: float,
    exclusions: Counter[str],
) -> list[dict[str, Any]]:
    """Return every eligible prediction boundary for one train subject."""
    subject_id = int(sequence.subject_id)
    if not rows:
        exclusions["missing_meds"] += 1
        return []
    try:
        encounters = _attach_case_times(
            find_encounter_cases(sequence, vocabulary=vocabulary),
            meds_rows=rows,
        )
    except ValueError:
        exclusions["encounter_alignment"] += 1
        return []

    is_long = panel == "long_term_shared"
    allowed = SHORT_PANEL_TYPES["ambulatory"] if is_long else SHORT_PANEL_TYPES[panel]
    max_horizon = max(LONG_HORIZONS_DAYS if is_long else SHORT_HORIZONS_DAYS)
    death_time = _death_time_v1_1(rows)
    eligible: list[dict[str, Any]] = []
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
        eligible.append(
            {
                "evaluation_case_id": (
                    f"train:{subject_id}:future:supervised_v2:{panel}:"
                    f"{int(index_case.encounter_index):05d}"
                ),
                "subject_id": subject_id,
                "split": "train",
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
    return eligible


def _select_subject_case(
    *,
    panel: str,
    sequence: Any,
    rows: list[dict[str, Any]],
    vocabulary: SeekVocabulary,
    minimum_prior_encounters: int,
    transition_grace_hours: float,
    seed: int,
    exclusions: Counter[str],
) -> dict[str, Any] | None:
    """Compatibility helper implementing the original one-history policy."""
    eligible = _eligible_subject_cases(
        panel=panel,
        sequence=sequence,
        rows=rows,
        vocabulary=vocabulary,
        minimum_prior_encounters=int(minimum_prior_encounters),
        transition_grace_hours=float(transition_grace_hours),
        exclusions=exclusions,
    )
    if not eligible:
        return None
    subject_id = int(sequence.subject_id)
    return min(
        eligible,
        key=lambda row: (
            _stable_hex(
                subject_id,
                row.get("index_encounter_id"),
                row.get("index_encounter_type"),
                row.get("index_time"),
                seed=int(seed),
            ),
            str(row["evaluation_case_id"]),
        ),
    )


def _history_rank(row: dict[str, Any], *, panel: str, seed: int) -> tuple[str, int, int]:
    """Deterministic patient/history ordering used only when a global cap binds."""
    return (
        _stable_hex(
            "history",
            panel,
            int(row["subject_id"]),
            row.get("index_encounter_id"),
            row.get("index_time"),
            seed=int(seed),
        ),
        int(row["subject_id"]),
        int(row["index_encounter_index"]),
    )


def build_supervised_panel_split_batched(
    *,
    panel: str,
    tokenized_root: Path,
    meds_root: Path,
    vocabulary: SeekVocabulary,
    max_cases: int,
    candidate_subjects: int,
    seed: int,
    minimum_prior_encounters: int = 3,
    transition_grace_hours: float = 24.0,
    subject_batch_size: int = 2500,
    history_policy: str = "one_per_subject",
) -> dict[str, Any]:
    """Build a train-split panel without loading the full population at once.

    ``history_policy='all_eligible'`` retains all task-eligible prediction
    boundaries for each patient. The caller must then use a patient-grouped
    fit/validation split; this function deliberately does not split patients.
    """
    if panel not in {*SHORT_PANEL_TYPES, "long_term_shared"}:
        raise ValueError(f"Unsupported panel: {panel}")
    if history_policy not in HISTORY_POLICIES:
        raise ValueError(
            f"Unsupported history_policy={history_policy!r}; choices={HISTORY_POLICIES}"
        )
    tokenized_root = Path(tokenized_root).resolve()
    meds_root = Path(meds_root).resolve()
    subject_ids = _ranked_subject_ids(
        tokenized_root,
        split="train",
        candidate_subjects=int(candidate_subjects),
        seed=int(seed),
    )
    if not subject_ids:
        raise ValueError("No train subjects are available")

    batch_size = max(1, int(subject_batch_size))
    exclusions: Counter[str] = Counter()
    selected_cases: list[dict[str, Any]] = []
    selected_outcomes: list[dict[str, Any]] = []
    eligible_subjects: set[int] = set()
    eligible_histories_seen = 0
    total_batches = (len(subject_ids) + batch_size - 1) // batch_size
    print(
        f"[supervised-cohort] {panel}: {len(subject_ids):,} candidate train subjects "
        f"in {total_batches:,} batches of <= {batch_size:,}; "
        f"history_policy={history_policy}",
        flush=True,
    )

    for batch_index, start in enumerate(range(0, len(subject_ids), batch_size), start=1):
        batch_ids = subject_ids[start : start + batch_size]
        sequences = load_subject_sequences(
            tokenized_root,
            subject_ids=batch_ids,
            split="train",
        )
        meds = _load_meds_events(meds_root, split="train", subject_ids=batch_ids)
        sequence_by_subject = {int(sequence.subject_id): sequence for sequence in sequences}
        batch_cases: list[dict[str, Any]] = []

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
                exclusions=exclusions,
            )
            if not eligible:
                continue
            eligible_subjects.add(subject_id)
            eligible_histories_seen += len(eligible)
            if history_policy == "one_per_subject":
                chosen = min(
                    eligible,
                    key=lambda row: (
                        _stable_hex(
                            subject_id,
                            row.get("index_encounter_id"),
                            row.get("index_encounter_type"),
                            row.get("index_time"),
                            seed=int(seed),
                        ),
                        str(row["evaluation_case_id"]),
                    ),
                )
                eligible = [chosen]
            for case in eligible:
                case["prompt_token_ids"] = list(
                    sequence.token_ids[: int(case["index_end_token_index"]) + 1]
                )
                case["prompt_token_count"] = len(case["prompt_token_ids"])
                batch_cases.append(case)

        if batch_cases:
            batch_outcomes = _base._label_cases(
                panel=panel,
                cases=batch_cases,
                sequence_by_subject=sequence_by_subject,
                meds=meds,
            )
            selected_cases.extend(batch_cases)
            selected_outcomes.extend(batch_outcomes)

        print(
            f"[supervised-cohort] {panel}: batch {batch_index:,}/{total_batches:,} "
            f"subjects={len(batch_ids):,} "
            f"eligible_subjects_so_far={len(eligible_subjects):,} "
            f"eligible_histories_so_far={eligible_histories_seen:,} "
            f"retained_histories_so_far={len(selected_cases):,}",
            flush=True,
        )
        del sequences, meds, sequence_by_subject, batch_cases

    if history_policy == "one_per_subject":
        selected_cases.sort(
            key=lambda row: (
                _stable_hex(
                    "subject",
                    panel,
                    int(row["subject_id"]),
                    seed=int(seed),
                ),
                int(row["subject_id"]),
            )
        )
    else:
        selected_cases.sort(key=lambda row: _history_rank(row, panel=panel, seed=int(seed)))

    selected_cases = selected_cases[: int(max_cases)]
    keep_ids = {str(row["evaluation_case_id"]) for row in selected_cases}
    selected_outcomes = [
        row
        for row in selected_outcomes
        if str(row.get("evaluation_case_id")) in keep_ids
    ]
    for order, case in enumerate(selected_cases):
        case["selection_order"] = int(order)

    retained_subject_count = len({int(row["subject_id"]) for row in selected_cases})
    print(
        f"[supervised-cohort] {panel}: complete; selected {len(selected_cases):,} "
        f"train histories from {retained_subject_count:,} subjects "
        f"({eligible_histories_seen:,} eligible histories observed)",
        flush=True,
    )
    return {
        "format_version": _base.BASELINE_FORMAT_VERSION,
        "panel": panel,
        "split": "train",
        "case_count": len(selected_cases),
        "eligible_subject_count": len(eligible_subjects),
        "eligible_history_count": int(eligible_histories_seen),
        "retained_subject_count": retained_subject_count,
        "candidate_subject_count": len(subject_ids),
        "history_policy": history_policy,
        "exclusion_counts": dict(sorted(exclusions.items())),
        "cases": selected_cases,
        "outcomes": selected_outcomes,
        "sequence_source": {
            "kind": "tokenized_parquet_batched",
            "root": str(tokenized_root / "data/train"),
            "subject_batch_size": batch_size,
            "history_policy": history_policy,
        },
    }
