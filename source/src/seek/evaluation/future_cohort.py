"""Frozen task-specific cohorts for longitudinal SEEK forecasting benchmarks.

The future-forecasting cohorts intentionally do not reuse the encounter-completion
sampling frame.  They share the held-out source population and vocabulary, but
choose one prediction index per subject using task-appropriate prospective
eligibility rules.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from seek.evaluation.progress import ProgressReporter
from seek.inference.cases import (
    find_encounter_cases,
    list_subject_ids,
    load_subject_sequences,
)
from seek.inference.parsing import parse_timeline
from seek.inference.schemas import EncounterCase, SubjectSequence
from seek.inference.vocabulary import SeekVocabulary, sha256_file

FUTURE_COHORT_FORMAT_VERSION = "seek-future-cohort-v1"
FUTURE_TASKS = ("next_encounter", "short_horizon", "disease_risk")
NEXT_ENCOUNTER_SELECTION_POLICIES = (
    "legacy_immediate_start_order_v1",
    "clean_completed_boundary_v1_0_1",
)
CLINICAL_CODE_PREFIXES = {
    "diagnosis": "ICD10CM//",
    "medication": "ATC//",
    "procedure": "CPT//",
    "numeric_lab": "LOINC//",
}


def _stable_hex(*values: Any, seed: int) -> str:
    payload = "|".join(str(value) for value in values)
    return hashlib.sha256(f"{seed}|{payload}".encode("utf-8")).hexdigest()


def _parquet_paths(root_or_path: Path, *, split: str) -> list[Path]:
    root_or_path = Path(root_or_path)
    if root_or_path.is_file():
        return [root_or_path]
    paths = sorted((root_or_path / "data" / split).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No MEDS parquet shards found: {root_or_path / 'data' / split}")
    return paths


def normalize_clinical_code(code: str) -> tuple[str, str] | None:
    """Return the shared future-event family and canonical code.

    ICD-10 diagnosis tokens are factorized during tokenization and reconstructed
    without punctuation by the parser.  MEDS retains dotted source codes, so we
    compact only the ICD suffix to make observed and generated event keys agree.
    """

    text = str(code)
    for family, prefix in CLINICAL_CODE_PREFIXES.items():
        if not text.startswith(prefix):
            continue
        suffix = text.removeprefix(prefix)
        if family == "diagnosis":
            suffix = suffix.replace(".", "")
        return family, f"{prefix}{suffix}"
    return None


def code_matches_outcome(code: str, *, prefixes: Sequence[str], exact_codes: Sequence[str] = ()) -> bool:
    normalized = normalize_clinical_code(code)
    canonical = str(code) if normalized is None else normalized[1]
    compact_exact = {
        (normalize_clinical_code(value) or ("", str(value)))[1]
        for value in exact_codes
    }
    if canonical in compact_exact:
        return True
    for prefix in prefixes:
        normalized_prefix = (normalize_clinical_code(prefix) or ("", str(prefix)))[1]
        if canonical.startswith(normalized_prefix):
            return True
    return False


def _load_meds_events(
    meds_root: Path,
    *,
    split: str,
    subject_ids: Sequence[int],
    progress: ProgressReporter | None = None,
) -> dict[int, list[dict[str, Any]]]:
    import polars as pl

    requested = tuple(sorted({int(value) for value in subject_ids}))
    if not requested:
        return {}
    if progress is not None:
        progress.heartbeat(
            message=f"loading MEDS rows for {len(requested):,} candidate subjects",
            force=True,
        )
    paths = _parquet_paths(meds_root, split=split)
    lazy = (
        pl.scan_parquet(paths)
        .filter(pl.col("subject_id").is_in(requested))
        .select(
            "subject_id",
            "time",
            "code",
            "event_priority",
            "encounter_id",
            "source_table",
            "source_row_id",
        )
        .sort(["subject_id", "time", "event_priority", "source_table", "source_row_id", "code"])
    )
    if progress is None:
        frame = lazy.collect()
    else:
        with progress.phase(f"scanning MEDS events for {len(requested):,} subjects"):
            frame = lazy.collect()
    by_subject: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in frame.iter_rows(named=True):
        by_subject[int(row["subject_id"])].append(dict(row))
    if progress is not None:
        progress.heartbeat(
            message=f"MEDS load complete: {frame.height:,} rows across {len(by_subject):,} subjects",
            force=True,
        )
    return dict(by_subject)


def _attach_case_times(
    cases: Sequence[EncounterCase],
    *,
    meds_rows: Sequence[Mapping[str, Any]],
) -> tuple[EncounterCase, ...]:
    starts = [row for row in meds_rows if str(row.get("code", "")).startswith("ENCOUNTER_START//")]
    if len(starts) != len(cases):
        raise ValueError(f"Tokenized/MEDS encounter count mismatch: {len(cases)} != {len(starts)}")
    attached: list[EncounterCase] = []
    for case, start in zip(cases, starts, strict=True):
        expected = f"ENCOUNTER_START//{case.encounter_type}"
        if str(start.get("code")) != expected:
            raise ValueError(
                f"Tokenized/MEDS encounter order mismatch for {case.evaluation_case_id}: "
                f"{expected} != {start.get('code')}"
            )
        encounter_id = start.get("encounter_id")
        end_code = f"ENCOUNTER_END//{case.encounter_type}"
        end_times = [
            row.get("time")
            for row in meds_rows
            if row.get("encounter_id") == encounter_id and str(row.get("code")) == end_code
        ]
        if not end_times:
            raise ValueError(f"Missing MEDS encounter end for {case.evaluation_case_id}")
        attached.append(
            replace(
                case,
                encounter_id=None if encounter_id is None else int(encounter_id),
                cutoff_time=start.get("time"),
                target_end_time=min(end_times),
            )
        )
    return tuple(attached)


def _death_time(rows: Sequence[Mapping[str, Any]]) -> datetime | None:
    values = [row.get("time") for row in rows if str(row.get("code")) == "[DEATH]" and row.get("time") is not None]
    return min(values) if values else None


def _next_encounter_after_completed_boundary(
    cases: Sequence[EncounterCase],
    *,
    index_case: EncounterCase,
) -> tuple[EncounterCase | None, str | None]:
    """Return the first encounter that truly begins after a clean index boundary.

    The forecast prompt ends at ``index_case.target_end_token_index``.  A valid
    next-encounter forecast therefore requires that no other encounter remains
    structurally open across that token boundary, and that the target encounter
    starts after the boundary in serialized token order.  Equal wall-clock time
    is allowed (zero-day delay) when the next encounter start token follows the
    index encounter end token.
    """

    boundary_token = int(index_case.target_end_token_index)
    index_time = index_case.target_end_time
    if index_time is None:
        return None, "candidate_missing_index_end"

    for other in cases:
        if int(other.encounter_index) == int(index_case.encounter_index):
            continue
        if (
            int(other.encounter_start_token_index) < boundary_token
            and int(other.target_end_token_index) > boundary_token
        ):
            return None, "candidate_open_concurrent_encounter_at_index_end"

    candidates = [
        candidate
        for candidate in cases
        if int(candidate.encounter_start_token_index) > boundary_token
    ]
    if not candidates:
        return None, "candidate_no_next_encounter_after_index_end"

    next_case = min(candidates, key=lambda row: int(row.encounter_start_token_index))
    if next_case.cutoff_time is None or next_case.target_end_time is None:
        return None, "candidate_incomplete_next_encounter"
    if next_case.cutoff_time < index_time:
        return None, "candidate_negative_next_encounter_delay"
    return next_case, None


def _select_next_encounter(
    cases: Sequence[EncounterCase],
    *,
    index_case: EncounterCase,
    policy: str,
) -> tuple[EncounterCase | None, str | None]:
    """Select a next encounter under an explicitly versioned cohort policy."""

    if policy == "legacy_immediate_start_order_v1":
        position = int(index_case.encounter_index)
        if position + 1 >= len(cases):
            return None, "candidate_no_next_encounter"
        next_case = cases[position + 1]
        if next_case.cutoff_time is None or next_case.target_end_time is None:
            return None, "candidate_incomplete_next_encounter"
        return next_case, None
    if policy == "clean_completed_boundary_v1_0_1":
        return _next_encounter_after_completed_boundary(cases, index_case=index_case)
    raise ValueError(f"Unsupported next-encounter selection policy: {policy}")


def _has_ascertainment(
    *,
    index_time: datetime,
    timeline_end_time: datetime | None,
    death_time: datetime | None,
    horizon_days: int,
) -> bool:
    horizon_time = index_time + timedelta(days=int(horizon_days))
    if death_time is not None and death_time <= horizon_time:
        return True
    return timeline_end_time is not None and timeline_end_time >= horizon_time


def _clinical_events_between(
    rows: Sequence[Mapping[str, Any]],
    *,
    start_exclusive: datetime,
    end_inclusive: datetime,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        when = row.get("time")
        if when is None or not (start_exclusive < when <= end_inclusive):
            continue
        normalized = normalize_clinical_code(str(row.get("code", "")))
        if normalized is None:
            continue
        family, code = normalized
        result.append({"time": when, "event_type": family, "code": code, "value": None})
    return result


def _next_encounter_events(
    sequence: SubjectSequence,
    next_case: EncounterCase,
    *,
    vocabulary: SeekVocabulary,
) -> list[dict[str, Any]]:
    parsed = parse_timeline(
        sequence.token_ids[: next_case.target_end_token_index + 1],
        vocabulary=vocabulary,
        mode="prompt",
    )
    rows: list[dict[str, Any]] = []
    for event in parsed.events:
        if event.token_start < next_case.encounter_start_token_index:
            continue
        if event.token_start > next_case.target_end_token_index:
            continue
        if not event.is_valid or event.event_type not in CLINICAL_CODE_PREFIXES:
            continue
        normalized = normalize_clinical_code(event.code)
        if normalized is None:
            continue
        rows.append({
            "event_type": normalized[0],
            "code": normalized[1],
            "value": event.value,
        })
    return rows


def _candidate_subject_ids(
    tokenized_root: Path,
    *,
    split: str,
    candidate_subjects: int,
    seed: int,
) -> tuple[int, ...]:
    all_ids = list_subject_ids(tokenized_root, split=split)
    ranked = sorted(all_ids, key=lambda value: (_stable_hex(value, seed=seed), value))
    return tuple(ranked[: int(candidate_subjects)])


def _select_one_per_subject(
    eligible: Mapping[int, Sequence[dict[str, Any]]],
    *,
    target_size: int,
    seed: int,
    balance_encounter_types: bool,
) -> list[dict[str, Any]]:
    one_each: list[dict[str, Any]] = []
    for subject_id, values in eligible.items():
        if not values:
            continue
        ranked = sorted(
            values,
            key=lambda row: (
                _stable_hex(row["evaluation_case_id"], seed=seed),
                str(row["evaluation_case_id"]),
            ),
        )
        one_each.append(dict(ranked[0]))

    if not balance_encounter_types:
        one_each.sort(key=lambda row: (_stable_hex(row["evaluation_case_id"], seed=seed), row["evaluation_case_id"]))
        return one_each[:target_size]

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in one_each:
        by_type[str(row["index_encounter_type"]).upper()].append(row)
    for values in by_type.values():
        values.sort(key=lambda row: (_stable_hex(row["evaluation_case_id"], seed=seed), row["evaluation_case_id"]))
    ordered_types = sorted(by_type)
    selected: list[dict[str, Any]] = []
    cursor = {name: 0 for name in ordered_types}
    while len(selected) < target_size:
        advanced = False
        for name in ordered_types:
            index = cursor[name]
            if index >= len(by_type[name]):
                continue
            selected.append(by_type[name][index])
            cursor[name] += 1
            advanced = True
            if len(selected) >= target_size:
                break
        if not advanced:
            break
    return selected


def _identity(*, task: str, parameters: Mapping[str, Any], cases: Sequence[Mapping[str, Any]], outcomes: Sequence[Mapping[str, Any]]) -> str:
    canonical = {
        "format_version": FUTURE_COHORT_FORMAT_VERSION,
        "task": task,
        "parameters": dict(parameters),
        "cases": [
            {
                "evaluation_case_id": row["evaluation_case_id"],
                "subject_id": row["subject_id"],
                "index_encounter_index": row["index_encounter_index"],
                "index_time": str(row["index_time"]),
                "prompt_token_count": len(row["prompt_token_ids"]),
                "next_encounter_type": row.get("next_encounter_type"),
                "next_delay_days": row.get("next_delay_days"),
            }
            for row in cases
        ],
        "outcomes": [
            {
                key: row.get(key)
                for key in (
                    "evaluation_case_id", "horizon_days", "event_type", "code", "value",
                    "outcome_name", "label", "status",
                )
            }
            for row in outcomes
        ],
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_future_forecast_cohort(
    *,
    name: str,
    task: str,
    tokenized_root: Path,
    meds_root: Path,
    split: str,
    vocabulary: SeekVocabulary,
    vocabulary_path: Path,
    tokenizer_manifest_path: Path | None,
    target_size: int,
    candidate_subjects: int,
    seed: int,
    minimum_prior_encounters: int,
    horizons_days: Sequence[int] = (),
    outcome_name: str | None = None,
    outcome_code_prefixes: Sequence[str] = (),
    outcome_exact_codes: Sequence[str] = (),
    balance_encounter_types: bool = False,
    require_max_horizon_ascertainment: bool = True,
    next_encounter_selection_policy: str = "legacy_immediate_start_order_v1",
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Build one task-specific held-out future-forecast cohort.

    Selection uses only data available at the index encounter except for an
    explicit follow-up ascertainment requirement.  Disease-risk cases exclude
    prevalent outcome codes at or before the index time.  Death is treated as a
    competing terminal event and therefore supplies outcome ascertainment.
    """

    if task not in FUTURE_TASKS:
        raise ValueError(f"Unsupported future task: {task}")
    if target_size < 1 or candidate_subjects < 1:
        raise ValueError("target_size and candidate_subjects must be positive")
    if minimum_prior_encounters < 0:
        raise ValueError("minimum_prior_encounters cannot be negative")
    if next_encounter_selection_policy not in NEXT_ENCOUNTER_SELECTION_POLICIES:
        raise ValueError(
            "Unsupported next-encounter selection policy: "
            f"{next_encounter_selection_policy!r}; expected one of "
            f"{NEXT_ENCOUNTER_SELECTION_POLICIES}"
        )
    horizons = tuple(sorted({int(value) for value in horizons_days}))
    if task in {"short_horizon", "disease_risk"} and not horizons:
        raise ValueError(f"{task} requires at least one horizon")
    if any(value < 1 for value in horizons):
        raise ValueError("forecast horizons must be positive days")
    if task == "disease_risk" and (not outcome_name or not (outcome_code_prefixes or outcome_exact_codes)):
        raise ValueError("disease_risk requires an outcome name and at least one code rule")

    if progress is None:
        subject_ids = _candidate_subject_ids(
            tokenized_root, split=split, candidate_subjects=candidate_subjects, seed=seed
        )
    else:
        progress.reset(label=f"future-cohort/{task}/load-sequences")
        with progress.phase(f"selecting {candidate_subjects:,} deterministic candidate subjects"):
            subject_ids = _candidate_subject_ids(
                tokenized_root, split=split, candidate_subjects=candidate_subjects, seed=seed
            )
    if progress is None:
        sequences = load_subject_sequences(tokenized_root, subject_ids=subject_ids, split=split)
    else:
        with progress.phase(f"loading {len(subject_ids):,} subject token sequences"):
            sequences = load_subject_sequences(tokenized_root, subject_ids=subject_ids, split=split)
    meds = _load_meds_events(
        meds_root, split=split, subject_ids=subject_ids, progress=progress
    )

    eligible: dict[int, list[dict[str, Any]]] = defaultdict(list)
    exclusion_counts: Counter[str] = Counter()
    max_horizon = max(horizons) if horizons else None

    # Eligibility intentionally stores only lightweight index metadata. Full
    # token prefixes and outcome rows are materialized *after* one deterministic
    # case per subject has been selected; otherwise a large disease-risk
    # candidate pool can retain hundreds of thousands of redundant prefix copies.
    if progress is not None:
        progress.reset(label=f"future-cohort/{task}/eligibility")
    for sequence_index, sequence in enumerate(sequences, start=1):
        rows = meds.get(sequence.subject_id, [])
        if not rows:
            exclusion_counts["missing_meds"] += 1
            continue
        raw_cases = find_encounter_cases(sequence, vocabulary=vocabulary)
        try:
            cases = _attach_case_times(raw_cases, meds_rows=rows)
        except ValueError:
            exclusion_counts["encounter_alignment"] += 1
            continue
        death = _death_time(rows)
        eligible_before_subject = len(eligible.get(sequence.subject_id, ()))
        for index_case in cases:
            if index_case.target_end_time is None:
                exclusion_counts["candidate_missing_index_end"] += 1
                continue
            if index_case.encounter_index < minimum_prior_encounters:
                exclusion_counts["candidate_insufficient_prior_encounters"] += 1
                continue
            index_time = index_case.target_end_time
            if task == "next_encounter":
                next_case, next_exclusion = _select_next_encounter(
                    cases,
                    index_case=index_case,
                    policy=next_encounter_selection_policy,
                )
                if next_case is None:
                    exclusion_counts[next_exclusion or "candidate_no_next_encounter"] += 1
                    continue
            elif max_horizon is not None and require_max_horizon_ascertainment:
                if not _has_ascertainment(
                    index_time=index_time,
                    timeline_end_time=sequence.timeline_end_time,
                    death_time=death,
                    horizon_days=max_horizon,
                ):
                    exclusion_counts["candidate_insufficient_future_ascertainment"] += 1
                    continue

            if task == "disease_risk":
                prevalent = any(
                    row.get("time") is not None
                    and row["time"] <= index_time
                    and code_matches_outcome(
                        str(row.get("code", "")),
                        prefixes=outcome_code_prefixes,
                        exact_codes=outcome_exact_codes,
                    )
                    for row in rows
                )
                if prevalent:
                    exclusion_counts["candidate_prevalent_outcome"] += 1
                    continue

            case_id = f"{split}:{sequence.subject_id}:future:{task}:{index_case.encounter_index:05d}"
            case_record: dict[str, Any] = {
                "evaluation_case_id": case_id,
                "subject_id": sequence.subject_id,
                "split": split,
                "index_encounter_index": index_case.encounter_index,
                "index_encounter_id": index_case.encounter_id,
                "index_encounter_type": index_case.encounter_type,
                "index_time": index_time,
                "index_end_token_index": index_case.target_end_token_index,
                "timeline_start_time": sequence.timeline_start_time,
                "timeline_end_time": sequence.timeline_end_time,
                "death_time": death,
                "next_encounter_index": None,
                "next_encounter_id": None,
                "next_encounter_type": None,
                "next_encounter_start_time": None,
                "next_encounter_end_time": None,
                "next_delay_days": None,
            }
            if task == "next_encounter":
                # ``next_case`` was selected above under the explicit cohort
                # policy.  Persist its encounter index so materialization does
                # not accidentally fall back to positional ``index + 1``.
                assert next_case is not None
                delay = (next_case.cutoff_time - index_time).total_seconds() / 86400.0
                if next_encounter_selection_policy == "clean_completed_boundary_v1_0_1" and delay < 0:
                    raise AssertionError(
                        f"Corrected next-encounter policy produced negative delay for {case_id}: {delay}"
                    )
                case_record.update(
                    {
                        "next_encounter_index": next_case.encounter_index,
                        "next_encounter_id": next_case.encounter_id,
                        "next_encounter_type": next_case.encounter_type,
                        "next_encounter_start_time": next_case.cutoff_time,
                        "next_encounter_end_time": next_case.target_end_time,
                        "next_delay_days": delay,
                    }
                )
            eligible[sequence.subject_id].append(case_record)

        if len(eligible.get(sequence.subject_id, ())) == eligible_before_subject:
            exclusion_counts["subject_no_eligible_index"] += 1

        if progress is not None:
            progress.progress(
                sequence_index,
                len(sequences),
                message=f"eligible subjects={len(eligible):,}",
            )

    selected = _select_one_per_subject(
        eligible,
        target_size=target_size,
        seed=seed,
        balance_encounter_types=balance_encounter_types,
    )
    if len(selected) < target_size:
        raise ValueError(
            f"Future cohort shortfall for {task}: selected {len(selected)} / {target_size}; "
            "increase candidate_subjects or relax prospective eligibility"
        )

    sequence_by_subject = {int(sequence.subject_id): sequence for sequence in sequences}
    outcomes: list[dict[str, Any]] = []
    if progress is not None:
        progress.reset(label=f"future-cohort/{task}/materialize-selected")
    for order, case_record in enumerate(selected):
        subject_id = int(case_record["subject_id"])
        sequence = sequence_by_subject[subject_id]
        rows = meds[subject_id]
        raw_cases = find_encounter_cases(sequence, vocabulary=vocabulary)
        cases = _attach_case_times(raw_cases, meds_rows=rows)
        index_position = int(case_record["index_encounter_index"])
        index_case = cases[index_position]
        if int(index_case.target_end_token_index) != int(case_record["index_end_token_index"]):
            raise AssertionError(
                f"Selected index encounter changed during materialization: {case_record['evaluation_case_id']}"
            )
        index_time = case_record["index_time"]
        case_id = str(case_record["evaluation_case_id"])
        case_record["selection_order"] = order
        case_record["prompt_token_ids"] = list(
            sequence.token_ids[: int(case_record["index_end_token_index"]) + 1]
        )
        case_record["prompt_token_count"] = len(case_record["prompt_token_ids"])

        if task == "next_encounter":
            next_index = int(case_record["next_encounter_index"])
            next_matches = [case for case in cases if int(case.encounter_index) == next_index]
            if len(next_matches) != 1:
                raise AssertionError(
                    f"Selected next encounter changed during materialization: {case_id}; "
                    f"encounter_index={next_index}, matches={len(next_matches)}"
                )
            next_case = next_matches[0]
            if int(next_case.encounter_start_token_index) <= int(case_record["index_end_token_index"]):
                if next_encounter_selection_policy == "clean_completed_boundary_v1_0_1":
                    raise AssertionError(
                        f"Corrected next encounter does not begin after prompt boundary: {case_id}"
                    )
            for event in _next_encounter_events(sequence, next_case, vocabulary=vocabulary):
                outcomes.append(
                    {
                        "evaluation_case_id": case_id,
                        "horizon_days": None,
                        "outcome_name": "next_encounter_clinical_event",
                        "label": 1,
                        "status": "observed",
                        **event,
                    }
                )
        elif task == "short_horizon":
            for horizon in horizons:
                end = index_time + timedelta(days=horizon)
                seen: set[tuple[str, str, str | None]] = set()
                for event in _clinical_events_between(
                    rows, start_exclusive=index_time, end_inclusive=end
                ):
                    key = (event["event_type"], event["code"], event["value"])
                    if key in seen:
                        continue
                    seen.add(key)
                    outcomes.append(
                        {
                            "evaluation_case_id": case_id,
                            "horizon_days": horizon,
                            "outcome_name": "clinical_event",
                            "label": 1,
                            "status": "observed",
                            "event_type": event["event_type"],
                            "code": event["code"],
                            "value": event["value"],
                        }
                    )
        else:
            death = case_record.get("death_time")
            outcome_times = [
                row.get("time")
                for row in rows
                if row.get("time") is not None
                and row["time"] > index_time
                and code_matches_outcome(
                    str(row.get("code", "")),
                    prefixes=outcome_code_prefixes,
                    exact_codes=outcome_exact_codes,
                )
            ]
            first_outcome = min(outcome_times) if outcome_times else None
            for horizon in horizons:
                end = index_time + timedelta(days=horizon)
                if first_outcome is not None and first_outcome <= end:
                    label, status = 1, "incident_event"
                elif death is not None and index_time < death <= end:
                    label, status = 0, "competing_death"
                elif sequence.timeline_end_time is not None and sequence.timeline_end_time >= end:
                    label, status = 0, "event_free"
                else:
                    label, status = None, "censored"
                outcomes.append(
                    {
                        "evaluation_case_id": case_id,
                        "horizon_days": horizon,
                        "outcome_name": outcome_name,
                        "label": label,
                        "status": status,
                        "event_type": "diagnosis",
                        "code": "|".join(outcome_code_prefixes or outcome_exact_codes),
                        "value": None,
                        "outcome_time": first_outcome,
                    }
                )
        if progress is not None:
            progress.progress(
                order + 1,
                len(selected),
                message=f"case={case_id}; outcome rows={len(outcomes):,}",
            )

    parameters = {
        "task": task,
        "split": split,
        "target_size": target_size,
        "candidate_subjects": candidate_subjects,
        "seed": seed,
        "minimum_prior_encounters": minimum_prior_encounters,
        "horizons_days": list(horizons),
        "outcome_name": outcome_name,
        "outcome_code_prefixes": list(outcome_code_prefixes),
        "outcome_exact_codes": list(outcome_exact_codes),
        "balance_encounter_types": bool(balance_encounter_types),
        "require_max_horizon_ascertainment": bool(require_max_horizon_ascertainment),
    }
    if (
        task == "next_encounter"
        and next_encounter_selection_policy != "legacy_immediate_start_order_v1"
    ):
        parameters["next_encounter_selection_policy"] = next_encounter_selection_policy
    identity = _identity(task=task, parameters=parameters, cases=selected, outcomes=outcomes)
    type_counts = Counter(str(row["index_encounter_type"]) for row in selected)
    horizon_status: dict[str, Counter[str]] = defaultdict(Counter)
    if task == "disease_risk":
        for row in outcomes:
            horizon_status[str(row["horizon_days"])][str(row["status"])] += 1
    event_row_counts: Counter[str] = Counter()
    event_case_sets: dict[str, set[str]] = defaultdict(set)
    for row in outcomes:
        if row.get("event_type"):
            family = str(row["event_type"])
            event_row_counts[family] += 1
            event_case_sets[family].add(str(row["evaluation_case_id"]))
    event_case_counts = {family: len(values) for family, values in event_case_sets.items()}
    label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    if task == "disease_risk":
        for row in outcomes:
            if row.get("horizon_days") is not None:
                label = "positive" if row.get("label") == 1 else "negative" if row.get("label") == 0 else "censored"
                label_counts[str(row["horizon_days"])][label] += 1

    candidate_index_exclusions, subject_exclusions = _split_exclusion_counts(exclusion_counts)

    return {
        "format_version": FUTURE_COHORT_FORMAT_VERSION,
        "name": name,
        "task": task,
        "cohort_identity": identity,
        "parameters": parameters,
        "case_count": len(selected),
        "subject_count": len({int(row["subject_id"]) for row in selected}),
        "source_candidate_subject_count": len(subject_ids),
        "eligible_subject_count": len(eligible),
        "index_encounter_type_counts": dict(sorted(type_counts.items())),
        "horizon_status_counts": {key: dict(sorted(value.items())) for key, value in sorted(horizon_status.items())},
        "horizon_label_counts": {key: dict(sorted(value.items())) for key, value in sorted(label_counts.items())},
        "candidate_index_exclusion_counts": candidate_index_exclusions,
        "subject_exclusion_counts": subject_exclusions,
        "clinical_event_family_case_coverage": dict(sorted(event_case_counts.items())),
        "clinical_event_family_rows": dict(sorted(event_row_counts.items())),
        "vocabulary": {"path": str(vocabulary_path), "sha256": sha256_file(vocabulary_path)},
        "tokenizer_manifest": None if tokenizer_manifest_path is None else {
            "path": str(tokenizer_manifest_path), "sha256": sha256_file(tokenizer_manifest_path)
        },
        "cases": selected,
        "outcomes": outcomes,
    }


def _split_exclusion_counts(counts: Mapping[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    """Split candidate-index rejections from subject-level exclusions.

    Candidate-index counters can exceed the number of subjects because one
    subject can contribute multiple rejected prediction indices.
    """
    candidate: dict[str, int] = {}
    subject: dict[str, int] = {}
    for key, value in counts.items():
        target = candidate if str(key).startswith("candidate_") else subject
        target[str(key)] = int(value)
    return dict(sorted(candidate.items())), dict(sorted(subject.items()))


def normalize_future_cohort_audit_fields(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize v0.20 audit metadata without changing cohort identity/data."""
    normalized = dict(manifest)
    legacy = normalized.pop("exclusion_counts", None)
    if legacy is not None:
        candidate, subject = _split_exclusion_counts(legacy)
        normalized.setdefault("candidate_index_exclusion_counts", candidate)
        normalized.setdefault("subject_exclusion_counts", subject)
    normalized.setdefault("candidate_index_exclusion_counts", {})
    normalized.setdefault("subject_exclusion_counts", {})
    return normalized


def _future_cohort_summary_lines(manifest: Mapping[str, Any]) -> list[str]:
    lines = [
        f"# SEEK future forecast cohort: {manifest['name']}", "",
        f"- Task: `{manifest['task']}`",
        f"- Cohort identity: `{manifest['cohort_identity']}`",
        f"- Cases/subjects: {manifest['case_count']} / {manifest['subject_count']}",
        f"- Eligible subjects before deterministic sampling: {manifest['eligible_subject_count']}",
        "", "## Prospective selection contract", "",
        "```json", json.dumps(manifest["parameters"], indent=2, sort_keys=True), "```", "",
        "## Index encounter distribution", "",
    ]
    for key, value in manifest.get("index_encounter_type_counts", {}).items():
        lines.append(f"- `{key}`: {value}")
    if manifest.get("horizon_status_counts"):
        lines.extend(["", "## Horizon ascertainment", ""])
        for horizon, values in manifest["horizon_status_counts"].items():
            lines.append(f"- {horizon} days: {values}")
    if manifest.get("horizon_label_counts"):
        lines.extend(["", "## Outcome labels", ""])
        for horizon, values in manifest["horizon_label_counts"].items():
            lines.append(f"- {horizon} days: {values}")
    if manifest.get("clinical_event_family_case_coverage"):
        lines.extend(["", "## Clinical family case coverage", ""])
        for family, count in manifest["clinical_event_family_case_coverage"].items():
            lines.append(f"- `{family}`: {count} cases")
    if manifest.get("candidate_index_exclusion_counts"):
        lines.extend(["", "## Candidate-index exclusions", ""])
        lines.append(
            "These count rejected candidate prediction indices, not unique subjects; "
            "multiple rejections may come from the same subject."
        )
        for reason, count in manifest["candidate_index_exclusion_counts"].items():
            lines.append(f"- `{reason}`: {count}")
    if manifest.get("subject_exclusion_counts"):
        lines.extend(["", "## Subject exclusions", ""])
        for reason, count in manifest["subject_exclusion_counts"].items():
            lines.append(f"- `{reason}`: {count}")
    return lines


def migrate_future_cohort_audit_metadata(path: Path) -> bool:
    """Persist v0.20.2 audit labels in-place; parquet payloads stay untouched."""
    root = Path(path).resolve()
    if root.is_file():
        root = root.parent
    manifest_path = root / "future_cohort_manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    normalized = normalize_future_cohort_audit_fields(raw)
    changed = normalized != raw
    if changed:
        manifest_path.write_text(
            json.dumps(normalized, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        (root / "summary.md").write_text(
            "\n".join(_future_cohort_summary_lines(normalized)) + "\n",
            encoding="utf-8",
        )
    return changed


def write_future_forecast_cohort(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cases = [dict(row) for row in result["cases"]]
    outcomes = [dict(row) for row in result["outcomes"]]
    case_path = root / "future_cohort.parquet"
    outcome_path = root / "future_outcomes.parquet"
    pl.DataFrame(cases, infer_schema_length=None).write_parquet(case_path, compression="zstd", statistics=True)
    if outcomes:
        pl.DataFrame(outcomes, infer_schema_length=None).write_parquet(outcome_path, compression="zstd", statistics=True)
    else:
        pl.DataFrame({"evaluation_case_id": []}).write_parquet(outcome_path, compression="zstd")
    manifest = {key: value for key, value in result.items() if key not in {"cases", "outcomes"}}
    manifest["files"] = {"cases": case_path.name, "outcomes": outcome_path.name, "summary": "summary.md"}
    manifest_path = root / "future_cohort_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")

    summary_path = root / "summary.md"
    summary_path.write_text(
        "\n".join(_future_cohort_summary_lines(manifest)) + "\n", encoding="utf-8"
    )
    return {"manifest": manifest_path, "cases": case_path, "outcomes": outcome_path, "summary": summary_path}


def load_future_forecast_cohort(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import polars as pl

    root = Path(path).resolve()
    if root.is_file():
        root = root.parent
    manifest_path = root / "future_cohort_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Not a SEEK future cohort: {root}")
    manifest = normalize_future_cohort_audit_fields(
        json.loads(manifest_path.read_text(encoding="utf-8"))
    )
    cases = pl.read_parquet(root / manifest["files"]["cases"]).sort("selection_order").to_dicts()
    outcomes = pl.read_parquet(root / manifest["files"]["outcomes"]).to_dicts()
    if len(cases) != int(manifest["case_count"]):
        raise ValueError("Future cohort case-count mismatch")
    return manifest, cases, outcomes
