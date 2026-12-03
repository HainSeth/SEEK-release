"""Shared multi-outcome future panels for SEEK Evaluation v1.1.

This module intentionally lives beside, rather than inside, the frozen v1.0.x
``future_cohort`` implementation. A v1.1 panel is a reusable set of patient
prediction boundaries whose simulated futures can answer multiple prespecified
clinical questions.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.evaluation.future_cohort import (
    _attach_case_times,
    _candidate_subject_ids,
    _load_meds_events,
    _stable_hex,
    code_matches_outcome,
)
from seek.inference.cases import find_encounter_cases, load_subject_sequences
from seek.inference.vocabulary import SeekVocabulary, sha256_file

SHARED_FUTURE_PANEL_FORMAT_VERSION = "seek-shared-future-panel-v1"
SHORT_HORIZONS_DAYS = (30, 60, 90)
LONG_HORIZONS_DAYS = (730, 1825, 3650)
DEFAULT_SHORT_PANEL_SIZE = 2048
DEFAULT_LONG_PANEL_SIZE = 6144
DEFAULT_ROLLOUTS_PER_CASE = 32
SUBJECT_SAMPLING_POLICY = "two_stage_subject_independent_v1"

SHORT_PANEL_TYPES: dict[str, frozenset[str]] = {
    "inpatient_discharge": frozenset({"INPATIENT"}),
    "ed_discharge": frozenset({"EMERGENCY"}),
    "ambulatory": frozenset({"AMBULATORY", "OUTPATIENT", "WELLNESS"}),
}

LONG_OUTCOMES: dict[str, tuple[str, ...]] = {
    "type_2_diabetes": ("ICD10CM//E11",),
    "heart_failure": ("ICD10CM//I50",),
    "ckd_stage3_plus": (
        "ICD10CM//N183",
        "ICD10CM//N184",
        "ICD10CM//N185",
        "ICD10CM//N186",
    ),
    "major_ascvd_event": (
        "ICD10CM//I21",
        "ICD10CM//I22",
        "ICD10CM//I63",
    ),
}


@dataclass(frozen=True, slots=True)
class EventOutcome:
    outcome_name: str
    event_types: tuple[str, ...]
    grace_hours: float = 0.0


def _death_time_v1_1(rows: Sequence[Mapping[str, Any]]) -> datetime | None:
    """Return MEDS death time while accepting historical token-space spelling."""

    values = [
        row.get("time")
        for row in rows
        if str(row.get("code", "")) in {"MEDS_DEATH", "[DEATH]"}
        and row.get("time") is not None
    ]
    return min(values) if values else None


def _has_ascertainment(
    *,
    index_time: datetime,
    timeline_end_time: datetime | None,
    death_time: datetime | None,
    horizon_days: int,
) -> bool:
    end = index_time + timedelta(days=int(horizon_days))
    if death_time is not None and index_time < death_time <= end:
        return True
    return timeline_end_time is not None and timeline_end_time >= end


def _prior_completed_count(cases: Sequence[Any], *, index_case: Any) -> int:
    """Count encounters completed before the index encounter begins."""

    index_start = index_case.cutoff_time
    if index_start is None:
        return 0
    return sum(
        1
        for other in cases
        if int(other.encounter_index) != int(index_case.encounter_index)
        and other.target_end_time is not None
        and other.target_end_time <= index_start
    )


def _select_one_index_per_subject_unbiased(
    eligible: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    panel: str,
    target_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select one index per subject, then sample subjects independently.

    The two hashes intentionally use different sampling stages.  Reusing the
    minimum per-index hash to rank subjects would give subjects with many
    eligible encounters more chances to enter the cohort and would therefore
    bias the cohort toward high-utilization patients.
    """

    one_per_subject: list[dict[str, Any]] = []
    for subject_id, candidates in eligible.items():
        if not candidates:
            continue
        selected = min(
            candidates,
            key=lambda row: (
                _stable_hex(
                    int(subject_id),
                    row.get("index_encounter_id"),
                    row.get("index_encounter_type"),
                    row.get("index_time"),
                    seed=int(seed),
                ),
                str(row.get("evaluation_case_id")),
            ),
        )
        one_per_subject.append(dict(selected))

    one_per_subject.sort(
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
    return one_per_subject[: int(target_size)]


def _encounter_start_times(
    rows: Sequence[Mapping[str, Any]],
    *,
    encounter_type: str,
    after: datetime,
    through: datetime,
) -> list[datetime]:
    prefix = f"ENCOUNTER_START//{str(encounter_type).upper()}"
    return sorted(
        row["time"]
        for row in rows
        if row.get("time") is not None
        and after < row["time"] <= through
        and str(row.get("code", "")) == prefix
    )


def _first_short_event_time(
    rows: Sequence[Mapping[str, Any]],
    *,
    index_time: datetime,
    horizon_days: int,
    event_types: Sequence[str],
    grace_hours: float = 0.0,
) -> datetime | None:
    start = index_time + timedelta(hours=float(grace_hours))
    end = index_time + timedelta(days=int(horizon_days))
    values: list[datetime] = []
    for encounter_type in event_types:
        values.extend(
            _encounter_start_times(
                rows,
                encounter_type=encounter_type,
                after=start,
                through=end,
            )
        )
    return min(values) if values else None


def _label_event_outcome(
    *,
    event_time: datetime | None,
    index_time: datetime,
    horizon_days: int,
    death_time: datetime | None,
    timeline_end_time: datetime | None,
) -> tuple[int | None, str]:
    """Label a prospective event with death treated as a competing terminal event."""

    end = index_time + timedelta(days=int(horizon_days))
    if event_time is not None and event_time <= end:
        if death_time is None or event_time <= death_time:
            return 1, "observed_event"
    if death_time is not None and index_time < death_time <= end:
        return 0, "competing_death"
    if timeline_end_time is not None and timeline_end_time >= end:
        return 0, "event_free"
    return None, "censored"


def _first_disease_time(
    rows: Sequence[Mapping[str, Any]],
    *,
    index_time: datetime,
    prefixes: Sequence[str],
) -> datetime | None:
    values = [
        row["time"]
        for row in rows
        if row.get("time") is not None
        and row["time"] > index_time
        and code_matches_outcome(str(row.get("code", "")), prefixes=prefixes)
    ]
    return min(values) if values else None


def _prevalent_disease(
    rows: Sequence[Mapping[str, Any]],
    *,
    index_time: datetime,
    prefixes: Sequence[str],
) -> bool:
    return any(
        row.get("time") is not None
        and row["time"] <= index_time
        and code_matches_outcome(str(row.get("code", "")), prefixes=prefixes)
        for row in rows
    )


def _panel_short_outcomes(panel: str) -> tuple[EventOutcome, ...]:
    if panel == "inpatient_discharge":
        return (
            EventOutcome("inpatient_readmission", ("INPATIENT",), grace_hours=24.0),
            EventOutcome(
                "post_inpatient_acute_care_reutilization",
                ("INPATIENT", "EMERGENCY"),
                grace_hours=24.0,
            ),
        )
    if panel == "ed_discharge":
        return (
            EventOutcome("ed_revisit", ("EMERGENCY",)),
            EventOutcome("post_ed_hospitalization", ("INPATIENT",)),
        )
    if panel == "ambulatory":
        return (
            EventOutcome(
                "acute_care_utilization",
                ("EMERGENCY", "URGENT_CARE", "INPATIENT"),
            ),
        )
    raise ValueError(f"Unsupported short panel: {panel}")


def _panel_identity(
    *,
    panel: str,
    parameters: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    outcomes: Sequence[Mapping[str, Any]],
) -> str:
    canonical = {
        "format_version": SHARED_FUTURE_PANEL_FORMAT_VERSION,
        "panel": panel,
        "parameters": dict(parameters),
        "cases": [
            {
                "evaluation_case_id": row["evaluation_case_id"],
                "subject_id": row["subject_id"],
                "index_encounter_index": row["index_encounter_index"],
                "index_time": str(row["index_time"]),
                "prompt_token_count": row["prompt_token_count"],
            }
            for row in cases
        ],
        "outcomes": [
            {
                key: row.get(key)
                for key in (
                    "evaluation_case_id",
                    "outcome_name",
                    "horizon_days",
                    "at_risk",
                    "label",
                    "status",
                    "outcome_time",
                )
            }
            for row in outcomes
        ],
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _select_panel_cases(
    *,
    panel: str,
    sequences: Sequence[Any],
    meds: Mapping[int, Sequence[Mapping[str, Any]]],
    vocabulary: SeekVocabulary,
    target_size: int,
    seed: int,
    minimum_prior_encounters: int,
    transition_grace_hours: float,
) -> tuple[list[dict[str, Any]], Counter[str], int]:
    is_long = panel == "long_term_shared"
    allowed = SHORT_PANEL_TYPES["ambulatory"] if is_long else SHORT_PANEL_TYPES[panel]
    max_horizon = max(LONG_HORIZONS_DAYS if is_long else SHORT_HORIZONS_DAYS)
    eligible: dict[int, list[dict[str, Any]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()

    for sequence in sequences:
        rows = meds.get(int(sequence.subject_id), ())
        if not rows:
            exclusions["missing_meds"] += 1
            continue
        try:
            cases = _attach_case_times(
                find_encounter_cases(sequence, vocabulary=vocabulary),
                meds_rows=rows,
            )
        except ValueError:
            exclusions["encounter_alignment"] += 1
            continue
        death_time = _death_time_v1_1(rows)

        for index_case in cases:
            if str(index_case.encounter_type).upper() not in allowed:
                continue
            if _prior_completed_count(cases, index_case=index_case) < int(minimum_prior_encounters):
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

            case_id = (
                f"held_out:{sequence.subject_id}:future:v1_1:{panel}:"
                f"{int(index_case.encounter_index):05d}"
            )
            eligible[int(sequence.subject_id)].append(
                {
                    "evaluation_case_id": case_id,
                    "subject_id": int(sequence.subject_id),
                    "split": "held_out",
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
        target_size=int(target_size),
        seed=int(seed),
    )
    if len(selected) < int(target_size):
        raise ValueError(
            f"Shared future panel shortfall for {panel}: selected {len(selected)} / {target_size}; "
            f"eligible_subjects={len(eligible)}"
        )
    return selected, exclusions, len(eligible)


def build_shared_future_panel(
    *,
    panel: str,
    tokenized_root: Path,
    meds_root: Path,
    split: str,
    vocabulary: SeekVocabulary,
    vocabulary_path: Path,
    tokenizer_manifest_path: Path | None,
    target_size: int,
    candidate_subjects: int,
    seed: int = 1729,
    minimum_prior_encounters: int = 3,
    transition_grace_hours: float = 24.0,
    rollouts_per_case: int = DEFAULT_ROLLOUTS_PER_CASE,
) -> dict[str, Any]:
    """Build one deterministic v1.1 shared rollout panel and observed outcomes."""

    supported = {*SHORT_PANEL_TYPES, "long_term_shared"}
    if panel not in supported:
        raise ValueError(f"Unsupported shared future panel: {panel}")
    if split != "held_out":
        raise ValueError("SEEK Evaluation v1.1 panels are frozen on held_out only")
    if target_size < 1 or candidate_subjects < 1 or rollouts_per_case < 1:
        raise ValueError("target_size, candidate_subjects, and rollouts_per_case must be positive")

    subject_ids = _candidate_subject_ids(
        tokenized_root,
        split=split,
        candidate_subjects=int(candidate_subjects),
        seed=int(seed),
    )
    sequences = load_subject_sequences(tokenized_root, subject_ids=subject_ids, split=split)
    meds = _load_meds_events(meds_root, split=split, subject_ids=subject_ids)
    selected, exclusions, eligible_subject_count = _select_panel_cases(
        panel=panel,
        sequences=sequences,
        meds=meds,
        vocabulary=vocabulary,
        target_size=target_size,
        seed=seed,
        minimum_prior_encounters=minimum_prior_encounters,
        transition_grace_hours=transition_grace_hours,
    )

    sequence_by_subject = {int(row.subject_id): row for row in sequences}
    outcomes: list[dict[str, Any]] = []
    horizons = LONG_HORIZONS_DAYS if panel == "long_term_shared" else SHORT_HORIZONS_DAYS

    for selection_order, case in enumerate(selected):
        subject_id = int(case["subject_id"])
        sequence = sequence_by_subject[subject_id]
        rows = meds[subject_id]
        case["selection_order"] = selection_order
        case["prompt_token_ids"] = list(
            sequence.token_ids[: int(case["index_end_token_index"]) + 1]
        )
        case["prompt_token_count"] = len(case["prompt_token_ids"])
        index_time = case["index_time"]
        death_time = case.get("death_time")
        case_id = str(case["evaluation_case_id"])

        if panel != "long_term_shared":
            for definition in _panel_short_outcomes(panel):
                for horizon in horizons:
                    event_time = _first_short_event_time(
                        rows,
                        index_time=index_time,
                        horizon_days=horizon,
                        event_types=definition.event_types,
                        grace_hours=definition.grace_hours,
                    )
                    label, status = _label_event_outcome(
                        event_time=event_time,
                        index_time=index_time,
                        horizon_days=horizon,
                        death_time=death_time,
                        timeline_end_time=sequence.timeline_end_time,
                    )
                    outcomes.append(
                        {
                            "evaluation_case_id": case_id,
                            "outcome_name": definition.outcome_name,
                            "horizon_days": int(horizon),
                            "at_risk": True,
                            "label": label,
                            "status": status,
                            "outcome_time": event_time,
                            "event_types": "|".join(definition.event_types),
                            "code_prefixes": None,
                        }
                    )
        else:
            for outcome_name, prefixes in LONG_OUTCOMES.items():
                prevalent = _prevalent_disease(rows, index_time=index_time, prefixes=prefixes)
                incident_time = None if prevalent else _first_disease_time(
                    rows,
                    index_time=index_time,
                    prefixes=prefixes,
                )
                for horizon in horizons:
                    if prevalent:
                        label, status = None, "prevalent_excluded"
                    else:
                        label, status = _label_event_outcome(
                            event_time=incident_time,
                            index_time=index_time,
                            horizon_days=horizon,
                            death_time=death_time,
                            timeline_end_time=sequence.timeline_end_time,
                        )
                        if status == "observed_event":
                            status = "incident_event"
                    outcomes.append(
                        {
                            "evaluation_case_id": case_id,
                            "outcome_name": outcome_name,
                            "horizon_days": int(horizon),
                            "at_risk": not prevalent,
                            "label": label,
                            "status": status,
                            "outcome_time": incident_time,
                            "event_types": "diagnosis",
                            "code_prefixes": "|".join(prefixes),
                        }
                    )

    parameters = {
        "panel": panel,
        "split": split,
        "target_size": int(target_size),
        "candidate_subjects": int(candidate_subjects),
        "seed": int(seed),
        "minimum_prior_completed_encounters": int(minimum_prior_encounters),
        "transition_grace_hours": float(transition_grace_hours),
        "horizons_days": list(horizons),
        "rollouts_per_case": int(rollouts_per_case),
        "subject_sampling_policy": SUBJECT_SAMPLING_POLICY,
        "short_outcomes": [
            definition.outcome_name
            for definition in (_panel_short_outcomes(panel) if panel != "long_term_shared" else ())
        ],
        "long_outcomes": list(LONG_OUTCOMES) if panel == "long_term_shared" else [],
        "death_code_contract": ["MEDS_DEATH", "[DEATH]"],
    }
    identity = _panel_identity(panel=panel, parameters=parameters, cases=selected, outcomes=outcomes)

    outcome_status_counts: dict[str, Counter[str]] = defaultdict(Counter)
    outcome_label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in outcomes:
        key = f"{row['outcome_name']}@{row['horizon_days']}d"
        outcome_status_counts[key][str(row["status"])] += 1
        if row["label"] == 1:
            outcome_label_counts[key]["positive"] += 1
        elif row["label"] == 0:
            outcome_label_counts[key]["negative"] += 1
        else:
            outcome_label_counts[key]["not_scored"] += 1

    return {
        "format_version": SHARED_FUTURE_PANEL_FORMAT_VERSION,
        "benchmark_version": "seek-foundation-v1.1.0",
        "panel": panel,
        "panel_identity": identity,
        "scientific_status": "qualified_design_not_protocol_locked",
        "parameters": parameters,
        "case_count": len(selected),
        "subject_count": len({int(row["subject_id"]) for row in selected}),
        "source_candidate_subject_count": len(subject_ids),
        "eligible_subject_count": int(eligible_subject_count),
        "candidate_index_exclusion_counts": dict(sorted(exclusions.items())),
        "index_encounter_type_counts": dict(
            sorted(Counter(str(row["index_encounter_type"]) for row in selected).items())
        ),
        "outcome_status_counts": {
            key: dict(sorted(value.items()))
            for key, value in sorted(outcome_status_counts.items())
        },
        "outcome_label_counts": {
            key: dict(sorted(value.items()))
            for key, value in sorted(outcome_label_counts.items())
        },
        "vocabulary": {"path": str(vocabulary_path), "sha256": sha256_file(vocabulary_path)},
        "tokenizer_manifest": None
        if tokenizer_manifest_path is None
        else {"path": str(tokenizer_manifest_path), "sha256": sha256_file(tokenizer_manifest_path)},
        "cases": selected,
        "outcomes": outcomes,
    }


def _summary_lines(manifest: Mapping[str, Any]) -> list[str]:
    lines = [
        f"# SEEK Evaluation v1.1 shared future panel: {manifest['panel']}",
        "",
        f"- Format: `{manifest['format_version']}`",
        f"- Panel identity: `{manifest['panel_identity']}`",
        f"- Cases/subjects: {manifest['case_count']} / {manifest['subject_count']}",
        f"- Eligible subjects before sampling: {manifest.get('eligible_subject_count', 'NA')}",
        f"- Scientific status: `{manifest['scientific_status']}`",
        "",
        "## Contract",
        "",
        "```json",
        json.dumps(manifest["parameters"], indent=2, sort_keys=True),
        "```",
        "",
        "## Observed outcome labels",
        "",
    ]
    for key, value in manifest.get("outcome_label_counts", {}).items():
        lines.append(f"- `{key}`: {value}")
    if manifest.get("outcome_status_counts"):
        lines.extend(["", "## Outcome status", ""])
        for key, value in manifest["outcome_status_counts"].items():
            lines.append(f"- `{key}`: {value}")
    if manifest.get("candidate_index_exclusion_counts"):
        lines.extend(["", "## Candidate-index exclusions", ""])
        for key, value in manifest["candidate_index_exclusion_counts"].items():
            lines.append(f"- `{key}`: {value}")
    return lines


def write_shared_future_panel(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cases_path = root / "future_cohort.parquet"
    outcomes_path = root / "future_outcomes.parquet"
    manifest_path = root / "future_panel_manifest.json"
    summary_path = root / "summary.md"

    pl.DataFrame(result["cases"], infer_schema_length=None).write_parquet(
        cases_path, compression="zstd", statistics=True
    )
    pl.DataFrame(result["outcomes"], infer_schema_length=None).write_parquet(
        outcomes_path, compression="zstd", statistics=True
    )
    manifest = {key: value for key, value in result.items() if key not in {"cases", "outcomes"}}
    manifest["files"] = {
        "cases": cases_path.name,
        "outcomes": outcomes_path.name,
        "summary": summary_path.name,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    summary_path.write_text("\n".join(_summary_lines(manifest)) + "\n", encoding="utf-8")
    return {
        "manifest": manifest_path,
        "cases": cases_path,
        "outcomes": outcomes_path,
        "summary": summary_path,
    }
