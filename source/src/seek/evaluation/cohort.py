"""Deterministic stratified encounter cohorts for SEEK evaluation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from seek.evaluation.progress import ProgressReporter
from seek.inference.cases import (
    attach_meds_encounter_provenance,
    find_encounter_cases,
    list_subject_ids,
    load_subject_sequences,
)
from seek.inference.parsing import generated_events, parse_timeline
from seek.inference.schemas import EncounterCase
from seek.inference.vocabulary import SeekVocabulary

DEFAULT_SCORED_EVENT_TYPES = frozenset(
    {"diagnosis", "medication", "procedure", "numeric_lab"}
)


@dataclass(frozen=True, slots=True)
class TargetLengthBin:
    name: str
    minimum: int
    maximum: int | None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Target-length bin name cannot be empty")
        if self.minimum < 0:
            raise ValueError("Target-length bin minimum cannot be negative")
        if self.maximum is not None and self.maximum < self.minimum:
            raise ValueError("Target-length bin maximum cannot be below minimum")

    def contains(self, value: int) -> bool:
        return int(value) >= self.minimum and (
            self.maximum is None or int(value) <= self.maximum
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


@dataclass(frozen=True, slots=True)
class ClinicalTargetProfile:
    """Clinical-event content of one hidden encounter target."""

    clinical_event_count: int
    unique_clinical_event_count: int
    clinical_event_type_count: int
    clinical_event_types: tuple[str, ...]

    @property
    def is_scoreable(self) -> bool:
        return self.unique_clinical_event_count > 0

    def to_record(self) -> dict[str, Any]:
        return {
            "target_clinical_event_count": self.clinical_event_count,
            "target_unique_clinical_event_count": self.unique_clinical_event_count,
            "target_clinical_event_type_count": self.clinical_event_type_count,
            "target_clinical_event_types": list(self.clinical_event_types),
            "clinical_scoreable": self.is_scoreable,
        }


DEFAULT_TARGET_LENGTH_BINS = (
    TargetLengthBin("short", 2, 5),
    TargetLengthBin("medium", 6, 15),
    TargetLengthBin("long", 16, 40),
)


def parse_target_length_bin(value: str) -> TargetLengthBin:
    """Parse ``NAME:MIN-MAX`` where MAX may be omitted or ``*``."""

    try:
        name, bounds = value.split(":", 1)
        minimum_text, maximum_text = bounds.split("-", 1)
    except ValueError as error:
        raise ValueError(
            "Target bin must use NAME:MIN-MAX, for example medium:6-15"
        ) from error
    maximum = None if maximum_text.strip() in {"", "*"} else int(maximum_text)
    return TargetLengthBin(name.strip(), int(minimum_text), maximum)


def target_length_bin(
    token_count: int,
    bins: Sequence[TargetLengthBin],
) -> str | None:
    matches = [item.name for item in bins if item.contains(token_count)]
    if len(matches) > 1:
        raise ValueError(
            f"Overlapping target-length bins for {token_count} tokens: {matches}"
        )
    return matches[0] if matches else None


def clinical_target_profile(
    case: EncounterCase,
    *,
    vocabulary: SeekVocabulary,
    scored_event_types: frozenset[str] = DEFAULT_SCORED_EVENT_TYPES,
) -> ClinicalTargetProfile:
    """Summarize valid scored clinical events in a case's hidden target."""

    prompt_count = len(case.prompt_token_ids)
    parsed = parse_timeline(
        (*case.prompt_token_ids, *case.observed_target_token_ids),
        vocabulary=vocabulary,
        mode="continuation",
        continuation_token_start=prompt_count,
    )
    events = [
        event
        for event in generated_events(parsed, prompt_token_count=prompt_count)
        if event.is_valid and event.event_type in scored_event_types
    ]
    keys = {
        (
            event.event_type,
            event.code,
            None if event.value is None else str(event.value),
        )
        for event in events
    }
    event_types = tuple(sorted({event.event_type for event in events}))
    return ClinicalTargetProfile(
        clinical_event_count=len(events),
        unique_clinical_event_count=len(keys),
        clinical_event_type_count=len(event_types),
        clinical_event_types=event_types,
    )


def profile_encounter_cases(
    cases: Sequence[EncounterCase],
    *,
    vocabulary: SeekVocabulary,
    scored_event_types: frozenset[str] = DEFAULT_SCORED_EVENT_TYPES,
) -> dict[str, ClinicalTargetProfile]:
    return {
        case.evaluation_case_id: clinical_target_profile(
            case,
            vocabulary=vocabulary,
            scored_event_types=scored_event_types,
        )
        for case in cases
    }


def _stable_hex(*values: Any, seed: int) -> str:
    payload = "|".join(str(value) for value in values)
    return hashlib.sha256(f"{seed}|{payload}".encode("utf-8")).hexdigest()


def deterministic_subject_sample(
    subject_ids: Iterable[int],
    *,
    limit: int,
    seed: int,
) -> tuple[int, ...]:
    """Select a stable pseudo-random subject subset independent of row order."""

    if limit < 1:
        raise ValueError("limit must be at least one")
    unique = sorted({int(value) for value in subject_ids})
    ranked = sorted(unique, key=lambda value: (_stable_hex(value, seed=seed), value))
    return tuple(ranked[:limit])


def case_stratum(
    case: EncounterCase,
    *,
    bins: Sequence[TargetLengthBin],
) -> tuple[str, str] | None:
    length_bin = target_length_bin(len(case.observed_target_token_ids), bins)
    if length_bin is None:
        return None
    return case.encounter_type.upper(), length_bin


def _case_rank(case: EncounterCase, *, seed: int) -> tuple[str, str]:
    return (
        _stable_hex(case.evaluation_case_id, case.encounter_id, seed=seed),
        case.evaluation_case_id,
    )


def _profile_is_eligible(
    profile: ClinicalTargetProfile | None,
    *,
    require_clinical_target: bool,
    minimum_target_clinical_events: int,
    minimum_target_unique_clinical_events: int,
    minimum_target_event_types: int,
) -> bool:
    if profile is None:
        return not (
            require_clinical_target
            or minimum_target_clinical_events > 0
            or minimum_target_unique_clinical_events > 0
            or minimum_target_event_types > 0
        )
    if require_clinical_target and not profile.is_scoreable:
        return False
    return (
        profile.clinical_event_count >= minimum_target_clinical_events
        and profile.unique_clinical_event_count
        >= minimum_target_unique_clinical_events
        and profile.clinical_event_type_count >= minimum_target_event_types
    )


def select_stratified_cases(
    cases: Sequence[EncounterCase],
    *,
    target_size: int,
    bins: Sequence[TargetLengthBin] = DEFAULT_TARGET_LENGTH_BINS,
    encounter_types: Iterable[str] | None = None,
    seed: int = 1729,
    max_cases_per_subject: int = 1,
    minimum_prompt_tokens: int | None = None,
    maximum_prompt_tokens: int | None = None,
    clinical_profiles: Mapping[str, ClinicalTargetProfile] | None = None,
    require_clinical_target: bool = False,
    minimum_target_clinical_events: int = 0,
    minimum_target_unique_clinical_events: int = 0,
    minimum_target_event_types: int = 0,
) -> tuple[EncounterCase, ...]:
    """Round-robin deterministic sampling across encounter-type/length strata."""

    if target_size < 1:
        raise ValueError("target_size must be at least one")
    if max_cases_per_subject < 1:
        raise ValueError("max_cases_per_subject must be at least one")
    for name, value in (
        ("minimum_target_clinical_events", minimum_target_clinical_events),
        (
            "minimum_target_unique_clinical_events",
            minimum_target_unique_clinical_events,
        ),
        ("minimum_target_event_types", minimum_target_event_types),
    ):
        if value < 0:
            raise ValueError(f"{name} cannot be negative")

    allowed = (
        None
        if encounter_types is None
        else {str(value).upper() for value in encounter_types}
    )
    strata: dict[tuple[str, str], list[EncounterCase]] = defaultdict(list)
    for case in cases:
        prompt_tokens = len(case.prompt_token_ids)
        if minimum_prompt_tokens is not None and prompt_tokens < minimum_prompt_tokens:
            continue
        if maximum_prompt_tokens is not None and prompt_tokens > maximum_prompt_tokens:
            continue
        profile = (
            None
            if clinical_profiles is None
            else clinical_profiles.get(case.evaluation_case_id)
        )
        if not _profile_is_eligible(
            profile,
            require_clinical_target=require_clinical_target,
            minimum_target_clinical_events=minimum_target_clinical_events,
            minimum_target_unique_clinical_events=(
                minimum_target_unique_clinical_events
            ),
            minimum_target_event_types=minimum_target_event_types,
        ):
            continue
        stratum = case_stratum(case, bins=bins)
        if stratum is None:
            continue
        if allowed is not None and stratum[0] not in allowed:
            continue
        strata[stratum].append(case)

    for values in strata.values():
        values.sort(key=lambda case: _case_rank(case, seed=seed))

    selected: list[EncounterCase] = []
    subject_counts: Counter[int] = Counter()
    cursors = {stratum: 0 for stratum in strata}
    encounter_order = sorted(
        {stratum[0] for stratum in strata},
        key=lambda value: (_stable_hex("encounter_type", value, seed=seed), value),
    )
    bin_order = [item.name for item in bins]
    ordered_strata = [
        (encounter_type, bin_name)
        for bin_name in bin_order
        for encounter_type in encounter_order
        if (encounter_type, bin_name) in strata
    ]

    while len(selected) < target_size:
        added = False
        for stratum in ordered_strata:
            values = strata[stratum]
            cursor = cursors[stratum]
            while cursor < len(values):
                candidate = values[cursor]
                cursor += 1
                if subject_counts[candidate.subject_id] >= max_cases_per_subject:
                    continue
                selected.append(candidate)
                subject_counts[candidate.subject_id] += 1
                added = True
                break
            cursors[stratum] = cursor
            if len(selected) >= target_size:
                break
        if not added:
            break

    return tuple(selected)


def _attach_selected_provenance(
    cases: Sequence[EncounterCase],
    *,
    meds_root_or_path: Path,
) -> tuple[EncounterCase, ...]:
    by_subject: dict[int, list[EncounterCase]] = defaultdict(list)
    for case in cases:
        by_subject[case.subject_id].append(case)
    attached: list[EncounterCase] = []
    for subject_id in sorted(by_subject):
        attached.extend(
            attach_meds_encounter_provenance(
                by_subject[subject_id],
                meds_root_or_path=meds_root_or_path,
                strict=False,
            )
        )
    by_id = {case.evaluation_case_id: case for case in attached}
    return tuple(by_id[case.evaluation_case_id] for case in cases)


def build_encounter_cohort(
    *,
    tokenized_root_or_path: Path,
    vocabulary: SeekVocabulary,
    split: str,
    target_size: int,
    candidate_subjects: int,
    seed: int,
    bins: Sequence[TargetLengthBin] = DEFAULT_TARGET_LENGTH_BINS,
    encounter_types: Iterable[str] | None = None,
    max_cases_per_subject: int = 1,
    minimum_prompt_tokens: int | None = None,
    maximum_prompt_tokens: int | None = None,
    meds_root_or_path: Path | None = None,
    scored_event_types: frozenset[str] = DEFAULT_SCORED_EVENT_TYPES,
    require_clinical_target: bool = False,
    minimum_target_clinical_events: int = 0,
    minimum_target_unique_clinical_events: int = 0,
    minimum_target_event_types: int = 0,
    progress: ProgressReporter | None = None,
) -> tuple[EncounterCase, ...]:
    """Build a deterministic cohort from a stable candidate-subject sample."""

    if progress is None:
        all_subjects = list_subject_ids(tokenized_root_or_path, split=split)
    else:
        with progress.phase("enumerating available subjects"):
            all_subjects = list_subject_ids(tokenized_root_or_path, split=split)
        progress.message(f"available subjects={len(all_subjects):,}; sampling up to {min(candidate_subjects, len(all_subjects)):,}")
    sampled_subjects = deterministic_subject_sample(
        all_subjects,
        limit=min(candidate_subjects, len(all_subjects)),
        seed=seed,
    )
    if progress is None:
        sequences = load_subject_sequences(
            tokenized_root_or_path,
            subject_ids=sampled_subjects,
            split=split,
        )
    else:
        with progress.phase(f"loading {len(sampled_subjects):,} candidate subject sequences"):
            sequences = load_subject_sequences(
                tokenized_root_or_path,
                subject_ids=sampled_subjects,
                split=split,
            )
        progress.message(f"loaded {len(sequences):,} subject sequences")
    candidates: list[EncounterCase] = []
    total_sequences = len(sequences)
    if progress is not None:
        progress.reset(label="build-cohort/scan-subjects")
    for index, sequence in enumerate(sequences, start=1):
        candidates.extend(find_encounter_cases(sequence, vocabulary=vocabulary))
        if progress is not None:
            progress.progress(index, total_sequences, message=f"candidate encounters={len(candidates):,}")
    if progress is not None:
        progress.reset(label="build-cohort/profile-targets")
        progress.message(f"profiling {len(candidates):,} candidate encounter targets")
    profiles: dict[str, ClinicalTargetProfile] = {}
    total_candidates = len(candidates)
    for index, case in enumerate(candidates, start=1):
        profiles[case.evaluation_case_id] = clinical_target_profile(
            case, vocabulary=vocabulary, scored_event_types=scored_event_types
        )
        if progress is not None:
            progress.progress(index, total_candidates, message="clinical target profiling")
    if progress is not None:
        progress.message("performing deterministic stratified selection")
    selected = select_stratified_cases(
        candidates,
        target_size=target_size,
        bins=bins,
        encounter_types=encounter_types,
        seed=seed,
        max_cases_per_subject=max_cases_per_subject,
        minimum_prompt_tokens=minimum_prompt_tokens,
        maximum_prompt_tokens=maximum_prompt_tokens,
        clinical_profiles=profiles,
        require_clinical_target=require_clinical_target,
        minimum_target_clinical_events=minimum_target_clinical_events,
        minimum_target_unique_clinical_events=(
            minimum_target_unique_clinical_events
        ),
        minimum_target_event_types=minimum_target_event_types,
    )
    if meds_root_or_path is not None:
        if progress is None:
            selected = _attach_selected_provenance(
                selected,
                meds_root_or_path=meds_root_or_path,
            )
        else:
            with progress.phase(f"attaching MEDS provenance to {len(selected):,} selected cases"):
                selected = _attach_selected_provenance(
                    selected,
                    meds_root_or_path=meds_root_or_path,
                )
        missing = [
            case.evaluation_case_id
            for case in selected
            if case.encounter_id is None
            or case.cutoff_time is None
            or case.target_end_time is None
        ]
        if missing:
            raise ValueError(
                "MEDS provenance could not be attached to selected cohort cases: "
                f"{missing[:10]}"
            )
    if progress is not None:
        progress.message(
            f"cohort selection complete: selected={len(selected):,}/{target_size:,} requested"
        )
    return selected


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cohort_case_record(
    case: EncounterCase,
    *,
    bins: Sequence[TargetLengthBin],
    selection_order: int,
    clinical_profile: ClinicalTargetProfile | None = None,
) -> dict[str, Any]:
    record = case.to_record()
    length_bin = target_length_bin(len(case.observed_target_token_ids), bins)
    record.update(
        {
            "selection_order": selection_order,
            "target_token_count": len(case.observed_target_token_ids),
            "prompt_token_count": len(case.prompt_token_ids),
            "target_length_bin": length_bin,
            "stratum": f"{case.encounter_type.upper()}::{length_bin}",
        }
    )
    if clinical_profile is not None:
        record.update(clinical_profile.to_record())
    else:
        record.update(
            {
                "target_clinical_event_count": None,
                "target_unique_clinical_event_count": None,
                "target_clinical_event_type_count": None,
                "target_clinical_event_types": None,
                "clinical_scoreable": None,
            }
        )
    return record


def _cohort_identity(
    records: Sequence[Mapping[str, Any]],
    *,
    parameters: Mapping[str, Any],
) -> str:
    canonical = {
        "parameters": dict(parameters),
        "cases": [
            {
                "evaluation_case_id": row["evaluation_case_id"],
                "encounter_id": row.get("encounter_id"),
                "stratum": row["stratum"],
                "prompt_token_count": row["prompt_token_count"],
                "target_token_count": row["target_token_count"],
                "target_unique_clinical_event_count": row.get(
                    "target_unique_clinical_event_count"
                ),
                "target_clinical_event_types": row.get(
                    "target_clinical_event_types"
                ),
            }
            for row in records
        ],
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_encounter_cohort(
    *,
    output_root: Path,
    name: str,
    cases: Sequence[EncounterCase],
    bins: Sequence[TargetLengthBin],
    parameters: Mapping[str, Any],
    vocabulary_path: Path,
    tokenizer_manifest_path: Path | None = None,
    vocabulary: SeekVocabulary | None = None,
    scored_event_types: frozenset[str] = DEFAULT_SCORED_EVENT_TYPES,
) -> dict[str, Any]:
    """Persist a frozen cohort with complete cases and identity metadata."""

    import polars as pl

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    profiles = (
        {}
        if vocabulary is None
        else profile_encounter_cases(
            cases,
            vocabulary=vocabulary,
            scored_event_types=scored_event_types,
        )
    )
    records = [
        _cohort_case_record(
            case,
            bins=bins,
            selection_order=index,
            clinical_profile=profiles.get(case.evaluation_case_id),
        )
        for index, case in enumerate(cases)
    ]
    identity = _cohort_identity(records, parameters=parameters)
    cohort_path = output_root / "cohort.parquet"
    pl.DataFrame(records).write_parquet(
        cohort_path,
        compression="zstd",
        statistics=True,
    )
    strata = Counter(str(row["stratum"]) for row in records)
    types = Counter(str(row["encounter_type"]) for row in records)
    scoreable_count = sum(bool(row.get("clinical_scoreable")) for row in records)
    clinical_type_counts: Counter[str] = Counter()
    for row in records:
        for event_type in row.get("target_clinical_event_types") or []:
            clinical_type_counts[str(event_type)] += 1
    manifest = {
        "format_version": "0.2",
        "name": name,
        "cohort_identity": identity,
        "case_count": len(records),
        "subject_count": len({int(row["subject_id"]) for row in records}),
        "scoreable_case_count": scoreable_count,
        "unscoreable_case_count": len(records) - scoreable_count,
        "scored_event_types": sorted(scored_event_types),
        "parameters": dict(parameters),
        "target_length_bins": [item.to_record() for item in bins],
        "encounter_type_counts": dict(sorted(types.items())),
        "stratum_counts": dict(sorted(strata.items())),
        "target_clinical_event_type_case_counts": dict(
            sorted(clinical_type_counts.items())
        ),
        "vocabulary": {
            "path": str(Path(vocabulary_path)),
            "sha256": _sha256(vocabulary_path),
        },
        "tokenizer_manifest": (
            None
            if tokenizer_manifest_path is None
            else {
                "path": str(Path(tokenizer_manifest_path)),
                "sha256": _sha256(tokenizer_manifest_path),
            }
        ),
        "files": {"cohort": "cohort.parquet", "summary": "summary.md"},
    }
    manifest_path = output_root / "cohort_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"# SEEK evaluation cohort: {name}",
        "",
        f"- Cohort identity: `{identity}`",
        f"- Cases: {len(records)}",
        f"- Subjects: {manifest['subject_count']}",
        f"- Clinically scoreable cases: {scoreable_count} / {len(records)}",
        f"- Split: `{parameters.get('split')}`",
        f"- Seed: {parameters.get('seed')}",
        "",
        "## Eligibility",
        "",
        f"- Minimum target clinical events: {parameters.get('minimum_target_clinical_events')}",
        f"- Minimum unique target clinical events: {parameters.get('minimum_target_unique_clinical_events')}",
        f"- Minimum target event types: {parameters.get('minimum_target_event_types')}",
        f"- Require clinical target: {parameters.get('require_clinical_target')}",
        "",
        "## Strata",
        "",
        "| Stratum | Cases |",
        "|---|---:|",
    ]
    for stratum, count in sorted(strata.items()):
        lines.append(f"| `{stratum}` | {count} |")
    lines.append("")
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


def resolve_cohort_root(path: Path) -> Path:
    path = Path(path).resolve()
    if path.is_file() and path.name == "cohort.parquet":
        return path.parent
    if (path / "cohort.parquet").exists() and (path / "cohort_manifest.json").exists():
        return path
    raise FileNotFoundError(f"Not a SEEK cohort directory: {path}")


def _datetime_or_none(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def encounter_case_from_record(row: Mapping[str, Any]) -> EncounterCase:
    return EncounterCase(
        evaluation_case_id=str(row["evaluation_case_id"]),
        subject_id=int(row["subject_id"]),
        split=str(row["split"]),
        encounter_index=int(row["encounter_index"]),
        encounter_type=str(row["encounter_type"]),
        encounter_start_token_index=int(row["encounter_start_token_index"]),
        cutoff_token_index_exclusive=int(row["cutoff_token_index_exclusive"]),
        target_end_token_index=int(row["target_end_token_index"]),
        prompt_token_ids=tuple(int(value) for value in row["prompt_token_ids"]),
        observed_target_token_ids=tuple(
            int(value) for value in row["observed_target_token_ids"]
        ),
        encounter_id=(
            None if row.get("encounter_id") is None else int(row["encounter_id"])
        ),
        cutoff_time=_datetime_or_none(row.get("cutoff_time")),
        target_end_time=_datetime_or_none(row.get("target_end_time")),
        timeline_start_time=_datetime_or_none(row.get("timeline_start_time")),
        timeline_end_time=_datetime_or_none(row.get("timeline_end_time")),
    )


def load_encounter_cohort(path: Path) -> tuple[dict[str, Any], tuple[EncounterCase, ...]]:
    import polars as pl

    root = resolve_cohort_root(path)
    manifest = json.loads((root / "cohort_manifest.json").read_text(encoding="utf-8"))
    frame = pl.read_parquet(root / "cohort.parquet").sort("selection_order")
    cases = tuple(
        encounter_case_from_record(dict(row))
        for row in frame.iter_rows(named=True)
    )
    if len(cases) != int(manifest["case_count"]):
        raise ValueError(
            f"Cohort case-count mismatch: {len(cases)} != {manifest['case_count']}"
        )
    return manifest, cases


def load_cohort_records(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load the persisted cohort manifest and enriched Parquet records."""

    import polars as pl

    root = resolve_cohort_root(path)
    manifest = json.loads((root / "cohort_manifest.json").read_text(encoding="utf-8"))
    records = [
        dict(row)
        for row in pl.read_parquet(root / "cohort.parquet")
        .sort("selection_order")
        .iter_rows(named=True)
    ]
    if len(records) != int(manifest["case_count"]):
        raise ValueError(
            f"Cohort case-count mismatch: {len(records)} != {manifest['case_count']}"
        )
    return manifest, records
