"""Patient-history context ablations for SEEK clinical next-token prediction."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seek.evaluation.contract import build_evaluation_contract, write_evaluation_contract
from seek.evaluation.progress import ProgressReporter
from seek.evaluation.taxonomy import (
    CLINICAL_FAMILIES,
    CLINICAL_ROLE,
    STRUCTURAL_ROLES,
    TAXONOMY_VERSION,
    token_evaluation_role,
)
from seek.inference.cases import list_subject_ids, load_subject_sequences
from seek.inference.loading import SeekModelBundle, load_model_bundle
from seek.inference.schemas import EncounterCase, SubjectSequence
from seek.inference.vocabulary import SeekVocabulary, sha256_file


PRIMARY_HISTORY_CONDITIONS = (
    "true_history",
    "no_prior_history",
    "recent_history",
    "wrong_patient_history",
)

# encounter_only is retained as a legacy/diagnostic condition. The primary v0.18
# contract preserves the target patient's static header and the target-specific
# temporal bridge into the current encounter across all controlled conditions.
HISTORY_CONDITIONS = (*PRIMARY_HISTORY_CONDITIONS, "encounter_only")

HISTORY_DEPTH_PREFIX = "history_depth_"

HISTORY_EFFECTS: dict[str, tuple[str, str, str]] = {
    "useful_history_gain": (
        "no_prior_history",
        "true_history",
        "Correct prior-history gain with target header/temporal bridge held fixed",
    ),
    "patient_specificity": (
        "wrong_patient_history",
        "true_history",
        "Correct-history gain vs wrong-patient history",
    ),
    "wrong_history_interference": (
        "wrong_patient_history",
        "no_prior_history",
        "Penalty from incompatible history vs controlled no-prior-history context",
    ),
    "long_range_history_benefit": (
        "recent_history",
        "true_history",
        "Benefit from history older than the recent-history window",
    ),
}


def history_effect_spec(
    evaluation: Mapping[str, Any], effect_name: str
) -> tuple[str, str, str]:
    """Resolve controlled history-effect contrasts with legacy fallback."""

    if effect_name not in HISTORY_EFFECTS:
        raise KeyError(f"Unknown history effect: {effect_name}")
    minuend, subtrahend, description = HISTORY_EFFECTS[effect_name]
    conditions = {str(value) for value in evaluation.get("conditions", [])}
    if "no_prior_history" not in conditions and effect_name in {
        "useful_history_gain", "wrong_history_interference"
    }:
        if "encounter_only" not in conditions:
            return minuend, subtrahend, description
        if effect_name == "useful_history_gain":
            return (
                "encounter_only",
                "true_history",
                "Legacy correct-history gain vs encounter-only",
            )
        return (
            "wrong_patient_history",
            "encounter_only",
            "Legacy wrong-history interference vs encounter-only",
        )
    return minuend, subtrahend, description


def history_depth_condition(encounters: int) -> str:
    value = int(encounters)
    if value < 1:
        raise ValueError("history depth must be at least one encounter")
    return f"{HISTORY_DEPTH_PREFIX}{value}"


def parse_history_depth_condition(condition: str) -> int | None:
    value = str(condition)
    if not value.startswith(HISTORY_DEPTH_PREFIX):
        return None
    try:
        depth = int(value[len(HISTORY_DEPTH_PREFIX):])
    except ValueError as error:
        raise ValueError(f"Invalid history-depth condition: {condition!r}") from error
    if depth < 1:
        raise ValueError(f"Invalid history-depth condition: {condition!r}")
    return depth

HEADLINE_GROUPS = (
    ("overall", "overall"),
    ("composite", "clinical_content"),
    ("composite", "structural_scaffolding"),
    ("role", "encounter_context"),
)



@dataclass(frozen=True, slots=True)
class HistoryContext:
    """One context condition paired to an immutable encounter target."""

    evaluation_case_id: str
    subject_id: int
    encounter_index: int
    encounter_type: str
    encounter_id: int | None
    condition: str
    prompt_token_ids: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    current_encounter_prefix_token_count: int
    patient_header_token_count: int
    available_prior_encounter_count: int
    effective_history_token_count: int
    logical_history_token_count: int
    left_truncated_history_tokens: int
    prior_encounters_included: int | None = None
    donor_subject_id: int | None = None
    donor_boundary_token_index: int | None = None
    wrong_history_length_matched: bool | None = None
    context_variant: int = 0
    target_bridge_token_count: int = 0
    prior_history_core_token_count: int = 0
    effective_prior_history_core_token_count: int = 0
    donor_history_core_token_count: int | None = None
    wrong_history_length_difference: int | None = None
    wrong_history_length_fraction_difference: float | None = None
    wrong_history_within_tolerance: bool | None = None
    patient_header_sha256: str | None = None
    target_bridge_sha256: str | None = None
    patient_header_preserved: bool | None = None
    target_bridge_preserved: bool | None = None

    @property
    def prompt_sha256(self) -> str:
        return _token_sha256(self.prompt_token_ids)

    @property
    def target_sha256(self) -> str:
        return _token_sha256(self.target_token_ids)

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> "HistoryContext":
        """Reconstruct a frozen history context from a persisted sample row."""

        return cls(
            evaluation_case_id=str(row["evaluation_case_id"]),
            subject_id=int(row["subject_id"]),
            encounter_index=int(row["encounter_index"]),
            encounter_type=str(row["encounter_type"]),
            encounter_id=(None if row.get("encounter_id") is None else int(row["encounter_id"])),
            condition=str(row["condition"]),
            prompt_token_ids=tuple(int(value) for value in row["prompt_token_ids"]),
            target_token_ids=tuple(int(value) for value in row["target_token_ids"]),
            current_encounter_prefix_token_count=int(row["current_encounter_prefix_token_count"]),
            patient_header_token_count=int(row.get("patient_header_token_count") or 0),
            available_prior_encounter_count=int(row.get("available_prior_encounter_count") or 0),
            effective_history_token_count=int(row.get("effective_history_token_count") or 0),
            logical_history_token_count=int(row.get("logical_history_token_count") or 0),
            left_truncated_history_tokens=int(row.get("left_truncated_history_tokens") or 0),
            prior_encounters_included=(None if row.get("prior_encounters_included") is None else int(row["prior_encounters_included"])),
            donor_subject_id=(None if row.get("donor_subject_id") is None else int(row["donor_subject_id"])),
            donor_boundary_token_index=(None if row.get("donor_boundary_token_index") is None else int(row["donor_boundary_token_index"])),
            wrong_history_length_matched=(None if row.get("wrong_history_length_matched") is None else bool(row["wrong_history_length_matched"])),
            context_variant=int(row.get("context_variant") or 0),
            target_bridge_token_count=int(row.get("target_bridge_token_count") or 0),
            prior_history_core_token_count=int(row.get("prior_history_core_token_count") or 0),
            effective_prior_history_core_token_count=int(row.get("effective_prior_history_core_token_count") or 0),
            donor_history_core_token_count=(None if row.get("donor_history_core_token_count") is None else int(row["donor_history_core_token_count"])),
            wrong_history_length_difference=(None if row.get("wrong_history_length_difference") is None else int(row["wrong_history_length_difference"])),
            wrong_history_length_fraction_difference=(None if row.get("wrong_history_length_fraction_difference") is None else float(row["wrong_history_length_fraction_difference"])),
            wrong_history_within_tolerance=(None if row.get("wrong_history_within_tolerance") is None else bool(row["wrong_history_within_tolerance"])),
            patient_header_sha256=row.get("patient_header_sha256"),
            target_bridge_sha256=row.get("target_bridge_sha256"),
            patient_header_preserved=(None if row.get("patient_header_preserved") is None else bool(row["patient_header_preserved"])),
            target_bridge_preserved=(None if row.get("target_bridge_preserved") is None else bool(row["target_bridge_preserved"])),
        )

    def to_sample_record(self) -> dict[str, Any]:
        return {**self.to_record(), "prompt_token_ids": list(self.prompt_token_ids), "target_token_ids": list(self.target_token_ids)}

    def to_record(self) -> dict[str, Any]:
        return {
            "evaluation_case_id": self.evaluation_case_id,
            "subject_id": self.subject_id,
            "encounter_index": self.encounter_index,
            "encounter_type": self.encounter_type,
            "encounter_id": self.encounter_id,
            "condition": self.condition,
            "context_variant": self.context_variant,
            "prompt_token_count": len(self.prompt_token_ids),
            "target_token_count": len(self.target_token_ids),
            "current_encounter_prefix_token_count": self.current_encounter_prefix_token_count,
            "patient_header_token_count": self.patient_header_token_count,
            "target_bridge_token_count": self.target_bridge_token_count,
            "prior_history_core_token_count": self.prior_history_core_token_count,
            "effective_prior_history_core_token_count": self.effective_prior_history_core_token_count,
            "available_prior_encounter_count": self.available_prior_encounter_count,
            "logical_history_token_count": self.logical_history_token_count,
            "effective_history_token_count": self.effective_history_token_count,
            "left_truncated_history_tokens": self.left_truncated_history_tokens,
            "prior_encounters_included": self.prior_encounters_included,
            "donor_subject_id": self.donor_subject_id,
            "donor_boundary_token_index": self.donor_boundary_token_index,
            "donor_history_core_token_count": self.donor_history_core_token_count,
            "wrong_history_length_matched": self.wrong_history_length_matched,
            "wrong_history_length_difference": self.wrong_history_length_difference,
            "wrong_history_length_fraction_difference": self.wrong_history_length_fraction_difference,
            "wrong_history_within_tolerance": self.wrong_history_within_tolerance,
            "patient_header_sha256": self.patient_header_sha256,
            "target_bridge_sha256": self.target_bridge_sha256,
            "patient_header_preserved": self.patient_header_preserved,
            "target_bridge_preserved": self.target_bridge_preserved,
            "prompt_sha256": self.prompt_sha256,
            "target_sha256": self.target_sha256,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _token_sha256(token_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    values = np.asarray(tuple(int(value) for value in token_ids), dtype="<u4")
    digest.update(values.tobytes())
    return digest.hexdigest()


def _stable_hex(*values: Any, seed: int) -> str:
    payload = "|".join(str(value) for value in values)
    return hashlib.sha256(f"{seed}|{payload}".encode("utf-8")).hexdigest()


def _indices_for_category(token_ids: Sequence[int], *, vocabulary: SeekVocabulary, category: str) -> tuple[int, ...]:
    return tuple(index for index, token_id in enumerate(token_ids) if vocabulary.category(int(token_id)) == category)


def _encounter_start_indices(token_ids: Sequence[int], *, vocabulary: SeekVocabulary) -> tuple[int, ...]:
    return _indices_for_category(token_ids, vocabulary=vocabulary, category="encounter_start")


def _encounter_end_indices(token_ids: Sequence[int], *, vocabulary: SeekVocabulary) -> tuple[int, ...]:
    return _indices_for_category(token_ids, vocabulary=vocabulary, category="encounter_end")


def _history_tail(history: Sequence[int], *, budget: int) -> tuple[int, ...]:
    if budget < 0:
        raise ValueError("History token budget cannot be negative")
    values = tuple(int(value) for value in history)
    return tuple() if budget == 0 else values[-budget:]


def _history_components(case: EncounterCase, *, vocabulary: SeekVocabulary) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int]:
    """Split target pre-current context into static header, complete prior encounters, and bridge.

    The bridge is the exact target-patient token sequence after the final prior
    ENCOUNTER_END and before the current ENCOUNTER_START. In SEEK this is usually
    one or more TIME tokens. Keeping it fixed removes a temporal-gap confound from
    the wrong-patient and no-history controls.
    """
    pre_current = tuple(int(value) for value in case.prompt_token_ids[: case.encounter_start_token_index])
    starts = _encounter_start_indices(pre_current, vocabulary=vocabulary)
    if not starts:
        return pre_current, tuple(), tuple(), 0
    first_start = starts[0]
    ends = tuple(index for index in _encounter_end_indices(pre_current, vocabulary=vocabulary) if index >= first_start)
    if not ends:
        raise ValueError(f"Prior encounter history has no ENCOUNTER_END for {case.evaluation_case_id}")
    last_end = ends[-1]
    return pre_current[:first_start], pre_current[first_start:last_end + 1], pre_current[last_end + 1 :], len(starts)


def _recent_core(prior_core: Sequence[int], *, vocabulary: SeekVocabulary, recent_encounters: int) -> tuple[tuple[int, ...], int]:
    if recent_encounters < 1:
        raise ValueError("recent_encounters must be at least one")
    core = tuple(int(value) for value in prior_core)
    starts = _encounter_start_indices(core, vocabulary=vocabulary)
    if not starts:
        return tuple(), 0
    included = min(int(recent_encounters), len(starts))
    return core[starts[-included] :], included


def _controlled_context(
    *,
    case: EncounterCase,
    condition: str,
    patient_header: Sequence[int],
    prior_core: Sequence[int],
    target_bridge: Sequence[int],
    current_prefix: Sequence[int],
    core_budget: int,
    available_prior_encounter_count: int,
    logical_prior_core_count: int,
    prior_encounters_included: int | None = None,
    context_variant: int = 0,
    donor_subject_id: int | None = None,
    donor_boundary_token_index: int | None = None,
    donor_history_core_token_count: int | None = None,
    wrong_history_length_difference: int | None = None,
    wrong_history_length_fraction_difference: float | None = None,
    wrong_history_within_tolerance: bool | None = None,
) -> HistoryContext:
    header = tuple(int(v) for v in patient_header)
    bridge = tuple(int(v) for v in target_bridge)
    logical_core = tuple(int(v) for v in prior_core)
    effective_core = _history_tail(logical_core, budget=core_budget)
    history = (*header, *effective_core, *bridge)
    prompt = (*history, *(int(v) for v in current_prefix))
    if not prompt:
        raise ValueError(f"History ablation condition {condition!r} produced an empty prompt")
    length_diff = wrong_history_length_difference
    return HistoryContext(
        evaluation_case_id=case.evaluation_case_id,
        subject_id=case.subject_id,
        encounter_index=case.encounter_index,
        encounter_type=case.encounter_type,
        encounter_id=case.encounter_id,
        condition=condition,
        prompt_token_ids=tuple(prompt),
        target_token_ids=tuple(int(v) for v in case.observed_target_token_ids),
        current_encounter_prefix_token_count=len(current_prefix),
        patient_header_token_count=len(header),
        available_prior_encounter_count=int(available_prior_encounter_count),
        effective_history_token_count=len(history),
        logical_history_token_count=len(header) + int(logical_prior_core_count) + len(bridge),
        left_truncated_history_tokens=max(0, int(logical_prior_core_count) - len(effective_core)),
        prior_encounters_included=prior_encounters_included,
        donor_subject_id=donor_subject_id,
        donor_boundary_token_index=donor_boundary_token_index,
        wrong_history_length_matched=(None if length_diff is None else length_diff == 0),
        context_variant=int(context_variant),
        target_bridge_token_count=len(bridge),
        prior_history_core_token_count=int(logical_prior_core_count),
        effective_prior_history_core_token_count=len(effective_core),
        donor_history_core_token_count=donor_history_core_token_count,
        wrong_history_length_difference=length_diff,
        wrong_history_length_fraction_difference=wrong_history_length_fraction_difference,
        wrong_history_within_tolerance=wrong_history_within_tolerance,
        patient_header_sha256=_token_sha256(header),
        target_bridge_sha256=_token_sha256(bridge),
        patient_header_preserved=True,
        target_bridge_preserved=True,
    )


def _legacy_encounter_only_context(*, case: EncounterCase, current_prefix: Sequence[int], patient_header: Sequence[int], target_bridge: Sequence[int], available_prior_encounter_count: int) -> HistoryContext:
    prompt = tuple(int(v) for v in current_prefix)
    return HistoryContext(
        evaluation_case_id=case.evaluation_case_id, subject_id=case.subject_id,
        encounter_index=case.encounter_index, encounter_type=case.encounter_type,
        encounter_id=case.encounter_id, condition="encounter_only",
        prompt_token_ids=prompt, target_token_ids=tuple(int(v) for v in case.observed_target_token_ids),
        current_encounter_prefix_token_count=len(current_prefix), patient_header_token_count=len(patient_header),
        available_prior_encounter_count=available_prior_encounter_count,
        effective_history_token_count=0, logical_history_token_count=0, left_truncated_history_tokens=0,
        prior_encounters_included=0, target_bridge_token_count=len(target_bridge),
        patient_header_sha256=_token_sha256(patient_header), target_bridge_sha256=_token_sha256(target_bridge),
        patient_header_preserved=False, target_bridge_preserved=False,
    )


def _donor_candidates(
    *, case: EncounterCase, donor_sequences: Sequence[SubjectSequence], vocabulary: SeekVocabulary,
    desired_core_tokens: int, desired_prior_encounters: int, core_budget: int,
    donor_seed: int, tolerance_fraction: float,
) -> list[dict[str, Any]]:
    if tolerance_fraction < 0:
        raise ValueError("donor length tolerance must be non-negative")
    tolerance_tokens = max(8, int(math.ceil(max(1, desired_core_tokens) * tolerance_fraction)))
    candidates: list[dict[str, Any]] = []
    for sequence in donor_sequences:
        if int(sequence.subject_id) == int(case.subject_id):
            continue
        tokens = tuple(int(v) for v in sequence.token_ids)
        starts = _encounter_start_indices(tokens, vocabulary=vocabulary)
        if len(starts) < 2:
            continue
        for current_pos in range(1, len(starts)):
            boundary = starts[current_pos]
            prefix = tokens[:boundary]
            ends = _encounter_end_indices(prefix, vocabulary=vocabulary)
            if not ends:
                continue
            end_exclusive = ends[-1] + 1  # deliberately exclude donor's bridge into its next encounter
            prior_starts = starts[:current_pos]
            low = max(1, int(desired_prior_encounters) - 2)
            high = min(len(prior_starts), int(desired_prior_encounters) + 2)
            for k in range(low, high + 1):
                start_index = prior_starts[-k]
                donor_core = tokens[start_index:end_exclusive]
                if not donor_core or len(donor_core) > core_budget:
                    continue
                diff = len(donor_core) - int(desired_core_tokens)
                candidates.append({
                    "subject_id": int(sequence.subject_id), "boundary": int(boundary),
                    "core": donor_core, "encounters": int(k), "length_difference": int(diff),
                    "fraction_difference": (0.0 if desired_core_tokens == 0 else abs(diff) / desired_core_tokens),
                    "within_tolerance": abs(diff) <= tolerance_tokens,
                    "encounter_difference": abs(k - int(desired_prior_encounters)),
                    "tie": _stable_hex(case.evaluation_case_id, sequence.subject_id, boundary, start_index, seed=donor_seed),
                })
    return candidates


def _select_wrong_patient_histories(
    *, case: EncounterCase, donor_sequences: Sequence[SubjectSequence], vocabulary: SeekVocabulary,
    desired_core_tokens: int, desired_prior_encounters: int, core_budget: int,
    donor_seed: int, donor_replicates: int, tolerance_fraction: float,
    require_matched: bool,
) -> tuple[dict[str, Any], ...]:
    if donor_replicates < 1:
        raise ValueError("wrong-history donor replicates must be at least one")
    candidates = _donor_candidates(
        case=case, donor_sequences=donor_sequences, vocabulary=vocabulary,
        desired_core_tokens=desired_core_tokens, desired_prior_encounters=desired_prior_encounters,
        core_budget=core_budget, donor_seed=donor_seed, tolerance_fraction=tolerance_fraction,
    )
    if not candidates:
        raise ValueError(f"No other-patient donor histories are available for {case.evaluation_case_id}")
    # Keep the single best complete-encounter candidate per donor subject, then
    # choose distinct donor patients. This avoids one donor contributing multiple
    # correlated pseudo-replicates.
    best_by_subject: dict[int, dict[str, Any]] = {}
    def rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (not bool(row["within_tolerance"]), int(row["encounter_difference"]), abs(int(row["length_difference"])), str(row["tie"]))
    for row in candidates:
        sid = int(row["subject_id"])
        if sid not in best_by_subject or rank(row) < rank(best_by_subject[sid]):
            best_by_subject[sid] = row
    ranked = sorted(best_by_subject.values(), key=rank)
    if require_matched:
        ranked = [row for row in ranked if bool(row["within_tolerance"])]
    if len(ranked) < donor_replicates:
        raise ValueError(
            f"Only {len(ranked)} suitable distinct donor patients available for {case.evaluation_case_id}; "
            f"need {donor_replicates}. Increase --donor-pool-size or relax donor tolerance."
        )
    return tuple(ranked[:donor_replicates])


def build_history_contexts(
    case: EncounterCase, *, vocabulary: SeekVocabulary, context_length: int,
    donor_sequences: Sequence[SubjectSequence], recent_encounters: int = 3,
    donor_seed: int = 1729, donor_replicates: int = 3,
    donor_length_tolerance_fraction: float = 0.15,
    conditions: Iterable[str] = PRIMARY_HISTORY_CONDITIONS,
    require_matched_wrong_history: bool = True,
) -> tuple[HistoryContext, ...]:
    """Construct controlled paired prompts while keeping the target exactly fixed.

    v0.18's primary conditions preserve the target patient's static header and
    exact temporal bridge into the current encounter. Only prior encounter content
    changes. Wrong-patient histories are complete encounter suffixes from distinct
    donor patients and never include the donor's own bridge into its next encounter.
    """
    requested = tuple(dict.fromkeys(str(value) for value in conditions))
    unknown = sorted(
        value for value in set(requested)
        if value not in set(HISTORY_CONDITIONS) and parse_history_depth_condition(value) is None
    )
    if unknown:
        raise ValueError(f"Unknown history-ablation conditions: {unknown}")
    if not requested:
        raise ValueError("At least one history-ablation condition is required")
    target = tuple(int(v) for v in case.observed_target_token_ids)
    current_prefix = tuple(int(v) for v in case.prompt_token_ids[case.encounter_start_token_index : case.cutoff_token_index_exclusive])
    if not target or not current_prefix:
        raise ValueError(f"Case {case.evaluation_case_id} requires non-empty current prefix and target")
    history_budget = int(context_length) - len(target) - len(current_prefix)
    if history_budget < 0:
        raise ValueError(f"Current prefix + target exceed context length for {case.evaluation_case_id}")

    header, prior_core, bridge, prior_count = _history_components(case, vocabulary=vocabulary)
    fixed_scaffold = len(header) + len(bridge)
    if fixed_scaffold > history_budget:
        raise ValueError(
            f"Target header + temporal bridge ({fixed_scaffold}) exceed history budget ({history_budget}) "
            f"for {case.evaluation_case_id}"
        )
    core_budget = history_budget - fixed_scaffold
    effective_true_core = _history_tail(prior_core, budget=core_budget)
    effective_prior_starts = _encounter_start_indices(effective_true_core, vocabulary=vocabulary)
    effective_prior_count = max(1, len(effective_prior_starts)) if prior_core else 0
    contexts: list[HistoryContext] = []

    if "true_history" in requested:
        contexts.append(_controlled_context(
            case=case, condition="true_history", patient_header=header, prior_core=prior_core,
            target_bridge=bridge, current_prefix=current_prefix, core_budget=core_budget,
            available_prior_encounter_count=prior_count, logical_prior_core_count=len(prior_core),
            prior_encounters_included=prior_count,
        ))
    if "no_prior_history" in requested:
        contexts.append(_controlled_context(
            case=case, condition="no_prior_history", patient_header=header, prior_core=(),
            target_bridge=bridge, current_prefix=current_prefix, core_budget=0,
            available_prior_encounter_count=prior_count, logical_prior_core_count=0,
            prior_encounters_included=0,
        ))
    if "recent_history" in requested:
        recent_core, included = _recent_core(prior_core, vocabulary=vocabulary, recent_encounters=recent_encounters)
        contexts.append(_controlled_context(
            case=case, condition="recent_history", patient_header=header, prior_core=recent_core,
            target_bridge=bridge, current_prefix=current_prefix, core_budget=core_budget,
            available_prior_encounter_count=prior_count, logical_prior_core_count=len(recent_core),
            prior_encounters_included=included,
        ))
    for depth_condition in requested:
        depth = parse_history_depth_condition(depth_condition)
        if depth is None:
            continue
        depth_core, included = _recent_core(
            prior_core, vocabulary=vocabulary, recent_encounters=depth
        )
        contexts.append(_controlled_context(
            case=case, condition=depth_condition, patient_header=header, prior_core=depth_core,
            target_bridge=bridge, current_prefix=current_prefix, core_budget=core_budget,
            available_prior_encounter_count=prior_count, logical_prior_core_count=len(depth_core),
            prior_encounters_included=included,
        ))
    if "wrong_patient_history" in requested:
        donor_rows = _select_wrong_patient_histories(
            case=case, donor_sequences=donor_sequences, vocabulary=vocabulary,
            desired_core_tokens=len(effective_true_core), desired_prior_encounters=effective_prior_count,
            core_budget=core_budget, donor_seed=donor_seed, donor_replicates=donor_replicates,
            tolerance_fraction=donor_length_tolerance_fraction,
            require_matched=require_matched_wrong_history,
        )
        for rank_index, donor in enumerate(donor_rows):
            contexts.append(_controlled_context(
                case=case, condition="wrong_patient_history", patient_header=header,
                prior_core=donor["core"], target_bridge=bridge, current_prefix=current_prefix,
                core_budget=core_budget, available_prior_encounter_count=prior_count,
                logical_prior_core_count=len(donor["core"]), prior_encounters_included=int(donor["encounters"]),
                context_variant=rank_index, donor_subject_id=int(donor["subject_id"]),
                donor_boundary_token_index=int(donor["boundary"]), donor_history_core_token_count=len(donor["core"]),
                wrong_history_length_difference=int(donor["length_difference"]),
                wrong_history_length_fraction_difference=float(donor["fraction_difference"]),
                wrong_history_within_tolerance=bool(donor["within_tolerance"]),
            ))
    if "encounter_only" in requested:
        contexts.append(_legacy_encounter_only_context(
            case=case, current_prefix=current_prefix, patient_header=header, target_bridge=bridge,
            available_prior_encounter_count=prior_count,
        ))

    if len({context.target_sha256 for context in contexts}) != 1:
        raise AssertionError("History-ablation contexts do not share an identical target")
    controlled = [
        c for c in contexts
        if c.condition in set(PRIMARY_HISTORY_CONDITIONS)
        or parse_history_depth_condition(c.condition) is not None
    ]
    if controlled:
        if len({c.patient_header_sha256 for c in controlled}) != 1:
            raise AssertionError("Controlled history conditions changed the target patient header")
        if len({c.target_bridge_sha256 for c in controlled}) != 1:
            raise AssertionError("Controlled history conditions changed the target temporal bridge")
        if not all(c.patient_header_preserved and c.target_bridge_preserved for c in controlled):
            raise AssertionError("Controlled history condition failed scaffold-preservation invariant")
    return tuple(contexts)


def deterministic_donor_subject_ids(
    subject_ids: Iterable[int], *, limit: int, seed: int
) -> tuple[int, ...]:
    """Stable pseudo-random donor pool independent of source row order."""

    if limit < 1:
        raise ValueError("donor pool size must be at least one")
    unique = sorted({int(value) for value in subject_ids})
    ranked = sorted(
        unique,
        key=lambda subject_id: (_stable_hex(subject_id, seed=seed), subject_id),
    )
    return tuple(ranked[: min(limit, len(ranked))])


def history_case_target_profile(
    case: EncounterCase, *, vocabulary: SeekVocabulary
) -> dict[str, Any]:
    """Describe the immutable encounter target for ablation eligibility/inspection."""

    target_ids = tuple(int(value) for value in case.observed_target_token_ids)
    roles = [token_evaluation_role(vocabulary.entry(token_id)) for token_id in target_ids]
    families = [vocabulary.category(token_id) for token_id in target_ids]
    clinical_count = sum(role == CLINICAL_ROLE for role in roles)
    structural_count = sum(role in STRUCTURAL_ROLES for role in roles)
    record: dict[str, Any] = {
        "evaluation_case_id": case.evaluation_case_id,
        "subject_id": int(case.subject_id),
        "encounter_index": int(case.encounter_index),
        "encounter_type": str(case.encounter_type),
        "encounter_id": case.encounter_id,
        "target_token_count": len(target_ids),
        "clinical_target_token_count": int(clinical_count),
        "clinical_target_fraction": (
            None if not target_ids else float(clinical_count / len(target_ids))
        ),
        "structural_target_token_count": int(structural_count),
        "encounter_context_target_token_count": int(
            sum(role == "encounter_context" for role in roles)
        ),
        "target_sha256": _token_sha256(target_ids),
    }
    for family in CLINICAL_FAMILIES:
        record[f"{family}_target_token_count"] = int(
            sum(value == family for value in families)
        )
    header, prior_core, bridge, prior_count = _history_components(case, vocabulary=vocabulary)
    if prior_count < 3:
        depth_bin = "0-2"
    elif prior_count <= 5:
        depth_bin = "3-5"
    elif prior_count <= 10:
        depth_bin = "6-10"
    elif prior_count <= 20:
        depth_bin = "11-20"
    else:
        depth_bin = "21+"
    record.update({
        "prior_encounter_count": int(prior_count),
        "patient_header_token_count": len(header),
        "prior_history_core_token_count": len(prior_core),
        "target_bridge_token_count": len(bridge),
        "history_depth_bin": depth_bin,
    })
    return record


def prepare_history_ablation_contexts(
    *,
    cohort_path: Path,
    tokenized_root: Path,
    vocabulary: SeekVocabulary,
    context_length: int,
    split: str,
    limit: int | None = None,
    minimum_prior_encounters: int = 1,
    minimum_clinical_target_tokens: int = 0,
    recent_encounters: int = 3,
    donor_pool_size: int = 128,
    donor_seed: int = 1729,
    donor_replicates: int = 3,
    donor_length_tolerance_fraction: float = 0.15,
    conditions: Iterable[str] = PRIMARY_HISTORY_CONDITIONS,
    require_matched_wrong_history: bool = True,
    progress: ProgressReporter | None = None,
) -> tuple[dict[str, Any], tuple[EncounterCase, ...], tuple[HistoryContext, ...]]:
    """Load a frozen encounter cohort and construct all requested contexts."""

    from seek.evaluation.cohort import load_encounter_cohort

    manifest, all_cases = load_encounter_cohort(cohort_path)
    if str(manifest.get("parameters", {}).get("split")) != str(split):
        raise ValueError("History-ablation split does not match frozen cohort split")
    if int(minimum_prior_encounters) < 0:
        raise ValueError("minimum_prior_encounters cannot be negative")
    if int(minimum_clinical_target_tokens) < 0:
        raise ValueError("minimum_clinical_target_tokens cannot be negative")
    source_profiles: list[dict[str, Any]] = []
    if progress is not None:
        progress.reset(label="history-sample/profile-cases")
    for index, case in enumerate(all_cases, start=1):
        source_profiles.append(history_case_target_profile(case, vocabulary=vocabulary))
        if progress is not None:
            progress.progress(index, len(all_cases), message="eligibility profiling")
    profile_by_id = {str(row["evaluation_case_id"]): row for row in source_profiles}
    prior_eligible = {
        str(row["evaluation_case_id"])
        for row in source_profiles
        if int(row["prior_encounter_count"]) >= int(minimum_prior_encounters)
    }
    clinical_eligible = {
        str(row["evaluation_case_id"])
        for row in source_profiles
        if int(row["clinical_target_token_count"]) >= int(minimum_clinical_target_tokens)
    }
    eligible_ids = prior_eligible & clinical_eligible
    eligible_cases = tuple(case for case in all_cases if case.evaluation_case_id in eligible_ids)
    manifest = dict(manifest)
    manifest["history_ablation_eligibility"] = {
        "source_cases": len(all_cases),
        "eligible_before_limit": len(eligible_cases),
        "excluded_insufficient_prior_history": len(all_cases) - len(prior_eligible),
        "excluded_insufficient_clinical_target": len(all_cases) - len(clinical_eligible),
        "minimum_prior_encounters": int(minimum_prior_encounters),
        "minimum_clinical_target_tokens": int(minimum_clinical_target_tokens),
    }
    if limit is not None and int(limit) < 1:
        raise ValueError("limit must be at least one")
    cases = eligible_cases if limit is None else eligible_cases[: int(limit)]
    if not cases:
        raise ValueError(
            "History-ablation evaluation does not contain any cases after the "
            "minimum-prior-encounters / minimum-clinical-target-tokens filters"
        )
    selected_profiles = [profile_by_id[case.evaluation_case_id] for case in cases]
    def _counts(field: str) -> dict[str, int]:
        output: dict[str, int] = {}
        for row in selected_profiles:
            key = str(row[field])
            output[key] = output.get(key, 0) + 1
        return dict(sorted(output.items()))
    manifest["history_ablation_eligibility"].update({
        "selected_cases": len(cases),
        "encounter_type_counts": _counts("encounter_type"),
        "history_depth_counts": _counts("history_depth_bin"),
        "target_family_case_counts": {
            family: sum(int(row[f"{family}_target_token_count"]) > 0 for row in selected_profiles)
            for family in CLINICAL_FAMILIES
        },
    })

    requested = tuple(dict.fromkeys(str(value) for value in conditions))
    needs_donors = "wrong_patient_history" in requested
    donor_sequences: tuple[SubjectSequence, ...] = tuple()
    if needs_donors:
        if progress is None:
            available_subjects = list_subject_ids(tokenized_root, split=split)
        else:
            with progress.phase("enumerating wrong-history donor subjects"):
                available_subjects = list_subject_ids(tokenized_root, split=split)
        donor_ids = deterministic_donor_subject_ids(
            available_subjects,
            limit=donor_pool_size,
            seed=donor_seed,
        )
        selected_subjects = {int(case.subject_id) for case in cases}
        donor_ids = tuple(sorted(set(donor_ids) | selected_subjects))
        if progress is None:
            donor_sequences = load_subject_sequences(
                tokenized_root, subject_ids=donor_ids, split=split
            )
        else:
            with progress.phase(f"loading {len(donor_ids):,} donor/target subject sequences"):
                donor_sequences = load_subject_sequences(
                    tokenized_root, subject_ids=donor_ids, split=split
                )
            progress.message(f"donor sequences loaded={len(donor_sequences):,}")

    contexts: list[HistoryContext] = []
    if progress is not None:
        progress.reset(label="history-sample/build-contexts")
    for case_index, case in enumerate(cases, start=1):
        contexts.extend(
            build_history_contexts(
                case,
                vocabulary=vocabulary,
                context_length=context_length,
                donor_sequences=donor_sequences,
                recent_encounters=recent_encounters,
                donor_seed=donor_seed,
                donor_replicates=donor_replicates,
                donor_length_tolerance_fraction=donor_length_tolerance_fraction,
                conditions=requested,
                require_matched_wrong_history=require_matched_wrong_history,
            )
        )
        if progress is not None:
            progress.progress(
                case_index, len(cases),
                message=f"contexts={len(contexts):,}",
            )
    return manifest, tuple(cases), tuple(contexts)


def build_history_ablation_sample(
    *,
    name: str,
    cohort_path: Path,
    tokenized_root: Path,
    vocabulary: SeekVocabulary,
    vocabulary_path: Path,
    context_length: int,
    split: str,
    run_name: str,
    run_identity: str | None,
    dataset_size: str,
    minimum_prior_encounters: int = 1,
    minimum_clinical_target_tokens: int = 0,
    recent_encounters: int = 3,
    donor_pool_size: int = 128,
    donor_seed: int = 1729,
    donor_replicates: int = 3,
    donor_length_tolerance_fraction: float = 0.15,
    conditions: Iterable[str] = PRIMARY_HISTORY_CONDITIONS,
    require_matched_wrong_history: bool = True,
    limit: int | None = None,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Freeze exact paired prompts/targets for checkpoint-matched history ablation."""

    if not str(name).strip():
        raise ValueError("History-ablation sample name cannot be empty")
    cohort_manifest, cases, contexts = prepare_history_ablation_contexts(
        cohort_path=Path(cohort_path),
        tokenized_root=Path(tokenized_root),
        vocabulary=vocabulary,
        context_length=int(context_length),
        split=str(split),
        limit=limit,
        minimum_prior_encounters=int(minimum_prior_encounters),
        minimum_clinical_target_tokens=int(minimum_clinical_target_tokens),
        recent_encounters=int(recent_encounters),
        donor_pool_size=int(donor_pool_size),
        donor_seed=int(donor_seed),
        donor_replicates=int(donor_replicates),
        donor_length_tolerance_fraction=float(donor_length_tolerance_fraction),
        conditions=conditions,
        require_matched_wrong_history=bool(require_matched_wrong_history),
        progress=progress,
    )
    context_records = [context.to_sample_record() for context in contexts]
    profile_records = [
        history_case_target_profile(case, vocabulary=vocabulary) for case in cases
    ]
    context_identity = hashlib.sha256(
        json.dumps(
            [
                {
                    "evaluation_case_id": row["evaluation_case_id"],
                    "condition": row["condition"],
                    "context_variant": int(row.get("context_variant") or 0),
                    "prompt_sha256": row["prompt_sha256"],
                    "target_sha256": row["target_sha256"],
                }
                for row in context_records
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    conditions_tuple = tuple(dict.fromkeys(str(value) for value in conditions))
    identity_payload = {
        "source_cohort_identity": cohort_manifest.get("cohort_identity"),
        "split": str(split),
        "vocabulary_sha256": sha256_file(Path(vocabulary_path)),
        "context_length": int(context_length),
        "conditions": list(conditions_tuple),
        "minimum_prior_encounters": int(minimum_prior_encounters),
        "minimum_clinical_target_tokens": int(minimum_clinical_target_tokens),
        "recent_encounters": int(recent_encounters),
        "donor_pool_size": int(donor_pool_size),
        "donor_seed": int(donor_seed),
        "donor_replicates": int(donor_replicates),
        "donor_length_tolerance_fraction": float(donor_length_tolerance_fraction),
        "context_contract": "controlled_scaffold_v2",
        "require_matched_wrong_history": bool(require_matched_wrong_history),
        "context_identity": context_identity,
        "case_ids": [case.evaluation_case_id for case in cases],
    }
    sample_identity = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return {
        "status": "passed",
        "format_version": "0.2",
        "taxonomy_version": TAXONOMY_VERSION,
        "created_at_utc": _utc_now_iso(),
        "name": str(name),
        "identity": sample_identity,
        "sample_identity": sample_identity,
        "context_identity": context_identity,
        "run_name": str(run_name),
        "run_identity": run_identity,
        "dataset_size": str(dataset_size),
        "split": str(split),
        "context_length": int(context_length),
        "vocabulary": {
            "path": str(Path(vocabulary_path).resolve()),
            "sha256": sha256_file(Path(vocabulary_path)),
        },
        "source_cohort": {
            "name": cohort_manifest.get("name"),
            "identity": cohort_manifest.get("cohort_identity"),
            "source_path": str(Path(cohort_path).resolve()),
            "source_case_count": cohort_manifest.get("case_count"),
        },
        "case_count": len(cases),
        "context_count": len(contexts),
        "eligibility_audit": cohort_manifest.get("history_ablation_eligibility"),
        "donor_match_audit": {
            "donor_contexts": sum(c.condition == "wrong_patient_history" for c in contexts),
            "distinct_donor_subjects": len({c.donor_subject_id for c in contexts if c.donor_subject_id is not None}),
            "within_tolerance_fraction": (
                None
                if not [c for c in contexts if c.condition == "wrong_patient_history"]
                else sum(bool(c.wrong_history_within_tolerance) for c in contexts if c.condition == "wrong_patient_history")
                / sum(c.condition == "wrong_patient_history" for c in contexts)
            ),
            "mean_absolute_length_difference": (
                None
                if not [c for c in contexts if c.condition == "wrong_patient_history"]
                else float(np.mean([abs(int(c.wrong_history_length_difference or 0)) for c in contexts if c.condition == "wrong_patient_history"]))
            ),
        },
        "conditions": list(conditions_tuple),
        "parameters": {
            "minimum_prior_encounters": int(minimum_prior_encounters),
            "minimum_clinical_target_tokens": int(minimum_clinical_target_tokens),
            "recent_encounters": int(recent_encounters),
            "donor_pool_size": int(donor_pool_size),
            "donor_seed": int(donor_seed),
            "donor_replicates": int(donor_replicates),
            "donor_length_tolerance_fraction": float(donor_length_tolerance_fraction),
            "context_contract": "controlled_scaffold_v2",
            "require_matched_wrong_history": bool(require_matched_wrong_history),
            "bounded": limit is not None,
            "limit": None if limit is None else int(limit),
        },
        "case_ids": [case.evaluation_case_id for case in cases],
        "case_contexts": context_records,
        "case_target_profiles": profile_records,
    }


def write_history_ablation_sample(
    *, sample: Mapping[str, Any], output_root: Path
) -> dict[str, Path]:
    """Persist a frozen history-ablation sample with exact context token IDs."""

    import polars as pl

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "sample_manifest.json"
    contexts_path = root / "case_contexts.parquet"
    profiles_path = root / "case_target_profiles.parquet"
    manifest = {
        key: value
        for key, value in sample.items()
        if key not in {"case_contexts", "case_target_profiles"}
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pl.DataFrame(sample["case_contexts"], infer_schema_length=None).write_parquet(
        contexts_path, compression="zstd", statistics=True
    )
    pl.DataFrame(sample["case_target_profiles"], infer_schema_length=None).write_parquet(
        profiles_path, compression="zstd", statistics=True
    )
    return {
        "sample_manifest": manifest_path,
        "case_contexts": contexts_path,
        "case_target_profiles": profiles_path,
    }


def load_history_ablation_sample(
    path: Path,
) -> tuple[dict[str, Any], tuple[HistoryContext, ...], tuple[dict[str, Any], ...]]:
    """Load exact frozen contexts for checkpoint-matched history ablation."""

    import polars as pl

    root = Path(path)
    if root.is_file():
        manifest_path = root
        root = root.parent
    else:
        manifest_path = root / "sample_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing history-ablation sample manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("status") != "passed"
        or not (manifest.get("identity") or manifest.get("sample_identity"))
    ):
        raise ValueError(f"Invalid history-ablation sample manifest: {manifest_path}")
    context_rows = pl.read_parquet(root / "case_contexts.parquet").to_dicts()
    profile_rows = pl.read_parquet(root / "case_target_profiles.parquet").to_dicts()
    contexts = tuple(HistoryContext.from_record(row) for row in context_rows)
    if len(contexts) != int(manifest["context_count"]):
        raise ValueError("Frozen history-ablation context count does not match manifest")
    case_ids = sorted({context.evaluation_case_id for context in contexts})
    if case_ids != sorted(str(value) for value in manifest.get("case_ids", [])):
        raise ValueError("Frozen history-ablation case IDs do not match manifest")
    identity_rows = []
    use_variants = str(manifest.get("format_version")) != "0.1"
    for context in contexts:
        row = {
            "evaluation_case_id": context.evaluation_case_id,
            "condition": context.condition,
            "prompt_sha256": context.prompt_sha256,
            "target_sha256": context.target_sha256,
        }
        if use_variants:
            row["context_variant"] = int(context.context_variant)
        identity_rows.append(row)
    context_identity = hashlib.sha256(
        json.dumps(identity_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if context_identity != str(manifest["context_identity"]):
        raise ValueError("Frozen history-ablation contexts do not match sample identity")
    return manifest, contexts, tuple(dict(row) for row in profile_rows)


def _group_loss_rows(
    *,
    context: HistoryContext,
    target_ids: np.ndarray,
    losses: np.ndarray,
    vocabulary: SeekVocabulary,
) -> list[dict[str, Any]]:
    if target_ids.ndim != 1 or losses.ndim != 1 or len(target_ids) != len(losses):
        raise ValueError("target IDs and losses must be aligned one-dimensional arrays")

    roles = np.asarray(
        [token_evaluation_role(vocabulary.entry(int(token_id))) for token_id in target_ids],
        dtype=object,
    )
    families = np.asarray(
        [vocabulary.category(int(token_id)) for token_id in target_ids],
        dtype=object,
    )

    def row(group_type: str, group_value: str, mask: np.ndarray) -> dict[str, Any]:
        count = int(mask.sum())
        loss_sum = float(losses[mask].sum(dtype=np.float64)) if count else 0.0
        return {
            "evaluation_case_id": context.evaluation_case_id,
            "subject_id": context.subject_id,
            "encounter_index": context.encounter_index,
            "encounter_type": context.encounter_type,
            "encounter_id": context.encounter_id,
            "condition": context.condition,
            "context_variant": int(context.context_variant),
            "donor_subject_id": context.donor_subject_id,
            "group_type": group_type,
            "group_value": group_value,
            "target_count": count,
            "loss_sum": loss_sum,
            "mean_nll": None if count == 0 else loss_sum / count,
            "perplexity": None if count == 0 else math.exp(loss_sum / count),
        }

    all_mask = np.ones(len(target_ids), dtype=bool)
    rows = [row("overall", "overall", all_mask)]
    structural_mask = np.isin(roles, tuple(STRUCTURAL_ROLES))
    clinical_mask = roles == CLINICAL_ROLE
    rows.extend(
        (
            row("composite", "structural_scaffolding", structural_mask),
            row("composite", "clinical_content", clinical_mask),
            row("composite", "non_structural", ~structural_mask),
        )
    )
    for role in sorted(set(str(value) for value in roles)):
        rows.append(row("role", role, roles == role))
    for family in sorted(set(str(value) for value in families)):
        rows.append(row("family", family, families == family))
    return rows


@torch.inference_mode()
def score_history_context(
    *, bundle: SeekModelBundle, context: HistoryContext
) -> list[dict[str, Any]]:
    """Teacher-force one immutable encounter target under one history context."""

    sequence = (*context.prompt_token_ids, *context.target_token_ids)
    if len(sequence) > bundle.context_length:
        raise ValueError(
            f"Ablation sequence has {len(sequence)} tokens, exceeding model context "
            f"length {bundle.context_length}"
        )
    if len(context.prompt_token_ids) < 1:
        raise ValueError("Ablation context requires at least one prompt token")

    input_ids = torch.tensor([sequence], dtype=torch.long, device=bundle.device)
    attention_mask = torch.ones_like(input_ids)
    outputs = bundle.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    token_losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        labels.reshape(-1),
        reduction="none",
    ).reshape(labels.shape)

    # labels[j] is sequence[j + 1]. The first target is at sequence[prompt_len].
    first_target_label_index = len(context.prompt_token_ids) - 1
    target_losses = token_losses[0, first_target_label_index:]
    target_ids = labels[0, first_target_label_index:]
    if int(target_ids.numel()) != len(context.target_token_ids):
        raise AssertionError("Teacher-forced target mask did not preserve all target tokens")
    if tuple(int(value) for value in target_ids.detach().cpu().tolist()) != (
        context.target_token_ids
    ):
        raise AssertionError("Teacher-forced target IDs differ from immutable target")

    return _group_loss_rows(
        context=context,
        target_ids=target_ids.detach().cpu().numpy().astype(np.int64),
        losses=target_losses.detach().cpu().double().numpy(),
        vocabulary=bundle.vocabulary,
    )


def _metric_key(row: Mapping[str, Any]) -> tuple[str, str]:
    return str(row["group_type"]), str(row["group_value"])




def _collapse_context_replicates(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Average repeated donor contexts within case before case-cluster bootstrap.

    The patient, not the donor context, remains the independent bootstrap unit.
    Each wrong-patient donor predicts the same immutable target, so averaging NLL
    across frozen donor replicates yields one wrong-history value per case.
    """
    grouped: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["evaluation_case_id"]), str(row["condition"]),
            str(row["group_type"]), str(row["group_value"]),
        )
        grouped.setdefault(key, []).append(row)
    collapsed: list[dict[str, Any]] = []
    donor_variability: list[dict[str, Any]] = []
    for key, values in grouped.items():
        counts = {int(row["target_count"]) for row in values}
        if len(counts) != 1:
            raise ValueError(f"Context replicates changed target count for {key}")
        count = next(iter(counts))
        first = dict(values[0])
        loss_values = np.asarray([float(row["loss_sum"]) for row in values], dtype=np.float64)
        first["loss_sum"] = float(np.mean(loss_values))
        first["mean_nll"] = None if count == 0 else float(first["loss_sum"] / count)
        first["perplexity"] = None if count == 0 else math.exp(float(first["mean_nll"]))
        first["context_replicates"] = len(values)
        collapsed.append(first)
        if key[1] == "wrong_patient_history" and len(values) > 1 and count > 0:
            nlls = loss_values / count
            donor_variability.append({
                "evaluation_case_id": key[0],
                "condition": key[1],
                "group_type": key[2],
                "group_value": key[3],
                "target_count": count,
                "donor_replicates": len(values),
                "mean_nll": float(np.mean(nlls)),
                "donor_nll_sd": float(np.std(nlls, ddof=1)),
                "donor_nll_min": float(np.min(nlls)),
                "donor_nll_max": float(np.max(nlls)),
            })
    return collapsed, donor_variability


def summarize_history_ablation(
    *,
    case_metric_rows: Sequence[Mapping[str, Any]],
    condition_order: Sequence[str],
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> dict[str, list[dict[str, Any]]]:
    """Aggregate condition NLLs and paired penalties with case-cluster bootstrap."""

    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least one")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")
    collapsed_rows, donor_variability = _collapse_context_replicates(case_metric_rows)
    case_ids = tuple(
        sorted({str(row["evaluation_case_id"]) for row in collapsed_rows})
    )
    if not case_ids:
        raise ValueError("No case metrics were supplied")
    conditions = tuple(dict.fromkeys(str(value) for value in condition_order))
    if "true_history" not in conditions:
        raise ValueError("History-ablation summary requires true_history")

    lookup: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    group_keys: set[tuple[str, str]] = set()
    for row in collapsed_rows:
        key = (
            str(row["evaluation_case_id"]),
            str(row["condition"]),
            str(row["group_type"]),
            str(row["group_value"]),
        )
        lookup[key] = row
        group_keys.add(_metric_key(row))

    required_groups = set(HEADLINE_GROUPS) | {("family", value) for value in CLINICAL_FAMILIES}
    evaluated_groups = tuple(sorted(group_keys & required_groups))
    alpha = (1.0 - confidence_level) / 2.0
    rng = np.random.default_rng(int(bootstrap_seed))
    sample_indices = rng.integers(
        0,
        len(case_ids),
        size=(int(bootstrap_samples), len(case_ids)),
    )

    condition_summary: list[dict[str, Any]] = []
    paired_deltas: list[dict[str, Any]] = []
    case_deltas: list[dict[str, Any]] = []

    for group_type, group_value in evaluated_groups:
        by_condition: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        valid_conditions: list[str] = []
        for condition in conditions:
            condition_rows = [
                lookup.get((case_id, condition, group_type, group_value))
                for case_id in case_ids
            ]
            # Family rows are intentionally sparse at scoring time. A missing row
            # therefore means that case has zero target tokens from this family.
            # Headline groups should always be present and still fail loudly.
            if any(row is None for row in condition_rows) and group_type != "family":
                continue
            counts = np.asarray(
                [0 if row is None else int(row["target_count"]) for row in condition_rows],
                dtype=np.float64,
            )
            losses = np.asarray(
                [0.0 if row is None else float(row["loss_sum"]) for row in condition_rows],
                dtype=np.float64,
            )
            by_condition[condition] = (counts, losses)
            valid_conditions.append(condition)
            total_count = float(counts.sum())
            estimate = None if total_count <= 0 else float(losses.sum() / total_count)
            case_nlls = np.full(len(case_ids), np.nan, dtype=np.float64)
            defined_cases = counts > 0
            case_nlls[defined_cases] = losses[defined_cases] / counts[defined_cases]
            macro_estimate = (
                None
                if not np.any(defined_cases)
                else float(np.nanmean(case_nlls))
            )
            bootstrap_counts = counts[sample_indices].sum(axis=1)
            bootstrap_losses = losses[sample_indices].sum(axis=1)
            valid = bootstrap_counts > 0
            distribution = np.full(int(bootstrap_samples), np.nan, dtype=np.float64)
            distribution[valid] = bootstrap_losses[valid] / bootstrap_counts[valid]
            macro_distribution = np.full(
                int(bootstrap_samples), np.nan, dtype=np.float64
            )
            sampled_case_nlls = case_nlls[sample_indices]
            sampled_defined = np.isfinite(sampled_case_nlls)
            sampled_counts = sampled_defined.sum(axis=1)
            macro_valid = sampled_counts > 0
            macro_distribution[macro_valid] = (
                np.nansum(sampled_case_nlls[macro_valid], axis=1)
                / sampled_counts[macro_valid]
            )
            finite = distribution[np.isfinite(distribution)]
            macro_finite = macro_distribution[np.isfinite(macro_distribution)]
            condition_summary.append(
                {
                    "condition": condition,
                    "group_type": group_type,
                    "group_value": group_value,
                    "cases": len(case_ids),
                    "defined_cases": int(np.sum(defined_cases)),
                    "target_count": int(total_count),
                    "mean_nll": estimate,
                    "perplexity": None if estimate is None else math.exp(estimate),
                    "ci_lower": (
                        None if finite.size == 0 else float(np.quantile(finite, alpha))
                    ),
                    "ci_upper": (
                        None
                        if finite.size == 0
                        else float(np.quantile(finite, 1.0 - alpha))
                    ),
                    "macro_mean_nll": macro_estimate,
                    "macro_ci_lower": (
                        None
                        if macro_finite.size == 0
                        else float(np.quantile(macro_finite, alpha))
                    ),
                    "macro_ci_upper": (
                        None
                        if macro_finite.size == 0
                        else float(np.quantile(macro_finite, 1.0 - alpha))
                    ),
                    "bootstrap_samples": int(bootstrap_samples),
                    "confidence_level": float(confidence_level),
                }
            )

        if "true_history" not in by_condition:
            continue
        true_counts, true_losses = by_condition["true_history"]
        true_total_count = float(true_counts.sum())
        true_estimate = (
            None
            if true_total_count <= 0
            else float(true_losses.sum() / true_total_count)
        )
        true_case_nlls = np.full(len(case_ids), np.nan, dtype=np.float64)
        true_defined = true_counts > 0
        true_case_nlls[true_defined] = (
            true_losses[true_defined] / true_counts[true_defined]
        )
        true_boot_counts = true_counts[sample_indices].sum(axis=1)
        true_boot_losses = true_losses[sample_indices].sum(axis=1)
        true_distribution = np.full(int(bootstrap_samples), np.nan, dtype=np.float64)
        true_valid = true_boot_counts > 0
        true_distribution[true_valid] = (
            true_boot_losses[true_valid] / true_boot_counts[true_valid]
        )

        for condition in valid_conditions:
            if condition == "true_history":
                continue
            counts, losses = by_condition[condition]
            for case_index, case_id in enumerate(case_ids):
                true_count = int(true_counts[case_index])
                ablated_count = int(counts[case_index])
                if true_count != ablated_count:
                    raise ValueError(
                        "History-ablation target counts changed across conditions for "
                        f"{case_id}, {group_type}/{group_value}: "
                        f"{true_count} != {ablated_count}"
                    )
                true_case_nll = (
                    None
                    if true_count <= 0
                    else float(true_losses[case_index] / true_count)
                )
                ablated_case_nll = (
                    None
                    if ablated_count <= 0
                    else float(losses[case_index] / ablated_count)
                )
                true_row = lookup.get((
                    case_id,
                    "true_history",
                    group_type,
                    group_value,
                ))
                if true_row is None:
                    true_row = lookup[(
                        case_id,
                        "true_history",
                        "overall",
                        "overall",
                    )]
                case_deltas.append(
                    {
                        "evaluation_case_id": case_id,
                        "subject_id": int(true_row["subject_id"]),
                        "encounter_index": (
                            None
                            if true_row.get("encounter_index") is None
                            else int(true_row["encounter_index"])
                        ),
                        "encounter_type": (
                            None
                            if true_row.get("encounter_type") is None
                            else str(true_row["encounter_type"])
                        ),
                        "encounter_id": true_row.get("encounter_id"),
                        "reference_condition": "true_history",
                        "ablated_condition": condition,
                        "group_type": group_type,
                        "group_value": group_value,
                        "target_count": true_count,
                        "true_history_nll": true_case_nll,
                        "ablated_nll": ablated_case_nll,
                        "nll_penalty": (
                            None
                            if true_case_nll is None or ablated_case_nll is None
                            else ablated_case_nll - true_case_nll
                        ),
                    }
                )
            total_count = float(counts.sum())
            estimate = None if total_count <= 0 else float(losses.sum() / total_count)
            penalty = (
                None
                if estimate is None or true_estimate is None
                else estimate - true_estimate
            )
            boot_counts = counts[sample_indices].sum(axis=1)
            boot_losses = losses[sample_indices].sum(axis=1)
            distribution = np.full(int(bootstrap_samples), np.nan, dtype=np.float64)
            valid = boot_counts > 0
            distribution[valid] = boot_losses[valid] / boot_counts[valid]
            delta_distribution = distribution - true_distribution
            finite = delta_distribution[np.isfinite(delta_distribution)]

            ablated_case_nlls = np.full(len(case_ids), np.nan, dtype=np.float64)
            ablated_defined = counts > 0
            ablated_case_nlls[ablated_defined] = (
                losses[ablated_defined] / counts[ablated_defined]
            )
            paired_case_penalties = ablated_case_nlls - true_case_nlls
            paired_defined = np.isfinite(paired_case_penalties)
            macro_penalty = (
                None
                if not np.any(paired_defined)
                else float(np.nanmean(paired_case_penalties))
            )
            sampled_penalties = paired_case_penalties[sample_indices]
            sampled_defined = np.isfinite(sampled_penalties)
            sampled_defined_counts = sampled_defined.sum(axis=1)
            macro_delta_distribution = np.full(
                int(bootstrap_samples), np.nan, dtype=np.float64
            )
            macro_valid = sampled_defined_counts > 0
            macro_delta_distribution[macro_valid] = (
                np.nansum(sampled_penalties[macro_valid], axis=1)
                / sampled_defined_counts[macro_valid]
            )
            macro_finite = macro_delta_distribution[
                np.isfinite(macro_delta_distribution)
            ]
            paired_deltas.append(
                {
                    "reference_condition": "true_history",
                    "ablated_condition": condition,
                    "group_type": group_type,
                    "group_value": group_value,
                    "cases": len(case_ids),
                    "defined_cases": int(np.sum(paired_defined)),
                    "nll_penalty": penalty,
                    "ci_lower": (
                        None if finite.size == 0 else float(np.quantile(finite, alpha))
                    ),
                    "ci_upper": (
                        None
                        if finite.size == 0
                        else float(np.quantile(finite, 1.0 - alpha))
                    ),
                    "macro_nll_penalty": macro_penalty,
                    "macro_ci_lower": (
                        None
                        if macro_finite.size == 0
                        else float(np.quantile(macro_finite, alpha))
                    ),
                    "macro_ci_upper": (
                        None
                        if macro_finite.size == 0
                        else float(np.quantile(macro_finite, 1.0 - alpha))
                    ),
                    "bootstrap_samples": int(bootstrap_samples),
                    "confidence_level": float(confidence_level),
                }
            )

    return {
        "condition_summary": condition_summary,
        "paired_condition_deltas": paired_deltas,
        "case_condition_deltas": case_deltas,
        "donor_variability": donor_variability,
    }



def build_history_depth_response_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Summarize controlled history-depth conditions on clinical target tokens."""

    conditions = [str(value) for value in result.get("conditions", [])]
    recent_encounters = int(result.get("recent_encounters") or 3)
    condition_rows = {
        str(row["condition"]): row
        for row in result.get("condition_summary", [])
        if str(row.get("group_type")) == "composite"
        and str(row.get("group_value")) == "clinical_content"
    }
    delta_rows = {
        str(row["ablated_condition"]): row
        for row in result.get("paired_condition_deltas", [])
        if str(row.get("group_type")) == "composite"
        and str(row.get("group_value")) == "clinical_content"
    }
    contexts_by_condition: dict[str, list[Mapping[str, Any]]] = {}
    for row in result.get("case_contexts", []):
        if int(row.get("context_variant") or 0) != 0:
            continue
        contexts_by_condition.setdefault(str(row["condition"]), []).append(row)

    canonical: dict[int, str] = {}
    if "no_prior_history" in conditions:
        canonical[0] = "no_prior_history"
    for condition in conditions:
        depth = parse_history_depth_condition(condition)
        if depth is not None:
            canonical[depth] = condition
    if "recent_history" in conditions and recent_encounters not in canonical:
        canonical[recent_encounters] = "recent_history"

    def context_stats(condition: str) -> tuple[float | None, float | None]:
        rows = contexts_by_condition.get(condition, [])
        included = [
            int(row["prior_encounters_included"])
            for row in rows
            if row.get("prior_encounters_included") is not None
        ]
        truncated = [int(row.get("left_truncated_history_tokens") or 0) > 0 for row in rows]
        return (
            None if not included else float(np.mean(included)),
            None if not truncated else float(np.mean(truncated)),
        )

    rows: list[dict[str, Any]] = []
    for depth in sorted(canonical):
        condition = canonical[depth]
        metric = condition_rows.get(condition)
        if metric is None:
            continue
        delta = delta_rows.get(condition)
        mean_included, fraction_truncated = context_stats(condition)
        rows.append({
            "depth_label": str(depth),
            "requested_prior_encounters": int(depth),
            "condition": condition,
            "cases": int(metric.get("cases") or 0),
            "target_count": int(metric.get("target_count") or 0),
            "mean_prior_encounters_included": mean_included,
            "fraction_cases_left_truncated": fraction_truncated,
            "mean_nll": metric.get("mean_nll"),
            "ci_lower": metric.get("ci_lower"),
            "ci_upper": metric.get("ci_upper"),
            "macro_mean_nll": metric.get("macro_mean_nll"),
            "macro_ci_lower": metric.get("macro_ci_lower"),
            "macro_ci_upper": metric.get("macro_ci_upper"),
            "nll_penalty_vs_full": None if delta is None else delta.get("nll_penalty"),
            "penalty_ci_lower": None if delta is None else delta.get("ci_lower"),
            "penalty_ci_upper": None if delta is None else delta.get("ci_upper"),
            "macro_nll_penalty_vs_full": None if delta is None else delta.get("macro_nll_penalty"),
        })

    full = condition_rows.get("true_history")
    if full is not None:
        mean_included, fraction_truncated = context_stats("true_history")
        rows.append({
            "depth_label": "full",
            "requested_prior_encounters": None,
            "condition": "true_history",
            "cases": int(full.get("cases") or 0),
            "target_count": int(full.get("target_count") or 0),
            "mean_prior_encounters_included": mean_included,
            "fraction_cases_left_truncated": fraction_truncated,
            "mean_nll": full.get("mean_nll"),
            "ci_lower": full.get("ci_lower"),
            "ci_upper": full.get("ci_upper"),
            "macro_mean_nll": full.get("macro_mean_nll"),
            "macro_ci_lower": full.get("macro_ci_lower"),
            "macro_ci_upper": full.get("macro_ci_upper"),
            "nll_penalty_vs_full": 0.0,
            "penalty_ci_lower": 0.0,
            "penalty_ci_upper": 0.0,
            "macro_nll_penalty_vs_full": 0.0,
        })
    return rows

def _bootstrap_interval(
    values: np.ndarray, confidence_level: float
) -> tuple[float | None, float | None]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None, None
    alpha = (1.0 - float(confidence_level)) / 2.0
    return (
        float(np.quantile(finite, alpha)),
        float(np.quantile(finite, 1.0 - alpha)),
    )


def _history_case_delta_lookup(
    result: Mapping[str, Any],
    *,
    group_type: str,
    group_value: str,
    condition: str,
) -> dict[str, Mapping[str, Any]]:
    return {
        str(row["evaluation_case_id"]): row
        for row in result.get("case_condition_deltas", [])
        if str(row.get("group_type")) == str(group_type)
        and str(row.get("group_value")) == str(group_value)
        and str(row.get("ablated_condition")) == str(condition)
    }


def _history_case_contrast(
    result: Mapping[str, Any],
    *,
    group_type: str,
    group_value: str,
    minuend_condition: str,
    subtrahend_condition: str,
) -> dict[str, dict[str, Any]]:
    """Return H(minuend)-H(subtrahend) for aligned cases."""

    minuend = _history_case_delta_lookup(
        result,
        group_type=group_type,
        group_value=group_value,
        condition=minuend_condition,
    )
    if subtrahend_condition == "true_history":
        case_ids = sorted(minuend)
        subtrahend: dict[str, Mapping[str, Any]] = {}
    else:
        subtrahend = _history_case_delta_lookup(
            result,
            group_type=group_type,
            group_value=group_value,
            condition=subtrahend_condition,
        )
        if set(minuend) != set(subtrahend):
            raise ValueError(
                "History contrast case alignment changed for "
                f"{group_type}/{group_value}: {minuend_condition} vs "
                f"{subtrahend_condition}"
            )
        case_ids = sorted(minuend)

    output: dict[str, dict[str, Any]] = {}
    for case_id in case_ids:
        left = minuend[case_id]
        left_count = int(left.get("target_count") or 0)
        right_count = (
            left_count
            if subtrahend_condition == "true_history"
            else int(subtrahend[case_id].get("target_count") or 0)
        )
        if left_count != right_count:
            raise ValueError(
                f"History contrast target count changed for {case_id}/"
                f"{group_type}/{group_value}"
            )
        left_value = left.get("nll_penalty")
        right_value = (
            0.0
            if subtrahend_condition == "true_history"
            else subtrahend[case_id].get("nll_penalty")
        )
        effect = (
            None
            if left_value is None or right_value is None
            else float(left_value) - float(right_value)
        )
        output[case_id] = {
            "evaluation_case_id": case_id,
            "target_count": left_count,
            "effect_value": effect,
        }
    return output


def _summarize_history_case_contrast(
    cases: Mapping[str, Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> dict[str, Any] | None:
    case_ids = sorted(cases)
    if not case_ids:
        return None
    counts = np.asarray(
        [float(cases[case_id].get("target_count") or 0) for case_id in case_ids],
        dtype=np.float64,
    )
    values = np.asarray(
        [
            np.nan
            if cases[case_id].get("effect_value") is None
            else float(cases[case_id]["effect_value"])
            for case_id in case_ids
        ],
        dtype=np.float64,
    )
    defined = np.isfinite(values) & (counts > 0)
    if not np.any(defined):
        return None
    point_counts = counts[defined]
    point_values = values[defined]
    weighted = float(np.sum(point_values * point_counts) / np.sum(point_counts))
    macro = float(np.mean(point_values))

    rng = np.random.default_rng(int(bootstrap_seed))
    samples = rng.integers(
        0, len(case_ids), size=(int(bootstrap_samples), len(case_ids))
    )
    sampled_values = values[samples]
    sampled_counts = counts[samples]
    sampled_defined = np.isfinite(sampled_values) & (sampled_counts > 0)
    denominators = np.where(sampled_defined, sampled_counts, 0.0).sum(axis=1)
    weighted_distribution = np.divide(
        np.where(sampled_defined, sampled_values * sampled_counts, 0.0).sum(axis=1),
        denominators,
        out=np.full(int(bootstrap_samples), np.nan, dtype=np.float64),
        where=denominators > 0,
    )
    defined_counts = sampled_defined.sum(axis=1)
    macro_distribution = np.divide(
        np.where(sampled_defined, sampled_values, 0.0).sum(axis=1),
        defined_counts,
        out=np.full(int(bootstrap_samples), np.nan, dtype=np.float64),
        where=defined_counts > 0,
    )
    lower, upper = _bootstrap_interval(weighted_distribution, confidence_level)
    macro_lower, macro_upper = _bootstrap_interval(
        macro_distribution, confidence_level
    )
    positive_fraction = float(np.mean(point_values > 0.0))
    return {
        "cases": len(case_ids),
        "defined_cases": int(np.sum(defined)),
        "target_count": int(np.sum(point_counts)),
        "effect": weighted,
        "ci_lower": lower,
        "ci_upper": upper,
        "macro_effect": macro,
        "macro_ci_lower": macro_lower,
        "macro_ci_upper": macro_upper,
        "positive_case_fraction": positive_fraction,
        # Backward-compatible name used by v0.17/v0.19 comparison outputs.
        "fraction_cases_positive": positive_fraction,
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "resampling_unit": "paired_evaluation_case",
    }


def build_history_effect_summary_rows(
    result: Mapping[str, Any],
    *,
    group_type: str,
    group_value: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    """Summarize the four explicit within-checkpoint history effects."""

    available = {str(value) for value in result.get("conditions", [])}
    rows: list[dict[str, Any]] = []
    for effect_index, effect_name in enumerate(HISTORY_EFFECTS):
        minuend, subtrahend, description = history_effect_spec(result, effect_name)
        if minuend not in available or subtrahend not in available:
            continue
        cases = _history_case_contrast(
            result,
            group_type=group_type,
            group_value=group_value,
            minuend_condition=minuend,
            subtrahend_condition=subtrahend,
        )
        summary = _summarize_history_case_contrast(
            cases,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=int(bootstrap_seed) + effect_index * 1_009,
            confidence_level=confidence_level,
        )
        if summary is None:
            continue
        rows.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                "effect_name": effect_name,
                "effect_description": description,
                "minuend_condition": minuend,
                "subtrahend_condition": subtrahend,
                **summary,
            }
        )
    return rows


def build_history_depth_incremental_rows(
    result: Mapping[str, Any],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    """Paired benefit from each successive increase in history depth."""

    conditions = {str(value) for value in result.get("conditions", [])}
    recent_encounters = int(result.get("recent_encounters") or 3)
    depth_conditions: dict[int, str] = {}
    if "no_prior_history" in conditions:
        depth_conditions[0] = "no_prior_history"
    for condition in conditions:
        depth = parse_history_depth_condition(condition)
        if depth is not None:
            depth_conditions[depth] = condition
    if "recent_history" in conditions and recent_encounters not in depth_conditions:
        depth_conditions[recent_encounters] = "recent_history"

    ordered: list[tuple[str, int | None, str]] = [
        (str(depth), depth, depth_conditions[depth])
        for depth in sorted(depth_conditions)
    ]
    if "true_history" in conditions:
        ordered.append(("full", None, "true_history"))

    rows: list[dict[str, Any]] = []
    for pair_index, (left, right) in enumerate(zip(ordered[:-1], ordered[1:], strict=True)):
        from_label, from_depth, from_condition = left
        to_label, to_depth, to_condition = right
        cases = _history_case_contrast(
            result,
            group_type="composite",
            group_value="clinical_content",
            minuend_condition=from_condition,
            subtrahend_condition=to_condition,
        )
        summary = _summarize_history_case_contrast(
            cases,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=int(bootstrap_seed) + pair_index * 10_007,
            confidence_level=confidence_level,
        )
        if summary is None:
            continue
        rows.append(
            {
                "from_depth_label": from_label,
                "to_depth_label": to_label,
                "from_requested_prior_encounters": from_depth,
                "to_requested_prior_encounters": to_depth,
                "from_condition": from_condition,
                "to_condition": to_condition,
                "nll_improvement": summary.pop("effect"),
                "macro_nll_improvement": summary.pop("macro_effect"),
                **summary,
            }
        )
    return rows


def build_history_context_audit_rows(
    result: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Quantify context-window saturation and history truncation by condition."""

    context_length = int(result.get("context_length") or 0)
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in result.get("case_contexts", []):
        grouped.setdefault(str(row["condition"]), []).append(row)

    output: list[dict[str, Any]] = []
    for condition, rows in sorted(grouped.items()):
        prompts = np.asarray(
            [int(row.get("prompt_token_count") or 0) for row in rows], dtype=np.float64
        )
        targets = np.asarray(
            [int(row.get("target_token_count") or 0) for row in rows], dtype=np.float64
        )
        totals = prompts + targets
        truncated = np.asarray(
            [int(row.get("left_truncated_history_tokens") or 0) for row in rows],
            dtype=np.float64,
        )
        included = np.asarray(
            [
                np.nan
                if row.get("prior_encounters_included") is None
                else float(row["prior_encounters_included"])
                for row in rows
            ],
            dtype=np.float64,
        )
        by_case: dict[str, list[int]] = {}
        by_case_truncated: dict[str, list[bool]] = {}
        for row, total_tokens, truncated_tokens in zip(rows, totals, truncated, strict=True):
            case_id = str(row["evaluation_case_id"])
            by_case.setdefault(case_id, []).append(int(total_tokens))
            by_case_truncated.setdefault(case_id, []).append(bool(truncated_tokens > 0))
        case_limit_hits = [
            any(value >= context_length for value in values)
            for values in by_case.values()
        ] if context_length > 0 else []
        case_truncations = [any(values) for values in by_case_truncated.values()]
        finite_included = included[np.isfinite(included)]
        output.append(
            {
                "condition": condition,
                "contexts": len(rows),
                "cases": len(by_case),
                "context_length": context_length,
                "mean_prompt_token_count": float(np.mean(prompts)),
                "max_prompt_token_count": int(np.max(prompts)),
                "mean_total_sequence_token_count": float(np.mean(totals)),
                "max_total_sequence_token_count": int(np.max(totals)),
                "context_limit_hit_context_fraction": (
                    None
                    if context_length <= 0
                    else float(np.mean(totals >= context_length))
                ),
                "context_limit_hit_case_fraction": (
                    None if not case_limit_hits else float(np.mean(case_limit_hits))
                ),
                "left_truncated_context_fraction": float(np.mean(truncated > 0)),
                "left_truncated_case_fraction": (
                    None if not case_truncations else float(np.mean(case_truncations))
                ),
                "mean_left_truncated_history_tokens": float(np.mean(truncated)),
                "max_left_truncated_history_tokens": int(np.max(truncated)),
                "mean_prior_encounters_included": (
                    None
                    if finite_included.size == 0
                    else float(np.mean(finite_included))
                ),
            }
        )
    return output


def build_wrong_history_donor_robustness_rows(
    result: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Aggregate across-case sensitivity of wrong-history NLL to donor choice."""

    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in result.get("donor_variability", []):
        key = (str(row.get("group_type")), str(row.get("group_value")))
        if key not in set(HEADLINE_GROUPS) | {
            ("family", family) for family in CLINICAL_FAMILIES
        }:
            continue
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, Any]] = []
    for (group_type, group_value), rows in sorted(grouped.items()):
        sds = np.asarray([float(row["donor_nll_sd"]) for row in rows], dtype=np.float64)
        ranges = np.asarray(
            [float(row["donor_nll_max"]) - float(row["donor_nll_min"]) for row in rows],
            dtype=np.float64,
        )
        output.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                "cases": len(rows),
                "mean_donor_nll_sd": float(np.mean(sds)),
                "median_donor_nll_sd": float(np.median(sds)),
                "p90_donor_nll_sd": float(np.quantile(sds, 0.90)),
                "max_donor_nll_sd": float(np.max(sds)),
                "mean_donor_nll_range": float(np.mean(ranges)),
                "p90_donor_nll_range": float(np.quantile(ranges, 0.90)),
                "max_donor_nll_range": float(np.max(ranges)),
            }
        )
    return output


def augment_history_ablation_result(
    result: dict[str, Any],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    """Attach post-scoring summaries that require no additional model forwards."""

    result["bootstrap_samples"] = int(bootstrap_samples)
    result["bootstrap_seed"] = int(bootstrap_seed)
    result["confidence_level"] = float(confidence_level)
    result["resampling_unit"] = "paired_evaluation_case"
    result["history_depth_response"] = build_history_depth_response_rows(result)
    result["history_depth_incremental"] = build_history_depth_incremental_rows(
        result,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed + 600_001,
        confidence_level=confidence_level,
    )
    result["effect_summary"] = build_history_effect_summary_rows(
        result,
        group_type="composite",
        group_value="clinical_content",
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed + 700_001,
        confidence_level=confidence_level,
    )
    family_effects: list[dict[str, Any]] = []
    for family_index, family in enumerate(CLINICAL_FAMILIES):
        family_effects.extend(
            build_history_effect_summary_rows(
                result,
                group_type="family",
                group_value=family,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 900_001 + family_index * 100_003,
                confidence_level=confidence_level,
            )
        )
    result["family_effect_summary"] = family_effects
    result["context_audit"] = build_history_context_audit_rows(result)
    result["wrong_history_donor_robustness"] = (
        build_wrong_history_donor_robustness_rows(result)
    )
    return result


def load_history_ablation_result_for_refresh(path: Path) -> dict[str, Any]:
    """Load persisted scoring tables required for post-hoc history refresh."""

    import polars as pl

    root = Path(path)
    summary_path = root / "summary.json" if root.is_dir() else root
    root = summary_path.parent
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing history-ablation summary: {summary_path}")
    result = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("status") != "passed":
        raise ValueError(f"Invalid history-ablation result: {summary_path}")
    required = (
        "case_contexts",
        "case_target_profiles",
        "case_condition_metrics",
    )
    for key in required:
        parquet_path = root / f"{key}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"History refresh requires persisted table: {parquet_path}"
            )
        result[key] = pl.read_parquet(parquet_path).to_dicts()
    result["_source_path"] = str(root.resolve())
    return result


def refresh_history_ablation_result(
    *,
    input_root: Path,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Rebuild derived history summaries from saved scoring rows only."""

    result = load_history_ablation_result_for_refresh(Path(input_root))
    summary = summarize_history_ablation(
        case_metric_rows=result["case_condition_metrics"],
        condition_order=result["conditions"],
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    result.update(summary)
    # Existing v0.19 runs did not persist runtime. Preserve it when present and
    # explicitly mark it unknown otherwise rather than inventing a duration.
    result.setdefault("scoring_elapsed_seconds", None)
    result.setdefault("evaluation_elapsed_seconds", None)
    result.setdefault("scoring_contexts_per_second", None)
    result["refreshed_at_utc"] = _utc_now_iso()
    result["refreshed_without_model_forward"] = True
    augment_history_ablation_result(
        result,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    return result

def _validate_cohort_against_run(
    *, cohort_manifest: Mapping[str, Any], bundle_or_vocabulary_path: Path
) -> None:
    expected = (cohort_manifest.get("vocabulary") or {}).get("sha256")
    if expected is None:
        return
    observed = sha256_file(bundle_or_vocabulary_path)
    if str(expected) != observed:
        raise ValueError("Frozen cohort vocabulary does not match selected model run")


@torch.inference_mode()
def evaluate_history_ablation(
    *,
    model_root: Path,
    run: str | Path,
    artifact: str | Path,
    cohort_path: Path | None,
    tokenized_root: Path,
    sample_path: Path | None = None,
    split: str = "held_out",
    conditions: Iterable[str] | None = None,
    recent_encounters: int = 3,
    donor_pool_size: int = 128,
    donor_seed: int = 1729,
    donor_replicates: int = 3,
    donor_length_tolerance_fraction: float = 0.15,
    require_matched_wrong_history: bool = True,
    limit: int | None = None,
    minimum_prior_encounters: int = 1,
    minimum_clinical_target_tokens: int = 0,
    device: str = "auto",
    dtype: str = "auto",
    attention_implementation: str = "auto",
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    verify_hashes: bool = True,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Evaluate immutable encounter targets under paired history conditions."""

    evaluation_started = time.perf_counter()
    requested_conditions = tuple(
        dict.fromkeys(str(value) for value in (conditions or PRIMARY_HISTORY_CONDITIONS))
    )
    if "true_history" not in requested_conditions:
        requested_conditions = ("true_history", *requested_conditions)
    if not any(value != "true_history" for value in requested_conditions):
        raise ValueError("history-ablation requires at least one ablated condition")
    bundle = load_model_bundle(
        model_root=Path(model_root),
        run=run,
        artifact=artifact,
        device=device,
        dtype=dtype,
        attention_implementation=attention_implementation,
        verify_hashes=verify_hashes,
    )
    history_sample: dict[str, Any] | None = None
    if sample_path is not None:
        if limit is not None:
            raise ValueError("--limit cannot be combined with a frozen history-ablation sample")
        history_sample, frozen_contexts, frozen_profiles = load_history_ablation_sample(
            Path(sample_path)
        )
        if str(history_sample.get("split")) != str(split):
            raise ValueError("History-ablation sample split does not match requested split")
        if int(history_sample.get("context_length")) != int(bundle.context_length):
            raise ValueError("History-ablation sample context length does not match model")
        expected_vocab = (history_sample.get("vocabulary") or {}).get("sha256")
        observed_vocab = sha256_file(bundle.metadata.vocabulary_path)
        if expected_vocab is not None and str(expected_vocab) != observed_vocab:
            raise ValueError("History-ablation sample vocabulary does not match model run")
        available_conditions = tuple(str(value) for value in history_sample["conditions"])
        if conditions is None:
            requested_conditions = available_conditions
        missing_conditions = sorted(set(requested_conditions) - set(available_conditions))
        if missing_conditions:
            raise ValueError(
                f"Frozen history-ablation sample does not contain conditions: {missing_conditions}"
            )
        contexts = tuple(
            context
            for context in frozen_contexts
            if context.condition in set(requested_conditions)
        )
        case_ids = sorted({context.evaluation_case_id for context in contexts})
        cohort_manifest = {
            "name": history_sample["source_cohort"].get("name"),
            "cohort_identity": history_sample["source_cohort"].get("identity"),
            "case_count": history_sample["source_cohort"].get("source_case_count"),
        }
        cases = tuple()
        target_profiles = [
            dict(row)
            for row in frozen_profiles
            if str(row["evaluation_case_id"]) in set(case_ids)
        ]
    else:
        if cohort_path is None:
            raise ValueError("history-ablation requires --cohort or --sample")
        cohort_manifest, cases, contexts = prepare_history_ablation_contexts(
            cohort_path=cohort_path,
            tokenized_root=tokenized_root,
            vocabulary=bundle.vocabulary,
            context_length=bundle.context_length,
            split=split,
            limit=limit,
            minimum_prior_encounters=minimum_prior_encounters,
            minimum_clinical_target_tokens=minimum_clinical_target_tokens,
            recent_encounters=recent_encounters,
            donor_pool_size=donor_pool_size,
            donor_seed=donor_seed,
            donor_replicates=donor_replicates,
            donor_length_tolerance_fraction=donor_length_tolerance_fraction,
            conditions=requested_conditions,
            require_matched_wrong_history=require_matched_wrong_history,
        )
        _validate_cohort_against_run(
            cohort_manifest=cohort_manifest,
            bundle_or_vocabulary_path=bundle.metadata.vocabulary_path,
        )
        target_profiles = [
            history_case_target_profile(case, vocabulary=bundle.vocabulary) for case in cases
        ]

    metric_rows: list[dict[str, Any]] = []
    scoring_started = time.perf_counter()
    total = len(contexts)
    # Eager causal-attention work grows strongly with sequence length. This is an
    # intentionally approximate L^2 proxy used only for operator ETA, not as a
    # scientific/runtime metric. It prevents an 8k-token context from counting as
    # equivalent progress to a 100-token context.
    context_work = [
        float((len(context.prompt_token_ids) + len(context.target_token_ids)) ** 2)
        for context in contexts
    ]
    total_work = float(sum(context_work))
    completed_work = 0.0
    if progress is not None:
        progress.reset(label=f"history-ablation/{bundle.artifact.name}")
    for index, (context, work) in enumerate(zip(contexts, context_work, strict=True), start=1):
        metric_rows.extend(score_history_context(bundle=bundle, context=context))
        completed_work += work
        if progress is not None:
            progress.progress(
                index,
                total,
                work_completed=completed_work,
                work_total=total_work,
                work_label="length-work",
                message=(
                    f"case={context.evaluation_case_id}; "
                    f"condition={context.condition}; variant={context.context_variant}"
                ),
            )
        else:
            # Preserve the previous library-call behavior when no reporter is supplied.
            elapsed = time.perf_counter() - scoring_started
            seconds_per_context = elapsed / index
            eta_seconds = max(0, total - index) * seconds_per_context
            print(
                f"history-ablation {bundle.artifact.name}: {index}/{total} contexts "
                f"({100.0 * index / total:.1f}%), case={context.evaluation_case_id}, "
                f"condition={context.condition}, elapsed={elapsed:.1f}s, "
                f"{seconds_per_context:.1f}s/context, ETA={eta_seconds:.1f}s"
            )

    scoring_elapsed_seconds = time.perf_counter() - scoring_started
    summary = summarize_history_ablation(
        case_metric_rows=metric_rows,
        condition_order=requested_conditions,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    context_records = [context.to_record() for context in contexts]
    if history_sample is not None:
        context_identity = str(history_sample["context_identity"])
    else:
        context_identity = hashlib.sha256(
            json.dumps(
                [
                    {
                        "evaluation_case_id": row["evaluation_case_id"],
                        "condition": row["condition"],
                        "context_variant": int(row.get("context_variant") or 0),
                        "prompt_sha256": row["prompt_sha256"],
                        "target_sha256": row["target_sha256"],
                    }
                    for row in context_records
                ],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    result = {
        "status": "passed",
        "format_version": "0.4",
        "taxonomy_version": TAXONOMY_VERSION,
        "created_at_utc": _utc_now_iso(),
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "dataset_size": bundle.metadata.dataset_size,
        "vocabulary_sha256": bundle.vocabulary.source_sha256,
        "artifact": bundle.artifact.to_dict(),
        "split": split,
        "cohort": {
            "name": cohort_manifest.get("name"),
            "identity": cohort_manifest.get("cohort_identity"),
            "source_path": (
                str(history_sample["source_cohort"].get("source_path"))
                if history_sample is not None
                else str(Path(cohort_path).resolve())
            ),
            "case_count": len({context.evaluation_case_id for context in contexts}),
            "source_case_count": cohort_manifest.get("case_count"),
        },
        "history_ablation_sample": (
            None
            if history_sample is None
            else {
                "name": history_sample.get("name"),
                "identity": history_sample.get("identity") or history_sample.get("sample_identity"),
                "context_identity": history_sample.get("context_identity"),
                "source_path": str(Path(sample_path).resolve()),
            }
        ),
        "context_length": bundle.context_length,
        "conditions": list(requested_conditions),
        "minimum_prior_encounters": int(
            (history_sample.get("parameters") or {}).get(
                "minimum_prior_encounters", minimum_prior_encounters
            )
        ),
        "minimum_clinical_target_tokens": int(
            (history_sample.get("parameters") or {}).get(
                "minimum_clinical_target_tokens", minimum_clinical_target_tokens
            )
        ),
        "recent_encounters": int(
            (history_sample.get("parameters") or {}).get(
                "recent_encounters", recent_encounters
            )
        ),
        "donor_pool_size": int(
            (history_sample.get("parameters") or {}).get(
                "donor_pool_size", donor_pool_size
            )
        ),
        "donor_seed": int(
            (history_sample.get("parameters") or {}).get("donor_seed", donor_seed)
        ),
        "donor_replicates": int(
            (history_sample.get("parameters") or {}).get("donor_replicates", donor_replicates)
        ),
        "donor_length_tolerance_fraction": float(
            (history_sample.get("parameters") or {}).get(
                "donor_length_tolerance_fraction", donor_length_tolerance_fraction
            )
        ),
        "context_contract": (
            (history_sample.get("parameters") or {}).get("context_contract")
            if history_sample is not None
            else "controlled_scaffold_v2"
        ),
        "require_matched_wrong_history": bool(
            (history_sample.get("parameters") or {}).get(
                "require_matched_wrong_history", require_matched_wrong_history
            )
        ),
        "bounded": bool(
            (history_sample.get("parameters") or {}).get("bounded", limit is not None)
        ),
        "context_identity": context_identity,
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "resampling_unit": "paired_evaluation_case",
        "scoring_elapsed_seconds": float(scoring_elapsed_seconds),
        "scoring_contexts_per_second": (
            None
            if scoring_elapsed_seconds <= 0
            else float(len(contexts) / scoring_elapsed_seconds)
        ),
        "case_contexts": context_records,
        "case_target_profiles": target_profiles,
        "case_condition_metrics": metric_rows,
        **summary,
    }
    augment_history_ablation_result(
        result,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    result["evaluation_elapsed_seconds"] = float(
        time.perf_counter() - evaluation_started
    )
    return result


def write_history_ablation(
    *, result: Mapping[str, Any], output_root: Path
) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "summary.json"
    contexts_path = root / "case_contexts.parquet"
    profiles_path = root / "case_target_profiles.parquet"
    metrics_path = root / "case_condition_metrics.parquet"
    condition_path = root / "condition_summary.parquet"
    deltas_path = root / "paired_condition_deltas.parquet"
    case_deltas_path = root / "case_condition_deltas.parquet"
    donor_variability_path = root / "wrong_history_donor_variability.parquet"
    donor_robustness_path = root / "wrong_history_donor_robustness.parquet"
    depth_response_path = root / "history_depth_response.parquet"
    depth_incremental_path = root / "history_depth_incremental.parquet"
    effect_summary_path = root / "effect_summary.parquet"
    family_effect_summary_path = root / "family_effect_summary.parquet"
    context_audit_path = root / "context_audit.parquet"
    markdown_path = root / "summary.md"

    payload = {
        key: value
        for key, value in result.items()
        if key not in {
            "case_contexts",
            "case_target_profiles",
            "case_condition_metrics",
            "case_condition_deltas",
            "donor_variability",
            "history_depth_response",
            "history_depth_incremental",
            "effect_summary",
            "family_effect_summary",
            "context_audit",
            "wrong_history_donor_robustness",
        }
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pl.DataFrame(result["case_contexts"]).write_parquet(contexts_path, compression="zstd")
    pl.DataFrame(result["case_target_profiles"]).write_parquet(
        profiles_path, compression="zstd"
    )
    pl.DataFrame(result["case_condition_metrics"]).write_parquet(
        metrics_path, compression="zstd"
    )
    pl.DataFrame(result["condition_summary"]).write_parquet(
        condition_path, compression="zstd"
    )
    pl.DataFrame(result["paired_condition_deltas"]).write_parquet(
        deltas_path, compression="zstd"
    )
    pl.DataFrame(result["case_condition_deltas"]).write_parquet(
        case_deltas_path, compression="zstd"
    )
    if result.get("donor_variability"):
        pl.DataFrame(result["donor_variability"]).write_parquet(
            donor_variability_path, compression="zstd"
        )
    if result.get("history_depth_response"):
        pl.DataFrame(result["history_depth_response"], infer_schema_length=None).write_parquet(
            depth_response_path, compression="zstd"
        )
    if result.get("history_depth_incremental"):
        pl.DataFrame(result["history_depth_incremental"], infer_schema_length=None).write_parquet(
            depth_incremental_path, compression="zstd"
        )
    if result.get("effect_summary"):
        pl.DataFrame(result["effect_summary"], infer_schema_length=None).write_parquet(
            effect_summary_path, compression="zstd"
        )
    if result.get("family_effect_summary"):
        pl.DataFrame(result["family_effect_summary"], infer_schema_length=None).write_parquet(
            family_effect_summary_path, compression="zstd"
        )
    if result.get("context_audit"):
        pl.DataFrame(result["context_audit"], infer_schema_length=None).write_parquet(
            context_audit_path, compression="zstd"
        )
    if result.get("wrong_history_donor_robustness"):
        pl.DataFrame(
            result["wrong_history_donor_robustness"], infer_schema_length=None
        ).write_parquet(donor_robustness_path, compression="zstd")

    lines = [
        "# SEEK patient-history ablation",
        "",
        f"- Run: `{result['run_name']}`",
        f"- Artifact: `{result['artifact']['name']}`",
        f"- Cohort: `{result['cohort']['name']}`",
        f"- Cases: {result['cohort']['case_count']}",
        f"- Conditions: {', '.join(result['conditions'])}",
        f"- Bootstrap: {int(result.get('bootstrap_samples') or 0):,} paired-case resamples, seed {result.get('bootstrap_seed')}, confidence {float(result.get('confidence_level') or 0.0):.1%}",
        f"- Scoring elapsed: {('unknown (pre-v0.19.2 run)' if result.get('scoring_elapsed_seconds') is None else f"{float(result['scoring_elapsed_seconds']):.1f} s")}",
        "",
        "## Clinical-target NLL penalty versus true history",
        "",
        "Positive values mean the ablated context predicted the identical clinical "
        "target worse than the true patient history.",
        "",
        "| Ablation | Token-weighted penalty | 95% CI | Case-macro penalty | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["paired_condition_deltas"]:
        if (
            row["group_type"] != "composite"
            or row["group_value"] != "clinical_content"
        ):
            continue
        estimate = row["nll_penalty"]
        lower = row["ci_lower"]
        upper = row["ci_upper"]
        estimate_text = "NA" if estimate is None else f"{float(estimate):.6f}"
        ci_text = (
            "NA"
            if lower is None or upper is None
            else f"[{float(lower):.6f}, {float(upper):.6f}]"
        )
        macro = row.get("macro_nll_penalty")
        macro_lower = row.get("macro_ci_lower")
        macro_upper = row.get("macro_ci_upper")
        macro_text = "NA" if macro is None else f"{float(macro):.6f}"
        macro_ci_text = (
            "NA"
            if macro_lower is None or macro_upper is None
            else f"[{float(macro_lower):.6f}, {float(macro_upper):.6f}]"
        )
        lines.append(
            f"| `{row['ablated_condition']}` | {estimate_text} | {ci_text} | "
            f"{macro_text} | {macro_ci_text} |"
        )
    lines.extend([
        "",
        "## Clinical-family NLL penalties",
        "",
        "Only families represented in the evaluated immutable targets are shown.",
        "",
        "| Family | Ablation | Token-weighted penalty | 95% CI | Case-macro penalty | 95% CI |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in result["paired_condition_deltas"]:
        if row["group_type"] != "family" or row["group_value"] not in CLINICAL_FAMILIES:
            continue
        estimate = row["nll_penalty"]
        lower = row["ci_lower"]
        upper = row["ci_upper"]
        estimate_text = "NA" if estimate is None else f"{float(estimate):.6f}"
        ci_text = (
            "NA"
            if lower is None or upper is None
            else f"[{float(lower):.6f}, {float(upper):.6f}]"
        )
        macro = row.get("macro_nll_penalty")
        macro_lower = row.get("macro_ci_lower")
        macro_upper = row.get("macro_ci_upper")
        macro_text = "NA" if macro is None else f"{float(macro):.6f}"
        macro_ci_text = (
            "NA"
            if macro_lower is None or macro_upper is None
            else f"[{float(macro_lower):.6f}, {float(macro_upper):.6f}]"
        )
        lines.append(
            f"| `{row['group_value']}` | `{row['ablated_condition']}` | "
            f"{estimate_text} | {ci_text} | {macro_text} | {macro_ci_text} |"
        )
    if result.get("history_depth_response"):
        lines.extend([
            "",
            "## History-depth dose response",
            "",
            "All rows preserve the target patient header, target temporal bridge, current encounter prefix, and immutable target.",
            "",
            "| Prior encounters | Condition | Clinical NLL | 95% CI | Penalty vs full | Mean logical N |",
            "|---:|---|---:|---:|---:|---:|",
        ])
        for row in result["history_depth_response"]:
            ci = (
                "NA" if row.get("ci_lower") is None or row.get("ci_upper") is None
                else f"[{float(row['ci_lower']):.4f}, {float(row['ci_upper']):.4f}]"
            )
            mean_nll = "NA" if row.get("mean_nll") is None else f"{float(row['mean_nll']):.4f}"
            penalty_value = row.get("nll_penalty_vs_full")
            penalty = "NA" if penalty_value is None else f"{float(penalty_value):.4f}"
            included_value = row.get("mean_prior_encounters_included")
            included = "NA" if included_value is None else f"{float(included_value):.2f}"
            lines.append(
                f"| {row['depth_label']} | `{row['condition']}` | {mean_nll} | "
                f"{ci} | {penalty} | {included} |"
            )
    if result.get("history_depth_incremental"):
        lines.extend([
            "",
            "## Incremental history-depth benefit",
            "",
            "Positive values mean that adding the next block of prior encounters lowered clinical-target NLL.",
            "",
            "| From | To | NLL improvement | 95% CI | Positive cases |",
            "|---:|---:|---:|---:|---:|",
        ])
        for row in result["history_depth_incremental"]:
            ci = (
                "NA"
                if row.get("ci_lower") is None or row.get("ci_upper") is None
                else f"[{float(row['ci_lower']):.4f}, {float(row['ci_upper']):.4f}]"
            )
            effect = row.get("nll_improvement")
            effect_text = "NA" if effect is None else f"{float(effect):.4f}"
            positive = row.get("positive_case_fraction")
            positive_text = "NA" if positive is None else f"{float(positive):.1%}"
            lines.append(
                f"| {row['from_depth_label']} | {row['to_depth_label']} | "
                f"{effect_text} | {ci} | {positive_text} |"
            )
    if result.get("effect_summary"):
        lines.extend([
            "",
            "## Explicit longitudinal-history effects",
            "",
            "| Effect | Estimate | 95% CI | Case-macro | Positive cases |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in result["effect_summary"]:
            ci = (
                "NA"
                if row.get("ci_lower") is None or row.get("ci_upper") is None
                else f"[{float(row['ci_lower']):.4f}, {float(row['ci_upper']):.4f}]"
            )
            estimate = "NA" if row.get("effect") is None else f"{float(row['effect']):.4f}"
            macro = "NA" if row.get("macro_effect") is None else f"{float(row['macro_effect']):.4f}"
            positive = row.get("positive_case_fraction")
            positive_text = "NA" if positive is None else f"{float(positive):.1%}"
            lines.append(
                f"| `{row['effect_name']}` | {estimate} | {ci} | {macro} | {positive_text} |"
            )
    if result.get("context_audit"):
        true_audit = next(
            (row for row in result["context_audit"] if row.get("condition") == "true_history"),
            None,
        )
        if true_audit is not None:
            lines.extend([
                "",
                "## Context-window audit",
                "",
                "`true_history` means maximal available prior history within the model context window.",
                "",
                f"- True-history cases hitting the {int(true_audit['context_length']):,}-token limit: {float(true_audit.get('context_limit_hit_case_fraction') or 0.0):.1%}",
                f"- True-history cases with left-truncated history: {float(true_audit.get('left_truncated_case_fraction') or 0.0):.1%}",
                f"- Maximum left-truncated history tokens: {int(true_audit.get('max_left_truncated_history_tokens') or 0):,}",
            ])
    if result.get("wrong_history_donor_robustness"):
        clinical_donor = next(
            (
                row for row in result["wrong_history_donor_robustness"]
                if row.get("group_type") == "composite"
                and row.get("group_value") == "clinical_content"
            ),
            None,
        )
        if clinical_donor is not None:
            lines.extend([
                "",
                "## Wrong-history donor robustness",
                "",
                f"Across {int(clinical_donor['cases'])} cases, mean donor-to-donor clinical NLL SD was {float(clinical_donor['mean_donor_nll_sd']):.4f}; p90 was {float(clinical_donor['p90_donor_nll_sd']):.4f}.",
            ])
    lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    files: dict[str, Path] = {
        "summary_json": summary_path,
        "summary_markdown": markdown_path,
        "case_contexts": contexts_path,
        "case_target_profiles": profiles_path,
        "case_condition_metrics": metrics_path,
        "condition_summary": condition_path,
        "paired_condition_deltas": deltas_path,
        "case_condition_deltas": case_deltas_path,
        **({"history_depth_response": depth_response_path} if result.get("history_depth_response") else {}),
        **({"history_depth_incremental": depth_incremental_path} if result.get("history_depth_incremental") else {}),
        **({"effect_summary": effect_summary_path} if result.get("effect_summary") else {}),
        **({"family_effect_summary": family_effect_summary_path} if result.get("family_effect_summary") else {}),
        **({"context_audit": context_audit_path} if result.get("context_audit") else {}),
        **(
            {"wrong_history_donor_variability": donor_variability_path}
            if result.get("donor_variability")
            else {}
        ),
        **(
            {"wrong_history_donor_robustness": donor_robustness_path}
            if result.get("wrong_history_donor_robustness")
            else {}
        ),
    }
    sample = result.get("history_ablation_sample") or {}
    artifact = result.get("artifact") or {}
    cohort = result.get("cohort") or {}
    contract = build_evaluation_contract(
        evaluation_type="history_utilization",
        run_name=result.get("run_name"), run_identity=result.get("run_identity"),
        artifact_name=artifact.get("name"), artifact_step=artifact.get("step"),
        vocabulary_sha256=result.get("vocabulary_sha256"),
        sample_name=sample.get("name"), sample_identity=sample.get("identity"),
        cohort_name=cohort.get("name"), cohort_identity=cohort.get("identity"),
        context_identity=result.get("context_identity"),
        bootstrap_samples=(None if result.get("bootstrap_samples") is None else int(result["bootstrap_samples"])),
        bootstrap_seed=(None if result.get("bootstrap_seed") is None else int(result["bootstrap_seed"])),
        confidence_level=(None if result.get("confidence_level") is None else float(result["confidence_level"])),
        extra={
            "context_contract": result.get("context_contract"),
            "conditions": result.get("conditions"),
            "resampling_unit": result.get("resampling_unit"),
            "scoring_elapsed_seconds": result.get("scoring_elapsed_seconds"),
            "evaluation_elapsed_seconds": result.get("evaluation_elapsed_seconds"),
        },
    )
    files["evaluation_contract"] = write_evaluation_contract(contract, root)
    return files
