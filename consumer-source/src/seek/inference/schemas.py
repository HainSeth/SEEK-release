"""Typed contracts shared by SEEK inference, evaluation, and visualization."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

ArtifactKind = Literal["exported", "checkpoint"]
ContextPolicy = Literal["left", "error"]
ParseMode = Literal["complete", "prompt", "continuation"]
EncounterBoundaryPolicy = Literal["strict_encounter", "matching_end", "any_encounter_end"]


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    run_root: Path
    selector: str
    path: Path
    kind: ArtifactKind
    name: str
    step: int | None
    run_identity: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_root": str(self.run_root),
            "selector": self.selector,
            "path": str(self.path),
            "kind": self.kind,
            "name": self.name,
            "step": self.step,
            "run_identity": self.run_identity,
        }


@dataclass(frozen=True, slots=True)
class RunMetadata:
    run_root: Path
    run_manifest: dict[str, Any]
    resolved_training_config: dict[str, Any]
    tokenizer_manifest: dict[str, Any]
    vocabulary_path: Path

    @property
    def run_name(self) -> str:
        return self.run_root.name

    @property
    def run_identity(self) -> str | None:
        value = self.run_manifest.get("run_identity")
        return None if value is None else str(value)

    @property
    def dataset_size(self) -> str:
        return str(self.run_manifest["size"])


@dataclass(frozen=True, slots=True)
class SubjectSequence:
    subject_id: int
    split: str
    token_ids: tuple[int, ...]
    timeline_start_time: datetime | None = None
    timeline_end_time: datetime | None = None

    @property
    def sequence_length(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True, slots=True)
class RolloutPrompt:
    evaluation_case_id: str
    prompt_token_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EncounterCase:
    evaluation_case_id: str
    subject_id: int
    split: str
    encounter_index: int
    encounter_type: str
    encounter_start_token_index: int
    cutoff_token_index_exclusive: int
    target_end_token_index: int
    prompt_token_ids: tuple[int, ...]
    observed_target_token_ids: tuple[int, ...]
    encounter_id: int | None = None
    cutoff_time: datetime | None = None
    target_end_time: datetime | None = None
    timeline_start_time: datetime | None = None
    timeline_end_time: datetime | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "evaluation_case_id": self.evaluation_case_id,
            "subject_id": self.subject_id,
            "split": self.split,
            "encounter_index": self.encounter_index,
            "encounter_type": self.encounter_type,
            "encounter_start_token_index": self.encounter_start_token_index,
            "cutoff_token_index_exclusive": self.cutoff_token_index_exclusive,
            "target_end_token_index": self.target_end_token_index,
            "prompt_token_ids": list(self.prompt_token_ids),
            "observed_target_token_ids": list(self.observed_target_token_ids),
            "encounter_id": self.encounter_id,
            "cutoff_time": self.cutoff_time,
            "target_end_time": self.target_end_time,
            "timeline_start_time": self.timeline_start_time,
            "timeline_end_time": self.timeline_end_time,
        }


@dataclass(frozen=True, slots=True)
class TokenStoppingRule:
    """Token-level generation boundary with explicit success and failure reasons.

    ``token_ids`` retain the original success-token semantics. ``failure_rules``
    are checked alongside the success token and allow encounter completion to
    stop immediately at invalid structural boundaries.
    """

    name: str
    token_ids: frozenset[int]
    increment_token_ids: frozenset[int] = field(default_factory=frozenset)
    initial_depth: int = 0
    failure_rules: tuple[tuple[str, frozenset[int]], ...] = field(
        default_factory=tuple
    )

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Stopping-rule name cannot be empty")
        if not self.token_ids:
            raise ValueError("Stopping rule must contain at least one token ID")
        if self.initial_depth < 0:
            raise ValueError("initial_depth cannot be negative")
        if self.increment_token_ids and self.initial_depth < 1:
            raise ValueError(
                "Depth-aware stopping requires an initial positive depth"
            )
        reasons = [reason for reason, _ in self.failure_rules]
        if any(not reason for reason in reasons):
            raise ValueError("Failure stopping-rule reasons cannot be empty")
        if len(reasons) != len(set(reasons)):
            raise ValueError("Failure stopping-rule reasons must be unique")

    def terminal_index(self, token_ids: tuple[int, ...]) -> int | None:
        """Return the requested-success boundary, preserving the v0.1 API."""

        depth = self.initial_depth
        for index, token_id in enumerate(token_ids):
            if token_id in self.increment_token_ids:
                depth += 1
            if token_id not in self.token_ids:
                continue
            if self.initial_depth == 0:
                return index
            depth -= 1
            if depth <= 0:
                return index
        return None

    def first_match(
        self,
        token_ids: tuple[int, ...],
    ) -> tuple[int, str, int, bool] | None:
        """Return the earliest success or failure boundary in a continuation."""

        success_index = self.terminal_index(token_ids)
        candidates: list[tuple[int, str, int, bool]] = []
        if success_index is not None:
            candidates.append(
                (success_index, self.name, token_ids[success_index], True)
            )
        for reason, boundary_ids in self.failure_rules:
            failure_index = next(
                (
                    index
                    for index, token_id in enumerate(token_ids)
                    if token_id in boundary_ids
                ),
                None,
            )
            if failure_index is not None:
                candidates.append(
                    (failure_index, reason, token_ids[failure_index], False)
                )
        if not candidates:
            return None
        return min(candidates, key=lambda value: value[0])


@dataclass(frozen=True, slots=True)
class RolloutSamplingConfig:
    num_rollouts: int = 8
    max_new_tokens: int = 512
    do_sample: bool = True
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    base_seed: int = 1729
    context_policy: ContextPolicy = "left"
    include_token_log_probabilities: bool = False

    def __post_init__(self) -> None:
        if self.num_rollouts < 1:
            raise ValueError("num_rollouts must be at least one")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least one")
        if self.do_sample and self.temperature <= 0:
            raise ValueError("temperature must be positive when sampling")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k cannot be negative")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if self.context_policy not in {"left", "error"}:
            raise ValueError("context_policy must be left or error")


@dataclass(frozen=True, slots=True)
class RawRollout:
    evaluation_case_id: str
    rollout_id: int
    seed: int
    prompt_token_count: int
    prompt_start_index: int
    generated_token_ids: tuple[int, ...]
    token_log_probabilities: tuple[float, ...] | None
    stop_reason: str
    stop_token_id: int | None
    reached_requested_stop: bool
    elapsed_seconds: float

    @property
    def generated_token_count(self) -> int:
        return len(self.generated_token_ids)

    def to_record(self) -> dict[str, Any]:
        return {
            "evaluation_case_id": self.evaluation_case_id,
            "rollout_id": self.rollout_id,
            "seed": self.seed,
            "prompt_token_count": self.prompt_token_count,
            "prompt_start_index": self.prompt_start_index,
            "generated_token_ids": list(self.generated_token_ids),
            "token_log_probabilities": (
                None
                if self.token_log_probabilities is None
                else list(self.token_log_probabilities)
            ),
            "stop_reason": self.stop_reason,
            "stop_token_id": self.stop_token_id,
            "reached_requested_stop": self.reached_requested_stop,
            "elapsed_seconds": self.elapsed_seconds,
            "generated_token_count": self.generated_token_count,
        }


@dataclass(frozen=True, slots=True)
class ParseIssue:
    code: str
    message: str
    token_start: int
    token_end_exclusive: int
    severity: Literal["warning", "error"] = "error"

    def to_record(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "token_start": self.token_start,
            "token_end_exclusive": self.token_end_exclusive,
            "severity": self.severity,
        }


@dataclass(frozen=True, slots=True)
class ParsedEvent:
    event_index: int
    token_start: int
    token_end_exclusive: int
    event_type: str
    code: str
    value: str | None
    raw_tokens: tuple[str, ...]
    gap_lower_seconds: float
    gap_upper_seconds: float
    gap_representative_seconds: float
    elapsed_lower_seconds: float
    elapsed_upper_seconds: float
    elapsed_representative_seconds: float
    is_valid: bool = True
    validation_errors: tuple[str, ...] = field(default_factory=tuple)

    def to_record(self) -> dict[str, Any]:
        return {
            "event_index": self.event_index,
            "token_start": self.token_start,
            "token_end_exclusive": self.token_end_exclusive,
            "event_type": self.event_type,
            "code": self.code,
            "value": self.value,
            "raw_tokens": list(self.raw_tokens),
            "gap_lower_seconds": self.gap_lower_seconds,
            "gap_upper_seconds": self.gap_upper_seconds,
            "gap_representative_seconds": self.gap_representative_seconds,
            "elapsed_lower_seconds": self.elapsed_lower_seconds,
            "elapsed_upper_seconds": self.elapsed_upper_seconds,
            "elapsed_representative_seconds": self.elapsed_representative_seconds,
            "is_valid": self.is_valid,
            "validation_errors": list(self.validation_errors),
        }


@dataclass(frozen=True, slots=True)
class ParsedTimeline:
    token_ids: tuple[int, ...]
    events: tuple[ParsedEvent, ...]
    issues: tuple[ParseIssue, ...]
    mode: ParseMode

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)
