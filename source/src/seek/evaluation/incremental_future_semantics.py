"""Incremental stopping semantics for high-throughput SEEK future generation.

The functions in this module are deliberately pure Python and dependency-light so
they can run in both the normal SEEK environment and the isolated vLLM runtime.
They implement the same structural stopping rules used by the frozen future
forecast evaluator while inspecting each newly generated token at most once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(slots=True)
class FutureSemanticState:
    """Mutable per-trajectory state for incremental stopping checks."""

    scanned_tokens: int = 0
    elapsed_committed_seconds: float = 0.0
    current_time_run: list[int] = field(default_factory=list)
    open_encounter_type: str | None = None


class IncrementalFutureSemanticMatcher:
    """Incrementally match next-encounter, horizon, and disease-risk boundaries."""

    def __init__(
        self,
        *,
        task: str,
        vocabulary_entries: Sequence[Mapping[str, Any]],
        terminal_token_ids: Mapping[str, int],
        time_buckets: Sequence[Mapping[str, Any]],
        horizon_days: int | None = None,
        outcome_prefixes: Sequence[str] = (),
        outcome_exact_codes: Sequence[str] = (),
        outcome_trigger_token_ids: Sequence[int] = (),
    ) -> None:
        if task not in {"next_encounter", "short_horizon", "disease_risk"}:
            raise ValueError(f"Unsupported future task: {task}")
        self.task = str(task)

        entries = sorted(
            (dict(value) for value in vocabulary_entries),
            key=lambda value: int(value["token_id"]),
        )
        ids = [int(value["token_id"]) for value in entries]
        if ids != list(range(len(entries))):
            raise ValueError("Vocabulary IDs must be contiguous from zero")
        self.token_by_id = tuple(str(value["token"]) for value in entries)
        self.category_by_id = tuple(str(value.get("category") or "") for value in entries)
        self.factor_meta_by_id = tuple(self._factor_metadata(token) for token in self.token_by_id)

        self.terminal_ids = {str(key): int(value) for key, value in terminal_token_ids.items()}
        required = {"death", "timeline_end", "patient_separator"}
        missing = sorted(required - set(self.terminal_ids))
        if missing:
            raise ValueError("Missing terminal token IDs: " + ", ".join(missing))

        self.time_bounds_by_id = {
            int(row["token_id"]): (
                float(row["lower_seconds"]),
                float(row["upper_seconds"]),
            )
            for row in time_buckets
        }
        self.largest_time_id = (
            int(max(time_buckets, key=lambda row: float(row["upper_seconds"]))["token_id"])
            if time_buckets
            else None
        )

        self.horizon_seconds = None if horizon_days is None else float(horizon_days) * 86400.0
        if self.task != "next_encounter" and self.horizon_seconds is None:
            raise ValueError(f"{self.task} requires horizon_days")

        self.outcome_prefixes = tuple(str(value) for value in outcome_prefixes)
        self.outcome_exact_codes = {str(value) for value in outcome_exact_codes}
        self.outcome_trigger_ids = {int(value) for value in outcome_trigger_token_ids}

    def new_state(self) -> FutureSemanticState:
        return FutureSemanticState()

    @property
    def explicit_stop_token_ids(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.terminal_ids.values())))

    @staticmethod
    def _factor_metadata(token: str) -> tuple[str, str, str] | None:
        parts = str(token).split("//")
        if len(parts) != 3:
            return None
        system, part, value = parts
        if system not in {"ICD10CM", "ATC"}:
            return None
        if part not in {"1-3", "4-5", "6-7"}:
            return None
        return system, part, value

    def _factorized_code_at(
        self,
        token_ids: Sequence[int],
        start: int,
    ) -> tuple[int, str, bool] | None:
        first = self.factor_meta_by_id[int(token_ids[start])]
        if first is None or first[1] != "1-3":
            return None
        system, _, first_value = first
        values = [first_value]
        index = start + 1
        valid = True
        for expected in ("4-5", "6-7"):
            if index >= len(token_ids):
                break
            observed = self.factor_meta_by_id[int(token_ids[index])]
            if observed is None or observed[0] != system:
                break
            part = observed[1]
            if part == "1-3":
                break
            if part != expected:
                valid = False
                break
            values.append(observed[2])
            index += 1
        return index, f"{system}//{''.join(values)}", valid

    def _code_matches_outcome(self, code: str) -> bool:
        return code in self.outcome_exact_codes or any(
            code.startswith(prefix) for prefix in self.outcome_prefixes
        )

    def _earliest_outcome_match(
        self,
        token_ids: Sequence[int],
        *,
        start: int,
    ) -> int | None:
        if self.task != "disease_risk":
            return None
        if not (self.outcome_prefixes or self.outcome_exact_codes):
            return None
        # A factorized clinical code spans at most three tokens. Revisit the two
        # preceding positions so codes split across vLLM blocks are not missed.
        begin = max(0, int(start) - 2)
        for index in range(begin, len(token_ids)):
            token_id = int(token_ids[index])
            if self.outcome_trigger_ids and token_id not in self.outcome_trigger_ids:
                continue
            parsed = self._factorized_code_at(token_ids, index)
            if parsed is None:
                continue
            end, code, valid = parsed
            if valid and self._code_matches_outcome(code):
                return max(index, end - 1)
        return None

    def _time_run_representative_seconds(self, run: Sequence[int]) -> float:
        if not run:
            return 0.0
        if self.largest_time_id is None:
            return 0.0
        if all(int(value) == int(self.largest_time_id) for value in run):
            count = len(run)
            width = float(self.time_bounds_by_id[int(self.largest_time_id)][1])
            return 0.75 * width if count == 1 else count * width
        lower = sum(self.time_bounds_by_id[int(value)][0] for value in run)
        upper = sum(self.time_bounds_by_id[int(value)][1] for value in run)
        return (float(lower) + float(upper)) / 2.0

    def covered_seconds(self, state: FutureSemanticState) -> float:
        return float(state.elapsed_committed_seconds) + self._time_run_representative_seconds(
            state.current_time_run
        )

    def match(
        self,
        token_ids: Sequence[int],
        state: FutureSemanticState,
    ) -> tuple[int, str, bool] | None:
        if self.task == "next_encounter":
            return self._match_next_encounter(token_ids, state)
        return self._match_horizon(token_ids, state)

    def _match_next_encounter(
        self,
        token_ids: Sequence[int],
        state: FutureSemanticState,
    ) -> tuple[int, str, bool] | None:
        index = int(state.scanned_tokens)
        while index < len(token_ids):
            token_id = int(token_ids[index])
            state.scanned_tokens = index + 1
            if token_id == self.terminal_ids["death"]:
                return index, "death_before_next_encounter", False
            if token_id == self.terminal_ids["timeline_end"]:
                return index, "timeline_end_before_next_encounter", False
            if token_id == self.terminal_ids["patient_separator"]:
                return index, "patient_boundary_before_next_encounter", False

            category = self.category_by_id[token_id]
            token = self.token_by_id[token_id]
            if category == "encounter_start":
                encounter_type = token.removeprefix("ENCOUNTER_START//")
                if state.open_encounter_type is not None:
                    return index, "nested_encounter_start", False
                state.open_encounter_type = encounter_type
            elif category == "encounter_end":
                encounter_type = token.removeprefix("ENCOUNTER_END//")
                if state.open_encounter_type is None:
                    return index, "orphan_encounter_end", False
                if encounter_type != state.open_encounter_type:
                    return index, "mismatched_encounter_end", False
                state.open_encounter_type = None
                return index, "next_encounter_complete", True
            index += 1
        return None

    def _match_horizon(
        self,
        token_ids: Sequence[int],
        state: FutureSemanticState,
    ) -> tuple[int, str, bool] | None:
        if self.horizon_seconds is None:
            raise RuntimeError("horizon matcher missing horizon_seconds")
        start = int(state.scanned_tokens)
        outcome_index = self._earliest_outcome_match(token_ids, start=start)
        scan_end = len(token_ids) if outcome_index is None else min(len(token_ids), outcome_index + 1)

        index = start
        while index < scan_end:
            token_id = int(token_ids[index])
            if token_id in self.time_bounds_by_id:
                state.current_time_run.append(token_id)
                state.scanned_tokens = index + 1
                if self.covered_seconds(state) >= self.horizon_seconds:
                    return index, "horizon_reached", True
                index += 1
                continue

            if state.current_time_run:
                state.elapsed_committed_seconds = self.covered_seconds(state)
                state.current_time_run.clear()

            state.scanned_tokens = index + 1
            if token_id == self.terminal_ids["death"]:
                return index, "death_before_horizon", True
            if token_id == self.terminal_ids["timeline_end"]:
                return index, "timeline_end_before_horizon", False
            if token_id == self.terminal_ids["patient_separator"]:
                return index, "patient_boundary_before_horizon", False
            index += 1

        if outcome_index is not None:
            state.scanned_tokens = max(state.scanned_tokens, outcome_index + 1)
            return outcome_index, "outcome_reached", True

        state.scanned_tokens = len(token_ids)
        return None
