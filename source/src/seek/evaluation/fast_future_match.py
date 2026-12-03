"""Fast scientific-equivalent stopping logic for long-horizon SEEK rollouts.

This module is intentionally isolated from the production generator until it has
been qualified against persisted frozen rollouts.  The main target is disease
risk, where the current implementation reparses the complete generated timeline
at every generation chunk solely to detect the first incident outcome.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from seek.evaluation.future_cohort import code_matches_outcome
from seek.tokenization.core import SEEK_TIME_BUCKETS

_TIME_BUCKETS = {bucket.token: bucket for bucket in SEEK_TIME_BUCKETS}
_LARGEST_BUCKET = SEEK_TIME_BUCKETS[-1]
_FACTOR_PATTERN = re.compile(
    r"^(?P<system>ICD10CM|ATC)//(?P<part>1-3|4-5|6-7)//(?P<value>[A-Z0-9]+)$"
)


def _time_run_representative_seconds(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    largest = _LARGEST_BUCKET.token
    if all(token == largest for token in tokens):
        count = len(tokens)
        width = float(_LARGEST_BUCKET.upper_seconds)
        return 0.75 * width if count == 1 else count * width
    lower = sum(float(_TIME_BUCKETS[token].lower_seconds) for token in tokens)
    upper = sum(float(_TIME_BUCKETS[token].upper_seconds) for token in tokens)
    return (lower + upper) / 2.0


def _factorized_event(
    token_ids: Sequence[int],
    *,
    start: int,
    vocabulary: Any,
) -> tuple[int, str, bool]:
    """Return parser-equivalent end/code/validity for ICD/ATC factor tokens."""

    first = vocabulary.token(token_ids[start])
    match = _FACTOR_PATTERN.match(first)
    if match is None or match.group("part") != "1-3":
        return start + 1, first, False

    system = match.group("system")
    values = [match.group("value")]
    expected_parts = ("4-5", "6-7")
    index = start + 1
    valid = True
    for expected in expected_parts:
        if index >= len(token_ids):
            break
        token = vocabulary.token(token_ids[index])
        next_match = _FACTOR_PATTERN.match(token)
        if next_match is None or next_match.group("system") != system:
            break
        part = next_match.group("part")
        if part == "1-3":
            break
        if part != expected:
            valid = False
            break
        values.append(next_match.group("value"))
        index += 1
    return index, f"{system}//{''.join(values)}", valid


class FastDiseaseRiskMatcher:
    """Single-pass disease/horizon matcher equivalent to the frozen matcher.

    The existing disease matcher performs two full scans after every generation
    chunk: one for the time horizon and another via ``parse_timeline`` for the
    target diagnosis.  This matcher combines those operations into one scan and
    reconstructs only factorized diagnosis events needed for outcome matching.
    """

    def __init__(
        self,
        *,
        vocabulary: Any,
        horizon_seconds: float,
        outcome_prefixes: Sequence[str],
        outcome_exact_codes: Sequence[str] = (),
    ) -> None:
        self.vocabulary = vocabulary
        self.horizon_seconds = float(horizon_seconds)
        self.outcome_prefixes = tuple(str(value) for value in outcome_prefixes)
        self.outcome_exact_codes = tuple(str(value) for value in outcome_exact_codes)
        self.death_id = self._optional_id("[DEATH]")
        self.timeline_end_id = self._optional_id("[TIMELINE_END]")
        self.patient_separator_id = self._optional_id("[PATIENT_SEPARATOR]")

    def _optional_id(self, token: str) -> int | None:
        try:
            return int(self.vocabulary.token_id(token))
        except KeyError:
            return None

    def __call__(self, token_ids: Sequence[int]) -> tuple[int, str, bool] | None:
        ids = tuple(int(value) for value in token_ids)
        elapsed = 0.0
        index = 0

        while index < len(ids):
            token_id = ids[index]
            if self.death_id is not None and token_id == self.death_id:
                return index, "death_before_horizon", True
            if self.timeline_end_id is not None and token_id == self.timeline_end_id:
                return index, "timeline_end_before_horizon", False
            if self.patient_separator_id is not None and token_id == self.patient_separator_id:
                return index, "patient_boundary_before_horizon", False

            category = self.vocabulary.category(token_id)
            if category == "time":
                run: list[str] = []
                while index < len(ids) and self.vocabulary.category(ids[index]) == "time":
                    token = self.vocabulary.token(ids[index])
                    if token not in _TIME_BUCKETS:
                        break
                    run.append(token)
                    index += 1
                    candidate = elapsed + _time_run_representative_seconds(run)
                    if candidate >= self.horizon_seconds:
                        return index - 1, "horizon_reached", True
                elapsed += _time_run_representative_seconds(run)
                if not run:
                    index += 1
                continue

            if category == "diagnosis":
                event_end, code, valid = _factorized_event(
                    ids,
                    start=index,
                    vocabulary=self.vocabulary,
                )
                if (
                    valid
                    and elapsed <= self.horizon_seconds
                    and code_matches_outcome(
                        code,
                        prefixes=self.outcome_prefixes,
                        exact_codes=self.outcome_exact_codes,
                    )
                ):
                    return max(index, event_end - 1), "outcome_reached", True
                index = max(index + 1, event_end)
                continue

            index += 1

        return None
