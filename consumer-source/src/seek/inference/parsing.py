"""Deterministic reconstruction and structural validation of SEEK token streams."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from typing import Literal, Sequence

from seek.inference.schemas import ParseIssue, ParsedEvent, ParsedTimeline, ParseMode
from seek.inference.vocabulary import SeekVocabulary
from seek.tokenization.core import SEEK_TIME_BUCKETS

_COMPONENT_PATTERN = re.compile(
    r"^(?P<system>ICD10CM|ATC)//(?P<part>1-3|4-5|6-7)//(?P<value>[A-Z0-9]+)$"
)

_TIME_BUCKETS = {bucket.token: bucket for bucket in SEEK_TIME_BUCKETS}
_LARGEST_BUCKET = SEEK_TIME_BUCKETS[-1]


def _issue(
    code: str,
    message: str,
    start: int,
    end: int,
    *,
    severity: Literal["warning", "error"] = "error",
) -> ParseIssue:
    return ParseIssue(
        code=code,
        message=message,
        token_start=start,
        token_end_exclusive=end,
        severity=severity,
    )



def _open_encounter_text(open_encounters: Counter[str]) -> str:
    values = [
        encounter_type
        for encounter_type, count in sorted(open_encounters.items())
        for _ in range(max(0, count))
    ]
    return ", ".join(values) if values else "none"


def _validation_message(
    code: str,
    *,
    event_type: str,
    token: str,
    open_encounters: Counter[str],
) -> str:
    if code == "nested_encounter_start":
        generated_type = token.removeprefix("ENCOUNTER_START//")
        return (
            f"Encounter start {generated_type} was generated while "
            f"{_open_encounter_text(open_encounters)} remained open"
        )
    if code == "mismatched_encounter_end":
        generated_type = token.removeprefix("ENCOUNTER_END//")
        return (
            f"Encounter end {generated_type} was generated while "
            f"{_open_encounter_text(open_encounters)} remained open"
        )
    return f"Invalid {event_type} event: {code}"

def _time_run_bounds(tokens: Sequence[str]) -> tuple[float, float, float, str | None]:
    if not tokens:
        return 0.0, 0.0, 0.0, None
    unknown = [token for token in tokens if token not in _TIME_BUCKETS]
    if unknown:
        return 0.0, 0.0, 0.0, f"Unknown time tokens: {unknown}"

    largest = _LARGEST_BUCKET.token
    if all(token == largest for token in tokens):
        count = len(tokens)
        width = float(_LARGEST_BUCKET.upper_seconds)
        if count == 1:
            # One largest token is ambiguous. It can encode the ordinary
            # [3mo, 6mo) bucket or a rounded long gap in [6mo, 9mo).
            lower = float(_LARGEST_BUCKET.lower_seconds)
            upper = 1.5 * width
            representative = 0.75 * width
        else:
            lower = (count - 0.5) * width
            upper = (count + 0.5) * width
            representative = count * width
        return lower, upper, representative, None

    lower = sum(float(_TIME_BUCKETS[token].lower_seconds) for token in tokens)
    upper = sum(float(_TIME_BUCKETS[token].upper_seconds) for token in tokens)
    representative = (lower + upper) / 2.0
    warning = None
    if len(tokens) > 1:
        warning = "Multiple nonterminal time tokens preceded one event"
    return lower, upper, representative, warning


def _factorized_event(
    token_ids: Sequence[int],
    *,
    start: int,
    vocabulary: SeekVocabulary,
    category: str,
) -> tuple[int, str, tuple[str, ...], tuple[str, ...]]:
    first = vocabulary.token(token_ids[start])
    match = _COMPONENT_PATTERN.match(first)
    errors: list[str] = []
    if match is None:
        return start + 1, first, (first,), ("invalid_factor_token",)
    if match.group("part") != "1-3":
        return start + 1, first, (first,), ("orphan_factor_component",)

    system = match.group("system")
    values = [match.group("value")]
    raw = [first]
    expected_parts = ("4-5", "6-7")
    index = start + 1
    for expected in expected_parts:
        if index >= len(token_ids):
            break
        token = vocabulary.token(token_ids[index])
        next_match = _COMPONENT_PATTERN.match(token)
        if next_match is None or next_match.group("system") != system:
            break
        part = next_match.group("part")
        if part == "1-3":
            break
        if part != expected:
            errors.append(f"expected_{expected}_found_{part}")
            break
        raw.append(token)
        values.append(next_match.group("value"))
        index += 1
    return index, f"{system}//{''.join(values)}", tuple(raw), tuple(errors)


def parse_timeline(
    token_ids: Sequence[int],
    *,
    vocabulary: SeekVocabulary,
    mode: ParseMode = "complete",
    continuation_token_start: int | None = None,
) -> ParsedTimeline:
    ids = tuple(int(value) for value in token_ids)
    events: list[ParsedEvent] = []
    issues: list[ParseIssue] = []
    open_encounters: Counter[str] = Counter()
    timeline_started = False
    timeline_ended = False
    elapsed_lower = 0.0
    elapsed_upper = 0.0
    elapsed_representative = 0.0
    pending_gap = (0.0, 0.0, 0.0)
    index = 0

    while index < len(ids):
        token_id = ids[index]
        token = vocabulary.token(token_id)
        category = vocabulary.category(token_id)

        if category == "time":
            start = index
            raw_time: list[str] = []
            while index < len(ids) and vocabulary.category(ids[index]) == "time":
                raw_time.append(vocabulary.token(ids[index]))
                index += 1
            lower, upper, representative, warning = _time_run_bounds(raw_time)
            pending_gap = (lower, upper, representative)
            elapsed_lower += lower
            elapsed_upper += upper
            elapsed_representative += representative
            if warning is not None:
                issues.append(
                    _issue(
                        "unusual_time_run",
                        warning,
                        start,
                        index,
                        severity="warning",
                    )
                )
            if index == len(ids):
                issues.append(
                    _issue(
                        "dangling_time_gap",
                        "Token sequence ends with a time gap and no following event",
                        start,
                        index,
                    )
                )
            continue

        event_start = index
        event_end = index + 1
        raw_tokens = (token,)
        code = token
        value: str | None = None
        event_errors: list[str] = []
        event_type = category
        if token == "[TIMELINE_START]":
            event_type = "timeline_start"
        elif token == "[TIMELINE_END]":
            event_type = "timeline_end"
        elif token == "[DEATH]":
            event_type = "death"

        if category in {"diagnosis", "medication"}:
            event_end, code, raw_tokens, factor_errors = _factorized_event(
                ids,
                start=index,
                vocabulary=vocabulary,
                category=category,
            )
            event_errors.extend(factor_errors)
        elif category == "numeric_lab":
            if index + 1 < len(ids):
                next_token = vocabulary.token(ids[index + 1])
                next_category = vocabulary.category(ids[index + 1])
                if next_category == "quantile" or next_token == "[UNK]":
                    value = next_token
                    raw_tokens = (token, next_token)
                    event_end = index + 2
                else:
                    event_errors.append("missing_lab_quantile")
            else:
                event_errors.append("missing_lab_quantile")
        elif category == "quantile":
            event_errors.append("orphan_quantile")
        elif token == "[UNK]":
            event_errors.append("orphan_unknown_token")
        elif token == "[PATIENT_SEPARATOR]":
            event_errors.append("patient_separator_inside_trajectory")
        elif token == "[PAD]":
            event_errors.append("padding_inside_trajectory")

        if token == "[TIMELINE_START]":
            if timeline_started:
                event_errors.append("duplicate_timeline_start")
            if timeline_ended:
                event_errors.append("timeline_start_after_end")
            timeline_started = True
        elif token == "[TIMELINE_END]":
            if not timeline_started:
                event_errors.append("timeline_end_without_start")
            if timeline_ended:
                event_errors.append("duplicate_timeline_end")
            if sum(open_encounters.values()) > 0:
                event_errors.append("timeline_end_with_open_encounter")
            timeline_ended = True
        elif timeline_ended:
            event_errors.append("event_after_timeline_end")

        if category in {"sex", "race", "age_start"} and timeline_started:
            event_errors.append("demographic_after_timeline_start")

        if category == "encounter_start":
            encounter_type = token.removeprefix("ENCOUNTER_START//")
            protected_continuation = (
                mode == "continuation"
                and continuation_token_start is not None
                and event_start >= continuation_token_start
            )
            if protected_continuation and sum(open_encounters.values()) > 0:
                # Preserve the encounter that was open at the prompt boundary.
                # Complete trajectories and historical prompt tokens retain the
                # original Counter-based nested-encounter behavior.
                event_errors.append("nested_encounter_start")
            else:
                open_encounters[encounter_type] += 1
        elif category == "encounter_end":
            encounter_type = token.removeprefix("ENCOUNTER_END//")
            if open_encounters[encounter_type] <= 0:
                if sum(open_encounters.values()) > 0:
                    event_errors.append("mismatched_encounter_end")
                else:
                    event_errors.append("orphan_encounter_end")
            else:
                open_encounters[encounter_type] -= 1

        event = ParsedEvent(
            event_index=len(events),
            token_start=event_start,
            token_end_exclusive=event_end,
            event_type=event_type,
            code=code,
            value=value,
            raw_tokens=raw_tokens,
            gap_lower_seconds=pending_gap[0],
            gap_upper_seconds=pending_gap[1],
            gap_representative_seconds=pending_gap[2],
            elapsed_lower_seconds=elapsed_lower,
            elapsed_upper_seconds=elapsed_upper,
            elapsed_representative_seconds=elapsed_representative,
            is_valid=not event_errors,
            validation_errors=tuple(event_errors),
        )
        events.append(event)
        for error in event_errors:
            issues.append(
                _issue(
                    error,
                    _validation_message(
                        error,
                        event_type=event_type,
                        token=token,
                        open_encounters=open_encounters,
                    ),
                    event_start,
                    event_end,
                )
            )
        pending_gap = (0.0, 0.0, 0.0)
        index = event_end

    if mode == "complete":
        if not timeline_started:
            issues.append(
                _issue(
                    "missing_timeline_start",
                    "Complete trajectory has no [TIMELINE_START] token",
                    0,
                    len(ids),
                )
            )
        if not timeline_ended:
            issues.append(
                _issue(
                    "missing_timeline_end",
                    "Complete trajectory has no [TIMELINE_END] token",
                    0,
                    len(ids),
                )
            )
        for encounter_type, count in sorted(open_encounters.items()):
            if count > 0:
                issues.append(
                    _issue(
                        "unclosed_encounter",
                        f"{count} open {encounter_type} encounter(s) remain",
                        0,
                        len(ids),
                    )
                )
    elif mode == "continuation" and continuation_token_start is not None:
        for encounter_type, count in sorted(open_encounters.items()):
            if count > 0:
                issues.append(
                    _issue(
                        "unclosed_encounter",
                        f"{count} open {encounter_type} encounter(s) remain",
                        len(ids),
                        len(ids),
                    )
                )

    return ParsedTimeline(
        token_ids=ids,
        events=tuple(events),
        issues=tuple(issues),
        mode=mode,
    )


def generated_events(
    parsed: ParsedTimeline,
    *,
    prompt_token_count: int,
) -> tuple[ParsedEvent, ...]:
    """Return events beginning in the generated continuation."""

    return tuple(
        replace(event, token_start=event.token_start - prompt_token_count,
                token_end_exclusive=event.token_end_exclusive - prompt_token_count)
        for event in parsed.events
        if event.token_start >= prompt_token_count
    )
