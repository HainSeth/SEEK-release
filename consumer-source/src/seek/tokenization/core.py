"""Pure tokenization rules for the SEEK event tokenizer.

This module intentionally contains no dataframe or filesystem code. The rules
are reusable from the build pipeline and straightforward to unit test.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, Sequence

SECONDS_PER_DAY = 24 * 60 * 60

PAD_TOKEN = "[PAD]"
UNKNOWN_TOKEN = "[UNK]"
PATIENT_SEPARATOR_TOKEN = "[PATIENT_SEPARATOR]"
TIMELINE_START_TOKEN = "[TIMELINE_START]"
TIMELINE_END_TOKEN = "[TIMELINE_END]"
DEATH_TOKEN = "[DEATH]"

QUANTILE_TOKENS = tuple(f"Q{i}" for i in range(1, 11))
AGE_START_TOKEN_PREFIX = "AGEBIN_STARTYEARBIN"
AGE_START_FALLBACK_SUFFIX = "UNSEEN_TRAIN"
DEFAULT_AGE_EDGES = tuple(range(18, 89, 5))
DEFAULT_START_YEAR_EDGES = tuple(range(1970, 2026, 5))


@dataclass(frozen=True)
class TimeBucket:
    """A categorical elapsed-time token with inclusive lower bound."""

    token: str
    lower_seconds: int
    upper_seconds: int


SEEK_TIME_BUCKETS = (
    TimeBucket("TIME//1m-5m", 60, 5 * 60),
    TimeBucket("TIME//5m-15m", 5 * 60, 15 * 60),
    TimeBucket("TIME//15m-1h", 15 * 60, 60 * 60),
    TimeBucket("TIME//1h-2h", 60 * 60, 2 * 60 * 60),
    TimeBucket("TIME//2h-6h", 2 * 60 * 60, 6 * 60 * 60),
    TimeBucket("TIME//6h-12h", 6 * 60 * 60, 12 * 60 * 60),
    TimeBucket("TIME//12h-1d", 12 * 60 * 60, SECONDS_PER_DAY),
    TimeBucket("TIME//1d-3d", SECONDS_PER_DAY, 3 * SECONDS_PER_DAY),
    TimeBucket("TIME//3d-1w", 3 * SECONDS_PER_DAY, 7 * SECONDS_PER_DAY),
    TimeBucket("TIME//1w-2w", 7 * SECONDS_PER_DAY, 14 * SECONDS_PER_DAY),
    TimeBucket("TIME//2w-1mo", 14 * SECONDS_PER_DAY, 30 * SECONDS_PER_DAY),
    TimeBucket("TIME//1mo-3mo", 30 * SECONDS_PER_DAY, 90 * SECONDS_PER_DAY),
    TimeBucket("TIME//3mo-6mo", 90 * SECONDS_PER_DAY, 180 * SECONDS_PER_DAY),
)

# Backward-compatible reference name for code written before SEEK naming was
# finalized. New code should use SEEK_TIME_BUCKETS.
CURIOSITY_TIME_BUCKETS = SEEK_TIME_BUCKETS


def _compact_code(code: str) -> str:
    """Remove punctuation and whitespace while preserving alphanumerics."""

    return re.sub(r"[^A-Za-z0-9]", "", code).upper()


def factorize_icd10cm(code: str) -> list[str]:
    """Factorize ICD-10-CM into Curiosity-style hierarchical components."""

    compact = _compact_code(code)
    if not compact:
        return []
    parts = (
        ("ICD10CM//1-3//", compact[0:3]),
        ("ICD10CM//4-5//", compact[3:5]),
        ("ICD10CM//6-7//", compact[5:7]),
    )
    return [prefix + value for prefix, value in parts if value]


def factorize_atc(code: str) -> list[str]:
    """Factorize a seven-character ATC code into three hierarchy tokens."""

    compact = _compact_code(code)
    if not compact:
        return []
    parts = (
        ("ATC//1-3//", compact[0:3]),
        ("ATC//4-5//", compact[3:5]),
        ("ATC//6-7//", compact[5:7]),
    )
    return [prefix + value for prefix, value in parts if value]


def _validated_edges(edges: Sequence[int], *, name: str) -> tuple[int, ...]:
    values = tuple(int(value) for value in edges)
    if not values:
        raise ValueError(f"{name} must contain at least one boundary")
    if any(left >= right for left, right in zip(values, values[1:])):
        raise ValueError(f"{name} must be strictly increasing")
    return values


def interval_labels(edges: Sequence[int]) -> tuple[str, ...]:
    """Return labels for open-ended, half-open intervals defined by ``edges``."""

    boundaries = _validated_edges(edges, name="edges")
    labels = [f"LT{boundaries[0]}"]
    labels.extend(
        f"{left}-{right}" for left, right in zip(boundaries, boundaries[1:])
    )
    labels.append(f"GE{boundaries[-1]}")
    return tuple(labels)


def interval_label(value: int | float, edges: Sequence[int]) -> str:
    """Assign ``value`` to an open-ended, half-open interval label."""

    boundaries = _validated_edges(edges, name="edges")
    if value < boundaries[0]:
        return f"LT{boundaries[0]}"
    for left, right in zip(boundaries, boundaries[1:]):
        if left <= value < right:
            return f"{left}-{right}"
    return f"GE{boundaries[-1]}"


def completed_age_years(birth_time: datetime, event_time: datetime) -> int:
    """Return completed integer years of age at ``event_time``."""

    if event_time < birth_time:
        raise ValueError("First encounter occurs before birth")
    years = event_time.year - birth_time.year
    birth_anniversary = (
        birth_time.month,
        birth_time.day,
        birth_time.hour,
        birth_time.minute,
        birth_time.second,
        birth_time.microsecond,
    )
    event_position = (
        event_time.month,
        event_time.day,
        event_time.hour,
        event_time.minute,
        event_time.second,
        event_time.microsecond,
    )
    return years - int(event_position < birth_anniversary)


def age_start_token(
    birth_time: datetime,
    first_encounter_time: datetime,
    *,
    age_edges: Sequence[int] = DEFAULT_AGE_EDGES,
    start_year_edges: Sequence[int] = DEFAULT_START_YEAR_EDGES,
    token_prefix: str = AGE_START_TOKEN_PREFIX,
) -> str:
    """Encode age and first-encounter year jointly in one static token."""

    age = completed_age_years(birth_time, first_encounter_time)
    age_bin = interval_label(age, age_edges)
    year_bin = interval_label(first_encounter_time.year, start_year_edges)
    return f"{token_prefix}//{age_bin},{year_bin}"


def predefined_age_start_tokens(
    *,
    age_edges: Sequence[int] = DEFAULT_AGE_EDGES,
    start_year_edges: Sequence[int] = DEFAULT_START_YEAR_EDGES,
    token_prefix: str = AGE_START_TOKEN_PREFIX,
) -> list[str]:
    """Return the full Cartesian product of predefined age/start-year bins."""

    age_labels = interval_labels(age_edges)
    year_labels = interval_labels(start_year_edges)
    return [
        f"{token_prefix}//{age_label},{year_label}"
        for age_label in age_labels
        for year_label in year_labels
    ]


def age_start_fallback_token(
    *,
    token_prefix: str = AGE_START_TOKEN_PREFIX,
    fallback_suffix: str = AGE_START_FALLBACK_SUFFIX,
) -> str:
    """Return the dedicated token for combinations unseen in training."""

    prefix = str(token_prefix).strip()
    suffix = str(fallback_suffix).strip()
    if not prefix:
        raise ValueError("token_prefix must be nonempty")
    if not suffix:
        raise ValueError("fallback_suffix must be nonempty")
    if "," in suffix:
        raise ValueError("fallback_suffix must not resemble a joint bin pair")
    return f"{prefix}//{suffix}"


def adaptive_quantile_tokens(num_bins: int, *, maximum_bins: int = 10) -> list[str]:
    """Map fewer empirical bins onto approximate decile-midpoint tokens.

    Examples are one bin -> Q5, two bins -> Q3/Q8, five bins ->
    Q1/Q3/Q5/Q7/Q9, and ten bins -> Q1 through Q10.
    """

    if not 1 <= num_bins <= maximum_bins <= 10:
        raise ValueError("Quantile bin counts must satisfy 1 <= bins <= maximum <= 10")
    tokens: list[str] = []
    for index in range(num_bins):
        midpoint = (index + 0.5) * maximum_bins / num_bins
        rank = math.floor(midpoint + 0.5)
        rank = min(max(rank, 1), maximum_bins)
        tokens.append(f"Q{rank}")
    return tokens


def adaptive_quantile_definition(
    raw_breaks: Sequence[float],
    *,
    maximum_value: float,
    maximum_bins: int = 10,
) -> tuple[list[float], list[str]]:
    """Collapse repeated empirical breaks and return adaptive bin labels.

    Raw breaks should be train-only lower-interpolated quantiles. Breaks equal
    to the training maximum are excluded because they would create an empty
    upper training bin.
    """

    if not math.isfinite(maximum_value):
        raise ValueError("maximum_value must be finite")
    unique_breaks = sorted(
        {
            float(value)
            for value in raw_breaks
            if value is not None
            and math.isfinite(float(value))
            and float(value) < maximum_value
        }
    )
    if len(unique_breaks) >= maximum_bins:
        unique_breaks = unique_breaks[: maximum_bins - 1]
    num_bins = len(unique_breaks) + 1
    return unique_breaks, adaptive_quantile_tokens(
        num_bins,
        maximum_bins=maximum_bins,
    )


def quantile_token(
    value: float,
    breaks: Sequence[float],
    bin_tokens: Sequence[str] | None = None,
) -> str:
    """Assign a numeric value using frozen adaptive quantile metadata."""

    if not math.isfinite(value):
        raise ValueError("Numeric value must be finite")
    rank = sum(float(boundary) < value for boundary in breaks)
    if bin_tokens is None:
        bin_tokens = tuple(f"Q{i}" for i in range(1, len(breaks) + 2))
    if len(bin_tokens) != len(breaks) + 1:
        raise ValueError("bin_tokens must contain exactly one more entry than breaks")
    return str(bin_tokens[rank])


def time_gap_tokens(
    delta: timedelta,
    *,
    buckets: Iterable[TimeBucket] = SEEK_TIME_BUCKETS,
) -> list[str]:
    """Convert elapsed time into SEEK categorical tokens."""

    seconds = delta.total_seconds()
    if seconds < 0:
        raise ValueError("Time gap cannot be negative")

    bucket_list = tuple(buckets)
    if not bucket_list:
        raise ValueError("At least one time bucket is required")

    for bucket in bucket_list:
        if bucket.lower_seconds <= seconds < bucket.upper_seconds:
            return [bucket.token]

    largest = bucket_list[-1]
    if seconds >= largest.upper_seconds:
        repeats = max(1, math.floor(seconds / largest.upper_seconds + 0.5))
        return [largest.token] * repeats
    return []


def predefined_tokens(
    *,
    age_edges: Sequence[int] = DEFAULT_AGE_EDGES,
    start_year_edges: Sequence[int] = DEFAULT_START_YEAR_EDGES,
    age_start_token_prefix: str = AGE_START_TOKEN_PREFIX,
    age_start_fallback_suffix: str = AGE_START_FALLBACK_SUFFIX,
) -> list[str]:
    """Return all deterministic tokens that should exist independent of data."""

    return [
        PAD_TOKEN,
        UNKNOWN_TOKEN,
        TIMELINE_START_TOKEN,
        TIMELINE_END_TOKEN,
        DEATH_TOKEN,
        *(bucket.token for bucket in SEEK_TIME_BUCKETS),
        *QUANTILE_TOKENS,
        *predefined_age_start_tokens(
            age_edges=age_edges,
            start_year_edges=start_year_edges,
            token_prefix=age_start_token_prefix,
        ),
        age_start_fallback_token(
            token_prefix=age_start_token_prefix,
            fallback_suffix=age_start_fallback_suffix,
        ),
        # This nonserialized training token is deliberately last. The vocabulary
        # builder appends it after learned tokens so adding explicit separation
        # does not renumber any pre-existing event token.
        PATIENT_SEPARATOR_TOKEN,
    ]
