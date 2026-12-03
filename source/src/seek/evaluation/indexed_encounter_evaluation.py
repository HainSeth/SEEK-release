"""Fast current-encounter evaluation using persisted bounded parse products.

The qualified batched current-encounter generator already stops and trims each
trajectory at the requested strict encounter boundary before persistence. Its
``parsed_events.parquet`` and parser issues therefore describe the exact bounded
continuation that the canonical evaluator would parse again.

This module keeps the canonical evaluator authoritative. For a manifest that
proves it was produced by the bounded batched generator under the requested
boundary policy, it temporarily serves those persisted parse products from an
in-memory cache when the canonical evaluator calls ``parse_timeline``. Unknown
or legacy artifacts fall back to the canonical reparsing path unchanged.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import seek.evaluation.encounter_completion as encounter_completion
from seek.evaluation.batched_encounter_rollout import BATCHED_ENCOUNTER_EXECUTION_VERSION
from seek.inference.schemas import ParseIssue, ParsedEvent, ParsedTimeline

_CANONICAL_EVALUATE = encounter_completion.evaluate_encounter_rollouts
_CANONICAL_PARSE = encounter_completion.parse_timeline


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def uses_persisted_bounded_parse(
    manifest: Mapping[str, Any], *, boundary_policy: str
) -> bool:
    """Return whether persisted parse products are exact for this evaluation.

    The fast path is intentionally narrow. It is enabled only for the current
    batched encounter backend, one generation chunk (the frozen current task),
    and the same encounter-boundary policy used during generation.
    """

    execution = manifest.get("execution") or {}
    sampling = manifest.get("sampling") or {}
    return (
        str(execution.get("generation_engine"))
        == BATCHED_ENCOUNTER_EXECUTION_VERSION
        and int(execution.get("generation_chunks_per_request") or 0) == 1
        and str(sampling.get("encounter_boundary_policy")) == str(boundary_policy)
    )


def _parsed_event(
    row: Mapping[str, Any], *, prompt_token_count: int
) -> ParsedEvent:
    """Restore a persisted generated-event row to full-sequence coordinates.

    ``write_rollout_artifacts`` persists rows returned by ``generated_events``.
    Those rows have token_start/token_end_exclusive shifted so zero is the first
    generated token. The canonical evaluator expects ``parse_timeline`` to
    return full-sequence coordinates and then calls ``generated_events`` itself.
    Add the prompt offset here so that second projection recovers the exact
    persisted continuation-relative coordinates instead of filtering every
    generated event away as if it belonged to the prompt.
    """

    offset = int(prompt_token_count)
    return ParsedEvent(
        event_index=int(row["event_index"]),
        token_start=offset + int(row["token_start"]),
        token_end_exclusive=offset + int(row["token_end_exclusive"]),
        event_type=str(row["event_type"]),
        code=str(row["code"]),
        value=None if row.get("value") is None else str(row.get("value")),
        raw_tokens=tuple(str(value) for value in (row.get("raw_tokens") or ())),
        gap_lower_seconds=float(row["gap_lower_seconds"]),
        gap_upper_seconds=float(row["gap_upper_seconds"]),
        gap_representative_seconds=float(row["gap_representative_seconds"]),
        elapsed_lower_seconds=float(row["elapsed_lower_seconds"]),
        elapsed_upper_seconds=float(row["elapsed_upper_seconds"]),
        elapsed_representative_seconds=float(row["elapsed_representative_seconds"]),
        is_valid=bool(row.get("is_valid", True)),
        validation_errors=tuple(
            str(value) for value in (row.get("validation_errors") or ())
        ),
    )


def _parse_issue(row: Mapping[str, Any]) -> ParseIssue:
    # Parse issues are persisted from ParsedTimeline directly and therefore
    # already retain full-sequence token coordinates. Do not offset them.
    return ParseIssue(
        code=str(row["code"]),
        message=str(row["message"]),
        token_start=int(row["token_start"]),
        token_end_exclusive=int(row["token_end_exclusive"]),
        severity=str(row.get("severity") or "error"),
    )


def _timeline_cache(
    input_root: Path, manifest: Mapping[str, Any]
) -> dict[tuple[int, ...], ParsedTimeline]:
    import polars as pl

    root = Path(input_root).resolve()
    case_path = root / "case.parquet"
    rollouts_path = root / "rollouts.parquet"
    if not case_path.exists() or not rollouts_path.exists():
        return {}

    event_name = (manifest.get("files") or {}).get("parsed_events")
    if not event_name:
        # A truly event-empty artifact has no persisted parse table. Keep the
        # canonical path for that uncommon case rather than fabricating a
        # schema-less cached result.
        return {}
    event_path = root / str(event_name)
    if not event_path.exists():
        return {}

    case_frame = pl.read_parquet(case_path)
    if case_frame.height != 1:
        return {}
    case = dict(case_frame.row(0, named=True))
    prompt = tuple(int(value) for value in case["prompt_token_ids"])
    prompt_count = len(prompt)
    rollouts = pl.read_parquet(rollouts_path)

    event_rows: dict[int, list[ParsedEvent]] = defaultdict(list)
    for row in pl.read_parquet(event_path).iter_rows(named=True):
        event_rows[int(row["rollout_id"])].append(
            _parsed_event(row, prompt_token_count=prompt_count)
        )

    issue_rows: dict[int, list[ParseIssue]] = defaultdict(list)
    issue_name = (manifest.get("files") or {}).get("parse_issues")
    issue_path = root / str(issue_name or "parse_issues.parquet")
    if issue_name and issue_path.exists():
        for row in pl.read_parquet(issue_path).iter_rows(named=True):
            # This issue is added by storage after parsing. The canonical
            # evaluator adds its own task-bounded form, so it must not appear in
            # the cached ParsedTimeline or it would be counted twice.
            if str(row.get("code")) == "requested_stop_not_reached":
                continue
            issue_rows[int(row["rollout_id"])].append(_parse_issue(row))

    result: dict[tuple[int, ...], ParsedTimeline] = {}
    for row in rollouts.iter_rows(named=True):
        rollout_id = int(row["rollout_id"])
        generated = tuple(int(value) for value in row["generated_token_ids"])
        full = (*prompt, *generated)
        result[full] = ParsedTimeline(
            token_ids=full,
            events=tuple(event_rows.get(rollout_id, ())),
            issues=tuple(issue_rows.get(rollout_id, ())),
            mode="continuation",
        )
    return result


def evaluate_encounter_rollouts_indexed(
    *,
    input_root: Path,
    vocabulary: Any,
    scored_event_types: frozenset[str] = encounter_completion.DEFAULT_SCORED_EVENT_TYPES,
    boundary_policy: str = "strict_encounter",
) -> dict[str, Any]:
    """Run the canonical evaluator with persisted parse lookup when qualified."""

    root = Path(input_root).resolve()
    manifest_path = root / "rollout_manifest.json"
    if not manifest_path.exists():
        return _CANONICAL_EVALUATE(
            input_root=root,
            vocabulary=vocabulary,
            scored_event_types=scored_event_types,
            boundary_policy=boundary_policy,
        )
    manifest = _read_json(manifest_path)
    if not uses_persisted_bounded_parse(manifest, boundary_policy=boundary_policy):
        return _CANONICAL_EVALUATE(
            input_root=root,
            vocabulary=vocabulary,
            scored_event_types=scored_event_types,
            boundary_policy=boundary_policy,
        )

    cache = _timeline_cache(root, manifest)
    if not cache:
        return _CANONICAL_EVALUATE(
            input_root=root,
            vocabulary=vocabulary,
            scored_event_types=scored_event_types,
            boundary_policy=boundary_policy,
        )

    def cached_parse(token_ids: Any, *args: Any, **kwargs: Any) -> ParsedTimeline:
        key = tuple(int(value) for value in token_ids)
        cached = cache.get(key)
        if cached is not None:
            return cached
        return _CANONICAL_PARSE(token_ids, *args, **kwargs)

    previous = encounter_completion.parse_timeline
    encounter_completion.parse_timeline = cached_parse
    try:
        result = _CANONICAL_EVALUATE(
            input_root=root,
            vocabulary=vocabulary,
            scored_event_types=scored_event_types,
            boundary_policy=boundary_policy,
        )
    finally:
        encounter_completion.parse_timeline = previous

    # This field is execution provenance only; keep the canonical persisted
    # contract stable so strict scientific regression remains byte/metric based.
    result.setdefault("execution", {})["persisted_bounded_parse_cache"] = True
    return result
