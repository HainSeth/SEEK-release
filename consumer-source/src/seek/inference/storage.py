"""Versioned Parquet and JSON persistence for inference cases and rollouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.inference.parsing import generated_events, parse_timeline
from seek.inference.schemas import EncounterCase, RawRollout
from seek.inference.vocabulary import SeekVocabulary


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def _records_dataframe(pl: Any, records: Sequence[Mapping[str, Any]]):
    """Build a Polars DataFrame after inspecting all record rows.

    Parsed-event records are intentionally sparse. For example, ``value`` is
    null for most event types and becomes a string such as ``Q9`` only for a
    numeric lab. Polars' default limited schema-inference window can therefore
    infer a Null column and fail when a later non-null value appears. These
    per-case artifact tables are small enough that full-row inference is the
    safer persistence contract.
    """

    return pl.DataFrame(records, infer_schema_length=None)


def write_rollout_artifacts(
    *,
    output_root: Path,
    case: EncounterCase,
    rollouts: Sequence[RawRollout],
    vocabulary: SeekVocabulary,
    run_name: str,
    artifact_name: str,
    artifact_step: int | None,
    run_identity: str | None,
    sampling_config: Mapping[str, Any],
    execution_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    import polars as pl

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    _records_dataframe(pl, [case.to_record()]).write_parquet(
        output_root / "case.parquet",
        compression="zstd",
        statistics=True,
    )
    rollout_records = [
        {
            "run_name": run_name,
            "artifact_name": artifact_name,
            "artifact_step": artifact_step,
            "logical_prompt_token_count": len(case.prompt_token_ids),
            "effective_prompt_token_count": rollout.prompt_token_count,
            "prompt_tokens_removed": rollout.prompt_start_index,
            "was_truncated": rollout.prompt_start_index > 0,
            **rollout.to_record(),
        }
        for rollout in rollouts
    ]
    _records_dataframe(pl, rollout_records).write_parquet(
        output_root / "rollouts.parquet",
        compression="zstd",
        statistics=True,
    )

    token_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    for rollout in rollouts:
        for generated_index, token_id in enumerate(rollout.generated_token_ids):
            log_probability = None
            if rollout.token_log_probabilities is not None:
                log_probability = rollout.token_log_probabilities[generated_index]
            token_rows.append(
                {
                    "run_name": run_name,
                    "artifact_name": artifact_name,
                    "artifact_step": artifact_step,
                    "evaluation_case_id": case.evaluation_case_id,
                    "rollout_id": rollout.rollout_id,
                    "generated_token_index": generated_index,
                    "token_id": token_id,
                    "token": vocabulary.token(token_id),
                    "category": vocabulary.category(token_id),
                    "log_probability": log_probability,
                }
            )

        # Parse against the complete logical patient history, even when the
        # model itself received a left-truncated context window. This preserves
        # demographic placement, encounter state, and elapsed-time semantics.
        full_ids = (*case.prompt_token_ids, *rollout.generated_token_ids)
        parsed = parse_timeline(
            full_ids,
            vocabulary=vocabulary,
            mode="continuation",
            continuation_token_start=len(case.prompt_token_ids),
        )
        for event in generated_events(
            parsed,
            prompt_token_count=len(case.prompt_token_ids),
        ):
            event_rows.append(
                {
                    "run_name": run_name,
                    "artifact_name": artifact_name,
                    "artifact_step": artifact_step,
                    "evaluation_case_id": case.evaluation_case_id,
                    "rollout_id": rollout.rollout_id,
                    **event.to_record(),
                }
            )
        for issue in parsed.issues:
            if issue.token_end_exclusive <= len(case.prompt_token_ids):
                continue
            generated_start = max(
                0,
                issue.token_start - len(case.prompt_token_ids),
            )
            generated_end = max(
                0,
                issue.token_end_exclusive - len(case.prompt_token_ids),
            )
            issue_rows.append(
                {
                    "run_name": run_name,
                    "artifact_name": artifact_name,
                    "artifact_step": artifact_step,
                    "evaluation_case_id": case.evaluation_case_id,
                    "rollout_id": rollout.rollout_id,
                    **issue.to_record(),
                    "sequence_token_start": issue.token_start,
                    "sequence_token_end_exclusive": issue.token_end_exclusive,
                    "generated_token_start": generated_start,
                    "generated_token_end_exclusive": generated_end,
                }
            )
        if not rollout.reached_requested_stop:
            issue_rows.append(
                {
                    "run_name": run_name,
                    "artifact_name": artifact_name,
                    "artifact_step": artifact_step,
                    "evaluation_case_id": case.evaluation_case_id,
                    "rollout_id": rollout.rollout_id,
                    "code": "requested_stop_not_reached",
                    "message": (
                        "Rollout ended with stop reason "
                        f"{rollout.stop_reason!r} before the requested encounter end"
                    ),
                    "token_start": (
                        len(case.prompt_token_ids)
                        + len(rollout.generated_token_ids)
                    ),
                    "token_end_exclusive": (
                        len(case.prompt_token_ids)
                        + len(rollout.generated_token_ids)
                    ),
                    "sequence_token_start": (
                        len(case.prompt_token_ids)
                        + len(rollout.generated_token_ids)
                    ),
                    "sequence_token_end_exclusive": (
                        len(case.prompt_token_ids)
                        + len(rollout.generated_token_ids)
                    ),
                    "generated_token_start": len(rollout.generated_token_ids),
                    "generated_token_end_exclusive": len(
                        rollout.generated_token_ids
                    ),
                    "severity": "error",
                }
            )

    _records_dataframe(pl, token_rows).write_parquet(
        output_root / "rollout_tokens.parquet",
        compression="zstd",
        statistics=True,
    )
    if event_rows:
        _records_dataframe(pl, event_rows).write_parquet(
            output_root / "parsed_events.parquet",
            compression="zstd",
            statistics=True,
        )
    if issue_rows:
        _records_dataframe(pl, issue_rows).write_parquet(
            output_root / "parse_issues.parquet",
            compression="zstd",
            statistics=True,
        )

    manifest = {
        "format_version": "0.2",
        "run_name": run_name,
        "run_identity": run_identity,
        "artifact_name": artifact_name,
        "artifact_step": artifact_step,
        "evaluation_case_id": case.evaluation_case_id,
        "requested_rollouts": len(rollouts),
        "usable_rollouts": sum(
            rollout.reached_requested_stop for rollout in rollouts
        ),
        "stop_reasons": {
            reason: sum(rollout.stop_reason == reason for rollout in rollouts)
            for reason in sorted({rollout.stop_reason for rollout in rollouts})
        },
        "sampling": dict(sampling_config),
        "execution": dict(execution_config or {}),
        "prompt": {
            "logical_prompt_tokens": len(case.prompt_token_ids),
            "effective_prompt_tokens": (
                rollouts[0].prompt_token_count if rollouts else None
            ),
            "prompt_start_index": (
                rollouts[0].prompt_start_index if rollouts else None
            ),
            "prompt_tokens_removed": (
                rollouts[0].prompt_start_index if rollouts else None
            ),
            "was_truncated": (
                bool(rollouts and rollouts[0].prompt_start_index > 0)
            ),
        },
        "files": {
            "case": "case.parquet",
            "rollouts": "rollouts.parquet",
            "rollout_tokens": "rollout_tokens.parquet",
            "parsed_events": (
                "parsed_events.parquet" if event_rows else None
            ),
            "parse_issues": "parse_issues.parquet" if issue_rows else None,
        },
    }
    _write_json(output_root / "rollout_manifest.json", manifest)
    return manifest
