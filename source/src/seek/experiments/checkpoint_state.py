"""Durable checkpoint-level state for SEEK scaling experiment orchestration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

FORMAT_VERSION = "seek-scaling-checkpoint-state-v1"

CHECKPOINT_STAGES = (
    "TRAINED",
    "CORE_HF_COMPLETE",
    "CORE_NEXT_GENERATION_COMPLETE",
    "CORE_SCORING_COMPLETE",
    "FUTURE_GENERATION_COMPLETE",
    "SCORING_COMPLETE",
    "AUDIT_PASS",
    "FINALIZED",
    "PRUNED",
    "COMPLETE",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _identity_mismatches(observed: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    return [
        str(key)
        for key, value in expected.items()
        if observed.get(key) != value
    ]


def load_or_create_checkpoint_state(
    path: Path,
    *,
    identity: Mapping[str, Any],
    stages: Sequence[str] = CHECKPOINT_STAGES,
) -> dict[str, Any]:
    """Load a compatible state file or create one with an immutable identity."""

    path = Path(path)
    stage_plan = [str(stage) for stage in stages]
    if not stage_plan or len(stage_plan) != len(set(stage_plan)):
        raise ValueError("Checkpoint stage plan must be non-empty and unique")

    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object: {path}")
        if value.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint state format: {value.get('format_version')!r}"
            )
        mismatches = _identity_mismatches(value.get("identity") or {}, identity)
        if mismatches:
            raise ValueError(
                "Checkpoint state identity mismatch: " + ", ".join(mismatches)
            )
        if list(value.get("stage_plan") or []) != stage_plan:
            raise ValueError("Checkpoint state stage plan differs from requested plan")
        _validate_completed_prefix(value)
        return value

    now = utc_now()
    value = {
        "format_version": FORMAT_VERSION,
        "identity": dict(identity),
        "stage_plan": stage_plan,
        "completed_stages": [],
        "stages": {},
        "status": "PENDING",
        "created_at_utc": now,
        "updated_at_utc": now,
    }
    atomic_json(path, value)
    return value


def _validate_completed_prefix(state: Mapping[str, Any]) -> None:
    plan = list(state.get("stage_plan") or [])
    completed = list(state.get("completed_stages") or [])
    if completed != plan[: len(completed)]:
        raise ValueError(
            "Checkpoint completed stages are not a prefix of the stage plan: "
            f"completed={completed!r}, plan={plan!r}"
        )


def next_stage(state: Mapping[str, Any]) -> str | None:
    _validate_completed_prefix(state)
    plan = list(state["stage_plan"])
    completed = list(state.get("completed_stages") or [])
    return None if len(completed) == len(plan) else str(plan[len(completed)])


def begin_stage(
    path: Path,
    state: dict[str, Any],
    *,
    stage: str,
    command: Sequence[str] | None = None,
) -> None:
    expected = next_stage(state)
    if expected != stage:
        raise ValueError(f"Cannot begin {stage}; next checkpoint stage is {expected}")
    row = state.setdefault("stages", {}).setdefault(stage, {})
    row.update(
        {
            "status": "RUNNING",
            "started_at_utc": utc_now(),
            "completed_at_utc": None,
            "failure": None,
        }
    )
    if command is not None:
        row["command"] = [str(value) for value in command]
    state["status"] = stage
    state["updated_at_utc"] = utc_now()
    atomic_json(path, state)


def complete_stage(
    path: Path,
    state: dict[str, Any],
    *,
    stage: str,
    outputs: Mapping[str, Any] | None = None,
    telemetry: Mapping[str, Any] | None = None,
) -> None:
    expected = next_stage(state)
    if expected != stage:
        raise ValueError(f"Cannot complete {stage}; next checkpoint stage is {expected}")
    row = state.setdefault("stages", {}).setdefault(stage, {})
    row["status"] = "PASSED"
    row["completed_at_utc"] = utc_now()
    if outputs is not None:
        row["outputs"] = dict(outputs)
    if telemetry is not None:
        row["telemetry"] = dict(telemetry)
    completed = state.setdefault("completed_stages", [])
    completed.append(stage)
    state["status"] = "COMPLETE" if next_stage(state) is None else "PENDING"
    state["updated_at_utc"] = utc_now()
    atomic_json(path, state)


def fail_stage(
    path: Path,
    state: dict[str, Any],
    *,
    stage: str,
    error: BaseException | str,
) -> None:
    expected = next_stage(state)
    if expected != stage:
        raise ValueError(f"Cannot fail {stage}; next checkpoint stage is {expected}")
    row = state.setdefault("stages", {}).setdefault(stage, {})
    row["status"] = "FAILED"
    row["failed_at_utc"] = utc_now()
    row["failure"] = {
        "type": type(error).__name__ if isinstance(error, BaseException) else "Error",
        "message": str(error),
    }
    state["status"] = "FAILED"
    state["updated_at_utc"] = utc_now()
    atomic_json(path, state)
