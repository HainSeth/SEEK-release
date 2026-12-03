#!/usr/bin/env python3
"""Publish one training checkpoint as an immutable scaling-evaluation milestone.

Scientific scaling milestones are evaluation artifacts, not resume checkpoints.
Only model weights plus the trainer-state identity/exposure metadata are copied.
Optimizer, sampler, RNG, and scheduler state remain solely in rolling operational
checkpoints under ``checkpoints/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _model_weight_files(checkpoint: Path) -> list[Path]:
    """Return model-weight files required by SEEK inference loading."""

    names = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    )
    paths = [checkpoint / name for name in names if (checkpoint / name).is_file()]
    paths.extend(sorted(path for path in checkpoint.glob("model-*.safetensors") if path.is_file()))
    paths.extend(sorted(path for path in checkpoint.glob("pytorch_model-*.bin") if path.is_file()))
    # Preserve order while removing duplicates.
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        if path.name not in seen:
            unique.append(path)
            seen.add(path.name)
    if not unique:
        raise FileNotFoundError(f"Checkpoint has no supported model weights: {checkpoint}")
    return unique


def _copy_evaluation_artifact(checkpoint: Path, destination: Path) -> list[str]:
    """Copy only files required to evaluate and identify a scientific milestone."""

    copied: list[str] = []
    for source in _model_weight_files(checkpoint):
        shutil.copy2(source, destination / source.name)
        copied.append(source.name)
    state = checkpoint / "trainer_state.json"
    if not state.is_file():
        raise FileNotFoundError(f"Checkpoint lacks trainer_state.json: {checkpoint}")
    shutil.copy2(state, destination / state.name)
    copied.append(state.name)
    return copied


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--planned-total-tokens", type=int, required=True)
    p.add_argument("--planned-total-steps", type=int, required=True)
    p.add_argument("--target-index", type=int, required=True)
    p.add_argument("--target-count", type=int, default=8)
    p.add_argument("--target-tokens", type=int, required=True)
    p.add_argument("--target-step", type=int, required=True)
    p.add_argument("--evaluation-tier", choices=("fast", "full"), required=True)
    return p


def main() -> None:
    args = _parser().parse_args()
    run_root = args.run_root.resolve()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    state_path = checkpoint / "trainer_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Checkpoint lacks trainer_state.json: {checkpoint}")
    state = _read_json(state_path)

    observed_step = int(state.get("global_step", -1))
    if observed_step != int(args.target_step):
        raise ValueError(
            f"Checkpoint step {observed_step} does not match target {args.target_step}"
        )
    if int(state.get("planned_total_steps", -1)) != int(args.planned_total_steps):
        raise ValueError("Checkpoint planned_total_steps differs from scaling plan")

    tokens_seen = int(state.get("tokens_seen", 0))
    if tokens_seen < int(args.target_tokens):
        raise ValueError(
            f"Checkpoint exposure {tokens_seen} has not reached target {args.target_tokens}"
        )

    target_count = int(args.target_count)
    target_index = int(args.target_index)
    if target_count <= 0 or not 1 <= target_index <= target_count:
        raise ValueError("target index/count are invalid")

    milestone = run_root / "milestones" / checkpoint.name
    marker = milestone / "scaling_checkpoint.json"
    if marker.exists():
        existing = _read_json(marker)
        checks = {
            "target_index": int(existing.get("target_index", -1)) == target_index,
            "target_count": int(existing.get("target_count", -1)) == target_count,
            "target_tokens": int(existing.get("target_tokens", -1)) == int(args.target_tokens),
            "target_step": int(existing.get("target_step", -1)) == int(args.target_step),
            "evaluation_tier": str(existing.get("evaluation_tier")) == args.evaluation_tier,
            "planned_total_tokens": int(existing.get("planned_total_tokens", -1)) == int(args.planned_total_tokens),
            "run_identity": str(existing.get("run_identity")) == str(state.get("run_identity")),
        }
        if not all(checks.values()):
            bad = [name for name, passed in checks.items() if not passed]
            raise ValueError("Existing milestone identity mismatch: " + ", ".join(bad))
        print(f"Scaling milestone already published: {milestone}")
        return

    if milestone.exists():
        raise FileExistsError(f"Milestone exists without READY metadata: {milestone}")

    milestone.parent.mkdir(parents=True, exist_ok=True)
    tmp = milestone.with_name(f".{milestone.name}.publishing")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    copied_files = _copy_evaluation_artifact(checkpoint, tmp)

    payload = {
        "format_version": "seek-scaling-checkpoint-v1",
        "status": "READY",
        "published_at_utc": _utc_now(),
        "run_name": run_root.name,
        "run_identity": state.get("run_identity"),
        "artifact": milestone.name,
        "optimizer_step": observed_step,
        "tokens_seen": tokens_seen,
        "planned_total_tokens": int(args.planned_total_tokens),
        "planned_total_steps": int(args.planned_total_steps),
        "target_index": target_index,
        "target_count": target_count,
        "target_fraction": target_index / target_count,
        "target_tokens": int(args.target_tokens),
        "target_step": int(args.target_step),
        "exposure_fraction_actual": tokens_seen / int(args.planned_total_tokens),
        "evaluation_tier": args.evaluation_tier,
        "storage_class": "evaluation_only",
        "artifact_files": copied_files,
    }
    _write_json(tmp / "scaling_checkpoint.json", payload)
    os.replace(tmp, milestone)

    plan_path = run_root / "scaling_plan.json"
    if plan_path.exists():
        plan = _read_json(plan_path)
    else:
        plan = {
            "format_version": "seek-scaling-plan-v1",
            "created_at_utc": _utc_now(),
            "run_name": run_root.name,
            "run_identity": state.get("run_identity"),
            "planned_total_tokens": int(args.planned_total_tokens),
            "planned_total_steps": int(args.planned_total_steps),
            "target_count": target_count,
            "targets": [],
        }
    if int(plan.get("planned_total_tokens", -1)) != int(args.planned_total_tokens):
        raise ValueError("Existing scaling plan planned_total_tokens mismatch")
    targets = list(plan.get("targets") or [])
    if not any(int(row.get("target_index", -1)) == target_index for row in targets):
        targets.append({
            "target_index": target_index,
            "target_fraction": target_index / target_count,
            "target_tokens": int(args.target_tokens),
            "target_step": int(args.target_step),
            "evaluation_tier": args.evaluation_tier,
            "artifact": milestone.name,
            "tokens_seen": tokens_seen,
            "status": "READY",
            "storage_class": "evaluation_only",
        })
        targets.sort(key=lambda row: int(row["target_index"]))
    plan["targets"] = targets
    plan["updated_at_utc"] = _utc_now()
    _write_json(plan_path, plan)
    print(f"Published scaling milestone: {milestone}")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
