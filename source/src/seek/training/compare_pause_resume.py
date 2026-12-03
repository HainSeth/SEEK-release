#!/usr/bin/env python3
"""Compare uninterrupted and pause/resume SEEK training artifacts.

Run this from the SEEK repository root after producing two completed runs with
identical immutable training configuration, one uninterrupted and one resumed.
The script compares final model tensors exactly and checks key training summary
fields. Exact tensor equality is expected for the current deterministic CPU
smoke-test setup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def _load_summary(project_root: Path, run_name: str) -> dict[str, object]:
    path = project_root / "reports" / "training" / run_name / "training.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing training summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_weights(project_root: Path, run_name: str) -> dict[str, torch.Tensor]:
    path = (
        project_root
        / "models"
        / "foundation"
        / run_name
        / "final"
        / "model.safetensors"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing final model weights: {path}")
    return load_file(str(path), device="cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uninterrupted", required=True)
    parser.add_argument("--resumed", required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    root = args.project_root.resolve()
    uninterrupted_summary = _load_summary(root, args.uninterrupted)
    resumed_summary = _load_summary(root, args.resumed)

    summary_fields = (
        "status",
        "global_steps",
        "tokens_seen",
        "planned_total_steps",
        "model_name",
        "size",
    )
    mismatched_summary = {
        field: (uninterrupted_summary.get(field), resumed_summary.get(field))
        for field in summary_fields
        if uninterrupted_summary.get(field) != resumed_summary.get(field)
    }
    if mismatched_summary:
        raise RuntimeError(f"Training summaries differ: {mismatched_summary}")

    uninterrupted = _load_weights(root, args.uninterrupted)
    resumed = _load_weights(root, args.resumed)

    if uninterrupted.keys() != resumed.keys():
        missing_from_resumed = sorted(uninterrupted.keys() - resumed.keys())
        missing_from_uninterrupted = sorted(resumed.keys() - uninterrupted.keys())
        raise RuntimeError(
            "Model tensor keys differ: "
            f"missing_from_resumed={missing_from_resumed}, "
            f"missing_from_uninterrupted={missing_from_uninterrupted}"
        )

    unequal: list[tuple[str, float]] = []
    for name in uninterrupted:
        left = uninterrupted[name]
        right = resumed[name]
        if not torch.equal(left, right):
            maximum_difference = float((left - right).abs().max().item())
            unequal.append((name, maximum_difference))

    if unequal:
        preview = unequal[:10]
        raise RuntimeError(
            f"{len(unequal)} tensors differ between runs; first differences: {preview}"
        )

    print("Pause/resume equivalence check passed")
    print(f"  uninterrupted: {args.uninterrupted}")
    print(f"  resumed:       {args.resumed}")
    print(f"  tensors:       {len(uninterrupted):,}")
    print(f"  global steps:  {resumed_summary['global_steps']}")
    print(f"  tokens seen:   {int(resumed_summary['tokens_seen']):,}")


if __name__ == "__main__":
    main()
