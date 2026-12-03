#!/usr/bin/env python3
"""Collect all currently available SEEK scaling metrics into one result cube."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.scaling_results import collect_scaling_results, write_scaling_results

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument(
        "--run",
        action="append",
        help="Limit collection to this model run; repeatable",
    )
    p.add_argument("--output-root", type=Path)
    p.add_argument("--no-write", action="store_true")
    return p


def main() -> None:
    args = _parser().parse_args()
    project_root = args.project_root.resolve()
    result = collect_scaling_results(project_root=project_root, run_names=args.run)
    print("=== SEEK SCALING RESULTS ===")
    print(f"Runs:             {result['run_count']}")
    print(f"Milestones:       {result['milestone_count']}")
    print(f"Metric rows:      {result['result_rows']}")
    for key, count in result["rows_by_evaluation_type"].items():
        print(f"  {key:28s} {count:8,d}")
    if args.no_write:
        return
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else project_root / "reports/experiments/seek-scaling-v1"
    )
    files = write_scaling_results(result, output_root)
    print("\n=== WRITTEN ===")
    for key, path in files.items():
        if path.exists():
            print(f"{key:20s} {path}")


if __name__ == "__main__":
    main()
