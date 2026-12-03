#!/usr/bin/env python3
"""Run memory-bounded nested-prefix convergence on persisted future rollouts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.memory_bounded_future_convergence import (
    evaluate_future_rollout_convergence_memory_bounded,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rollout-count", type=int, action="append", dest="rollout_counts")
    parser.add_argument("--minimum-event-cases", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=1729)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--reliability-bins", type=int, default=10)
    parser.add_argument("--reference-evaluation-root", type=Path)
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = evaluate_future_rollout_convergence_memory_bounded(
        cohort_root=args.cohort,
        rollout_root=args.rollouts,
        output_root=args.output_root,
        rollout_counts=args.rollout_counts or (1, 2, 4, 8, 16, 32),
        minimum_event_cases=args.minimum_event_cases,
        reliability_bins=args.reliability_bins,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        confidence_level=args.confidence_level,
        reference_evaluation_root=args.reference_evaluation_root,
        heartbeat_seconds=args.heartbeat_seconds,
    )
    print("\n=== MEMORY-BOUNDED FUTURE ROLLOUT CONVERGENCE COMPLETE ===", flush=True)
    print(f"Task:              {result['task']}")
    print(f"Rollout counts:    {result['rollout_counts']}")
    print(f"Reference count:   {result['reference_rollouts_per_case']}")
    print(f"Summary rows:      {len(result['summary_rows']):,}")
    print(f"Paired deltas:     {len(result['paired_brier_deltas']):,}")
    print(f"Output:            {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
