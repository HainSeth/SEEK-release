#!/usr/bin/env python3
"""Run compact nested-prefix convergence for SEEK disease risk."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.future_evaluation import write_future_rollout_convergence
from seek.evaluation.optimized_disease import evaluate_compact_disease_convergence


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--rollouts", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--rollout-count", type=int, action="append", dest="rollout_counts")
    p.add_argument("--minimum-event-cases", type=int, default=5)
    p.add_argument("--reliability-bins", type=int, default=10)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    p.add_argument("--confidence-level", type=float, default=0.95)
    return p


def main() -> None:
    args = _parser().parse_args()
    result = evaluate_compact_disease_convergence(
        cohort_root=args.cohort,
        rollout_root=args.rollouts,
        rollout_counts=args.rollout_counts or (1, 2, 4, 8, 16, 32),
        minimum_event_cases=int(args.minimum_event_cases),
        reliability_bins=int(args.reliability_bins),
        bootstrap_samples=int(args.bootstrap_samples),
        bootstrap_seed=int(args.bootstrap_seed),
        confidence_level=float(args.confidence_level),
    )
    write_future_rollout_convergence(result, args.output_root)
    print("=== COMPACT DISEASE CONVERGENCE COMPLETE ===")
    print(f"Rollout counts: {result['rollout_counts']}")
    print(f"Reference:      {result['reference_rollouts_per_case']}")
    print(f"Summary rows:   {len(result['summary_rows']):,}")
    print(f"Paired deltas:  {len(result['paired_brier_deltas']):,}")
    print(f"Output:         {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
