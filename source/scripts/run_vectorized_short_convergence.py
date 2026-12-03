#!/usr/bin/env python3
"""Run vectorized SEEK short-horizon rollout convergence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.vectorized_short_convergence import (
    evaluate_short_horizon_convergence_vectorized,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--rollouts", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--rollout-count", type=int, action="append", dest="rollout_counts")
    p.add_argument("--minimum-event-cases", type=int, default=5)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    p.add_argument("--confidence-level", type=float, default=0.95)
    p.add_argument("--reliability-bins", type=int, default=10)
    p.add_argument("--reference-evaluation-root", type=Path)
    return p


def main() -> None:
    args = _parser().parse_args()
    result = evaluate_short_horizon_convergence_vectorized(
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
    )
    print("\n=== VECTORIZED SHORT-HORIZON CONVERGENCE COMPLETE ===", flush=True)
    print(f"Rollout counts: {result['rollout_counts']}")
    print(f"Reference:      {result['reference_rollouts_per_case']}")
    print(f"Summary rows:   {len(result['summary_rows']):,}")
    print(f"Paired deltas:  {len(result['paired_brier_deltas']):,}")
    print(f"Output:         {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
