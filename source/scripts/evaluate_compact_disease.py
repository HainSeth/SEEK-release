#!/usr/bin/env python3
"""Evaluate SEEK disease risk from rollout-level sufficient statistics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.future_evaluation import write_future_forecast_evaluation
from seek.evaluation.optimized_disease import evaluate_compact_disease_forecast


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--rollouts", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--minimum-event-cases", type=int, default=5)
    p.add_argument("--reliability-bins", type=int, default=10)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    p.add_argument("--confidence-level", type=float, default=0.95)
    p.add_argument("--max-rollouts-per-case", type=int)
    p.add_argument("--vocabulary-sha256")
    return p


def main() -> None:
    args = _parser().parse_args()
    result = evaluate_compact_disease_forecast(
        cohort_root=args.cohort,
        rollout_root=args.rollouts,
        minimum_event_cases=int(args.minimum_event_cases),
        reliability_bins=int(args.reliability_bins),
        bootstrap_samples=int(args.bootstrap_samples),
        bootstrap_seed=int(args.bootstrap_seed),
        confidence_level=float(args.confidence_level),
        max_rollouts_per_case=args.max_rollouts_per_case,
    )
    files = write_future_forecast_evaluation(
        result,
        args.output_root,
        vocabulary_sha256=args.vocabulary_sha256,
    )
    print("=== COMPACT DISEASE EVALUATION COMPLETE ===")
    print(f"Cases:       {(result.get('cohort') or {}).get('evaluated_case_count')}")
    print(f"Rollouts:    {(result.get('rollout_diagnostics') or {}).get('rollout_count')}")
    print(f"Output:      {args.output_root.resolve()}")
    print(f"Summary:     {files['summary_json']}")


if __name__ == "__main__":
    main()
