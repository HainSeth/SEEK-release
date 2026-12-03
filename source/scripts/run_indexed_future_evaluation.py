#!/usr/bin/env python3
"""Run canonical future evaluation with indexed clinical-event occurrence lookup."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import seek.evaluation.future_evaluation as future_evaluation
from seek.evaluation.indexed_event_probability import indexed_event_probability_analysis
from seek.evaluation.progress import ProgressReporter
from seek.inference.artifacts import load_run_metadata, resolve_run_root
from seek.inference.vocabulary import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--rollouts", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--minimum-event-cases", type=int, default=5)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    p.add_argument("--confidence-level", type=float, default=0.95)
    p.add_argument("--reliability-bins", type=int, default=10)
    return p


def _resolve(project_root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (project_root / value).resolve()


def main() -> None:
    args = _parser().parse_args()
    if int(args.minimum_event_cases) < 1:
        raise ValueError("--minimum-event-cases must be positive")
    if int(args.bootstrap_samples) < 1:
        raise ValueError("--bootstrap-samples must be positive")
    if int(args.reliability_bins) < 1:
        raise ValueError("--reliability-bins must be positive")

    project_root = args.project_root.resolve()

    # Change only the event-occurrence lookup primitive. The canonical evaluator,
    # statistical calculations, result assembly, and writers remain authoritative.
    future_evaluation._event_probability_analysis = indexed_event_probability_analysis

    started = time.perf_counter()
    result = future_evaluation.evaluate_future_forecast(
        cohort_root=_resolve(project_root, args.cohort),
        rollout_root=_resolve(project_root, args.rollouts),
        minimum_event_cases=int(args.minimum_event_cases),
        reliability_bins=int(args.reliability_bins),
        bootstrap_samples=int(args.bootstrap_samples),
        bootstrap_seed=int(args.bootstrap_seed),
        confidence_level=float(args.confidence_level),
        progress=ProgressReporter("indexed-future-evaluation", heartbeat_seconds=10.0),
    )

    vocabulary_sha = None
    try:
        model_root = _resolve(project_root, args.model_root)
        run_root = resolve_run_root(model_root, str(result.get("run_name")))
        vocabulary_sha = sha256_file(load_run_metadata(run_root).vocabulary_path)
    except Exception:
        pass

    files = future_evaluation.write_future_forecast_evaluation(
        result,
        _resolve(project_root, args.output_root),
        vocabulary_sha256=vocabulary_sha,
    )
    elapsed = time.perf_counter() - started
    print("=== INDEXED FUTURE EVALUATION COMPLETE ===")
    print(f"Task:       {result['task']}")
    print(f"Cases:      {(result.get('cohort') or {}).get('evaluated_case_count')}")
    print(f"Wall:       {elapsed:.3f}s")
    print(f"Output:     {_resolve(project_root, args.output_root)}")
    print(f"Summary:    {files['summary_json']}")


if __name__ == "__main__":
    main()
