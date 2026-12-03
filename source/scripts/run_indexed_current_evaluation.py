#!/usr/bin/env python3
"""Run current-encounter CLI stages with persisted bounded-parse acceleration.

All arguments and subcommands are delegated to the canonical
``foundation_model_evaluation`` CLI.  Only the per-case encounter evaluator is
replaced with a guarded fast path; legacy artifacts automatically fall back to
canonical reparsing.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import seek.evaluation.encounter_completion as encounter_completion
from seek.evaluation.indexed_encounter_evaluation import (
    evaluate_encounter_rollouts_indexed,
)

# Patch before importing dependent CLI modules so their imported evaluator
# references resolve to the guarded optimized implementation.
encounter_completion.evaluate_encounter_rollouts = evaluate_encounter_rollouts_indexed

import seek.evaluation.rollout_convergence as rollout_convergence

rollout_convergence.evaluate_encounter_rollouts = evaluate_encounter_rollouts_indexed

from seek.evaluation import foundation_model_evaluation


if __name__ == "__main__":
    foundation_model_evaluation.main()
