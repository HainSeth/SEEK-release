#!/usr/bin/env python3
"""Build streamed training cohorts for the Task-Specific Risk Model Benchmark."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seek.experiments.task_specific_risk_cli import run_compat_stage

run_compat_stage(project_root=ROOT, implementation_script="build_curiosity_supervised_cohort_streaming.py")
