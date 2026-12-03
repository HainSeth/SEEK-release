"""Helpers for canonical task-specific risk-model benchmark command names."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

from seek.evaluation.task_specific_risk_contract import EXPERIMENT_ROOT_NAME


def run_compat_stage(*, project_root: Path, implementation_script: str) -> None:
    """Run an existing stage implementation with the canonical artifact root.

    The scientific stage implementations predate the experiment-class rename.
    This helper gives users stable, correctly named entry points without copying
    large CLI implementations. An explicit --experiment-root still wins.
    """
    project_root = Path(project_root).resolve()
    explicit_root = any(
        arg == "--experiment-root" or arg.startswith("--experiment-root=")
        for arg in sys.argv[1:]
    )
    if not explicit_root:
        sys.argv.extend(
            [
                "--experiment-root",
                str(project_root / "reports/experiments" / EXPERIMENT_ROOT_NAME),
            ]
        )
    runpy.run_path(
        str(project_root / "scripts" / implementation_script),
        run_name="__main__",
    )
