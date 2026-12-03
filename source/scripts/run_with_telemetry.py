#!/usr/bin/env python3
"""Run one command while recording SEEK wall-time and hardware-energy telemetry."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.runtime_telemetry import (
    PARENT_STAGE_ENV,
    TELEMETRY_ROOT_ENV,
    PhaseMeasurement,
    measure_phase,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--telemetry-root", type=Path, required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--category")
    p.add_argument("--backend")
    p.add_argument("--command", required=True)
    return p


def main() -> None:
    args = _parser().parse_args()
    root = args.telemetry_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env[TELEMETRY_ROOT_ENV] = str(root)
    env[PARENT_STAGE_ENV] = str(args.stage)

    measurement = PhaseMeasurement(
        name=str(args.stage),
        scope="suite_stage",
        category=None if args.category is None else str(args.category),
        backend=None if args.backend is None else str(args.backend),
        telemetry_root=root,
    )
    with measure_phase(measurement):
        completed = subprocess.run(
            str(args.command),
            shell=True,
            env=env,
            check=False,
        )
        if completed.returncode != 0:
            raise subprocess.CalledProcessError(
                int(completed.returncode), str(args.command)
            )

    record = measurement.record or {}
    energy = record.get("energy") or {}
    gpu_j = ((energy.get("gpu") or {}).get("energy_joules"))
    cpu_j = ((energy.get("cpu") or {}).get("energy_joules"))
    print(
        "telemetry: "
        f"stage={args.stage} wall={float(record.get('wall_seconds') or 0.0):.3f}s "
        f"gpu_J={gpu_j if gpu_j is not None else 'N/A'} "
        f"cpu_J={cpu_j if cpu_j is not None else 'N/A'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
