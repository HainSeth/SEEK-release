#!/usr/bin/env python3
"""Compact PASS/FAIL audit for a completed SEEK Evaluation v1.1 shared-panel run.

This script performs no model inference. It validates generation/scoring invariants
and prints a small travel-friendly summary suitable for qualification before a
full benchmark run.

Cumulative end-to-end probabilities use the same rollout denominator at every
nested horizon and therefore must be nondecreasing. Conditional-usable
probabilities intentionally use a horizon-specific ascertainment denominator;
those probabilities can legitimately decrease as the usable rollout set changes.
Conditional drops are therefore reported as a censoring/denominator diagnostic,
not treated as a qualification failure.

The locked v1.1 design explicitly permits the generation safety cap as a terminal
boundary. ``max_new_tokens`` is therefore a coverage diagnostic, not by itself a
qualification failure. It remains visible in stop counts so appreciable cap-hit
rates can be investigated rather than silently hidden.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

SAFETY_CAP_STOP_REASONS = {"max_new_tokens"}
ALLOWED_STOP_REASONS = {
    "horizon_reached",
    "death_before_horizon",
    "timeline_end_before_horizon",
    "patient_boundary_before_horizon",
    *SAFETY_CAP_STOP_REASONS,
}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace-root", type=Path, required=True)
    p.add_argument("--coherence-tolerance", type=float, default=1e-12)
    return p


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _file_mib(root: Path) -> float:
    total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    return total / 1024.0 / 1024.0


def _coherence_summary(frame: pl.DataFrame) -> tuple[int, float]:
    if frame.height == 0:
        return 0, 0.0
    return (
        int(frame["violating_cases"].sum()),
        float(frame["max_probability_drop"].max() or 0.0),
    )


def main() -> None:
    args = _parser().parse_args()
    workspace = args.workspace_root.resolve()
    lane_manifest_path = workspace / "lane_manifest.json"
    lane_result_path = workspace / "lane_result.json"
    scoring_root = workspace / "scoring"

    required = [
        lane_manifest_path,
        lane_result_path,
        scoring_root / "compact_rollouts.parquet",
        scoring_root / "case_probabilities.parquet",
        scoring_root / "metrics.parquet",
        scoring_root / "temporal_coherence.parquet",
        scoring_root / "rollout_convergence.parquet",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing qualification artifacts:\n  " + "\n  ".join(missing))

    lane = _read_json(lane_manifest_path)
    lane_result = _read_json(lane_result_path)
    compact = pl.read_parquet(scoring_root / "compact_rollouts.parquet")
    probabilities = pl.read_parquet(scoring_root / "case_probabilities.parquet")
    metrics = pl.read_parquet(scoring_root / "metrics.parquet")
    coherence = pl.read_parquet(scoring_root / "temporal_coherence.parquet")
    convergence = pl.read_parquet(scoring_root / "rollout_convergence.parquet")

    failures: list[str] = []
    task_manifest = {str(row["panel"]): row for row in lane.get("tasks", [])}
    expected_by_panel = {
        panel: int(task["workload"]["request_count"])
        for panel, task in task_manifest.items()
    }
    observed_by_panel = {
        str(row["panel"]): int(row["len"])
        for row in compact.group_by("panel").len().to_dicts()
    }
    for panel, expected in expected_by_panel.items():
        observed = observed_by_panel.get(panel, 0)
        if observed != expected:
            failures.append(f"{panel}: compact rollouts {observed:,} != expected {expected:,}")

    unexpected_stops = (
        compact.filter(~pl.col("stop_reason").is_in(sorted(ALLOWED_STOP_REASONS)))
        .group_by(["panel", "stop_reason"])
        .len()
        .sort(["panel", "stop_reason"])
    )
    if unexpected_stops.height:
        failures.append("unexpected generation stop reason(s) present")

    safety_cap_stops = (
        compact.filter(pl.col("stop_reason").is_in(sorted(SAFETY_CAP_STOP_REASONS)))
        .group_by(["panel", "stop_reason"])
        .len()
        .sort(["panel", "stop_reason"])
    )

    if probabilities.height == 0:
        failures.append("no case-probability rows")
    else:
        bad_probability_count = probabilities.filter(
            pl.col("probability").is_not_null()
            & ((pl.col("probability") < 0.0) | (pl.col("probability") > 1.0))
        ).height
        if bad_probability_count:
            failures.append(f"{bad_probability_count} probabilities outside [0,1]")

    if coherence.height == 0:
        failures.append("no temporal-coherence rows")
        end_to_end_coherence = coherence
        conditional_coherence = coherence
    else:
        end_to_end_coherence = coherence.filter(pl.col("probability_mode") == "end_to_end")
        conditional_coherence = coherence.filter(
            pl.col("probability_mode") == "conditional_usable"
        )
        if end_to_end_coherence.height == 0:
            failures.append("no end-to-end temporal-coherence rows")
        end_to_end_violations, end_to_end_max_drop = _coherence_summary(end_to_end_coherence)
        if end_to_end_violations:
            failures.append(
                f"end-to-end temporal coherence violated in {end_to_end_violations} case-group(s)"
            )
        if end_to_end_max_drop > float(args.coherence_tolerance):
            failures.append(
                f"maximum end-to-end nested-horizon probability drop "
                f"{end_to_end_max_drop:.6g} exceeds tolerance "
                f"{float(args.coherence_tolerance):.6g}"
            )

    generation_result_by_panel = {
        str(row.get("task_label") or row.get("panel") or row.get("task")): row
        for row in lane_result.get("tasks", [])
    }

    coverage = (
        compact.with_columns(
            (
                (pl.col("stop_reason") == "horizon_reached")
                | pl.col("stop_reason").str.starts_with("death_before_")
            ).alias("usable_max_horizon")
        )
        .group_by("panel")
        .agg(
            pl.len().alias("rollouts"),
            pl.col("evaluation_case_id").n_unique().alias("cases"),
            pl.col("usable_max_horizon").sum().alias("usable"),
            pl.col("usable_max_horizon").mean().alias("usable_fraction"),
        )
        .sort("panel")
    )

    stops = (
        compact.group_by(["panel", "stop_reason"])
        .len()
        .sort(["panel", "stop_reason"])
    )

    print("=== SEEK v1.1 SHARED-PANEL QUALIFICATION AUDIT ===")
    print(f"Workspace: {workspace}")
    print(f"Compact rollouts: {compact.height:,}")
    print(f"Case probabilities: {probabilities.height:,}")
    print(f"Metric rows: {metrics.height:,}")
    print(f"Convergence rows: {convergence.height:,}")
    print(f"Scoring artifact size: {_file_mib(scoring_root):.2f} MiB")

    print("\nCOVERAGE")
    for row in coverage.to_dicts():
        panel = str(row["panel"])
        generation = generation_result_by_panel.get(panel, {})
        generation_seconds = generation.get("generation_seconds")
        seconds_text = "NA" if generation_seconds is None else f"{float(generation_seconds):.2f}s"
        print(
            f"  {panel:20s} cases={int(row['cases']):4,d} "
            f"rollouts={int(row['rollouts']):6,d} "
            f"usable={int(row['usable']):6,d} "
            f"coverage={100.0 * float(row['usable_fraction']):6.2f}% "
            f"generation={seconds_text}"
        )

    print("\nSTOP REASONS")
    for row in stops.to_dicts():
        print(
            f"  {str(row['panel']):20s} {str(row['stop_reason']):32s} {int(row['len']):6,d}"
        )

    if safety_cap_stops.height:
        print("\nSAFETY-CAP STOPS — COVERAGE DIAGNOSTIC")
        for row in safety_cap_stops.to_dicts():
            panel = str(row["panel"])
            count = int(row["len"])
            denominator = int(observed_by_panel.get(panel, 0))
            fraction = 0.0 if denominator <= 0 else count / denominator
            print(
                f"  {panel:20s} {str(row['stop_reason']):32s} "
                f"{count:6,d} ({100.0 * fraction:.4f}%)"
            )
        print("  note: safety-cap termination is permitted by the locked v1.1 protocol;")
        print("        affected rollouts remain incomplete unless their represented time covers the horizon")

    if coherence.height:
        end_to_end_violations, end_to_end_max_drop = _coherence_summary(end_to_end_coherence)
        conditional_violations, conditional_max_drop = _coherence_summary(conditional_coherence)
        print("\nTEMPORAL COHERENCE — HARD INVARIANT (END-TO-END)")
        print(f"  rows: {end_to_end_coherence.height}")
        print(f"  violating cases: {end_to_end_violations}")
        print(f"  max probability drop: {end_to_end_max_drop:.6g}")
        print("\nCONDITIONAL-USABLE DENOMINATOR DIAGNOSTIC")
        print(f"  rows: {conditional_coherence.height}")
        print(f"  case-groups with probability drops: {conditional_violations}")
        print(f"  max probability drop: {conditional_max_drop:.6g}")
        print("  note: drops are permitted because usable rollouts change with horizon")

    if unexpected_stops.height:
        print("\nUNEXPECTED STOPS")
        for row in unexpected_stops.to_dicts():
            print(
                f"  {str(row['panel']):20s} {str(row['stop_reason']):32s} {int(row['len']):6,d}"
            )

    if failures:
        print("\nQUALIFICATION: FAIL")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("\nQUALIFICATION: PASS")


if __name__ == "__main__":
    main()
