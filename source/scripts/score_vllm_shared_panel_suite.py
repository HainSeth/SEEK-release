#!/usr/bin/env python3
"""Score saved SEEK Evaluation v1.1 shared-panel vLLM trajectories.

This command performs no model inference.  It streams each generated trajectory
once into compact sufficient statistics, scores all compatible endpoint/horizon
views, and writes metrics/convergence artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.evaluation.shared_future_scoring import (
    compact_panel_rollouts,
    load_observed_outcomes,
    rollout_convergence,
    score_panel_probabilities,
    summarize_metrics,
    temporal_coherence,
    write_scoring_outputs,
)
from seek.inference.vllm_shared_panel_pipeline import PANEL_ORDER, verify_v1_1_cohort_set

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--workspace-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    p.add_argument("--confidence-level", type=float, default=0.95)
    p.add_argument("--reliability-bins", type=int, default=10)
    return p


def _read(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _cohort_root_from_lane_manifest(lane_manifest: dict) -> Path:
    """Resolve the frozen cohort directory from supported v1.1 lane manifests."""

    direct = lane_manifest.get("cohort_root")
    if direct:
        return Path(str(direct)).resolve()

    benchmark = lane_manifest.get("benchmark") or {}
    cohort_set = benchmark.get("cohort_set") if isinstance(benchmark, dict) else None
    if cohort_set:
        return Path(str(cohort_set)).resolve().parent

    tasks = lane_manifest.get("tasks") or []
    cohort_paths = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        cohort = task.get("cohort") or {}
        if isinstance(cohort, dict) and cohort.get("path"):
            cohort_paths.append(Path(str(cohort["path"])).resolve())
    if cohort_paths:
        parents = {path.parent for path in cohort_paths}
        if len(parents) == 1:
            return next(iter(parents))

    raise ValueError(
        "Unable to resolve frozen v1.1 cohort root from lane manifest; expected "
        "benchmark.cohort_set or task cohort paths"
    )


def main() -> None:
    args = _parser().parse_args()
    if int(args.bootstrap_samples) < 1 or int(args.reliability_bins) < 1:
        raise ValueError("bootstrap samples and reliability bins must be positive")
    if not 0.0 < float(args.confidence_level) < 1.0:
        raise ValueError("confidence level must be in (0, 1)")

    project_root = args.project_root.resolve()
    workspace_root = args.workspace_root.resolve()
    lane_manifest_path = workspace_root / "lane_manifest.json"
    lane_result_path = workspace_root / "lane_result.json"
    if not lane_manifest_path.exists() or not lane_result_path.exists():
        raise FileNotFoundError(
            f"Expected completed v1.1 generation workspace under {workspace_root}"
        )
    lane_manifest = _read(lane_manifest_path)
    lane_result = _read(lane_result_path)
    cohort_root = _cohort_root_from_lane_manifest(lane_manifest)
    lock, panel_manifests = verify_v1_1_cohort_set(cohort_root)

    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else workspace_root / "scoring"
    )
    tasks = {str(row["panel"]): row for row in lane_manifest["tasks"]}
    if set(tasks) != set(PANEL_ORDER):
        raise ValueError(f"Lane panels do not match v1.1 contract: {sorted(tasks)}")

    print("=== SEEK v1.1 SHARED-PANEL SCORING ===")
    print(f"Generation workspace:     {workspace_root}")
    print(f"Frozen cohorts:           {cohort_root}")
    print(f"Output:                   {output_root}")
    print("Model inference:          none")

    all_compact: list[dict] = []
    all_probabilities: list[dict] = []
    all_convergence: list[dict] = []

    measurement = PhaseMeasurement(
        name="v1_1_shared_panel_scoring",
        scope="suite_stage",
        category="scoring",
        backend="compact-shared-future-scorer-v1",
    )
    with measure_phase(measurement):
        for panel in PANEL_ORDER:
            task = tasks[panel]
            panel_manifest = panel_manifests[panel]
            compact = compact_panel_rollouts(
                panel_manifest=panel_manifest,
                task_manifest=task,
            )
            case_ids = {str(row["evaluation_case_id"]) for row in compact}
            observed = load_observed_outcomes(cohort_root / panel, case_ids=case_ids)
            probabilities = score_panel_probabilities(
                panel=panel,
                compact_rollouts=compact,
                observed_outcomes=observed,
            )
            convergence = rollout_convergence(
                compact_rollouts=compact,
                observed_outcomes=observed,
                panel=panel,
            )
            all_compact.extend(compact)
            all_probabilities.extend(probabilities)
            all_convergence.extend(convergence)
            print(
                f"  {panel:20s} rollouts={len(compact):,} "
                f"cases={len(case_ids):,} probability_rows={len(probabilities):,}",
                flush=True,
            )

        metrics, reliability = summarize_metrics(
            probability_rows=all_probabilities,
            bootstrap_samples=int(args.bootstrap_samples),
            bootstrap_seed=int(args.bootstrap_seed),
            confidence_level=float(args.confidence_level),
            reliability_bins=int(args.reliability_bins),
        )
        coherence = temporal_coherence(all_probabilities)
        measurement.work = {
            "rollouts": len(all_compact),
            "case_probability_rows": len(all_probabilities),
            "metric_rows": len(metrics),
        }

        telemetry = measurement.record or {}
        outputs = write_scoring_outputs(
            output_root=output_root,
            compact_rows=all_compact,
            probability_rows=all_probabilities,
            metrics_rows=metrics,
            reliability_rows=reliability,
            coherence_rows=coherence,
            convergence_rows=all_convergence,
            provenance={
                "lane_manifest": str(lane_manifest_path),
                "lane_result": str(lane_result_path),
                "cohort_set_identity": lock.get("benchmark_version"),
                "cohort_lock": str(cohort_root / "cohort_set_manifest.json"),
                "model": lane_manifest.get("model"),
                "telemetry": telemetry,
            },
        )

    record = measurement.record or {}
    print("\n=== SCORING COMPLETE ===")
    print(f"Compact rollouts:         {len(all_compact):,}")
    print(f"Case probabilities:       {len(all_probabilities):,}")
    print(f"Metric rows:              {len(metrics):,}")
    print(f"Convergence rows:         {len(all_convergence):,}")
    print(f"Wall seconds:             {float(record.get('wall_seconds') or 0.0):.3f}")
    energy = ((record.get("energy") or {}).get("gpu") or {}).get("energy_joules")
    print(f"Allocated GPU energy J:   {energy}")
    for key, path in outputs.items():
        print(f"  {key:22s} {path}")


if __name__ == "__main__":
    main()
