#!/usr/bin/env python3
"""Fit endpoint-specific risk models with durable wall-time and energy telemetry.

Each logical job is one (panel, endpoint, model). The model is trained only on
SEEK-train histories, tuned on the persisted patient-disjoint validation split,
and scored on the exact frozen held-out cases used by SEEK.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    SRC = Path(__file__).resolve().parents[1] / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.evaluation.supervised_risk_baseline_v2 import DEFAULT_SEED, PANEL_ORDER
from seek.evaluation.supervised_risk_splits import endpoint_slug, iter_endpoint_manifests
from seek.evaluation.supervised_risk_streamed_fit import (
    completed_model_job,
    fit_endpoint_job,
    model_job_root,
)
from seek.evaluation.task_specific_risk_contract import EXPERIMENT_ROOT_NAME
from seek.experiments.file_work_queue import try_claim_work

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = PROJECT_ROOT / "reports/experiments" / EXPERIMENT_ROOT_NAME
REMEASURE_PROBABILITY_TOLERANCE = 1e-6


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, choices=PANEL_ORDER)
    p.add_argument("--model", required=True, choices=("logistic", "xgboost"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--next-ready", action="store_true")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--poll-seconds", type=float, default=10.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--remeasure-completed",
        action="store_true",
        help=(
            "Re-run otherwise-complete jobs that lack runtime_telemetry, verify the "
            "rerun against the accepted held-out predictions, restore the accepted "
            "artifacts unchanged, and attach only the measured compute telemetry."
        ),
    )
    return p


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".restore-tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def _has_telemetry(manifest: dict[str, Any] | None) -> bool:
    return bool(manifest and isinstance(manifest.get("runtime_telemetry"), dict))


def _attach_telemetry(
    job_root: Path,
    record: dict[str, Any],
    *,
    remeasure_validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import polars as pl

    manifest_path = job_root / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    energy = record.get("energy") or {}
    gpu = energy.get("gpu") or {}
    cpu = energy.get("cpu") or {}
    payload["runtime_telemetry"] = record
    payload["elapsed_seconds"] = float(
        record.get("wall_seconds") or payload.get("elapsed_seconds") or 0.0
    )
    payload["gpu_energy_kwh"] = gpu.get("energy_kwh")
    payload["cpu_energy_kwh"] = cpu.get("energy_kwh")
    payload["measured_energy_kwh"] = energy.get("measured_energy_kwh")
    payload["compute_scope"] = (
        "feature-matrix assembly + model fit/validation + frozen held-out scoring"
    )
    if remeasure_validation is not None:
        payload["telemetry_remeasurement_validation"] = remeasure_validation
    _atomic_json(manifest_path, payload)

    metrics_path = job_root / str(payload["metrics_file"])
    frame = pl.read_parquet(metrics_path)
    frame = frame.with_columns(
        pl.lit(float(payload["elapsed_seconds"])).alias("wall_seconds"),
        pl.lit(payload.get("gpu_energy_kwh"), dtype=pl.Float64).alias("gpu_energy_kwh"),
        pl.lit(payload.get("cpu_energy_kwh"), dtype=pl.Float64).alias("cpu_energy_kwh"),
        pl.lit(payload.get("measured_energy_kwh"), dtype=pl.Float64).alias(
            "measured_energy_kwh"
        ),
        pl.lit(str(payload.get("execution_device") or "unknown")).alias(
            "execution_device"
        ),
    )
    tmp = metrics_path.with_suffix(metrics_path.suffix + ".tmp")
    frame.write_parquet(tmp, compression="zstd", statistics=True)
    tmp.replace(metrics_path)
    return payload


def _validate_remeasurement(
    accepted_predictions: Any,
    repeated_predictions: Any,
) -> dict[str, Any]:
    import numpy as np

    keys = ["evaluation_case_id", "label"]
    left = accepted_predictions.sort("evaluation_case_id")
    right = repeated_predictions.sort("evaluation_case_id")
    if left.height != right.height:
        raise RuntimeError(
            f"Telemetry remeasurement changed held-out row count: {left.height} != {right.height}"
        )
    if left.select(keys).to_dicts() != right.select(keys).to_dicts():
        raise RuntimeError("Telemetry remeasurement changed held-out case IDs or labels")
    a = left.get_column("probability").to_numpy().astype(float, copy=False)
    b = right.get_column("probability").to_numpy().astype(float, copy=False)
    maximum = 0.0 if a.size == 0 else float(np.max(np.abs(a - b)))
    if maximum > REMEASURE_PROBABILITY_TOLERANCE:
        raise RuntimeError(
            "Telemetry remeasurement did not reproduce accepted probabilities within "
            f"tolerance: max_abs_delta={maximum:.3e} > {REMEASURE_PROBABILITY_TOLERANCE:.1e}"
        )
    return {
        "accepted_artifacts_preserved": True,
        "held_out_rows": int(left.height),
        "maximum_absolute_probability_delta": maximum,
        "probability_tolerance": REMEASURE_PROBABILITY_TOLERANCE,
    }


def _remeasure_preserving_accepted_job(
    *,
    here: Path,
    measurement: PhaseMeasurement,
    fit_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rerun for telemetry, validate, then restore accepted scientific outputs."""
    import polars as pl

    accepted = completed_model_job(here)
    if accepted is None:
        raise RuntimeError(f"Cannot remeasure incomplete accepted job: {here}")
    manifest_path = here / "manifest.json"
    predictions_path = here / str(accepted["predictions_file"])
    metrics_path = here / str(accepted["metrics_file"])
    original_bytes = {
        manifest_path: manifest_path.read_bytes(),
        predictions_path: predictions_path.read_bytes(),
        metrics_path: metrics_path.read_bytes(),
    }
    accepted_predictions = pl.read_parquet(predictions_path)
    validation: dict[str, Any] | None = None
    try:
        with measure_phase(measurement):
            fit_endpoint_job(**fit_kwargs, resume=False)
        repeated_predictions = pl.read_parquet(predictions_path)
        validation = _validate_remeasurement(
            accepted_predictions,
            repeated_predictions,
        )
    finally:
        for path, payload in original_bytes.items():
            _atomic_bytes(path, payload)
    if validation is None:
        raise RuntimeError("Telemetry remeasurement did not complete validation")
    return dict(measurement.record or {}), validation


def _metric_summary(job_root: Path, result: dict[str, Any]) -> str:
    import polars as pl

    frame = pl.read_parquet(job_root / str(result["metrics_file"]))
    row = frame.row(0, named=True)

    def fmt(name: str) -> str:
        value = row.get(name)
        return "NA" if value is None else f"{float(value):.4f}"

    energy = result.get("measured_energy_kwh")
    energy_text = (
        "energy=NA" if energy is None else f"energy={float(energy):.6f} kWh"
    )
    return (
        f"AUROC={fmt('auroc')} AUPRC={fmt('auprc')} Brier={fmt('brier_score')} "
        f"ECE={fmt('expected_calibration_error')} val_AUPRC={fmt('validation_auprc')} "
        f"{energy_text}"
    )


def main() -> None:
    args = _parser().parse_args()
    if args.next_ready and args.watch:
        raise SystemExit("Choose at most one of --next-ready and --watch")
    if args.model == "logistic" and args.device != "cpu":
        raise SystemExit("Logistic regression uses --device cpu")

    experiment_root = args.experiment_root.resolve()
    panel_root = experiment_root / "cohorts" / args.panel
    feature_root = panel_root / "feature_store"
    split_root = panel_root / "endpoint_splits"
    result_root = experiment_root / "fit_jobs"
    feature_manifest_path = feature_root / "manifest.json"
    split_manifest_path = split_root / "manifest.json"
    if not feature_manifest_path.exists():
        raise SystemExit(f"Feature store is not finalized: {feature_manifest_path}")
    if not split_manifest_path.exists():
        raise SystemExit(f"Endpoint splits are not finalized: {split_manifest_path}")

    feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    vocabulary_size = int(feature_manifest["vocabulary_size"])
    endpoints = tuple(
        (str(row["outcome_name"]), int(row["horizon_days"]))
        for row in iter_endpoint_manifests(split_root)
    )
    if not endpoints:
        raise SystemExit(f"No completed endpoint splits found under {split_root}")

    print("=== TASK-SPECIFIC RISK MODEL FIT WORKER ===")
    print(f"panel:        {args.panel}")
    print(f"model:        {args.model}")
    print(f"device:       {args.device}")
    print(f"endpoints:    {len(endpoints)}")
    print(f"vocabulary:   {vocabulary_size:,}")
    print(f"results:      {result_root}")
    print(f"remeasure:    {bool(args.remeasure_completed)}")
    print()

    def job_root(outcome_name: str, horizon_days: int) -> Path:
        return model_job_root(
            result_root=result_root,
            panel=args.panel,
            outcome_name=outcome_name,
            horizon_days=int(horizon_days),
            model_name=args.model,
        )

    def pending() -> tuple[tuple[str, int], ...]:
        rows: list[tuple[str, int]] = []
        for outcome_name, horizon_days in endpoints:
            manifest = completed_model_job(job_root(outcome_name, horizon_days))
            if manifest is None or args.no_resume:
                rows.append((outcome_name, horizon_days))
            elif args.remeasure_completed and not _has_telemetry(manifest):
                rows.append((outcome_name, horizon_days))
        return tuple(rows)

    def claim_and_fit_one() -> bool:
        for outcome_name, horizon_days in pending():
            endpoint = endpoint_slug(outcome_name, int(horizon_days))
            work_id = f"{args.panel}__{endpoint}__{args.model}"
            with try_claim_work(
                claim_root=result_root / ".claims",
                work_id=work_id,
                metadata={
                    "stage": "task_specific_risk_model_fit",
                    "panel": args.panel,
                    "outcome_name": outcome_name,
                    "horizon_days": int(horizon_days),
                    "model_name": args.model,
                    "device": args.device,
                },
            ) as claim:
                if claim is None:
                    continue
                if (outcome_name, int(horizon_days)) not in pending():
                    continue

                here = job_root(outcome_name, horizon_days)
                measurement = PhaseMeasurement(
                    name=work_id,
                    scope="task_specific_risk_model_job",
                    category="risk_stratification",
                    backend=args.model,
                    telemetry_root=here / "telemetry",
                    work={
                        "panel": args.panel,
                        "outcome_name": outcome_name,
                        "horizon_days": int(horizon_days),
                        "model_name": args.model,
                        "device": args.device,
                    },
                )
                fit_kwargs = {
                    "project_root": PROJECT_ROOT,
                    "panel": args.panel,
                    "outcome_name": outcome_name,
                    "horizon_days": int(horizon_days),
                    "model_name": args.model,
                    "device": args.device,
                    "feature_root": feature_root,
                    "split_root": split_root,
                    "result_root": result_root,
                    "vocabulary_size": vocabulary_size,
                    "base_seed": int(args.seed),
                    "jobs": int(args.jobs),
                }
                accepted = completed_model_job(here)
                if args.remeasure_completed and accepted is not None and not _has_telemetry(accepted):
                    record, validation = _remeasure_preserving_accepted_job(
                        here=here,
                        measurement=measurement,
                        fit_kwargs=fit_kwargs,
                    )
                    result = _attach_telemetry(
                        here,
                        record,
                        remeasure_validation=validation,
                    )
                else:
                    with measure_phase(measurement):
                        fit_endpoint_job(
                            **fit_kwargs,
                            resume=not bool(args.no_resume),
                        )
                    result = _attach_telemetry(
                        here,
                        dict(measurement.record or {}),
                    )
                print(
                    f"[risk-model-fit] {outcome_name}@{int(horizon_days)}d {args.model}: "
                    f"complete in {float(result['elapsed_seconds']) / 60.0:.1f} min, "
                    f"peak RSS={float(result.get('peak_rss_mb') or 0.0):,.0f} MiB; "
                    f"{_metric_summary(here, result)}",
                    flush=True,
                )
                return True
        return False

    if not args.next_ready and not args.watch:
        while claim_and_fit_one():
            pass
    elif args.next_ready:
        if not claim_and_fit_one():
            print("[risk-model-fit] no currently claimable unfinished endpoint")
    else:
        while True:
            if claim_and_fit_one():
                continue
            remaining = pending()
            if not remaining:
                print(
                    f"[risk-model-fit] COMPLETE: all {len(endpoints)} {args.model} "
                    f"jobs for {args.panel} satisfy the requested telemetry state"
                )
                return
            time.sleep(max(0.1, float(args.poll_seconds)))

    remaining = pending()
    if remaining:
        print(f"[risk-model-fit] {len(remaining)} job(s) remain or are held by other workers")
    else:
        print(
            f"[risk-model-fit] COMPLETE: all {len(endpoints)} {args.model} jobs for {args.panel}"
        )


if __name__ == "__main__":
    main()
