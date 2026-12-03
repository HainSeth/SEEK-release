"""Aggregate elastic task-specific risk-model fit jobs into manuscript artifacts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from seek.evaluation.supervised_risk_baseline_v2 import PANEL_ORDER
from seek.evaluation.supervised_risk_splits import iter_endpoint_manifests
from seek.evaluation.supervised_risk_streamed_fit import completed_model_job, model_job_root
from seek.evaluation.task_specific_risk_contract import (
    COMPARISON_SCOPE,
    FORMAT_VERSION,
    HISTORY_POLICY,
    MAX_FIT_CASES,
    MAX_POOL_CASES,
    MAX_VALIDATION_CASES,
    MODEL_SELECTION_DESCRIPTION,
    PRIMARY_COMPARATOR,
    PROTOCOL,
    VALIDATION_FRACTION,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def expected_jobs(
    *,
    experiment_root: Path,
    panels: Sequence[str] = PANEL_ORDER,
    models: Sequence[str] = ("logistic", "xgboost"),
) -> tuple[dict[str, Any], ...]:
    root = Path(experiment_root).resolve()
    jobs: list[dict[str, Any]] = []
    for panel in panels:
        split_root = root / "cohorts" / str(panel) / "endpoint_splits"
        endpoints = tuple(iter_endpoint_manifests(split_root))
        if not endpoints:
            jobs.append(
                {
                    "panel": str(panel),
                    "missing_stage": "endpoint_splits",
                    "path": str(split_root),
                }
            )
            continue
        for endpoint in endpoints:
            for model in models:
                jobs.append(
                    {
                        "panel": str(panel),
                        "outcome_name": str(endpoint["outcome_name"]),
                        "horizon_days": int(endpoint["horizon_days"]),
                        "model_name": str(model),
                        "path": str(
                            model_job_root(
                                result_root=root / "fit_jobs",
                                panel=str(panel),
                                outcome_name=str(endpoint["outcome_name"]),
                                horizon_days=int(endpoint["horizon_days"]),
                                model_name=str(model),
                            )
                        ),
                    }
                )
    return tuple(jobs)


def missing_jobs(
    *,
    experiment_root: Path,
    panels: Sequence[str] = PANEL_ORDER,
    models: Sequence[str] = ("logistic", "xgboost"),
) -> tuple[dict[str, Any], ...]:
    missing: list[dict[str, Any]] = []
    for job in expected_jobs(
        experiment_root=experiment_root, panels=panels, models=models
    ):
        if job.get("missing_stage"):
            missing.append(job)
            continue
        if completed_model_job(Path(str(job["path"]))) is None:
            missing.append(job)
    return tuple(missing)


def _panel_summary(root: Path, panel: str) -> dict[str, Any]:
    panel_root = root / "cohorts" / str(panel)
    cohort_manifest = _read_json(panel_root / "train_pool_streamed/manifest.json")
    feature_manifest = _read_json(panel_root / "feature_store/manifest.json")
    split_manifest = _read_json(panel_root / "endpoint_splits/manifest.json")
    return {
        "train_pool_cases": int(cohort_manifest["case_count"]),
        "train_pool_subjects": int(cohort_manifest["eligible_subject_count"]),
        "eligible_history_count": int(cohort_manifest["eligible_history_count"]),
        "held_out_cases": None,
        "train_sequence_source": {
            "kind": "streamed_tokenized_parquet",
            "storage_format": cohort_manifest.get("storage_format"),
        },
        "history_policy": HISTORY_POLICY,
        "patient_grouped_fit_validation": True,
        "feature_shards": int(feature_manifest["feature_shard_count"]),
        "feature_nnz": int(feature_manifest["nnz"]),
        "endpoints": int(split_manifest["endpoint_count"]),
    }


def _compute_summary(job_manifests: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize directly measured task-specific model compute without estimation."""
    rows: list[dict[str, Any]] = []
    for manifest in job_manifests:
        telemetry = manifest.get("runtime_telemetry") or {}
        energy = telemetry.get("energy") or {}
        gpu = energy.get("gpu") or {}
        cpu = energy.get("cpu") or {}
        rows.append(
            {
                "panel": manifest.get("panel"),
                "outcome_name": manifest.get("outcome_name"),
                "horizon_days": manifest.get("horizon_days"),
                "model_name": manifest.get("model_name"),
                "execution_device": manifest.get("execution_device"),
                "wall_seconds": manifest.get("elapsed_seconds"),
                "peak_rss_mb": manifest.get("peak_rss_mb"),
                "gpu_energy_kwh": gpu.get("energy_kwh"),
                "cpu_energy_kwh": cpu.get("energy_kwh"),
                "measured_energy_kwh": energy.get("measured_energy_kwh"),
            }
        )
    return {
        "scope": "per-endpoint dedicated-model fit, validation, and frozen held-out scoring",
        "measurement_policy": (
            "Wall time and peak RSS are recorded for every job. Energy is included only "
            "when hardware counters or measured GPU power telemetry were available; "
            "missing energy is never estimated from TDP."
        ),
        "jobs": rows,
    }


def aggregate_streamed_results(
    *,
    experiment_root: Path,
    vocabulary_path: Path,
    panels: Sequence[str] = PANEL_ORDER,
    models: Sequence[str] = ("logistic", "xgboost"),
    pool_max_cases: int = MAX_POOL_CASES,
    fit_max_cases: int = MAX_FIT_CASES,
    validation_max_cases: int = MAX_VALIDATION_CASES,
    validation_fraction: float = VALIDATION_FRACTION,
    candidate_subjects: int = MAX_POOL_CASES,
    minimum_prior_encounters: int = 3,
    transition_grace_hours: float = 24.0,
    seed: int = 1729,
) -> dict[str, Any]:
    """Write final predictions/metrics/manifest after every required job completes."""
    import polars as pl

    root = Path(experiment_root).resolve()
    panel_values = tuple(dict.fromkeys(str(value) for value in panels))
    model_values = tuple(dict.fromkeys(str(value) for value in models))
    missing = missing_jobs(
        experiment_root=root, panels=panel_values, models=model_values
    )
    if missing:
        preview = "; ".join(
            f"{row.get('panel')}/{row.get('outcome_name', row.get('missing_stage'))}"
            f"@{row.get('horizon_days', '?')}d/{row.get('model_name', '?')}"
            for row in missing[:8]
        )
        raise RuntimeError(
            f"Cannot finalize task-specific risk-model results: {len(missing)} required "
            f"work item(s) are incomplete. {preview}"
        )

    metric_paths: list[Path] = []
    prediction_paths: list[Path] = []
    job_manifests: list[dict[str, Any]] = []
    for job in expected_jobs(
        experiment_root=root, panels=panel_values, models=model_values
    ):
        here = Path(str(job["path"]))
        manifest = completed_model_job(here)
        if manifest is None:
            raise AssertionError(f"Completed job disappeared during aggregation: {here}")
        job_manifests.append(manifest)
        metric_paths.append(here / str(manifest["metrics_file"]))
        prediction_paths.append(here / str(manifest["predictions_file"]))

    metrics = pl.concat(
        [pl.read_parquet(path) for path in metric_paths], how="diagonal_relaxed"
    )
    predictions = pl.concat(
        [pl.read_parquet(path) for path in prediction_paths], how="diagonal_relaxed"
    )
    endpoint_keys = ["panel", "outcome_name", "horizon_days"]
    metric_key = endpoint_keys + ["model_name"]
    prediction_key = metric_key + ["evaluation_case_id"]
    if metrics.select(pl.struct(metric_key).n_unique()).item() != metrics.height:
        raise ValueError("Duplicate endpoint/model metric rows detected during aggregation")
    if predictions.select(pl.struct(prediction_key).n_unique()).item() != predictions.height:
        raise ValueError("Duplicate held-out prediction rows detected during aggregation")

    metrics = metrics.with_columns(
        (pl.col("model_name") == PRIMARY_COMPARATOR).alias("selected_primary")
    )
    strongest = (
        metrics.filter(pl.col("auroc").is_not_null())
        .sort(
            endpoint_keys + ["auroc", "model_name"],
            descending=[False, False, False, True, False],
        )
        .group_by(endpoint_keys, maintain_order=True)
        .first()
        .select(endpoint_keys + [pl.col("model_name").alias("strongest_model")])
    )
    metrics = (
        metrics.join(strongest, on=endpoint_keys, how="left")
        .with_columns(
            (pl.col("model_name") == pl.col("strongest_model")).alias(
                "strongest_observed_auroc"
            )
        )
        .drop("strongest_model")
        .sort(metric_key)
    )
    predictions = predictions.sort(prediction_key)

    predictions_path = root / "predictions.parquet"
    metrics_path = root / "metrics.parquet"
    tmp_predictions = root / "predictions.parquet.tmp"
    tmp_metrics = root / "metrics.parquet.tmp"
    predictions.write_parquet(tmp_predictions, compression="zstd", statistics=True)
    metrics.write_parquet(tmp_metrics, compression="zstd", statistics=True)
    tmp_predictions.replace(predictions_path)
    tmp_metrics.replace(metrics_path)

    vocab_frame = pl.read_parquet(Path(vocabulary_path).resolve(), columns=["token_id"])
    vocabulary_size = int(vocab_frame.get_column("token_id").max()) + 1
    panel_summaries = {panel: _panel_summary(root, panel) for panel in panel_values}
    devices = sorted(
        {str(row.get("execution_device") or "unknown") for row in job_manifests}
    )
    manifest = {
        "format_version": FORMAT_VERSION,
        "protocol": PROTOCOL,
        "experiment_class": "Task-Specific Risk Model Benchmark",
        "comparison_scope": COMPARISON_SCOPE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "panels": list(panel_values),
        "models": list(model_values),
        "primary_comparator": PRIMARY_COMPARATOR,
        "training_source_split": "train",
        "seek_tuning_split_used": False,
        "held_out_source": "frozen seek-foundation-v1.1.0 panel cases",
        "feature_representation": "sparse bag-of-token counts over full frozen SEEK vocabulary",
        "vocabulary_path": str(Path(vocabulary_path).resolve()),
        "vocabulary_size": int(vocabulary_size),
        "pool_max_cases": int(pool_max_cases),
        "fit_max_cases": int(fit_max_cases),
        "validation_max_cases": int(validation_max_cases),
        "validation_fraction_when_limited": float(validation_fraction),
        "candidate_subjects": int(candidate_subjects),
        "history_policy": HISTORY_POLICY,
        "minimum_prior_encounters": int(minimum_prior_encounters),
        "transition_grace_hours": float(transition_grace_hours),
        "seed": int(seed),
        "class_weighting": "none",
        "execution_architecture": (
            "elastic streamed cohort -> sparse feature shards -> persisted endpoint "
            "splits -> endpoint/model fit jobs"
        ),
        "execution_devices": devices,
        "model_selection": MODEL_SELECTION_DESCRIPTION,
        "logistic": (
            "MaxAbs-scaled counts; SGD logistic loss; prespecified regularization grid; "
            "1000 max iterations"
        ),
        "xgboost": (
            "raw counts; n_estimators=10000; max_depth=6; learning_rate=0.1; "
            "subsample=0.8; early stopping=100; tree_method=hist; CUDA used for GPU jobs"
        ),
        "design_contract": {
            "multiple_histories_per_patient": True,
            "samples_grouped_by_patient": True,
            "approximately_stratified_by_task_label": True,
            "all_available_examples_up_to_fit_max": True,
            "validation_reserved_from_training": True,
            "development_and_test_untouched": True,
            "raw_counts_for_xgboost": True,
            "max_abs_scaled_counts_for_logistic": True,
            "no_inverse_frequency_class_weighting": True,
            "primary_task_specific_model": PRIMARY_COMPARATOR,
        },
        "compute": _compute_summary(job_manifests),
        "panel_summaries": panel_summaries,
        "prediction_rows": int(predictions.height),
        "metric_rows": int(metrics.height),
        "gaps": [],
        "cohort_only": False,
        "files": {
            "predictions": predictions_path.name,
            "metrics": metrics_path.name,
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return manifest
