"""Model fitting from sharded task-specific risk benchmark artifacts.

The fitting stage consumes only finalized sparse feature shards, persisted
patient-grouped endpoint splits, and the exact frozen held-out panel. It never
reconstructs the multi-million-history cohort as Python dictionaries.

One logical work unit is (panel, outcome, horizon, model). Logistic regression
uses the canonical CPU implementation. XGBoost can use either CPU or CUDA while
holding the scientific hyperparameters fixed.
"""
from __future__ import annotations

import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.supervised_risk_baseline_v2 import (
    DEFAULT_LOGISTIC_ALPHAS,
    bag_of_token_counts,
    binary_metrics,
    endpoint_labels,
    fit_predict_endpoint,
    load_frozen_heldout_panel,
)
from seek.evaluation.supervised_risk_splits import endpoint_root, stable_seed

FIT_FORMAT_VERSION = "seek-supervised-risk-streamed-fit-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def model_job_root(
    *, result_root: Path, panel: str, outcome_name: str, horizon_days: int, model_name: str
) -> Path:
    endpoint = endpoint_root(Path(result_root), outcome_name, int(horizon_days)).name
    return Path(result_root).resolve() / str(panel) / endpoint / str(model_name).lower()


def _feature_matrix_paths(feature_root: Path) -> dict[str, Path]:
    root = Path(feature_root).resolve()
    result: dict[str, Path] = {}
    for path in sorted(root.glob("shards/worker-*/*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(payload.get("status")) != "complete":
            continue
        shard_id = str(payload.get("feature_shard_id") or "")
        matrix_file = payload.get("matrix_file")
        if not shard_id or not matrix_file:
            continue
        matrix_path = path.parent / str(matrix_file)
        if not matrix_path.exists():
            continue
        if shard_id in result:
            raise ValueError(f"Duplicate feature_shard_id in feature store: {shard_id}")
        result[shard_id] = matrix_path
    if not result:
        raise FileNotFoundError(f"No completed sparse feature shards found under {root}")
    return result


def load_partition_matrix(
    partition_path: Path, *, feature_root: Path
) -> tuple[Any, np.ndarray, Any]:
    """Assemble one persisted split in canonical-row order.

    Feature batches are physically organized by cohort-build shard, whereas the
    scientific row order is the global history rank. We load each physical CSR
    shard once, stack selected rows, then apply one sparse row permutation back
    to the persisted split order. This is bounded by the endpoint matrix rather
    than by Python prompt objects.
    """
    import polars as pl
    from scipy import sparse

    frame = pl.read_parquet(Path(partition_path).resolve()).sort("canonical_row")
    if frame.height == 0:
        raise ValueError(f"Empty endpoint partition: {partition_path}")
    required = {
        "evaluation_case_id",
        "canonical_row",
        "subject_id",
        "feature_shard_id",
        "feature_row",
        "label",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Endpoint partition is missing columns: {missing}")
    if frame.get_column("canonical_row").n_unique() != frame.height:
        raise ValueError(f"Duplicate canonical rows in endpoint partition: {partition_path}")

    matrix_paths = _feature_matrix_paths(feature_root)
    grouped = (
        frame.with_row_index("partition_row")
        .group_by("feature_shard_id", maintain_order=True)
        .agg(
            pl.col("feature_row").alias("feature_rows"),
            pl.col("partition_row").alias("partition_rows"),
        )
    )

    blocks: list[Any] = []
    target_rows: list[np.ndarray] = []
    column_count: int | None = None
    for row in grouped.iter_rows(named=True):
        shard_id = str(row["feature_shard_id"])
        matrix_path = matrix_paths.get(shard_id)
        if matrix_path is None:
            raise FileNotFoundError(f"Missing CSR shard for feature_shard_id={shard_id}")
        source = sparse.load_npz(matrix_path).tocsr()
        if column_count is None:
            column_count = int(source.shape[1])
        elif int(source.shape[1]) != column_count:
            raise ValueError("Feature shard column counts do not agree")
        local_rows = np.asarray(row["feature_rows"], dtype=np.int64)
        if local_rows.size and (
            int(local_rows.min()) < 0 or int(local_rows.max()) >= int(source.shape[0])
        ):
            raise IndexError(f"Feature row outside source matrix for {shard_id}")
        blocks.append(source[local_rows])
        target_rows.append(np.asarray(row["partition_rows"], dtype=np.int64))
        del source

    matrix = sparse.vstack(blocks, format="csr")
    physical_to_target = np.concatenate(target_rows)
    if physical_to_target.size != frame.height:
        raise AssertionError("Assembled sparse row count does not match endpoint partition")
    order = np.argsort(physical_to_target, kind="stable")
    if not np.array_equal(
        physical_to_target[order], np.arange(frame.height, dtype=np.int64)
    ):
        raise AssertionError("Could not reconstruct canonical endpoint row order")
    del blocks, target_rows, physical_to_target
    matrix = matrix[order].tocsr()
    labels = frame.get_column("label").to_numpy().astype(np.int8, copy=False)
    return matrix, labels, frame


def _xgboost_booster_predict(
    *, xgb: Any, model: Any, matrix: Any
) -> np.ndarray:
    """Predict from a CUDA booster without invoking CPU inplace prediction.

    ``XGBClassifier.predict_proba`` first attempts ``inplace_predict``. With a
    CUDA booster and host SciPy CSR input, XGBoost warns and falls back to a
    DMatrix path. Constructing the DMatrix explicitly is the supported host-to-
    CUDA prediction path and avoids that warning while preserving the exact
    early-stopped tree range selected by the sklearn wrapper.
    """
    best_iteration = getattr(model, "best_iteration", None)
    kwargs: dict[str, Any] = {}
    if best_iteration is not None:
        kwargs["iteration_range"] = (0, int(best_iteration) + 1)
    dmatrix = xgb.DMatrix(matrix)
    return np.asarray(
        model.get_booster().predict(dmatrix, **kwargs),
        dtype=np.float64,
    )


def _gpu_xgboost_predict(
    *,
    x_train: Any,
    y_train: np.ndarray,
    x_tuning: Any,
    y_tuning: np.ndarray,
    x_test: Any,
    seed: int,
    jobs: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("GPU XGBoost requested but xgboost is not installed") from exc

    build_info: dict[str, Any] = {}
    try:
        build_info = dict(xgb.build_info())
    except Exception:
        pass
    if build_info and not bool(build_info.get("USE_CUDA", False)):
        raise RuntimeError("Installed XGBoost build is CPU-only; CUDA XGBoost was requested")

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=10_000,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=1.0,
        min_child_weight=1.0,
        reg_lambda=1.0,
        tree_method="hist",
        device="cuda",
        n_jobs=int(jobs),
        random_state=int(seed),
        early_stopping_rounds=100,
    )
    model.fit(x_train, y_train, eval_set=[(x_tuning, y_tuning)], verbose=False)
    tuning_p = _xgboost_booster_predict(xgb=xgb, model=model, matrix=x_tuning)
    test_p = _xgboost_booster_predict(xgb=xgb, model=model, matrix=x_test)
    best_iteration = getattr(model, "best_iteration", None)
    return np.asarray(test_p, dtype=np.float64), {
        "model_name": "xgboost",
        "tuning_auprc": binary_metrics(y_tuning, tuning_p)["auprc"],
        "best_iteration": None if best_iteration is None else int(best_iteration),
        "execution_device": "cuda",
        "tree_method": "hist",
        "prediction_path": "explicit_dmatrix_booster_predict",
        "xgboost_build_info": json.dumps(build_info, sort_keys=True, default=str),
    }


def _fit_predict(
    *,
    model_name: str,
    device: str,
    x_train: Any,
    y_train: np.ndarray,
    x_validation: Any,
    y_validation: np.ndarray,
    x_test: Any,
    seed: int,
    jobs: int,
    logistic_alphas: Sequence[float] = DEFAULT_LOGISTIC_ALPHAS,
) -> tuple[np.ndarray, dict[str, Any]]:
    name = str(model_name).lower()
    execution_device = str(device).lower()
    if name == "logistic" and execution_device != "cpu":
        raise ValueError("Logistic regression uses the canonical CPU implementation")
    if name == "xgboost" and execution_device == "cuda":
        return _gpu_xgboost_predict(
            x_train=x_train,
            y_train=y_train,
            x_tuning=x_validation,
            y_tuning=y_validation,
            x_test=x_test,
            seed=int(seed),
            jobs=int(jobs),
        )
    probabilities, metadata = fit_predict_endpoint(
        model_name=name,
        x_train=x_train,
        y_train=y_train,
        x_tuning=x_validation,
        y_tuning=y_validation,
        x_test=x_test,
        seed=int(seed),
        jobs=int(jobs),
        logistic_alphas=tuple(logistic_alphas),
    )
    metadata = {**metadata, "execution_device": execution_device}
    return probabilities, metadata


def completed_model_job(path: Path) -> dict[str, Any] | None:
    manifest_path = Path(path).resolve() / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if str(payload.get("status")) != "complete":
        return None
    for key in ("predictions_file", "metrics_file"):
        value = payload.get(key)
        if not value or not (manifest_path.parent / str(value)).exists():
            return None
    return payload


def fit_endpoint_job(
    *,
    project_root: Path,
    panel: str,
    outcome_name: str,
    horizon_days: int,
    model_name: str,
    device: str,
    feature_root: Path,
    split_root: Path,
    result_root: Path,
    vocabulary_size: int,
    base_seed: int,
    jobs: int = -1,
    resume: bool = True,
) -> dict[str, Any]:
    """Fit one endpoint/model and persist exact frozen held-out predictions."""
    import polars as pl

    name = str(model_name).lower()
    here = model_job_root(
        result_root=result_root,
        panel=panel,
        outcome_name=outcome_name,
        horizon_days=int(horizon_days),
        model_name=name,
    )
    cached = completed_model_job(here) if resume else None
    if cached is not None:
        return cached

    split_here = endpoint_root(split_root, outcome_name, int(horizon_days))
    split_manifest_path = split_here / "manifest.json"
    if not split_manifest_path.exists():
        raise FileNotFoundError(f"Endpoint split is missing: {split_manifest_path}")
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if str(split_manifest.get("status")) != "complete":
        raise ValueError(f"Endpoint split is not complete: {split_manifest_path}")

    started = _utc_now()
    timer = time.perf_counter()
    x_fit, y_fit, fit_rows = load_partition_matrix(
        split_here / str(split_manifest["fit_file"]), feature_root=feature_root
    )
    x_validation, y_validation, validation_rows = load_partition_matrix(
        split_here / str(split_manifest["validation_file"]), feature_root=feature_root
    )

    held_out = load_frozen_heldout_panel(Path(project_root).resolve(), panel)
    held_matrix = bag_of_token_counts(held_out["cases"], int(vocabulary_size))
    test_indices, test_labels, test_ids = endpoint_labels(
        held_out["cases"],
        held_out["outcomes"],
        outcome_name=outcome_name,
        horizon_days=int(horizon_days),
    )
    y_test = np.asarray(test_labels, dtype=np.int8)
    if np.unique(y_test).size < 2:
        raise ValueError(
            f"Frozen held-out endpoint contains one class: {panel}/{outcome_name}@{horizon_days}d"
        )
    x_test = held_matrix[np.asarray(test_indices, dtype=np.int64)]

    model_seed = stable_seed(
        int(base_seed), panel, outcome_name, int(horizon_days), name
    )
    probabilities, fit_metadata = _fit_predict(
        model_name=name,
        device=device,
        x_train=x_fit,
        y_train=y_fit,
        x_validation=x_validation,
        y_validation=y_validation,
        x_test=x_test,
        seed=int(model_seed),
        jobs=int(jobs),
    )
    point = binary_metrics(y_test, probabilities)

    fit_subject_count = int(fit_rows.get_column("subject_id").n_unique())
    validation_subject_count = int(validation_rows.get_column("subject_id").n_unique())
    metric_row = {
        "panel": panel,
        "outcome_name": outcome_name,
        "horizon_days": int(horizon_days),
        "model_name": name,
        "validation_auprc": fit_metadata.get("tuning_auprc"),
        "tuning_auprc": fit_metadata.get("tuning_auprc"),
        "fit_cases": int(len(y_fit)),
        "fit_subjects": fit_subject_count,
        "fit_positives": int(np.sum(y_fit == 1)),
        "validation_cases": int(len(y_validation)),
        "validation_subjects": validation_subject_count,
        "validation_positives": int(np.sum(y_validation == 1)),
        "held_out_cases": int(len(y_test)),
        "held_out_positives": int(np.sum(y_test == 1)),
        **point,
        "fit_metadata": json.dumps(fit_metadata, sort_keys=True, default=str),
    }
    prediction_frame = pl.DataFrame(
        {
            "panel": [panel] * len(test_ids),
            "outcome_name": [outcome_name] * len(test_ids),
            "horizon_days": [int(horizon_days)] * len(test_ids),
            "model_name": [name] * len(test_ids),
            "evaluation_case_id": test_ids,
            "label": y_test,
            "probability": probabilities,
        }
    )
    metrics_frame = pl.DataFrame([metric_row], infer_schema_length=None)

    here.mkdir(parents=True, exist_ok=True)
    predictions_path = here / "predictions.parquet"
    metrics_path = here / "metrics.parquet"
    tmp_predictions = here / "predictions.parquet.tmp"
    tmp_metrics = here / "metrics.parquet.tmp"
    prediction_frame.write_parquet(
        tmp_predictions, compression="zstd", statistics=True
    )
    metrics_frame.write_parquet(tmp_metrics, compression="zstd", statistics=True)
    tmp_predictions.replace(predictions_path)
    tmp_metrics.replace(metrics_path)

    elapsed = float(time.perf_counter() - timer)
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    manifest = {
        "format_version": FIT_FORMAT_VERSION,
        "status": "complete",
        "panel": panel,
        "outcome_name": outcome_name,
        "horizon_days": int(horizon_days),
        "model_name": name,
        "execution_device": str(device).lower(),
        "model_seed": int(model_seed),
        "fit_case_count": int(len(y_fit)),
        "validation_case_count": int(len(y_validation)),
        "held_out_case_count": int(len(y_test)),
        "fit_matrix_nnz": int(x_fit.nnz),
        "validation_matrix_nnz": int(x_validation.nnz),
        "vocabulary_size": int(vocabulary_size),
        "started_at_utc": started,
        "completed_at_utc": _utc_now(),
        "elapsed_seconds": elapsed,
        "peak_rss_mb": peak_rss_mb,
        "predictions_file": predictions_path.name,
        "metrics_file": metrics_path.name,
        "source_feature_store": str(Path(feature_root).resolve()),
        "source_endpoint_split": str(split_here.resolve()),
        "fit_metadata": fit_metadata,
    }
    _json_write(here / "manifest.json", manifest)
    return manifest
