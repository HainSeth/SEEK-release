"""Persistent endpoint splits for streamed Curiosity supervised-risk fitting.

This module freezes the patient-disjoint fit/validation assignment once per
(panel, outcome, horizon). Both logistic regression and XGBoost then consume the
same persisted rows, preventing backend-specific split drift and avoiding a
second pass through millions of Python case dictionaries.

The split algorithm is intentionally identical to the original manuscript
runner: ``StratifiedGroupKFold`` with patient groups, selection of the candidate
fold closest to the requested validation size/prevalence, followed by the same
deterministic patient-safe fit cap.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

SPLIT_FORMAT_VERSION = "seek-supervised-risk-endpoint-splits-v1"
DEFAULT_FIT_MAX_CASES = 5_000_000
DEFAULT_VALIDATION_MAX_CASES = 625_000
DEFAULT_VALIDATION_FRACTION = 0.10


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


def stable_seed(base: int, *parts: object) -> int:
    """Match the deterministic seed derivation in the canonical v2 runner."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int(base) + int.from_bytes(digest[:4], "little") % 1_000_000_000


def _group_safe_fit_cap(
    positions: np.ndarray,
    groups: np.ndarray,
    *,
    fit_max_cases: int,
    seed: int,
) -> np.ndarray:
    """Deterministically cap fit rows without splitting a patient group."""
    positions = np.asarray(positions, dtype=np.int64)
    if positions.size <= int(fit_max_cases):
        return positions
    group_values = np.asarray(groups)[positions]
    unique_groups = sorted(
        {int(value) for value in group_values},
        key=lambda value: (
            hashlib.sha256(f"{seed}|fit-group|{value}".encode("utf-8")).hexdigest(),
            value,
        ),
    )
    selected: list[int] = []
    for group in unique_groups:
        members = positions[group_values == group]
        if selected and len(selected) + int(members.size) > int(fit_max_cases):
            continue
        selected.extend(int(value) for value in members)
        if len(selected) >= int(fit_max_cases):
            break
    if not selected:
        raise ValueError("Patient-grouped fit cap removed all training histories")
    return np.asarray(sorted(selected), dtype=np.int64)


def endpoint_fit_validation_split(
    *,
    matrix_indices: np.ndarray,
    labels: np.ndarray,
    subject_ids: np.ndarray,
    fit_max_cases: int,
    validation_max_cases: int,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Patient-disjoint, approximately label-stratified fit/validation split."""
    from sklearn.model_selection import StratifiedGroupKFold

    matrix_indices = np.asarray(matrix_indices, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int8)
    subject_ids = np.asarray(subject_ids, dtype=np.int64)
    if not (matrix_indices.size == labels.size == subject_ids.size):
        raise ValueError("Endpoint indices, labels, and subject IDs must have identical length")
    counts = {int(value): int(np.sum(labels == value)) for value in np.unique(labels)}
    if set(counts) != {0, 1} or min(counts.values()) < 2:
        raise ValueError(
            f"Need at least two examples of each class for grouped stratification; counts={counts}"
        )
    unique_groups = np.unique(subject_ids)
    if unique_groups.size < 2:
        raise ValueError("Need at least two patients for a grouped validation split")

    n = int(labels.size)
    desired_validation = max(2, int(round(float(validation_fraction) * n)))
    desired_validation = min(int(validation_max_cases), desired_validation, n - 2)
    target_fraction = desired_validation / float(n)
    nominal_splits = max(2, int(round(1.0 / max(target_fraction, 1.0 / n))))
    n_splits = min(
        nominal_splits,
        int(unique_groups.size),
        int(min(counts.values())),
    )
    if n_splits < 2:
        raise ValueError(
            f"Insufficient grouped class support for stratified split; groups={unique_groups.size}, counts={counts}"
        )

    splitter = StratifiedGroupKFold(
        n_splits=int(n_splits),
        shuffle=True,
        random_state=int(seed),
    )
    overall_prevalence = float(np.mean(labels))
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    dummy = np.zeros((n, 1), dtype=np.int8)
    for fit_pos, validation_pos in splitter.split(dummy, labels, groups=subject_ids):
        if fit_pos.size == 0 or validation_pos.size == 0:
            continue
        if np.unique(labels[fit_pos]).size < 2 or np.unique(labels[validation_pos]).size < 2:
            continue
        size_error = abs(int(validation_pos.size) - desired_validation) / max(1, desired_validation)
        prevalence_error = abs(float(np.mean(labels[validation_pos])) - overall_prevalence)
        score = float(size_error + prevalence_error)
        if best is None or score < best[0]:
            best = (
                score,
                np.asarray(fit_pos, dtype=np.int64),
                np.asarray(validation_pos, dtype=np.int64),
            )
    if best is None:
        raise ValueError("Could not construct a patient-disjoint validation fold containing both classes")

    _, fit_pos, validation_pos = best
    fit_pos = _group_safe_fit_cap(
        fit_pos,
        subject_ids,
        fit_max_cases=int(fit_max_cases),
        seed=int(seed) + 1,
    )
    fit_groups = set(int(value) for value in subject_ids[fit_pos])
    validation_groups = set(int(value) for value in subject_ids[validation_pos])
    if fit_groups & validation_groups:
        raise AssertionError("Patient leakage detected between fit and validation")
    if np.unique(labels[fit_pos]).size < 2:
        raise ValueError("Patient-grouped fit cap left only one class")
    return matrix_indices[fit_pos], matrix_indices[validation_pos]


def discover_outcome_shards(cohort_root: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(Path(cohort_root).resolve().glob("shards/worker-*/outcomes/batch-*.parquet"))
    )


def discover_endpoints(cohort_root: Path) -> tuple[tuple[str, int], ...]:
    """Discover task definitions while projecting only endpoint columns."""
    import polars as pl

    paths = discover_outcome_shards(cohort_root)
    if not paths:
        return ()
    frame = (
        pl.scan_parquet(paths)
        .select("outcome_name", "horizon_days")
        .unique()
        .sort("outcome_name", "horizon_days")
        .collect()
    )
    return tuple(
        (str(row["outcome_name"]), int(row["horizon_days"]))
        for row in frame.iter_rows(named=True)
    )


def endpoint_slug(outcome_name: str, horizon_days: int) -> str:
    safe = "".join(
        ch if ch.isalnum() or ch in "-_" else "-" for ch in str(outcome_name)
    ).strip("-")
    return f"{safe or 'outcome'}__{int(horizon_days)}d"


def endpoint_root(split_root: Path, outcome_name: str, horizon_days: int) -> Path:
    return Path(split_root).resolve() / endpoint_slug(outcome_name, int(horizon_days))


def _complete_endpoint_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if str(payload.get("status")) != "complete":
        return None
    for key in ("fit_file", "validation_file"):
        value = payload.get(key)
        if not value or not (path.parent / str(value)).exists():
            return None
    return payload


def pending_endpoints(
    *, cohort_root: Path, split_root: Path
) -> tuple[tuple[str, int], ...]:
    pending: list[tuple[str, int]] = []
    for outcome_name, horizon_days in discover_endpoints(cohort_root):
        manifest = endpoint_root(split_root, outcome_name, horizon_days) / "manifest.json"
        if _complete_endpoint_manifest(manifest) is None:
            pending.append((outcome_name, int(horizon_days)))
    return tuple(pending)


def _endpoint_frame(
    *,
    cohort_root: Path,
    row_index_path: Path,
    outcome_name: str,
    horizon_days: int,
) -> Any:
    import polars as pl

    outcome_paths = discover_outcome_shards(cohort_root)
    if not outcome_paths:
        raise FileNotFoundError(f"No streamed outcomes found under {cohort_root}")
    if not Path(row_index_path).exists():
        raise FileNotFoundError(f"Feature row index is missing: {row_index_path}")

    outcomes = (
        pl.scan_parquet(outcome_paths)
        .filter(
            (pl.col("outcome_name") == str(outcome_name))
            & (pl.col("horizon_days") == int(horizon_days))
            & pl.col("label").is_not_null()
            & pl.col("at_risk").fill_null(True)
        )
        .select("evaluation_case_id", pl.col("label").cast(pl.Int8).alias("label"))
    )
    rows = pl.scan_parquet(row_index_path).select(
        "evaluation_case_id",
        "canonical_row",
        "subject_id",
        "feature_shard_id",
        "feature_row",
    )
    frame = (
        rows.join(outcomes, on="evaluation_case_id", how="inner")
        .sort("canonical_row")
        .collect()
    )
    if frame.height == 0:
        raise ValueError(f"No scored training rows for {outcome_name}@{int(horizon_days)}d")
    if frame.get_column("evaluation_case_id").n_unique() != frame.height:
        raise ValueError(
            f"Duplicate scored case rows for {outcome_name}@{int(horizon_days)}d"
        )
    return frame


def materialize_endpoint_split(
    *,
    panel: str,
    cohort_root: Path,
    feature_root: Path,
    split_root: Path,
    outcome_name: str,
    horizon_days: int,
    base_seed: int,
    fit_max_cases: int = DEFAULT_FIT_MAX_CASES,
    validation_max_cases: int = DEFAULT_VALIDATION_MAX_CASES,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    resume: bool = True,
) -> dict[str, Any]:
    """Persist one endpoint's exact grouped fit and validation row assignments."""
    import polars as pl

    here = endpoint_root(split_root, outcome_name, int(horizon_days))
    manifest_path = here / "manifest.json"
    cached = _complete_endpoint_manifest(manifest_path) if resume else None
    if cached is not None:
        return cached

    feature_manifest_path = Path(feature_root).resolve() / "manifest.json"
    if not feature_manifest_path.exists():
        raise FileNotFoundError(
            f"Feature store must be finalized before endpoint splitting: {feature_manifest_path}"
        )
    feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    if str(feature_manifest.get("status")) != "complete":
        raise ValueError("Feature store is not complete")
    row_index_path = Path(feature_root).resolve() / str(feature_manifest["row_index_file"])

    frame = _endpoint_frame(
        cohort_root=cohort_root,
        row_index_path=row_index_path,
        outcome_name=str(outcome_name),
        horizon_days=int(horizon_days),
    )
    matrix_indices = frame.get_column("canonical_row").to_numpy().astype(np.int64, copy=False)
    labels = frame.get_column("label").to_numpy().astype(np.int8, copy=False)
    subject_ids = frame.get_column("subject_id").to_numpy().astype(np.int64, copy=False)
    seed = stable_seed(base_seed, panel, outcome_name, int(horizon_days), "split")
    fit_indices, validation_indices = endpoint_fit_validation_split(
        matrix_indices=matrix_indices,
        labels=labels,
        subject_ids=subject_ids,
        fit_max_cases=int(fit_max_cases),
        validation_max_cases=int(validation_max_cases),
        validation_fraction=float(validation_fraction),
        seed=int(seed),
    )

    fit_keys = pl.DataFrame({"canonical_row": fit_indices})
    validation_keys = pl.DataFrame({"canonical_row": validation_indices})
    fit = frame.join(fit_keys, on="canonical_row", how="semi").sort("canonical_row")
    validation = frame.join(validation_keys, on="canonical_row", how="semi").sort("canonical_row")

    fit_subjects = set(int(value) for value in fit.get_column("subject_id").to_list())
    validation_subjects = set(
        int(value) for value in validation.get_column("subject_id").to_list()
    )
    if fit_subjects & validation_subjects:
        raise AssertionError("Patient leakage detected in persisted endpoint split")
    if fit.get_column("label").n_unique() != 2:
        raise ValueError("Persisted fit split does not contain both classes")
    if validation.get_column("label").n_unique() != 2:
        raise ValueError("Persisted validation split does not contain both classes")

    here.mkdir(parents=True, exist_ok=True)
    fit_path = here / "fit.parquet"
    validation_path = here / "validation.parquet"
    tmp_fit = here / "fit.parquet.tmp"
    tmp_validation = here / "validation.parquet.tmp"
    fit.write_parquet(tmp_fit, compression="zstd", statistics=True)
    validation.write_parquet(tmp_validation, compression="zstd", statistics=True)
    tmp_fit.replace(fit_path)
    tmp_validation.replace(validation_path)

    eligible_count = int(frame.height)
    manifest = {
        "format_version": SPLIT_FORMAT_VERSION,
        "status": "complete",
        "panel": str(panel),
        "outcome_name": str(outcome_name),
        "horizon_days": int(horizon_days),
        "split_seed": int(seed),
        "base_seed": int(base_seed),
        "fit_max_cases": int(fit_max_cases),
        "validation_max_cases": int(validation_max_cases),
        "validation_fraction_when_limited": float(validation_fraction),
        "eligible_case_count": eligible_count,
        "fit_case_count": int(fit.height),
        "validation_case_count": int(validation.height),
        "unused_after_fit_cap_count": int(eligible_count - fit.height - validation.height),
        "fit_subject_count": len(fit_subjects),
        "validation_subject_count": len(validation_subjects),
        "fit_positive_count": int(fit.get_column("label").sum()),
        "validation_positive_count": int(validation.get_column("label").sum()),
        "fit_file": fit_path.name,
        "validation_file": validation_path.name,
        "source_feature_store": str(Path(feature_root).resolve()),
        "source_cohort": str(Path(cohort_root).resolve()),
        "completed_at_utc": _utc_now(),
    }
    _json_write(manifest_path, manifest)
    return manifest


def finalize_endpoint_splits(
    *, panel: str, cohort_root: Path, split_root: Path
) -> dict[str, Any] | None:
    """Finalize a panel-level split manifest after every endpoint is complete."""
    endpoints = discover_endpoints(cohort_root)
    if not endpoints:
        raise ValueError(f"No endpoints discovered under {cohort_root}")
    manifests: list[dict[str, Any]] = []
    for outcome_name, horizon_days in endpoints:
        path = endpoint_root(split_root, outcome_name, horizon_days) / "manifest.json"
        payload = _complete_endpoint_manifest(path)
        if payload is None:
            return None
        manifests.append(payload)

    root = Path(split_root).resolve()
    manifest = {
        "format_version": SPLIT_FORMAT_VERSION,
        "status": "complete",
        "panel": str(panel),
        "endpoint_count": len(manifests),
        "endpoints": [
            {
                "outcome_name": str(row["outcome_name"]),
                "horizon_days": int(row["horizon_days"]),
                "fit_case_count": int(row["fit_case_count"]),
                "validation_case_count": int(row["validation_case_count"]),
            }
            for row in manifests
        ],
        "completed_at_utc": _utc_now(),
    }
    _json_write(root / "manifest.json", manifest)
    return manifest


def iter_endpoint_manifests(split_root: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(Path(split_root).resolve().glob("*/manifest.json")):
        payload = _complete_endpoint_manifest(path)
        if payload is not None:
            yield payload
