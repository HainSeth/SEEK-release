"""Sparse feature storage for streamed Curiosity supervised-risk cohorts.

The cohort builder persists prompt token IDs in bounded Parquet batches. This
module converts those batches independently into sparse bag-of-token-count CSR
matrices, then builds a narrow canonical row index. The feature representation
is exactly ``supervised_risk_baseline.bag_of_token_counts``; only storage and
execution are changed.

Canonical row ordering matches the previous bounded in-memory cohort builder:
``(history_rank, subject_id, index_encounter_index)``. This matters because the
endpoint-specific grouped fit/validation splitter is deterministic with respect
to input row order.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from seek.evaluation.supervised_risk_baseline import bag_of_token_counts

FEATURE_FORMAT_VERSION = "seek-supervised-risk-feature-store-v1"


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


def discover_case_shards(cohort_root: Path) -> tuple[Path, ...]:
    """Return persisted case batches in deterministic filesystem order."""
    root = Path(cohort_root).resolve()
    return tuple(sorted(root.glob("shards/worker-*/cases/batch-*.parquet")))


def feature_shard_id(case_path: Path, *, cohort_root: Path) -> str:
    """Stable logical ID derived from the cohort-relative case path."""
    relative = Path(case_path).resolve().relative_to(Path(cohort_root).resolve())
    value = relative.as_posix()
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    worker = relative.parts[1]
    batch = relative.stem
    return f"{worker}__{batch}__{digest}"


def feature_paths(
    case_path: Path, *, cohort_root: Path, feature_root: Path
) -> dict[str, Path]:
    relative = Path(case_path).resolve().relative_to(Path(cohort_root).resolve())
    worker = relative.parts[1]
    stem = relative.stem
    root = Path(feature_root).resolve() / "shards" / worker
    return {
        "matrix": root / f"{stem}.npz",
        "rows": root / f"{stem}.parquet",
        "manifest": root / f"{stem}.json",
    }


def _complete_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if str(payload.get("status")) != "complete":
        return None
    for key in ("matrix_file", "rows_file"):
        value = payload.get(key)
        if not value or not (path.parent / str(value)).exists():
            return None
    return payload


def build_feature_shard(
    *,
    case_path: Path,
    cohort_root: Path,
    feature_root: Path,
    vocabulary_size: int,
    resume: bool = True,
) -> dict[str, Any]:
    """Convert one bounded case Parquet batch to CSR plus narrow row metadata."""
    import polars as pl
    from scipy import sparse

    case_path = Path(case_path).resolve()
    cohort_root = Path(cohort_root).resolve()
    feature_root = Path(feature_root).resolve()
    paths = feature_paths(case_path, cohort_root=cohort_root, feature_root=feature_root)
    cached = _complete_manifest(paths["manifest"]) if resume else None
    if cached is not None:
        return cached

    frame = pl.read_parquet(case_path)
    required = {
        "evaluation_case_id",
        "subject_id",
        "index_encounter_index",
        "history_rank",
        "prompt_token_ids",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Feature source {case_path} is missing columns: {missing}")
    rows = frame.to_dicts()
    matrix = bag_of_token_counts(rows, int(vocabulary_size))
    if int(matrix.shape[0]) != int(frame.height):
        raise AssertionError("CSR row count does not match source case batch")

    paths["matrix"].parent.mkdir(parents=True, exist_ok=True)
    tmp_matrix = paths["matrix"].with_suffix(".npz.tmp")
    # scipy appends .npz when given a path without that suffix. Writing through
    # a file object keeps the atomic temporary filename exactly as requested.
    with tmp_matrix.open("wb") as handle:
        sparse.save_npz(handle, matrix, compressed=True)
    tmp_matrix.replace(paths["matrix"])

    row_frame = frame.select(
        "evaluation_case_id",
        "subject_id",
        "index_encounter_index",
        "history_rank",
    ).with_row_index("feature_row")
    row_frame = row_frame.with_columns(
        pl.lit(feature_shard_id(case_path, cohort_root=cohort_root)).alias("feature_shard_id")
    )
    tmp_rows = paths["rows"].with_suffix(".parquet.tmp")
    row_frame.write_parquet(tmp_rows, compression="zstd", statistics=True)
    tmp_rows.replace(paths["rows"])

    manifest = {
        "format_version": FEATURE_FORMAT_VERSION,
        "status": "complete",
        "feature_shard_id": feature_shard_id(case_path, cohort_root=cohort_root),
        "source_case_file": str(case_path.relative_to(cohort_root)),
        "matrix_file": paths["matrix"].name,
        "rows_file": paths["rows"].name,
        "row_count": int(frame.height),
        "column_count": int(vocabulary_size),
        "nnz": int(matrix.nnz),
        "data_dtype": str(matrix.dtype),
        "completed_at_utc": _utc_now(),
    }
    _json_write(paths["manifest"], manifest)
    return manifest


def pending_feature_shards(
    *, cohort_root: Path, feature_root: Path
) -> tuple[Path, ...]:
    """Return case shards whose feature artifacts are not complete."""
    pending: list[Path] = []
    for case_path in discover_case_shards(cohort_root):
        paths = feature_paths(case_path, cohort_root=cohort_root, feature_root=feature_root)
        if _complete_manifest(paths["manifest"]) is None:
            pending.append(case_path)
    return tuple(pending)


def finalize_feature_store(
    *,
    cohort_root: Path,
    feature_root: Path,
    vocabulary_size: int,
) -> dict[str, Any] | None:
    """Create canonical row index after every source case shard is featured."""
    import polars as pl

    cohort_root = Path(cohort_root).resolve()
    feature_root = Path(feature_root).resolve()
    cohort_manifest_path = cohort_root / "manifest.json"
    if not cohort_manifest_path.exists():
        raise FileNotFoundError(f"Missing finalized cohort manifest: {cohort_manifest_path}")
    cohort_manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
    if str(cohort_manifest.get("status")) != "complete":
        raise ValueError("Cannot finalize features for an incomplete cohort")

    case_paths = discover_case_shards(cohort_root)
    if not case_paths:
        raise ValueError(f"No streamed case shards found under {cohort_root}")

    manifests: list[dict[str, Any]] = []
    row_paths: list[Path] = []
    for case_path in case_paths:
        paths = feature_paths(case_path, cohort_root=cohort_root, feature_root=feature_root)
        payload = _complete_manifest(paths["manifest"])
        if payload is None:
            return None
        if int(payload.get("column_count") or -1) != int(vocabulary_size):
            raise ValueError(
                f"Vocabulary mismatch in {paths['manifest']}: "
                f"{payload.get('column_count')} != {int(vocabulary_size)}"
            )
        manifests.append(payload)
        row_paths.append(paths["rows"])

    row_index = (
        pl.scan_parquet(row_paths)
        .sort(["history_rank", "subject_id", "index_encounter_index"])
        .with_row_index("canonical_row")
        .collect()
    )
    if row_index.get_column("evaluation_case_id").n_unique() != row_index.height:
        raise ValueError("Duplicate evaluation_case_id detected while finalizing feature store")

    expected_rows = int(cohort_manifest.get("case_count") or -1)
    if int(row_index.height) != expected_rows:
        raise ValueError(
            f"Feature row count {row_index.height:,} != cohort case count {expected_rows:,}"
        )

    feature_root.mkdir(parents=True, exist_ok=True)
    row_index_path = feature_root / "row_index.parquet"
    tmp_index = feature_root / "row_index.parquet.tmp"
    row_index.write_parquet(tmp_index, compression="zstd", statistics=True)
    tmp_index.replace(row_index_path)

    manifest = {
        "format_version": FEATURE_FORMAT_VERSION,
        "status": "complete",
        "storage_format": "csr_npz_shards_v1",
        "panel": cohort_manifest.get("panel"),
        "source_cohort": str(cohort_root),
        "source_cohort_format_version": cohort_manifest.get("format_version"),
        "vocabulary_size": int(vocabulary_size),
        "feature_shard_count": len(manifests),
        "row_count": int(row_index.height),
        "nnz": int(sum(int(row.get("nnz", 0)) for row in manifests)),
        "canonical_order": ["history_rank", "subject_id", "index_encounter_index"],
        "row_index_file": row_index_path.name,
        "completed_at_utc": _utc_now(),
    }
    _json_write(feature_root / "manifest.json", manifest)
    return manifest


def iter_feature_manifests(feature_root: Path) -> Iterable[dict[str, Any]]:
    """Yield completed feature-shard manifests in deterministic order."""
    for path in sorted(Path(feature_root).resolve().glob("shards/worker-*/*.json")):
        payload = _complete_manifest(path)
        if payload is not None:
            yield payload
