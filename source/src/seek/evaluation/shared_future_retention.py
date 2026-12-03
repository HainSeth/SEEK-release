"""Retention/finalization for SEEK Evaluation v1.1 shared future runs.

Raw generated trajectories are useful for qualification/debugging but are much
larger than the sufficient-statistic scoring artifacts required for routine
T/S/M/L comparisons. This module validates a completed scored workspace,
creates a compact hashed result package, and optionally removes only regenerable
workspace-local inputs/outputs after the package has been verified.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

BENCHMARK_NAME = "seek-foundation-v1.1.0"
RETENTION_FORMAT_VERSION = "seek-v1.1-shared-future-retention-v1"
EXPECTED_FULL_REQUESTS = {
    "inpatient_discharge": 2048 * 32,
    "ed_discharge": 2048 * 32,
    "ambulatory": 2048 * 32,
    "long_term_shared": 6144 * 32,
}
ALLOWED_STOP_REASONS = {
    "horizon_reached",
    "death_before_horizon",
    "timeline_end_before_horizon",
    "patient_boundary_before_horizon",
    # The locked v1.1 scientific design explicitly permits the generation
    # safety cap as a terminal boundary. These rollouts remain coverage-limited
    # unless their represented time already reaches the queried horizon.
    "max_new_tokens",
}
SCORING_FILES = (
    "compact_rollouts.parquet",
    "case_probabilities.parquet",
    "metrics.parquet",
    "reliability.parquet",
    "temporal_coherence.parquet",
    "rollout_convergence.parquet",
    "summary.json",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _workspace_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def validate_shared_panel_workspace(
    workspace_root: Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Validate generation + scoring invariants before compact finalization."""

    import polars as pl

    root = Path(workspace_root).resolve()
    lane_manifest_path = root / "lane_manifest.json"
    lane_result_path = root / "lane_result.json"
    scoring_root = root / "scoring"
    required = [lane_manifest_path, lane_result_path]
    required.extend(scoring_root / name for name in SCORING_FILES)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing completed shared-panel artifacts:\n  " + "\n  ".join(missing))

    lane = _read_json(lane_manifest_path)
    lane_result = _read_json(lane_result_path)
    benchmark = dict(lane.get("benchmark") or {})
    if str(benchmark.get("name")) != BENCHMARK_NAME:
        raise ValueError(
            f"Expected benchmark {BENCHMARK_NAME}, found {benchmark.get('name')!r}"
        )

    tasks = {str(row["panel"]): dict(row) for row in lane.get("tasks", [])}
    if set(tasks) != set(EXPECTED_FULL_REQUESTS):
        raise ValueError(f"Unexpected v1.1 panel set: {sorted(tasks)}")

    expected_requests = {
        panel: int(task["workload"]["request_count"])
        for panel, task in tasks.items()
    }
    if not allow_partial:
        if lane.get("limit") is not None:
            raise ValueError("Refusing to finalize a limited qualification run without --allow-partial")
        for panel, expected in EXPECTED_FULL_REQUESTS.items():
            observed = expected_requests.get(panel)
            if observed != expected:
                raise ValueError(f"{panel}: expected {expected:,} requests, found {observed:,}")

    compact = pl.read_parquet(scoring_root / "compact_rollouts.parquet")
    probabilities = pl.read_parquet(scoring_root / "case_probabilities.parquet")
    coherence = pl.read_parquet(scoring_root / "temporal_coherence.parquet")

    compact_counts = {
        str(row["panel"]): int(row["len"])
        for row in compact.group_by("panel").len().to_dicts()
    }
    for panel, expected in expected_requests.items():
        observed = compact_counts.get(panel, 0)
        if observed != expected:
            raise ValueError(f"{panel}: compact rollouts {observed:,} != expected {expected:,}")

    unexpected = compact.filter(~pl.col("stop_reason").is_in(sorted(ALLOWED_STOP_REASONS)))
    if unexpected.height:
        values = unexpected.group_by(["panel", "stop_reason"]).len().to_dicts()
        raise ValueError(f"Unexpected generation stop reason(s): {values}")

    if probabilities.height == 0:
        raise ValueError("No case-probability rows found in completed scoring output")
    bad_probability_count = probabilities.filter(
        pl.col("probability").is_not_null()
        & ((pl.col("probability") < 0.0) | (pl.col("probability") > 1.0))
    ).height
    if bad_probability_count:
        raise ValueError(f"{bad_probability_count} probabilities outside [0, 1]")

    hard = coherence.filter(pl.col("probability_mode") == "end_to_end")
    if hard.height == 0:
        raise ValueError("No end-to-end temporal-coherence rows found")
    hard_violations = int(hard["violating_cases"].sum())
    hard_max_drop = float(hard["max_probability_drop"].max() or 0.0)
    if hard_violations or hard_max_drop > 1e-12:
        raise ValueError(
            "End-to-end temporal coherence failed: "
            f"violating_case_groups={hard_violations}, max_drop={hard_max_drop}"
        )

    stop_counts: dict[str, dict[str, int]] = {}
    for row in (
        compact.group_by(["panel", "stop_reason"]).len().sort(["panel", "stop_reason"]).to_dicts()
    ):
        stop_counts.setdefault(str(row["panel"]), {})[str(row["stop_reason"])] = int(row["len"])

    task_results = {
        str(row.get("task_label") or row.get("panel") or row.get("task")): dict(row)
        for row in lane_result.get("tasks", [])
    }
    generation = {}
    for panel in EXPECTED_FULL_REQUESTS:
        row = task_results.get(panel)
        if row is None:
            raise ValueError(f"lane_result missing aggregate task result for {panel}")
        result_requests = int(row.get("request_count") or 0)
        if result_requests != expected_requests[panel]:
            raise ValueError(
                f"{panel}: lane_result requests {result_requests:,} != "
                f"manifest requests {expected_requests[panel]:,}"
            )
        generation[panel] = {
            "request_count": result_requests,
            "generation_seconds": float(row.get("generation_seconds") or 0.0),
            "kept_tokens": int(row.get("kept_tokens") or 0),
            "engine_delivered_tokens": int(row.get("engine_delivered_tokens") or 0),
            "kept_tokens_per_second": float(row.get("kept_tokens_per_second") or 0.0),
            "over_generation_ratio": float(row.get("over_generation_ratio") or 0.0),
            "gpu_energy_joules": (row.get("telemetry") or {}).get("gpu_energy_joules"),
        }

    return {
        "workspace": str(root),
        "lane_manifest": lane,
        "lane_result": lane_result,
        "expected_requests": expected_requests,
        "total_requests": int(sum(expected_requests.values())),
        "stop_reason_counts": stop_counts,
        "end_to_end_temporal_coherence": {
            "violating_case_groups": hard_violations,
            "max_probability_drop": hard_max_drop,
        },
        "generation": generation,
        "workspace_bytes_before_finalization": _workspace_bytes(root),
    }


def _copy_compact_artifacts(workspace: Path, output_root: Path) -> dict[str, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for source_name, target_name in (
        ("lane_manifest.json", "lane_manifest.json"),
        ("lane_result.json", "lane_result.json"),
    ):
        source = workspace / source_name
        target = output_root / target_name
        shutil.copy2(source, target)
        outputs[target_name] = target

    scoring = workspace / "scoring"
    for name in SCORING_FILES:
        target_name = "scoring_summary.json" if name == "summary.json" else name
        target = output_root / target_name
        shutil.copy2(scoring / name, target)
        outputs[target_name] = target
    return outputs


def _verify_hashes(files: Mapping[str, Path], hashes: Mapping[str, str]) -> None:
    for name, path in files.items():
        observed = sha256_file(path)
        expected = str(hashes[name])
        if observed != expected:
            raise RuntimeError(f"Finalized artifact hash mismatch for {name}: {observed} != {expected}")


def prune_regenerable_shared_panel_workspace(workspace_root: Path) -> list[str]:
    """Delete only workspace-local data that can be regenerated from the lock."""

    root = Path(workspace_root).resolve()
    removed: list[str] = []
    for candidate in (root / "tasks", root / "model"):
        if candidate.exists():
            if candidate.is_dir():
                shutil.rmtree(candidate)
            else:
                candidate.unlink()
            removed.append(str(candidate))
    return removed


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def finalize_shared_panel_workspace(
    workspace_root: Path,
    *,
    output_root: Path | None = None,
    prune_raw: bool = False,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Finalize a completed v1.1 workspace and optionally prune raw trajectories."""

    root = Path(workspace_root).resolve()
    validation = validate_shared_panel_workspace(root, allow_partial=allow_partial)
    final_root = (
        Path(output_root).resolve()
        if output_root is not None
        else root / "finalized"
    )
    unsafe_roots = (root / "tasks", root / "model", root / "scoring")
    if final_root == root or any(_is_within(final_root, candidate) for candidate in unsafe_roots):
        raise ValueError(f"Unsafe finalization output path: {final_root}")

    files = _copy_compact_artifacts(root, final_root)
    hashes = {name: sha256_file(path) for name, path in sorted(files.items())}
    _verify_hashes(files, hashes)
    compact_bytes = sum(path.stat().st_size for path in files.values())

    lane = validation["lane_manifest"]
    manifest = {
        "format_version": RETENTION_FORMAT_VERSION,
        "benchmark": BENCHMARK_NAME,
        "protocol_status": "protocol_locked",
        "source_workspace": str(root),
        "partial_run": bool(lane.get("limit") is not None),
        "limit": lane.get("limit"),
        "model": lane.get("model"),
        "benchmark_contract": lane.get("benchmark"),
        "seed_policy": lane.get("seed_policy"),
        "request_count": validation["total_requests"],
        "panel_request_counts": validation["expected_requests"],
        "stop_reason_counts": validation["stop_reason_counts"],
        "end_to_end_temporal_coherence": validation["end_to_end_temporal_coherence"],
        "generation": validation["generation"],
        "workspace_bytes_before_finalization": validation["workspace_bytes_before_finalization"],
        "compact_bytes": compact_bytes,
        "files": {
            name: {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashes[name],
            }
            for name, path in sorted(files.items())
        },
        "raw_pruned": False,
        "removed_paths": [],
    }
    manifest_path = final_root / "retention_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    if prune_raw:
        removed = prune_regenerable_shared_panel_workspace(root)
        manifest["raw_pruned"] = True
        manifest["removed_paths"] = removed
        manifest["workspace_bytes_after_pruning"] = _workspace_bytes(root)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )

    # Final verification occurs after optional pruning; compact results must remain intact.
    _verify_hashes(files, hashes)
    return manifest
