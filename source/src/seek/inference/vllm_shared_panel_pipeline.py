"""Prepare SEEK Evaluation v1.1 shared panels for persistent vLLM generation.

The frozen v1.1 benchmark stores one prompt per patient panel case.  This module
creates a compact transport workload in which each prompt is written once and
rollout requests refer to it by case ID.  The isolated vLLM engine resolves those
references in memory.  No model inference or outcome scoring happens here.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.inference.artifacts import load_run_metadata, resolve_artifact, resolve_run_root
from seek.inference.vllm_qualification import prepare_vllm_model_view
from seek.inference.vocabulary import SeekVocabulary
from seek.tokenization.core import SEEK_TIME_BUCKETS

PANEL_ORDER = (
    "inpatient_discharge",
    "ed_discharge",
    "ambulatory",
    "long_term_shared",
)
SHORT_PANELS = frozenset(PANEL_ORDER[:-1])
V1_1_BENCHMARK = "seek-foundation-v1.1.0"
V1_1_COHORT_SET_FORMAT = "seek-evaluation-v1.1-cohort-set-v1"
V1_1_LANE_FORMAT = "seek-vllm-shared-panel-lane-v1"
ENGINE_TASK = "short_horizon"
ROLLOUTS_PER_CASE = 32
BASE_SEED = 1729
SHORT_HORIZONS_DAYS = (30, 60, 90)
LONG_HORIZONS_DAYS = (730, 1825, 3650)
SHORT_MAX_NEW_TOKENS = 4096
LONG_MAX_NEW_TOKENS = 32768
TEMPERATURE = 1.0
TOP_P = 1.0
TOP_K = 0
REPETITION_PENALTY = 1.0
CONTEXT_POLICY = "left"
PANEL_SEED_STRIDE = 10_000_000
V1_1_SEED_POLICY = (
    "base_seed + panel_index * 10000000 + selection_order * 32 + rollout_id; "
    "continuation adds segment_index * 1000003"
)


def _resolve(project_root: Path, value: Path | str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _panel_file_paths(panel_root: Path, manifest: Mapping[str, Any]) -> dict[str, Path]:
    files = dict(manifest.get("files") or {})
    return {
        "cases": panel_root / str(files.get("cases", "future_cohort.parquet")),
        "outcomes": panel_root / str(files.get("outcomes", "future_outcomes.parquet")),
        "summary": panel_root / str(files.get("summary", "summary.md")),
        "manifest": panel_root / "future_panel_manifest.json",
    }


def verify_v1_1_cohort_set(cohort_root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Verify the committed v1.1 cohort lock and every recorded file hash."""

    cohort_root = Path(cohort_root).resolve()
    lock_path = cohort_root / "cohort_set_manifest.json"
    lock = _read_json(lock_path)
    if lock.get("format_version") != V1_1_COHORT_SET_FORMAT:
        raise ValueError(f"Unexpected v1.1 cohort-set format: {lock.get('format_version')!r}")
    if lock.get("benchmark_version") != V1_1_BENCHMARK:
        raise ValueError(f"Unexpected v1.1 benchmark version: {lock.get('benchmark_version')!r}")
    if int(lock.get("rollouts_per_case", -1)) != ROLLOUTS_PER_CASE:
        raise ValueError("Frozen v1.1 cohort lock does not specify 32 rollouts/case")
    if int(lock.get("sampling_seed", -1)) != BASE_SEED:
        raise ValueError("Frozen v1.1 cohort lock does not specify seed 1729")

    locked_panels = dict(lock.get("panels") or {})
    if set(locked_panels) != set(PANEL_ORDER):
        raise ValueError(
            f"Frozen v1.1 panel set mismatch: expected {PANEL_ORDER}, got {sorted(locked_panels)}"
        )

    manifests: dict[str, dict[str, Any]] = {}
    for panel in PANEL_ORDER:
        locked = dict(locked_panels[panel])
        panel_root = cohort_root / str(locked.get("path") or panel)
        manifest = _read_json(panel_root / "future_panel_manifest.json")
        if manifest.get("panel") != panel:
            raise ValueError(f"{panel}: panel manifest mismatch")
        if manifest.get("panel_identity") != locked.get("panel_identity"):
            raise ValueError(f"{panel}: panel identity does not match cohort-set lock")
        if int(manifest.get("case_count", -1)) != int(locked.get("case_count", -2)):
            raise ValueError(f"{panel}: case count does not match cohort-set lock")

        paths = _panel_file_paths(panel_root, manifest)
        hashes = dict(locked.get("file_sha256") or {})
        for role, expected in hashes.items():
            if role not in paths:
                raise ValueError(f"{panel}: unsupported locked file role {role!r}")
            path = paths[role]
            if not path.exists():
                raise FileNotFoundError(f"{panel}: missing frozen {role} artifact: {path}")
            observed = _sha256(path)
            if observed != str(expected):
                raise ValueError(
                    f"{panel}: SHA-256 mismatch for {role}: expected {expected}, got {observed}"
                )
        manifests[panel] = manifest
    return lock, manifests


def panel_seed(
    *,
    panel_index: int,
    selection_order: int,
    rollout_id: int,
    base_seed: int = BASE_SEED,
) -> int:
    """Stable request seed that is unchanged by qualification limits/sharding."""

    if panel_index < 0 or selection_order < 0 or rollout_id < 0:
        raise ValueError("panel_index, selection_order, and rollout_id must be non-negative")
    return int(
        base_seed
        + int(panel_index) * PANEL_SEED_STRIDE
        + int(selection_order) * ROLLOUTS_PER_CASE
        + int(rollout_id)
    )


def _load_panel_cases(panel_root: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    import polars as pl

    files = dict(manifest.get("files") or {})
    path = panel_root / str(files.get("cases", "future_cohort.parquet"))
    frame = pl.read_parquet(path).sort("selection_order")
    rows = frame.to_dicts()
    if len(rows) != int(manifest["case_count"]):
        raise ValueError(
            f"{manifest.get('panel')}: frozen case count mismatch: {len(rows)} != {manifest['case_count']}"
        )
    return rows


def _write_prompt_table(path: Path, cases: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            row = {
                "prompt_ref": str(case["evaluation_case_id"]),
                "prompt_token_ids": [int(value) for value in case["prompt_token_ids"]],
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def _write_request_shards(
    *,
    panel: str,
    panel_index: int,
    cases: Sequence[Mapping[str, Any]],
    rollout_count: int,
    request_window_size: int,
    workload_root: Path,
    generated_root: Path,
) -> list[dict[str, Any]]:
    if int(request_window_size) < 1:
        raise ValueError("request_window_size must be positive")
    request_count = len(cases) * int(rollout_count)
    shard_count = math.ceil(request_count / int(request_window_size)) if request_count else 0
    shards: list[dict[str, Any]] = []
    for shard_index in range(shard_count):
        start = shard_index * int(request_window_size)
        stop = min(request_count, start + int(request_window_size))
        shard_root = generated_root / f"shard-{shard_index:05d}"
        shards.append(
            {
                "shard_index": int(shard_index),
                "unit_start": int(start),
                "unit_stop": int(stop),
                "request_count": int(stop - start),
                "path": str(workload_root / f"shard-{shard_index:05d}.jsonl"),
                "raw_rollouts": str(shard_root / "raw_rollouts.jsonl"),
                "result": str(shard_root / "result.json"),
            }
        )

    handle = None
    active_shard = -1
    try:
        for case in cases:
            case_id = str(case["evaluation_case_id"])
            selection_order = int(case["selection_order"])
            for rollout_id in range(int(rollout_count)):
                global_index = selection_order * int(rollout_count) + rollout_id
                # Qualification limits preserve original selection_order values,
                # and frozen panels are ordered contiguously from zero.
                if global_index >= request_count:
                    raise ValueError(
                        f"{panel}: non-contiguous selection_order={selection_order}"
                    )
                shard_index = global_index // int(request_window_size)
                if shard_index != active_shard:
                    if handle is not None:
                        handle.close()
                    workload_root.mkdir(parents=True, exist_ok=True)
                    handle = Path(shards[shard_index]["path"]).open("w", encoding="utf-8")
                    active_shard = shard_index
                row = {
                    "request_id": f"{panel}:{case_id}::{rollout_id}",
                    "evaluation_case_id": case_id,
                    "subject_id": int(case["subject_id"]),
                    "selection_order": selection_order,
                    "rollout_id": int(rollout_id),
                    "seed": panel_seed(
                        panel_index=panel_index,
                        selection_order=selection_order,
                        rollout_id=rollout_id,
                    ),
                    "prompt_ref": case_id,
                }
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    finally:
        if handle is not None:
            handle.close()
    return shards


def prepare_vllm_shared_panel_lane(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
    artifact: str,
    cohort_root: Path,
    workspace_root: Path,
    limit: int | None = None,
    request_window_size: int = 4096,
    verify_model_hashes: bool = True,
    restart: bool = False,
) -> Path:
    """Prepare four frozen v1.1 shared-panel workloads for one vLLM engine."""

    if limit is not None and int(limit) < 1:
        raise ValueError("limit must be positive")
    if int(request_window_size) < 1:
        raise ValueError("request_window_size must be positive")

    project_root = Path(project_root).resolve()
    model_root = _resolve(project_root, model_root)
    cohort_root = _resolve(project_root, cohort_root)
    workspace_root = Path(workspace_root).resolve()
    if restart and workspace_root.exists():
        shutil.rmtree(workspace_root)
    workspace_root.mkdir(parents=True, exist_ok=True)

    lock, panel_manifests = verify_v1_1_cohort_set(cohort_root)
    model = prepare_vllm_model_view(
        project_root=project_root,
        model_root=model_root,
        model_run=str(model_run),
        artifact=str(artifact),
        output_root=workspace_root,
        verify_hashes=verify_model_hashes,
    )
    run_root = resolve_run_root(model_root, str(model_run))
    metadata = load_run_metadata(run_root, verify_hashes=verify_model_hashes)
    artifact_ref = resolve_artifact(run_root, str(artifact))
    model["artifact_step"] = int(artifact_ref.step)
    model["model_root"] = str(model_root)

    vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
    vocabulary.require_tokens(
        {"[PAD]", "[TIMELINE_END]", "[DEATH]", "[PATIENT_SEPARATOR]"}
    )
    vocabulary_entries = [
        {
            "token_id": int(entry.token_id),
            "token": str(entry.token),
            "category": str(entry.category),
        }
        for entry in vocabulary.entries
    ]
    time_buckets = [
        {
            "token": bucket.token,
            "token_id": int(vocabulary.token_id(bucket.token)),
            "lower_seconds": int(bucket.lower_seconds),
            "upper_seconds": int(bucket.upper_seconds),
        }
        for bucket in SEEK_TIME_BUCKETS
    ]
    terminal_ids = {
        "timeline_end": int(vocabulary.token_id("[TIMELINE_END]")),
        "death": int(vocabulary.token_id("[DEATH]")),
        "patient_separator": int(vocabulary.token_id("[PATIENT_SEPARATOR]")),
    }

    tasks: list[dict[str, Any]] = []
    for panel_index, panel in enumerate(PANEL_ORDER):
        manifest = panel_manifests[panel]
        panel_root = cohort_root / panel
        frozen_vocab_sha = str((manifest.get("vocabulary") or {}).get("sha256") or "")
        if frozen_vocab_sha and frozen_vocab_sha != str(vocabulary.source_sha256):
            raise ValueError(
                f"{panel}: frozen cohort vocabulary {frozen_vocab_sha} does not match "
                f"model-run vocabulary {vocabulary.source_sha256}"
            )

        cases = _load_panel_cases(panel_root, manifest)
        source_case_count = len(cases)
        if limit is not None:
            cases = cases[: int(limit)]
        horizons = LONG_HORIZONS_DAYS if panel == "long_term_shared" else SHORT_HORIZONS_DAYS
        maximum_horizon = max(horizons)
        max_new_tokens = (
            LONG_MAX_NEW_TOKENS if panel == "long_term_shared" else SHORT_MAX_NEW_TOKENS
        )

        task_workspace = workspace_root / "tasks" / panel
        workload_root = task_workspace / "workloads"
        generated_root = task_workspace / "generated"
        prompt_table = task_workspace / "prompts.jsonl"
        _write_prompt_table(prompt_table, cases)
        shards = _write_request_shards(
            panel=panel,
            panel_index=panel_index,
            cases=cases,
            rollout_count=ROLLOUTS_PER_CASE,
            request_window_size=int(request_window_size),
            workload_root=workload_root,
            generated_root=generated_root,
        )
        request_count = len(cases) * ROLLOUTS_PER_CASE

        tasks.append(
            {
                "task": ENGINE_TASK,
                "panel": panel,
                "cohort": {
                    "identity": str(manifest["panel_identity"]),
                    "path": str(panel_root),
                    "case_count": len(cases),
                    "source_case_count": source_case_count,
                },
                "sampling": {
                    "num_rollouts": ROLLOUTS_PER_CASE,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": True,
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "top_k": TOP_K,
                    "repetition_penalty": REPETITION_PENALTY,
                    "base_seed": BASE_SEED,
                    "context_policy": CONTEXT_POLICY,
                    "scientific_chunk_new_tokens": 128,
                    "seed_policy": V1_1_SEED_POLICY,
                },
                "semantics": {
                    # Shared trajectories stop only at the maximum time horizon
                    # or a terminal patient event. No disease outcome is a stop.
                    "horizon_days": int(maximum_horizon),
                    "horizons_days": list(horizons),
                    "outcome_code_prefixes": [],
                    "outcome_exact_codes": [],
                    "outcome_trigger_token_ids": [],
                    "terminal_token_ids": terminal_ids,
                    "time_buckets": time_buckets,
                    "vocabulary_entries": vocabulary_entries,
                },
                "prompt_table": str(prompt_table),
                "workload": {
                    "request_count": request_count,
                    "request_window_size": int(request_window_size),
                    "shards": shards,
                },
                "task_result": str(task_workspace / "task_result.json"),
            }
        )

    lane_manifest = {
        "format_version": V1_1_LANE_FORMAT,
        "benchmark": {
            "name": V1_1_BENCHMARK,
            "cohort_set": str(cohort_root / "cohort_set_manifest.json"),
            "cohort_set_sha256": _sha256(cohort_root / "cohort_set_manifest.json"),
        },
        "model": {
            **model,
            "run_identity": str(metadata.run_identity),
            "vocabulary_identity": str(vocabulary.source_sha256),
        },
        "base_seed": BASE_SEED,
        "limit": None if limit is None else int(limit),
        "request_window_size": int(request_window_size),
        "seed_policy": V1_1_SEED_POLICY,
        "cohort_lock": lock,
        "tasks": tasks,
        "workspace_root": str(workspace_root),
        "lane_result": str(workspace_root / "lane_result.json"),
    }
    manifest_path = workspace_root / "lane_manifest.json"
    _atomic_json(manifest_path, lane_manifest)
    return manifest_path
