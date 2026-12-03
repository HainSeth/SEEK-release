"""Normal-environment preparation/materialization for the vLLM future lane."""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from seek.evaluation.batched_future_rollout import _concat_parquets
from seek.evaluation.benchmark import load_benchmark_spec
from seek.evaluation.future_cohort import (
    load_future_forecast_cohort,
    normalize_clinical_code,
)
from seek.evaluation.future_rollout import (
    FUTURE_ROLLOUT_FORMAT_VERSION,
)
from seek.inference.artifacts import load_run_metadata, resolve_run_root
from seek.inference.parsing import parse_timeline
from seek.inference.vllm_qualification import prepare_vllm_model_view
from seek.inference.vocabulary import SeekVocabulary
from seek.tokenization.core import SEEK_TIME_BUCKETS

TASK_ORDER = ("next_encounter", "short_horizon", "disease_risk")
VLLM_FUTURE_LANE_FORMAT_VERSION = "seek-vllm-future-lane-v1"
VLLM_FUTURE_BACKEND = "vllm-blockwise-prefix-cache-v1"
VLLM_FUTURE_SEED_POLICY = (
    "base_seed + case_index * num_rollouts + rollout_id; "
    "continuation adds segment_index * 1000003"
)


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _canonical_code(value: str) -> str:
    normalized = normalize_clinical_code(str(value))
    return str(value) if normalized is None else str(normalized[1])


def _outcome_trigger_ids(
    *,
    vocabulary: SeekVocabulary,
    prefixes: list[str],
) -> list[int]:
    result: set[int] = set()
    for prefix in prefixes:
        if not prefix.startswith("ICD10CM//"):
            continue
        suffix = prefix.removeprefix("ICD10CM//")
        if len(suffix) < 3:
            continue
        token = f"ICD10CM//1-3//{suffix[:3]}"
        try:
            result.add(int(vocabulary.token_id(token)))
        except KeyError:
            pass
    return sorted(result)


def prepare_vllm_future_lane(
    *,
    project_root: Path,
    spec_path: Path,
    model_root: Path,
    model_run: str,
    artifact: str,
    workspace_root: Path,
    canonical_future_root: Path,
    limit: int | None = None,
    request_window_size: int = 4096,
    verify_hashes: bool = True,
    restart: bool = False,
) -> Path:
    """Freeze all three future workloads for one persistent vLLM engine."""

    if limit is not None and int(limit) < 1:
        raise ValueError("limit must be positive")
    if int(request_window_size) < 1:
        raise ValueError("request_window_size must be positive")

    project_root = Path(project_root).resolve()
    workspace_root = Path(workspace_root).resolve()
    canonical_future_root = Path(canonical_future_root).resolve()
    if restart and workspace_root.exists():
        shutil.rmtree(workspace_root)
    workspace_root.mkdir(parents=True, exist_ok=True)

    spec = load_benchmark_spec(Path(spec_path).resolve())
    common = dict(spec["future_forecasting"]["common_generation"])
    if not bool(common.get("do_sample", True)):
        raise ValueError("vLLM future lane currently requires sampled generation")
    if str(common.get("context_policy")) != "left":
        raise ValueError("vLLM future lane currently requires left context policy")

    model = prepare_vllm_model_view(
        project_root=project_root,
        model_root=Path(model_root),
        model_run=str(model_run),
        artifact=str(artifact),
        output_root=workspace_root,
        verify_hashes=verify_hashes,
    )
    run_root = resolve_run_root(_resolve(project_root, model_root), model_run)
    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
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

    rollout_count = int(common["num_rollouts"])
    base_seed = int(common["base_seed"])
    tasks: list[dict[str, Any]] = []
    for task_name in TASK_ORDER:
        cfg = dict(spec["future_forecasting"][task_name])
        cohort_root = _resolve(project_root, cfg["cohort"]["path"])
        cohort_manifest, cases, _ = load_future_forecast_cohort(cohort_root)
        if str(cohort_manifest.get("task")) != task_name:
            raise ValueError(
                f"Frozen cohort task mismatch for {task_name}: "
                f"{cohort_manifest.get('task')}"
            )
        if limit is not None:
            cases = cases[: int(limit)]

        parameters = dict(cohort_manifest.get("parameters") or {})
        horizons = [int(value) for value in parameters.get("horizons_days", [])]
        horizon_days = None if task_name == "next_encounter" else max(horizons)
        outcome_prefixes = [
            _canonical_code(str(value))
            for value in parameters.get("outcome_code_prefixes", []) or []
        ]
        outcome_exact_codes = [
            _canonical_code(str(value))
            for value in parameters.get("outcome_exact_codes", []) or []
        ]

        task_workspace = workspace_root / "tasks" / task_name
        workload_root = task_workspace / "workloads"
        workload_root.mkdir(parents=True, exist_ok=True)
        units: list[dict[str, Any]] = []
        for case_index, case in enumerate(cases):
            prompt = [int(value) for value in case["prompt_token_ids"]]
            case_id = str(case["evaluation_case_id"])
            for rollout_id in range(rollout_count):
                units.append(
                    {
                        "request_id": f"{case_id}::{rollout_id}",
                        "evaluation_case_id": case_id,
                        "subject_id": int(case["subject_id"]),
                        "selection_order": int(case["selection_order"]),
                        "rollout_id": int(rollout_id),
                        "seed": int(
                            base_seed
                            + case_index * rollout_count
                            + rollout_id
                        ),
                        "prompt_token_ids": prompt,
                    }
                )

        shard_count = math.ceil(len(units) / int(request_window_size)) if units else 0
        shards: list[dict[str, Any]] = []
        for shard_index in range(shard_count):
            start = shard_index * int(request_window_size)
            stop = min(len(units), start + int(request_window_size))
            workload_path = workload_root / f"shard-{shard_index:05d}.jsonl"
            with workload_path.open("w", encoding="utf-8") as handle:
                for row in units[start:stop]:
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            shard_root = task_workspace / "generated" / f"shard-{shard_index:05d}"
            shards.append(
                {
                    "shard_index": int(shard_index),
                    "unit_start": int(start),
                    "unit_stop": int(stop),
                    "request_count": int(stop - start),
                    "path": str(workload_path),
                    "raw_rollouts": str(shard_root / "raw_rollouts.jsonl"),
                    "result": str(shard_root / "result.json"),
                }
            )

        task_manifest = {
            "task": task_name,
            "cohort": {
                "name": str(cohort_manifest["name"]),
                "identity": str(cohort_manifest["cohort_identity"]),
                "path": str(cohort_root),
                "case_count": len(cases),
                "source_case_count": int(cohort_manifest["case_count"]),
            },
            "sampling": {
                "num_rollouts": rollout_count,
                "max_new_tokens": int(cfg["rollout"]["max_new_tokens"]),
                "do_sample": True,
                "temperature": float(common["temperature"]),
                "top_p": float(common["top_p"]),
                "top_k": int(common["top_k"]),
                "repetition_penalty": float(common["repetition_penalty"]),
                "base_seed": base_seed,
                "context_policy": str(common["context_policy"]),
                "scientific_chunk_new_tokens": int(common["chunk_new_tokens"]),
                "seed_policy": VLLM_FUTURE_SEED_POLICY,
            },
            "semantics": {
                "horizon_days": horizon_days,
                "horizons_days": horizons,
                "outcome_code_prefixes": outcome_prefixes,
                "outcome_exact_codes": outcome_exact_codes,
                "outcome_trigger_token_ids": _outcome_trigger_ids(
                    vocabulary=vocabulary,
                    prefixes=outcome_prefixes,
                ),
                "terminal_token_ids": terminal_ids,
                "time_buckets": time_buckets,
                "vocabulary_entries": vocabulary_entries,
            },
            "workload": {
                "request_count": len(units),
                "request_window_size": int(request_window_size),
                "shards": shards,
            },
            "task_result": str(task_workspace / "task_result.json"),
            "canonical_output_root": str(
                canonical_future_root / str(cohort_manifest["name"])
            ),
        }
        tasks.append(task_manifest)

    manifest = {
        "format_version": VLLM_FUTURE_LANE_FORMAT_VERSION,
        "benchmark": {
            "name": str(spec["benchmark"]["name"]),
            "protocol_version": str(spec["benchmark"]["protocol_version"]),
            "spec": str(Path(spec_path).resolve()),
        },
        "model": {
            **model,
            "run_identity": str(metadata.run_identity),
            "vocabulary_identity": str(vocabulary.source_sha256),
        },
        "base_seed": base_seed,
        "limit": None if limit is None else int(limit),
        "request_window_size": int(request_window_size),
        "tasks": tasks,
        "workspace_root": str(workspace_root),
        "canonical_future_root": str(canonical_future_root),
        "lane_result": str(workspace_root / "lane_result.json"),
    }
    manifest_path = workspace_root / "lane_manifest.json"
    _atomic_json(manifest_path, manifest)
    return manifest_path


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(dict(json.loads(line)))
    return rows


def _event_rows_for_raw(
    *,
    raw: Mapping[str, Any],
    task: str,
    vocabulary: SeekVocabulary,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    generated = tuple(int(value) for value in raw["generated_token_ids"])
    parsed = parse_timeline(generated, vocabulary=vocabulary, mode="prompt")
    events: list[dict[str, Any]] = []
    for event in parsed.events:
        normalized = normalize_clinical_code(event.code)
        canonical = event.code if normalized is None else normalized[1]
        events.append(
            {
                "evaluation_case_id": str(raw["evaluation_case_id"]),
                "rollout_id": int(raw["rollout_id"]),
                "task": task,
                "event_index": int(event.event_index),
                "event_type": str(event.event_type),
                "code": str(canonical),
                "value": None if event.value is None else str(event.value),
                "relative_elapsed_seconds": max(
                    0.0, float(event.elapsed_representative_seconds)
                ),
                "is_valid": bool(event.is_valid),
                "validation_errors": list(event.validation_errors),
            }
        )

    next_start = next(
        (
            row
            for row in events
            if row["event_type"] == "encounter_start" and row["is_valid"]
        ),
        None,
    )
    death = next(
        (row for row in events if row["event_type"] == "death" and row["is_valid"]),
        None,
    )
    rollout = {
        "evaluation_case_id": str(raw["evaluation_case_id"]),
        "subject_id": int(raw["subject_id"]),
        "selection_order": int(raw["selection_order"]),
        "task": task,
        "rollout_id": int(raw["rollout_id"]),
        "seed": int(raw["seed"]),
        "generated_token_ids": list(generated),
        "generated_token_count": len(generated),
        "stop_reason": str(raw["stop_reason"]),
        "reached_requested_stop": bool(raw["reached_requested_stop"]),
        "covered_representative_seconds": float(
            raw.get("covered_representative_seconds") or 0.0
        ),
        "covered_representative_days": float(
            raw.get("covered_representative_days") or 0.0
        ),
        "logical_prompt_token_count": int(raw["logical_prompt_token_count"]),
        "prompt_tokens_removed_max": int(raw["prompt_tokens_removed_max"]),
        "used_sliding_window": bool(raw["used_sliding_window"]),
        "wall_seconds": float(raw["wall_seconds"]),
        "predicted_next_encounter_type": (
            None
            if next_start is None
            else str(next_start["code"]).removeprefix("ENCOUNTER_START//")
        ),
        "predicted_next_delay_days": (
            None
            if next_start is None
            else float(next_start["relative_elapsed_seconds"]) / 86400.0
        ),
        "death_before_requested_boundary": death is not None,
        "vllm_model_generated_token_count": int(
            raw.get("model_generated_token_count") or len(generated)
        ),
        "vllm_semantic_trimmed_token_count": int(
            raw.get("semantic_trimmed_token_count") or 0
        ),
        "vllm_segment_count": int(raw.get("segment_count") or 1),
    }
    return rollout, events


def _compact_disease_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    generated = [int(value) for value in raw["generated_token_ids"]]
    return {
        "evaluation_case_id": str(raw["evaluation_case_id"]),
        "subject_id": int(raw["subject_id"]),
        "selection_order": int(raw["selection_order"]),
        "task": "disease_risk",
        "rollout_id": int(raw["rollout_id"]),
        "seed": int(raw["seed"]),
        "generated_token_ids": generated,
        "generated_token_count": len(generated),
        "stop_reason": str(raw["stop_reason"]),
        "reached_requested_stop": bool(raw["reached_requested_stop"]),
        "covered_representative_seconds": float(
            raw.get("covered_representative_seconds") or 0.0
        ),
        "covered_representative_days": float(
            raw.get("covered_representative_days") or 0.0
        ),
        "logical_prompt_token_count": int(raw["logical_prompt_token_count"]),
        "prompt_tokens_removed_max": int(raw["prompt_tokens_removed_max"]),
        "used_sliding_window": bool(raw["used_sliding_window"]),
        "wall_seconds": float(raw["wall_seconds"]),
        "predicted_next_encounter_type": None,
        "predicted_next_delay_days": None,
        "death_before_requested_boundary": str(raw["stop_reason"])
        == "death_before_horizon",
        "vllm_model_generated_token_count": int(
            raw.get("model_generated_token_count") or len(generated)
        ),
        "vllm_semantic_trimmed_token_count": int(
            raw.get("semantic_trimmed_token_count") or 0
        ),
        "vllm_segment_count": int(raw.get("segment_count") or 1),
    }


def materialize_vllm_future_lane(
    *,
    manifest_path: Path,
    verify_hashes: bool = True,
    restart: bool = False,
) -> dict[str, Path]:
    """Convert vLLM raw shard outputs into canonical future-rollout artifacts."""

    import polars as pl

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    project_root = Path(manifest["benchmark"]["spec"]).resolve().parents[2]
    model = dict(manifest["model"])
    run_root = resolve_run_root(project_root / "models/foundation", model["run_name"])
    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
    vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
    lane_result = json.loads(Path(manifest["lane_result"]).read_text(encoding="utf-8"))
    lane_task_results = {
        str(row["task"]): dict(row) for row in lane_result.get("tasks", [])
    }

    markers: dict[str, Path] = {}
    for task_manifest in manifest["tasks"]:
        task = str(task_manifest["task"])
        task_result = lane_task_results.get(task)
        if task_result is None:
            raise ValueError(f"Missing vLLM lane result for task: {task}")
        output_root = Path(task_manifest["canonical_output_root"]).resolve()
        if restart and output_root.exists():
            shutil.rmtree(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        parts_root = output_root / "parts"
        parts_root.mkdir(parents=True, exist_ok=True)

        rollout_parts: list[Path] = []
        event_parts: list[Path] = []
        rollout_count = 0
        event_count = 0
        stop_counts: Counter[str] = Counter()
        for shard in task_result["shards"]:
            shard_index = int(shard["shard_index"])
            raw_rows = _load_jsonl(Path(shard["raw_rollouts"]))
            rollout_rows: list[dict[str, Any]] = []
            event_rows: list[dict[str, Any]] = []
            for raw in raw_rows:
                if task == "disease_risk":
                    rollout = _compact_disease_row(raw)
                    events: list[dict[str, Any]] = []
                else:
                    rollout, events = _event_rows_for_raw(
                        raw=raw,
                        task=task,
                        vocabulary=vocabulary,
                    )
                rollout_rows.append(rollout)
                event_rows.extend(events)
                stop_counts[str(rollout["stop_reason"])] += 1

            part_root = parts_root / f"window-{shard_index:05d}"
            part_root.mkdir(parents=True, exist_ok=True)
            rollout_path = part_root / "future_rollouts.parquet"
            pl.DataFrame(rollout_rows, infer_schema_length=None).write_parquet(
                rollout_path,
                compression="zstd",
                statistics=True,
            )
            rollout_parts.append(rollout_path)
            rollout_count += len(rollout_rows)
            if event_rows:
                event_path = part_root / "future_events.parquet"
                pl.DataFrame(event_rows, infer_schema_length=None).write_parquet(
                    event_path,
                    compression="zstd",
                    statistics=True,
                )
                event_parts.append(event_path)
                event_count += len(event_rows)

        rollout_path = output_root / "future_rollouts.parquet"
        event_path = output_root / "future_events.parquet"
        _concat_parquets(rollout_parts, rollout_path)
        if event_parts:
            _concat_parquets(event_parts, event_path)
        else:
            pl.DataFrame(
                {"evaluation_case_id": [], "rollout_id": []}
            ).write_parquet(event_path, compression="zstd")

        sampling = dict(task_manifest["sampling"])
        sampling_manifest = {
            "num_rollouts": int(sampling["num_rollouts"]),
            "max_new_tokens": int(sampling["max_new_tokens"]),
            "do_sample": True,
            "temperature": float(sampling["temperature"]),
            "top_p": float(sampling["top_p"]),
            "top_k": int(sampling["top_k"]),
            "repetition_penalty": float(sampling["repetition_penalty"]),
            "base_seed": int(sampling["base_seed"]),
            "context_policy": str(sampling["context_policy"]),
            "chunk_new_tokens": int(sampling["scientific_chunk_new_tokens"]),
            "time_horizon_convention": "SEEK time-bucket representative seconds",
            "sliding_context": True,
            "disease_outcome_early_stop": task == "disease_risk",
            "backend": VLLM_FUTURE_BACKEND,
            "seed_policy": str(sampling["seed_policy"]),
        }
        result_manifest = {
            "format_version": FUTURE_ROLLOUT_FORMAT_VERSION,
            "task": task,
            "cohort": dict(task_manifest["cohort"]),
            "run_name": str(model["run_name"]),
            "run_identity": str(model["run_identity"]),
            "artifact_name": str(model["artifact"]),
            "artifact_step": int(model.get("artifact_step") or 0),
            "sampling": sampling_manifest,
            "execution": {
                "backend": VLLM_FUTURE_BACKEND,
                "vllm_version": lane_result.get("vllm_version"),
                "torch_version": lane_result.get("torch_version"),
                "cuda_runtime": lane_result.get("cuda_runtime"),
                "gpu": lane_result.get("gpu"),
                "prefix_caching": lane_result.get("prefix_caching"),
                "block_tokens": lane_result.get("block_tokens"),
                "max_num_seqs": lane_result.get("max_num_seqs"),
                "gpu_memory_utilization": lane_result.get("gpu_memory_utilization"),
            },
            "runtime_seconds": float(task_result.get("generation_seconds") or 0.0),
            "invocation_runtime_seconds": float(
                task_result.get("generation_seconds") or 0.0
            ),
            "cohort_outcome_rows": None,
            "work": {
                "generation_engine": VLLM_FUTURE_BACKEND,
                "request_window_size": int(manifest["request_window_size"]),
                "window_count": len(task_result["shards"]),
                "stop_reason_counts": dict(sorted(stop_counts.items())),
            },
            "rollout_count": int(rollout_count),
            "event_count": int(event_count),
            "files": {
                "rollouts": rollout_path.name,
                "events": event_path.name,
            },
        }
        marker = output_root / "future_rollout_manifest.json"
        _atomic_json(marker, result_manifest)
        markers[task] = marker

    return markers
