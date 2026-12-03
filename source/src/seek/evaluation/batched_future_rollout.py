"""High-throughput, resumable future rollouts using SEEK batched generation.

This module intentionally leaves the locked Evaluation v1.0.1 protocol unchanged.
It changes only the execution backend.  Generation is checkpointed in deterministic
windows so long runs can resume without the very large JSON journals used by the
legacy per-rollout path.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.evaluation.future_cohort import (
    load_future_forecast_cohort,
    normalize_clinical_code,
)
from seek.evaluation.future_rollout import (
    FUTURE_ROLLOUT_FORMAT_VERSION,
    _disease_outcome_match,
    _horizon_match,
    _next_encounter_match,
    _sampling_manifest,
    generated_elapsed_seconds,
)
from seek.evaluation.progress import ProgressReporter
from seek.inference.batched_generation import (
    GenerationRequest,
    GenerationResult,
    generate_chunked_batch,
)
from seek.inference.loading import SeekModelBundle
from seek.inference.parsing import parse_timeline
from seek.inference.schemas import RolloutSamplingConfig

BATCHED_FUTURE_EXECUTION_VERSION = "seek-batched-future-v1"
BATCHED_WINDOW_FORMAT_VERSION = "seek-batched-future-window-v1"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def batched_execution_metadata(
    bundle: SeekModelBundle,
    *,
    generation_batch_size: int,
    generation_window_size: int,
) -> dict[str, Any]:
    """Execution settings that can alter sampled trajectories."""

    import torch

    metadata = dict(bundle.execution_metadata)
    accelerator_model = None
    if bundle.device.type == "cuda":
        index = bundle.device.index
        if index is None:
            index = torch.cuda.current_device()
        accelerator_model = torch.cuda.get_device_name(index)
    elif bundle.device.type == "mps":
        accelerator_model = "Apple MPS"
    elif bundle.device.type == "cpu":
        accelerator_model = "CPU"
    metadata.update(
        {
            "generation_engine": BATCHED_FUTURE_EXECUTION_VERSION,
            "generation_batch_size": int(generation_batch_size),
            "generation_window_size": int(generation_window_size),
            "accelerator_model": accelerator_model,
            "torch_version": str(torch.__version__),
            "transformers_version": _package_version("transformers"),
            "cuda_runtime": None if torch.version.cuda is None else str(torch.version.cuda),
        }
    )
    return metadata


def _window_root(root: Path, index: int) -> Path:
    return root / "parts" / f"window-{int(index):05d}"


def _window_manifest_path(root: Path, index: int) -> Path:
    return _window_root(root, index) / "window_manifest.json"


def _event_rows(
    generated_token_ids: Sequence[int],
    *,
    vocabulary: Any,
) -> list[dict[str, Any]]:
    parsed = parse_timeline(
        tuple(int(value) for value in generated_token_ids),
        vocabulary=vocabulary,
        mode="prompt",
    )
    rows: list[dict[str, Any]] = []
    for event in parsed.events:
        normalized = normalize_clinical_code(event.code)
        code = event.code if normalized is None else normalized[1]
        rows.append(
            {
                "event_index": int(event.event_index),
                "event_type": str(event.event_type),
                "code": str(code),
                "value": None if event.value is None else str(event.value),
                "relative_elapsed_seconds": max(
                    0.0, float(event.elapsed_representative_seconds)
                ),
                "is_valid": bool(event.is_valid),
                "validation_errors": list(event.validation_errors),
            }
        )
    return rows


def _result_payload(
    result: GenerationResult,
    *,
    case: Mapping[str, Any],
    task: str,
    vocabulary: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    generated = tuple(int(value) for value in result.generated_token_ids)
    covered_seconds = generated_elapsed_seconds(generated, vocabulary=vocabulary)
    events = _event_rows(generated, vocabulary=vocabulary)
    next_start = next(
        (
            row
            for row in events
            if row["event_type"] == "encounter_start" and row["is_valid"]
        ),
        None,
    )
    death = next(
        (
            row
            for row in events
            if row["event_type"] == "death" and row["is_valid"]
        ),
        None,
    )
    case_id, rollout_id = result.request_id
    rollout = {
        "evaluation_case_id": str(case_id),
        "subject_id": int(case["subject_id"]),
        "selection_order": int(case["selection_order"]),
        "task": str(task),
        "rollout_id": int(rollout_id),
        "seed": int(result.seed),
        "generated_token_count": len(generated),
        "stop_reason": str(result.stop_reason),
        "reached_requested_stop": bool(result.reached_requested_stop),
        "covered_representative_seconds": float(covered_seconds),
        "covered_representative_days": float(covered_seconds) / 86400.0,
        "logical_prompt_token_count": len(case["prompt_token_ids"]),
        "prompt_tokens_removed_max": int(result.prompt_tokens_removed_max),
        "used_sliding_window": bool(result.used_sliding_window),
        # In batched execution this is active-batch participation time, not an
        # exclusive single-trajectory runtime. It remains non-scientific metadata.
        "wall_seconds": float(result.elapsed_seconds),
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
        "generated_token_ids": list(generated),
    }
    event_rows = [
        {
            "evaluation_case_id": str(case_id),
            "rollout_id": int(rollout_id),
            "task": str(task),
            **event,
        }
        for event in events
    ]
    return rollout, event_rows


def _write_window(
    root: Path,
    index: int,
    *,
    rollout_rows: Sequence[Mapping[str, Any]],
    event_rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> None:
    import polars as pl

    window = _window_root(root, index)
    window.mkdir(parents=True, exist_ok=True)
    rollout_path = window / "future_rollouts.parquet"
    event_path = window / "future_events.parquet"
    pl.DataFrame(list(rollout_rows), infer_schema_length=None).write_parquet(
        rollout_path, compression="zstd", statistics=True
    )
    if event_rows:
        pl.DataFrame(list(event_rows), infer_schema_length=None).write_parquet(
            event_path, compression="zstd", statistics=True
        )
    else:
        pl.DataFrame(
            {
                "evaluation_case_id": [],
                "rollout_id": [],
                "task": [],
                "event_index": [],
                "event_type": [],
                "code": [],
                "value": [],
                "relative_elapsed_seconds": [],
                "is_valid": [],
                "validation_errors": [],
            }
        ).write_parquet(event_path, compression="zstd")
    payload = dict(manifest)
    payload.update(
        {
            "rollout_count": len(rollout_rows),
            "event_count": len(event_rows),
            "files": {
                "rollouts": rollout_path.name,
                "events": event_path.name,
            },
        }
    )
    _atomic_write_json(_window_manifest_path(root, index), payload)


def _concat_parquets(paths: Sequence[Path], output_path: Path) -> None:
    """Concatenate Parquet parts with bounded memory."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    if not paths:
        raise ValueError("No Parquet parts to concatenate")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for path in paths:
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=65536):
                if writer is None:
                    writer = pq.ParquetWriter(
                        output_path,
                        batch.schema,
                        compression="zstd",
                    )
                writer.write_table(pa.Table.from_batches([batch]))
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        # Every part was physically empty. Preserve the first part schema.
        table = pq.read_table(paths[0])
        pq.write_table(table, output_path, compression="zstd")


def run_batched_future_forecast_rollouts(
    *,
    bundle: SeekModelBundle,
    cohort_root: Path,
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    generation_batch_size: int,
    generation_window_size: int = 2048,
    limit: int | None = None,
    progress: ProgressReporter | None = None,
    output_root: Path,
    restart: bool = False,
) -> dict[str, Any]:
    """Generate canonical future-rollout artifacts with resumable batch windows."""

    if generation_batch_size < 1:
        raise ValueError("generation_batch_size must be positive")
    if generation_window_size < generation_batch_size:
        raise ValueError("generation_window_size must be >= generation_batch_size")
    if chunk_new_tokens < 1:
        raise ValueError("chunk_new_tokens must be positive")

    root = Path(output_root).resolve()
    if restart and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:limit]

    task = str(cohort_manifest["task"])
    parameters = cohort_manifest.get("parameters") or {}
    horizons = [int(value) for value in parameters.get("horizons_days", [])]
    max_horizon = max(horizons) if horizons else None
    horizon_seconds = None if max_horizon is None else float(max_horizon) * 86400.0
    outcome_prefixes = tuple(
        str(value) for value in parameters.get("outcome_code_prefixes", []) or []
    )
    outcome_exact_codes = tuple(
        str(value) for value in parameters.get("outcome_exact_codes", []) or []
    )

    sampling_manifest = _sampling_manifest(
        sampling,
        chunk_new_tokens=chunk_new_tokens,
        task=task,
    )
    execution = batched_execution_metadata(
        bundle,
        generation_batch_size=generation_batch_size,
        generation_window_size=generation_window_size,
    )

    state = {
        "format_version": BATCHED_FUTURE_EXECUTION_VERSION,
        "task": task,
        "cohort_name": cohort_manifest["name"],
        "cohort_identity": cohort_manifest["cohort_identity"],
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "sampling": sampling_manifest,
        "execution": execution,
        "limit": None if limit is None else int(limit),
    }
    state_path = root / "batched_rollout_state.json"
    if state_path.exists():
        observed = json.loads(state_path.read_text(encoding="utf-8"))
        mismatches = [
            key
            for key, value in state.items()
            if observed.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                "Existing batched rollout output is incompatible with this invocation: "
                + ", ".join(mismatches)
            )
    else:
        _atomic_write_json(state_path, state)

    units: list[tuple[dict[str, Any], int]] = []
    for case in cases:
        for rollout_id in range(int(sampling.num_rollouts)):
            units.append((case, rollout_id))
    window_count = math.ceil(len(units) / generation_window_size) if units else 0

    def matcher(request: GenerationRequest, generated: tuple[int, ...]):
        if task == "next_encounter":
            return _next_encounter_match(generated, vocabulary=bundle.vocabulary)
        if horizon_seconds is None:
            raise ValueError(f"{task} requires a horizon")
        horizon_match = _horizon_match(
            generated,
            vocabulary=bundle.vocabulary,
            horizon_seconds=horizon_seconds,
        )
        if task != "disease_risk":
            return horizon_match
        outcome_match = _disease_outcome_match(
            generated_token_ids=generated,
            vocabulary=bundle.vocabulary,
            outcome_prefixes=outcome_prefixes,
            outcome_exact_codes=outcome_exact_codes,
            horizon_seconds=horizon_seconds,
        )
        candidates = [
            value for value in (horizon_match, outcome_match) if value is not None
        ]
        return min(candidates, key=lambda value: value[0]) if candidates else None

    completed_units = 0
    reused_windows = 0
    runtime_current = 0.0
    if progress is not None:
        progress.reset(label=f"future-rollout/{task}/batched")

    for window_index in range(window_count):
        start = window_index * generation_window_size
        stop = min(len(units), start + generation_window_size)
        window_units = units[start:stop]
        manifest_path = _window_manifest_path(root, window_index)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_keys = (
                BATCHED_WINDOW_FORMAT_VERSION,
                window_index,
                start,
                stop,
                state["cohort_identity"],
                execution,
            )
            observed_keys = (
                manifest.get("format_version"),
                manifest.get("window_index"),
                manifest.get("unit_start"),
                manifest.get("unit_stop"),
                manifest.get("cohort_identity"),
                manifest.get("execution"),
            )
            if observed_keys != expected_keys:
                raise ValueError(f"Incompatible completed generation window: {manifest_path}")
            completed_units += len(window_units)
            reused_windows += 1
            if progress is not None:
                progress.progress(
                    completed_units,
                    len(units),
                    message=f"reused window {window_index + 1}/{window_count}",
                )
            continue

        case_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        requests: list[GenerationRequest] = []
        for case, rollout_id in window_units:
            key = (str(case["evaluation_case_id"]), int(rollout_id))
            case_by_key[key] = case
            requests.append(
                GenerationRequest(
                    request_id=key,
                    prompt_token_ids=tuple(int(value) for value in case["prompt_token_ids"]),
                    seed=int(sampling.base_seed) + int(rollout_id),
                )
            )

        started = time.perf_counter()
        results = generate_chunked_batch(
            bundle=bundle,
            requests=requests,
            config=sampling,
            chunk_new_tokens=chunk_new_tokens,
            batch_size=generation_batch_size,
            matcher=matcher,
        )
        window_runtime = time.perf_counter() - started
        runtime_current += window_runtime

        rollout_rows: list[dict[str, Any]] = []
        event_rows: list[dict[str, Any]] = []
        for result in results:
            case = case_by_key[result.request_id]
            rollout, events = _result_payload(
                result,
                case=case,
                task=task,
                vocabulary=bundle.vocabulary,
            )
            rollout_rows.append(rollout)
            event_rows.extend(events)
        if len(rollout_rows) != len(window_units):
            raise RuntimeError(
                f"Generation window {window_index} returned {len(rollout_rows)} "
                f"rollouts for {len(window_units)} requests"
            )

        _write_window(
            root,
            window_index,
            rollout_rows=rollout_rows,
            event_rows=event_rows,
            manifest={
                "format_version": BATCHED_WINDOW_FORMAT_VERSION,
                "window_index": int(window_index),
                "unit_start": int(start),
                "unit_stop": int(stop),
                "cohort_identity": state["cohort_identity"],
                "execution": execution,
                "runtime_seconds": float(window_runtime),
            },
        )
        completed_units += len(window_units)
        if progress is not None:
            progress.progress(
                completed_units,
                len(units),
                message=f"window {window_index + 1}/{window_count}",
                force=True,
            )

    manifests = [
        json.loads(_window_manifest_path(root, index).read_text(encoding="utf-8"))
        for index in range(window_count)
    ]
    rollout_parts = [
        _window_root(root, index) / manifests[index]["files"]["rollouts"]
        for index in range(window_count)
    ]
    event_parts = [
        _window_root(root, index) / manifests[index]["files"]["events"]
        for index in range(window_count)
    ]
    rollout_path = root / "future_rollouts.parquet"
    event_path = root / "future_events.parquet"
    _concat_parquets(rollout_parts, rollout_path)
    _concat_parquets(event_parts, event_path)

    rollout_count = sum(int(manifest["rollout_count"]) for manifest in manifests)
    event_count = sum(int(manifest["event_count"]) for manifest in manifests)
    total_runtime = sum(float(manifest.get("runtime_seconds") or 0.0) for manifest in manifests)
    final_manifest = {
        "format_version": FUTURE_ROLLOUT_FORMAT_VERSION,
        "task": task,
        "cohort": {
            "name": cohort_manifest["name"],
            "identity": cohort_manifest["cohort_identity"],
            "case_count": len(cases),
            "source_case_count": len(cases),
        },
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "sampling": sampling_manifest,
        "execution": execution,
        "runtime_seconds": float(total_runtime),
        "invocation_runtime_seconds": float(runtime_current),
        "cohort_outcome_rows": len(outcomes),
        "work": {
            "generation_engine": BATCHED_FUTURE_EXECUTION_VERSION,
            "generation_batch_size": int(generation_batch_size),
            "generation_window_size": int(generation_window_size),
            "window_count": int(window_count),
            "reused_windows": int(reused_windows),
        },
        "rollout_count": int(rollout_count),
        "event_count": int(event_count),
        "files": {
            "rollouts": rollout_path.name,
            "events": event_path.name,
        },
    }
    manifest_path = root / "future_rollout_manifest.json"
    _atomic_write_json(manifest_path, final_manifest)
    complete_state = dict(state)
    complete_state.update(
        {
            "status": "complete",
            "window_count": int(window_count),
            "rollout_count": int(rollout_count),
            "event_count": int(event_count),
        }
    )
    _atomic_write_json(state_path, complete_state)
    return {
        "manifest": manifest_path,
        "rollouts": rollout_path,
        "events": event_path,
        "rollout_count": rollout_count,
        "event_count": event_count,
        "runtime_seconds": total_runtime,
        "invocation_runtime_seconds": runtime_current,
        "reused_windows": reused_windows,
    }
