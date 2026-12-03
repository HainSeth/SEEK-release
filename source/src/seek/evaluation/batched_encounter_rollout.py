"""Batched current-encounter rollouts preserving the legacy artifact contract.

The locked encounter-completion benchmark is unchanged. This module changes only
how independent rollout requests are scheduled on an accelerator, then persists
each case through ``write_rollout_artifacts`` so existing evaluation consumers do
not need to know which generation backend produced the samples.
"""

from __future__ import annotations

import gc
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.evaluation.cohort import load_encounter_cohort
from seek.inference.batched_generation import (
    GenerationRequest,
    GenerationResult,
    generate_chunked_batch,
)
from seek.inference.loading import SeekModelBundle
from seek.inference.reuse import rollout_manifest_compatibility_errors
from seek.inference.sampling import encounter_completion_stopping_rule
from seek.inference.schemas import (
    EncounterBoundaryPolicy,
    EncounterCase,
    RawRollout,
    RolloutSamplingConfig,
)
from seek.inference.storage import write_rollout_artifacts

BATCHED_ENCOUNTER_EXECUTION_VERSION = "seek-batched-encounter-v1"
DEFAULT_GENERATION_BATCH_SIZE = 512
DEFAULT_CASE_WINDOW_SIZE = 16


def _slug(value: Any) -> str:
    return "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in str(value)
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def encounter_execution_metadata(
    bundle: SeekModelBundle,
    *,
    generation_batch_size: int,
    case_window_size: int,
) -> dict[str, Any]:
    """Static execution settings used when deciding whether case artifacts match."""

    metadata = dict(bundle.execution_metadata)
    metadata.update(
        {
            "generation_engine": BATCHED_ENCOUNTER_EXECUTION_VERSION,
            "requested_generation_batch_size": int(generation_batch_size),
            "case_window_size": int(case_window_size),
            # The locked encounter protocol uses one 128-token generation call.
            # Keeping one chunk preserves the legacy prompt-truncation semantics.
            "generation_chunks_per_request": 1,
        }
    )
    return metadata


def _request_key(case: EncounterCase, rollout_id: int) -> tuple[str, int]:
    return str(case.evaluation_case_id), int(rollout_id)


def _matcher_for_cases(
    cases: Sequence[EncounterCase],
    *,
    bundle: SeekModelBundle,
    boundary_policy: EncounterBoundaryPolicy,
):
    rules = {
        str(case.evaluation_case_id): encounter_completion_stopping_rule(
            case,
            vocabulary=bundle.vocabulary,
            policy=boundary_policy,
        )
        for case in cases
    }

    def matcher(request: GenerationRequest, generated: tuple[int, ...]):
        case_id = str(request.request_id[0])
        match = rules[case_id].first_match(generated)
        if match is None:
            return None
        terminal_index, stop_reason, _token_id, reached_requested_stop = match
        return terminal_index, stop_reason, reached_requested_stop

    return matcher


def _raw_rollout(case: EncounterCase, result: GenerationResult) -> RawRollout:
    generated = tuple(int(value) for value in result.generated_token_ids)
    prompt_start_index = int(result.prompt_tokens_removed_max)
    prompt_token_count = len(case.prompt_token_ids) - prompt_start_index
    stop_token_id = (
        None
        if not generated or str(result.stop_reason) in {"max_new_tokens", "empty_generation"}
        else int(generated[-1])
    )
    return RawRollout(
        evaluation_case_id=str(case.evaluation_case_id),
        rollout_id=int(result.request_id[1]),
        seed=int(result.seed),
        prompt_token_count=int(prompt_token_count),
        prompt_start_index=prompt_start_index,
        generated_token_ids=generated,
        token_log_probabilities=None,
        stop_reason=str(result.stop_reason),
        stop_token_id=stop_token_id,
        reached_requested_stop=bool(result.reached_requested_stop),
        # Batched timing is active-batch participation time, not exclusive wall
        # time. It is persisted only as non-scientific execution metadata.
        elapsed_seconds=float(result.elapsed_seconds),
    )


def _generate_with_oom_backoff(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    sampling: RolloutSamplingConfig,
    matcher: Any,
    requested_batch_size: int,
) -> tuple[tuple[GenerationResult, ...], int, int]:
    """Retry a whole case window at smaller batch sizes after CUDA OOM."""

    import torch

    batch_size = min(max(1, int(requested_batch_size)), len(requests))
    oom_count = 0
    while True:
        try:
            results = generate_chunked_batch(
                bundle=bundle,
                requests=requests,
                config=sampling,
                # Exactly one chunk preserves legacy prompt sizing and makes the
                # current-encounter backend a scheduling optimization only.
                chunk_new_tokens=int(sampling.max_new_tokens),
                batch_size=batch_size,
                matcher=matcher,
            )
            return results, batch_size, oom_count
        except torch.OutOfMemoryError:
            if bundle.device.type != "cuda" or batch_size <= 1:
                raise
            oom_count += 1
            batch_size = max(1, batch_size // 2)
            gc.collect()
            torch.cuda.empty_cache()


def _compatible_existing(
    *,
    case_root: Path,
    case: EncounterCase,
    bundle: SeekModelBundle,
    sampling: RolloutSamplingConfig,
    boundary_policy: EncounterBoundaryPolicy,
    execution: Mapping[str, Any],
) -> bool:
    manifest_path = case_root / "rollout_manifest.json"
    if not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return not rollout_manifest_compatibility_errors(
        manifest,
        run_name=bundle.run_name,
        artifact_name=bundle.artifact.name,
        evaluation_case_id=case.evaluation_case_id,
        sampling=sampling,
        boundary_policy=str(boundary_policy),
        execution_config=execution,
    )


def run_batched_encounter_cohort(
    *,
    bundle: SeekModelBundle,
    cohort_root: Path,
    sampling: RolloutSamplingConfig,
    boundary_policy: EncounterBoundaryPolicy,
    output_root: Path,
    generation_batch_size: int = DEFAULT_GENERATION_BATCH_SIZE,
    case_window_size: int = DEFAULT_CASE_WINDOW_SIZE,
    limit: int | None = None,
    restart: bool = False,
) -> dict[str, Any]:
    """Generate a frozen encounter cohort in batched case windows.

    ``generation_batch_size`` is a ceiling. If the first difficult window OOMs,
    the resolved smaller size becomes the starting size for all later windows so
    model/hardware-specific memory limits are learned once per invocation.
    """

    if generation_batch_size < 1:
        raise ValueError("generation_batch_size must be positive")
    if case_window_size < 1:
        raise ValueError("case_window_size must be positive")
    if sampling.include_token_log_probabilities:
        raise ValueError("batched encounter generation does not emit token log probabilities")

    root = Path(output_root).resolve()
    if restart and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    cohort_manifest, cases = load_encounter_cohort(cohort_root)
    cases = list(cases)
    if limit is not None:
        if int(limit) < 1:
            raise ValueError("limit must be positive")
        cases = cases[: int(limit)]
    if not cases:
        raise ValueError("The selected encounter cohort contains no cases")

    execution = encounter_execution_metadata(
        bundle,
        generation_batch_size=generation_batch_size,
        case_window_size=case_window_size,
    )
    records: list[dict[str, Any]] = []
    total_oom_retries = 0
    requested_batch_sizes: list[int] = []
    resolved_batch_sizes: list[int] = []
    stable_batch_size = int(generation_batch_size)

    pending: list[EncounterCase] = []
    for case in cases:
        case_root = root / str(case.evaluation_case_id).replace(":", "_")
        if _compatible_existing(
            case_root=case_root,
            case=case,
            bundle=bundle,
            sampling=sampling,
            boundary_policy=boundary_policy,
            execution=execution,
        ):
            existing = json.loads(
                (case_root / "rollout_manifest.json").read_text(encoding="utf-8")
            )
            records.append(
                {
                    "evaluation_case_id": case.evaluation_case_id,
                    "status": "skipped_compatible_existing",
                    "usable_rollouts": existing.get("usable_rollouts"),
                    "requested_rollouts": existing.get("requested_rollouts"),
                    "output_root": str(case_root),
                }
            )
        else:
            pending.append(case)

    for window_start in range(0, len(pending), int(case_window_size)):
        window_cases = pending[window_start : window_start + int(case_window_size)]
        case_by_id = {str(case.evaluation_case_id): case for case in window_cases}
        requests = [
            GenerationRequest(
                request_id=_request_key(case, rollout_id),
                prompt_token_ids=tuple(int(value) for value in case.prompt_token_ids),
                seed=int(sampling.base_seed) + int(rollout_id),
            )
            for case in window_cases
            for rollout_id in range(int(sampling.num_rollouts))
        ]
        matcher = _matcher_for_cases(
            window_cases,
            bundle=bundle,
            boundary_policy=boundary_policy,
        )
        window_requested_batch_size = min(stable_batch_size, len(requests))
        generated, resolved_batch_size, oom_count = _generate_with_oom_backoff(
            bundle=bundle,
            requests=requests,
            sampling=sampling,
            matcher=matcher,
            requested_batch_size=window_requested_batch_size,
        )
        requested_batch_sizes.append(int(window_requested_batch_size))
        resolved_batch_sizes.append(int(resolved_batch_size))
        stable_batch_size = min(stable_batch_size, int(resolved_batch_size))
        total_oom_retries += int(oom_count)

        results_by_case: dict[str, list[GenerationResult]] = {
            str(case.evaluation_case_id): [] for case in window_cases
        }
        for result in generated:
            results_by_case[str(result.request_id[0])].append(result)

        for case_id, case in case_by_id.items():
            case_results = sorted(
                results_by_case[case_id], key=lambda value: int(value.request_id[1])
            )
            if len(case_results) != int(sampling.num_rollouts):
                raise RuntimeError(
                    f"Case {case_id} returned {len(case_results)} rollouts; "
                    f"expected {sampling.num_rollouts}"
                )
            raw = tuple(_raw_rollout(case, result) for result in case_results)
            case_root = root / case_id.replace(":", "_")
            if case_root.exists():
                shutil.rmtree(case_root)
            manifest = write_rollout_artifacts(
                output_root=case_root,
                case=case,
                rollouts=raw,
                vocabulary=bundle.vocabulary,
                run_name=bundle.run_name,
                artifact_name=bundle.artifact.name,
                artifact_step=bundle.artifact.step,
                run_identity=bundle.metadata.run_identity,
                sampling_config={
                    **asdict(sampling),
                    "encounter_boundary_policy": str(boundary_policy),
                },
                execution_config=execution,
            )
            records.append(
                {
                    "evaluation_case_id": case.evaluation_case_id,
                    "status": "completed",
                    "usable_rollouts": manifest["usable_rollouts"],
                    "requested_rollouts": manifest["requested_rollouts"],
                    "output_root": str(case_root),
                }
            )

    batch_manifest = {
        "format_version": "seek-batched-encounter-cohort-v1",
        "cohort_name": cohort_manifest["name"],
        "cohort_identity": cohort_manifest["cohort_identity"],
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "boundary_policy": str(boundary_policy),
        "sampling": asdict(sampling),
        "execution": execution,
        "requested_cases": len(cases),
        "completed_cases": sum(row["status"] == "completed" for row in records),
        "reused_cases": sum(
            row["status"] == "skipped_compatible_existing" for row in records
        ),
        "failed_cases": 0,
        "oom_retry_count": int(total_oom_retries),
        "window_requested_generation_batch_sizes": requested_batch_sizes,
        "resolved_generation_batch_sizes": resolved_batch_sizes,
        "final_stable_generation_batch_size": int(stable_batch_size),
        "cases": records,
    }
    batch_path = root / "cohorts" / _slug(cohort_manifest["name"]) / "cohort_rollout_manifest.json"
    _write_json(batch_path, batch_manifest)
    return {**batch_manifest, "manifest": str(batch_path)}