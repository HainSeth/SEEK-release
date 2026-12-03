"""Persistent vLLM engine for SEEK future-trajectory generation.

This module is importable from the isolated vLLM virtual environment.  It owns
only inference execution; frozen cohort preparation and canonical SEEK parsing
remain in the normal project environment.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from seek.evaluation.incremental_future_semantics import (
    FutureSemanticState,
    IncrementalFutureSemanticMatcher,
)

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")


@dataclass(slots=True)
class _TrajectoryState:
    row: dict[str, Any]
    semantic: FutureSemanticState
    generated: list[int] = field(default_factory=list)
    segment_index: int = 0
    prompt_tokens_removed_max: int = 0
    model_generated_token_count: int = 0
    started_at: float = field(default_factory=time.perf_counter)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Non-object JSONL row in {path}")
            rows.append(value)
    if not rows:
        raise ValueError(f"Workload is empty: {path}")
    return rows


def _resolve_prompt_references(
    rows: list[dict[str, Any]],
    prompt_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach shared prompt lists to compact request rows without copying tokens."""

    prompts: dict[str, list[int]] = {}
    for row in prompt_rows:
        ref = str(row.get("prompt_ref") or "")
        if not ref:
            raise ValueError("Prompt-table row is missing prompt_ref")
        if ref in prompts:
            raise ValueError(f"Duplicate prompt_ref in prompt table: {ref}")
        token_ids = row.get("prompt_token_ids")
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError(f"Prompt table has empty/non-list prompt for {ref}")
        prompts[ref] = [int(value) for value in token_ids]

    for row in rows:
        if "prompt_token_ids" in row:
            row["prompt_token_ids"] = [int(value) for value in row["prompt_token_ids"]]
            continue
        ref = str(row.get("prompt_ref") or "")
        if not ref:
            raise ValueError(
                f"Request {row.get('request_id')} has neither prompt_token_ids nor prompt_ref"
            )
        try:
            row["prompt_token_ids"] = prompts[ref]
        except KeyError as exc:
            raise ValueError(
                f"Request {row.get('request_id')} refers to unknown prompt_ref={ref!r}"
            ) from exc
    return rows


def _append_implied_stop_token(
    tokens: list[int],
    stop_reason: Any,
    terminal_ids: set[int],
) -> None:
    if not isinstance(stop_reason, int):
        return
    token_id = int(stop_reason)
    if token_id not in terminal_ids:
        return
    if not tokens or int(tokens[-1]) != token_id:
        tokens.append(token_id)


class VLLMFutureEngine:
    """One resident vLLM model reused across SEEK future tasks."""

    def __init__(
        self,
        *,
        model: Mapping[str, Any],
        base_seed: int,
        gpu_memory_utilization: float = 0.90,
        max_num_seqs: int = 512,
        prefix_caching: bool = True,
    ) -> None:
        if not 0.0 < float(gpu_memory_utilization) <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if int(max_num_seqs) < 1:
            raise ValueError("max_num_seqs must be positive")

        # Do not query torch.cuda before LLM construction.  Initializing CUDA in
        # the frontend forces vLLM to switch its worker multiprocessing method to
        # spawn, which added ~100 s of startup latency during qualification.
        try:
            import vllm
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is unavailable. Invoke the lane with .venv-vllm/bin/python."
            ) from exc

        self._vllm = vllm
        self._sampling_params_cls = SamplingParams
        self.model_info = dict(model)
        self.context_length = int(model["context_length"])
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.max_num_seqs = int(max_num_seqs)
        self.prefix_caching = bool(prefix_caching)

        load_started = time.perf_counter()
        self.llm = LLM(
            model=str(Path(model["model_view"]).resolve()),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=self.context_length,
            gpu_memory_utilization=self.gpu_memory_utilization,
            tensor_parallel_size=1,
            trust_remote_code=False,
            seed=int(base_seed),
            enable_prefix_caching=self.prefix_caching,
            disable_log_stats=True,
            max_num_seqs=self.max_num_seqs,
        )
        self.engine_load_seconds = time.perf_counter() - load_started

        # CUDA is safe to inspect after the engine worker is initialized.
        try:
            import torch

            self.torch_version = str(torch.__version__)
            self.cuda_runtime = None if torch.version.cuda is None else str(torch.version.cuda)
            self.gpu_name = (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            )
        except Exception:
            self.torch_version = None
            self.cuda_runtime = None
            self.gpu_name = None

    @property
    def vllm_version(self) -> str:
        return str(getattr(self._vllm, "__version__", "unknown"))

    def generate_task(
        self,
        *,
        task_manifest: Mapping[str, Any],
        output_path: Path,
        result_path: Path,
        block_tokens: int = 256,
        progress: bool = True,
    ) -> dict[str, Any]:
        if int(block_tokens) < 1:
            raise ValueError("block_tokens must be positive")

        task = str(task_manifest["task"])
        sampling = dict(task_manifest["sampling"])
        semantics = dict(task_manifest["semantics"])
        rows = _read_jsonl(Path(task_manifest["workload"]["path"]).resolve())
        prompt_table = task_manifest.get("prompt_table")
        if prompt_table is not None:
            rows = _resolve_prompt_references(
                rows,
                _read_jsonl(Path(str(prompt_table)).resolve()),
            )
        elif any("prompt_token_ids" not in row for row in rows):
            raise ValueError("Workload contains prompt references but no prompt_table")
        total_budget = int(sampling["max_new_tokens"])
        if total_budget < 1:
            raise ValueError("max_new_tokens must be positive")

        matcher = IncrementalFutureSemanticMatcher(
            task=task,
            vocabulary_entries=semantics["vocabulary_entries"],
            terminal_token_ids=semantics["terminal_token_ids"],
            time_buckets=semantics.get("time_buckets", ()),
            horizon_days=semantics.get("horizon_days"),
            outcome_prefixes=semantics.get("outcome_code_prefixes", ()),
            outcome_exact_codes=semantics.get("outcome_exact_codes", ()),
            outcome_trigger_token_ids=semantics.get("outcome_trigger_token_ids", ()),
        )
        terminal_ids = set(matcher.explicit_stop_token_ids)

        states = [
            _TrajectoryState(row=dict(row), semantic=matcher.new_state()) for row in rows
        ]
        pending = states
        completed_rows: list[dict[str, Any]] = []
        stop_counts: Counter[str] = Counter()
        total_engine_delivered = 0
        total_kept = 0
        llm_generate_wall = 0.0
        semantic_wall = 0.0
        scheduling_wall = 0.0
        wave_count = 0

        def finalize(
            state: _TrajectoryState,
            *,
            stop_reason: str,
            reached_requested_stop: bool,
            terminal_index: int | None = None,
        ) -> None:
            nonlocal total_kept
            if terminal_index is not None and terminal_index + 1 < len(state.generated):
                del state.generated[terminal_index + 1 :]
            covered_seconds = matcher.covered_seconds(state.semantic)
            completed_rows.append(
                {
                    "request_id": str(state.row["request_id"]),
                    "evaluation_case_id": str(state.row["evaluation_case_id"]),
                    "subject_id": int(state.row["subject_id"]),
                    "selection_order": int(state.row["selection_order"]),
                    "rollout_id": int(state.row["rollout_id"]),
                    "seed": int(state.row["seed"]),
                    "generated_token_ids": state.generated,
                    "generated_token_count": len(state.generated),
                    "model_generated_token_count": int(state.model_generated_token_count),
                    "semantic_trimmed_token_count": max(
                        0, int(state.model_generated_token_count) - len(state.generated)
                    ),
                    "stop_reason": str(stop_reason),
                    "reached_requested_stop": bool(reached_requested_stop),
                    "covered_representative_seconds": float(covered_seconds),
                    "covered_representative_days": float(covered_seconds / 86400.0),
                    "logical_prompt_token_count": len(state.row["prompt_token_ids"]),
                    "prompt_tokens_removed_max": int(state.prompt_tokens_removed_max),
                    "used_sliding_window": bool(state.prompt_tokens_removed_max > 0),
                    "segment_count": int(state.segment_index + 1),
                    "wall_seconds": float(time.perf_counter() - state.started_at),
                    "death_before_requested_boundary": str(stop_reason).startswith(
                        "death_before_"
                    ),
                }
            )
            stop_counts[str(stop_reason)] += 1
            total_kept += len(state.generated)

        generation_started = time.perf_counter()
        while pending:
            wave_count += 1
            schedule_started = time.perf_counter()
            prompts: list[dict[str, list[int]]] = []
            params: list[Any] = []
            scheduled: list[_TrajectoryState] = []

            for state in pending:
                remaining = total_budget - len(state.generated)
                if remaining <= 0:
                    finalize(
                        state,
                        stop_reason="max_new_tokens",
                        reached_requested_stop=False,
                    )
                    continue

                block = min(int(block_tokens), remaining, self.context_length - 1)
                logical = [*state.row["prompt_token_ids"], *state.generated]
                maximum_input = self.context_length - block
                start = max(0, len(logical) - maximum_input)
                state.prompt_tokens_removed_max = max(
                    state.prompt_tokens_removed_max, start
                )
                effective = logical[start:]
                segment_max = min(
                    block,
                    remaining,
                    self.context_length - len(effective),
                )
                if segment_max < 1:
                    raise RuntimeError(
                        f"No generation room for {state.row['request_id']} "
                        f"segment={state.segment_index}"
                    )

                prompts.append({"prompt_token_ids": effective})
                params.append(
                    self._sampling_params_cls(
                        n=1,
                        temperature=float(sampling["temperature"]),
                        top_p=float(sampling["top_p"]),
                        top_k=int(sampling["top_k"]),
                        repetition_penalty=float(sampling["repetition_penalty"]),
                        seed=int(state.row["seed"])
                        + state.segment_index * 1_000_003,
                        max_tokens=int(segment_max),
                        stop_token_ids=list(terminal_ids),
                        ignore_eos=False,
                        detokenize=False,
                        logprobs=None,
                        prompt_logprobs=None,
                    )
                )
                scheduled.append(state)
            scheduling_wall += time.perf_counter() - schedule_started
            if not scheduled:
                break

            llm_started = time.perf_counter()
            outputs = self.llm.generate(prompts, params, use_tqdm=False)
            llm_wave_wall = time.perf_counter() - llm_started
            llm_generate_wall += llm_wave_wall
            if len(outputs) != len(scheduled):
                raise RuntimeError(
                    f"vLLM returned {len(outputs)} outputs for {len(scheduled)} prompts"
                )

            semantic_started = time.perf_counter()
            next_pending: list[_TrajectoryState] = []
            wave_delivered = 0
            wave_kept_before = total_kept
            for state, output in zip(scheduled, outputs, strict=True):
                if len(output.outputs) != 1:
                    raise RuntimeError(
                        f"Expected one completion for {state.row['request_id']}"
                    )
                completion = output.outputs[0]
                segment_tokens = [int(value) for value in completion.token_ids]
                state.model_generated_token_count += len(segment_tokens)
                total_engine_delivered += len(segment_tokens)
                wave_delivered += len(segment_tokens)
                state.generated.extend(segment_tokens)
                _append_implied_stop_token(
                    state.generated,
                    completion.stop_reason,
                    terminal_ids,
                )

                match = matcher.match(state.generated, state.semantic)
                if match is not None:
                    terminal_index, reason, reached = match
                    finalize(
                        state,
                        stop_reason=reason,
                        reached_requested_stop=reached,
                        terminal_index=terminal_index,
                    )
                    continue

                if len(state.generated) >= total_budget:
                    if len(state.generated) > total_budget:
                        del state.generated[total_budget:]
                    finalize(
                        state,
                        stop_reason="max_new_tokens",
                        reached_requested_stop=False,
                    )
                    continue

                state.segment_index += 1
                next_pending.append(state)

            semantic_wave_wall = time.perf_counter() - semantic_started
            semantic_wall += semantic_wave_wall
            pending = next_pending

            if progress:
                elapsed = max(1e-9, time.perf_counter() - generation_started)
                print(
                    f"{task} wave={wave_count:02d} active={len(scheduled):,} "
                    f"survivors={len(pending):,} "
                    f"completed={len(completed_rows):,}/{len(states):,} "
                    f"delivered={wave_delivered:,} "
                    f"kept_finished={total_kept - wave_kept_before:,} "
                    f"llm={llm_wave_wall:.3f}s semantic={semantic_wave_wall:.3f}s "
                    f"kept_tok/s={total_kept / elapsed:,.1f}",
                    flush=True,
                )

        generation_wall = time.perf_counter() - generation_started
        if len(completed_rows) != len(states):
            raise RuntimeError(
                f"Completed {len(completed_rows)} trajectories for {len(states)} requests"
            )

        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_started = time.perf_counter()
        with output_path.open("w", encoding="utf-8") as handle:
            for row in completed_rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        output_write_wall = time.perf_counter() - write_started

        lengths = [int(row["generated_token_count"]) for row in completed_rows]
        model_counts = [int(row["model_generated_token_count"]) for row in completed_rows]
        segments = [int(row["segment_count"]) for row in completed_rows]
        kept_rate = total_kept / generation_wall if generation_wall else 0.0
        delivered_rate = (
            total_engine_delivered / generation_wall if generation_wall else 0.0
        )
        engine_only_rate = (
            total_engine_delivered / llm_generate_wall if llm_generate_wall else 0.0
        )
        p90 = (
            statistics.quantiles(lengths, n=10)[8]
            if len(lengths) >= 10
            else float(max(lengths))
        )

        result = {
            "format_version": "seek-vllm-future-task-result-v1",
            "task": task,
            "raw_rollouts": str(output_path),
            "vllm_version": self.vllm_version,
            "torch_version": self.torch_version,
            "cuda_runtime": self.cuda_runtime,
            "gpu": self.gpu_name,
            "engine_load_seconds": float(self.engine_load_seconds),
            "generation_seconds": float(generation_wall),
            "llm_generate_seconds": float(llm_generate_wall),
            "semantic_cpu_seconds": float(semantic_wall),
            "scheduling_seconds": float(scheduling_wall),
            "output_write_seconds": float(output_write_wall),
            "request_count": len(states),
            "kept_tokens": int(total_kept),
            "engine_delivered_tokens": int(total_engine_delivered),
            "kept_tokens_per_second": float(kept_rate),
            "engine_delivered_tokens_per_second": float(delivered_rate),
            "engine_only_tokens_per_second": float(engine_only_rate),
            "over_generation_ratio": (
                float(total_engine_delivered / total_kept) if total_kept else 0.0
            ),
            "wave_count": int(wave_count),
            "stop_reason_counts": dict(sorted(stop_counts.items())),
            "block_tokens": int(block_tokens),
            "lengths": {
                "min": min(lengths),
                "median": float(statistics.median(lengths)),
                "p90": float(p90),
                "max": max(lengths),
            },
            "model_token_counts": {
                "median": float(statistics.median(model_counts)),
                "max": max(model_counts),
            },
            "segments": {
                "median": float(statistics.median(segments)),
                "max": max(segments),
            },
        }
        result_path = Path(result_path).resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return result
