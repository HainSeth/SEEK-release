"""Experimental exact-semantics generation for duplicated SEEK RNG streams.

The frozen SEEK evaluation seed contract uses ``base_seed + rollout_id`` for
all cases.  Within one draining generation group, rows that share a seed start
with identical ``torch.Generator`` state and advance once per decode step.  The
existing independent sampler therefore computes the same random Exp(1) noise
vector repeatedly for those rows.

PyTorch 2.5.1 implements ``torch.multinomial(probabilities, 1)`` via the Gumbel
fast path: draw Exp(1) noise with the supplied generator, divide probabilities
by that noise, and take argmax.  This module reuses one generator/noise draw per
identical seed stream and applies it to all rows sharing that stream.  It is
restricted to no-refill draining groups and neutral SEEK sampling transforms so
that qualification can compare token-for-token with the frozen backend.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Mapping, Sequence

from seek.inference.batched_generation import (
    GenerationMatch,
    GenerationMatcher,
    GenerationRequest,
    GenerationResult,
    _left_padded_batch,
    _model_generate_or_oom,
    _torch_generator,
)
from seek.inference.loading import SeekModelBundle
from seek.inference.schemas import RolloutSamplingConfig


@dataclass(slots=True)
class _GroupedActiveState:
    request: GenerationRequest
    generated: list[int] = field(default_factory=list)
    prompt_tokens_removed_max: int = 0
    elapsed_seconds: float = 0.0


def _neutral_sampling(config: RolloutSamplingConfig) -> bool:
    return bool(
        config.do_sample
        and float(config.temperature) == 1.0
        and float(config.top_p) == 1.0
        and int(config.top_k) == 0
        and float(config.repetition_penalty) == 1.0
    )


class GroupedSeedSamplingProcessor:
    """Reproduce row-wise multinomial draws while deduplicating equal RNG streams.

    This is an exact-qualification prototype for the frozen neutral sampling
    configuration.  Each unique seed owns one generator.  Rows carrying that
    seed receive the same Exp(1) vector that their separately seeded generators
    would have produced at the same decode step.
    """

    def __init__(
        self,
        *,
        generators_by_seed: Mapping[int, Any],
        row_seeds: Sequence[int],
        config: RolloutSamplingConfig,
    ) -> None:
        if not _neutral_sampling(config):
            raise ValueError(
                "Grouped-seed sampling currently requires do_sample=True, "
                "temperature=1, top_p=1, top_k=0, repetition_penalty=1"
            )
        self.generators_by_seed = dict(generators_by_seed)
        self.row_seeds = tuple(int(value) for value in row_seeds)
        self.config = config

        groups: dict[int, list[int]] = {}
        for row_index, seed in enumerate(self.row_seeds):
            if seed not in self.generators_by_seed:
                raise ValueError(f"Missing generator for seed {seed}")
            groups.setdefault(seed, []).append(row_index)
        self.groups = tuple((seed, tuple(indices)) for seed, indices in groups.items())

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        del input_ids
        import torch

        # Neutral SEEK sampling has no row-dependent logit transform.  One
        # batched softmax removes thousands of Python/CUDA dispatches while
        # preserving the same per-row categorical probabilities.
        probabilities = torch.softmax(scores, dim=-1)
        selected = torch.empty(
            (probabilities.shape[0],),
            dtype=torch.long,
            device=probabilities.device,
        )

        for seed, row_indices in self.groups:
            indices = torch.as_tensor(
                row_indices,
                dtype=torch.long,
                device=probabilities.device,
            )
            # Match torch.multinomial(..., 1) in PyTorch 2.5.1: q ~ Exp(1),
            # sample = argmax(probabilities / q).  All rows in this group have
            # identical generator state under the frozen SEEK seed contract.
            noise = torch.empty(
                (probabilities.shape[-1],),
                dtype=probabilities.dtype,
                device=probabilities.device,
            ).exponential_(
                1.0,
                generator=self.generators_by_seed[seed],
            )
            group_probabilities = probabilities.index_select(0, indices)
            group_selected = torch.argmax(
                group_probabilities / noise.unsqueeze(0),
                dim=-1,
            )
            selected.index_copy_(0, indices, group_selected)

        processed = torch.full_like(scores, -torch.inf)
        processed.scatter_(1, selected.reshape(-1, 1), 0.0)
        return processed


def generate_chunked_batch_grouped_seed(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    config: RolloutSamplingConfig,
    chunk_new_tokens: int,
    batch_size: int,
    matcher: GenerationMatcher,
) -> tuple[GenerationResult, ...]:
    """Generate one no-refill draining group with deduplicated equal seed streams."""

    import torch
    from transformers import LogitsProcessorList

    if not requests:
        return ()
    if batch_size < len(requests):
        raise ValueError(
            "Grouped-seed generation is restricted to no-refill draining groups; "
            "batch_size must be >= number of requests"
        )
    if chunk_new_tokens < 1:
        raise ValueError("chunk_new_tokens must be positive")
    if config.max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not _neutral_sampling(config):
        raise ValueError("Grouped-seed generation requires neutral SEEK sampling")

    pad_id = bundle.vocabulary.token_id("[PAD]")
    eos_id = bundle.vocabulary.token_id("[TIMELINE_END]")

    generators_by_seed = {
        int(seed): _torch_generator(int(seed), device=bundle.device)
        for seed in dict.fromkeys(int(request.seed) for request in requests)
    }
    active: list[_GroupedActiveState] = [
        _GroupedActiveState(request=request) for request in requests
    ]
    completed: list[GenerationResult] = []

    with torch.inference_mode():
        while active:
            remaining = [
                int(config.max_new_tokens) - len(state.generated) for state in active
            ]
            budget = min(
                int(chunk_new_tokens),
                min(remaining),
                int(bundle.context_length) - 1,
            )
            # _left_padded_batch only requires request/generated/trim attributes,
            # which _GroupedActiveState deliberately mirrors.
            input_ids, attention_mask, input_width = _left_padded_batch(  # type: ignore[arg-type]
                active,
                context_length=bundle.context_length,
                generation_budget=budget,
                pad_token_id=pad_id,
                device=bundle.device,
            )
            processor = GroupedSeedSamplingProcessor(
                generators_by_seed=generators_by_seed,
                row_seeds=[state.request.seed for state in active],
                config=config,
            )

            started = time.perf_counter()
            output, oom = _model_generate_or_oom(
                bundle.model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=budget,
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
                logits_processor=LogitsProcessorList([processor]),
                return_dict_in_generate=True,
                output_scores=False,
            )
            if oom:
                raise torch.OutOfMemoryError(
                    "CUDA out of memory during grouped-seed model.generate"
                )
            chunk_elapsed = time.perf_counter() - started
            chunk_rows = output.sequences[:, input_width:].detach().cpu().tolist()

            survivors: list[_GroupedActiveState] = []
            for row_index, state in enumerate(active):
                state.elapsed_seconds += chunk_elapsed
                new_ids = [int(value) for value in chunk_rows[row_index]]
                if eos_id in new_ids:
                    eos_index = new_ids.index(eos_id)
                    new_ids = new_ids[: eos_index + 1]
                state.generated.extend(new_ids)

                generated_tuple = tuple(state.generated)
                match = matcher(state.request, generated_tuple)
                if match is not None:
                    terminal_index, stop_reason, reached_requested_stop = match
                    state.generated = state.generated[: terminal_index + 1]
                elif eos_id in new_ids:
                    stop_reason = "timeline_end_before_requested_boundary"
                    reached_requested_stop = False
                elif len(state.generated) >= int(config.max_new_tokens):
                    stop_reason = "max_new_tokens"
                    reached_requested_stop = False
                elif not new_ids:
                    stop_reason = "empty_generation"
                    reached_requested_stop = False
                else:
                    survivors.append(state)
                    continue

                generated_tuple = tuple(state.generated)
                completed.append(
                    GenerationResult(
                        request_id=state.request.request_id,
                        seed=int(state.request.seed),
                        generated_token_ids=generated_tuple,
                        stop_reason=stop_reason,
                        reached_requested_stop=bool(reached_requested_stop),
                        prompt_tokens_removed_max=int(state.prompt_tokens_removed_max),
                        used_sliding_window=(
                            state.prompt_tokens_removed_max > 0
                            or len(state.request.prompt_token_ids) + len(generated_tuple)
                            > bundle.context_length
                        ),
                        elapsed_seconds=float(state.elapsed_seconds),
                    )
                )

            active = survivors

    order = {request.request_id: index for index, request in enumerate(requests)}
    completed.sort(key=lambda value: order[value.request_id])
    return tuple(completed)
