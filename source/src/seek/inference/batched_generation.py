"""Deterministic chunked batching for SEEK autoregressive generation.

The engine deliberately batches only within one generation chunk.  At chunk
boundaries each trajectory is reconstructed from its logical prompt plus
continuation, matching SEEK's existing sliding-window semantics while allowing
many trajectories to share the expensive model forward passes.

Per-trajectory torch.Generator instances isolate stochastic sampling from batch
order, shard placement, and refill behavior.  This makes batch size an
execution choice rather than part of the scientific sampling contract whenever
batch-size equivalence holds for the underlying kernels.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Sequence

from seek.inference.loading import SeekModelBundle
from seek.inference.schemas import RolloutSamplingConfig

GenerationMatch = tuple[int, str, bool]
GenerationMatcher = Callable[["GenerationRequest", tuple[int, ...]], GenerationMatch | None]


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """One independently sampled continuation."""

    request_id: Hashable
    prompt_token_ids: tuple[int, ...]
    seed: int


@dataclass(frozen=True, slots=True)
class GenerationResult:
    request_id: Hashable
    seed: int
    generated_token_ids: tuple[int, ...]
    stop_reason: str
    reached_requested_stop: bool
    prompt_tokens_removed_max: int
    used_sliding_window: bool
    elapsed_seconds: float


@dataclass(slots=True)
class _ActiveState:
    request: GenerationRequest
    generator: Any
    generated: list[int] = field(default_factory=list)
    prompt_tokens_removed_max: int = 0
    elapsed_seconds: float = 0.0


class _IndependentSamplingProcessor:
    """Sample one token per row from independent RNG streams, then force it.

    ``transformers.generate`` is run in greedy mode.  This processor applies the
    sampling transforms used by SEEK and replaces each row's logits with a
    single selected token.  The selected token is drawn with the trajectory's
    own torch.Generator, so unrelated rows cannot advance its RNG stream.

    Sampling deliberately remains row-wise so each request keeps its independent
    RNG stream.  Selected token tensors stay on-device until one batched scatter
    at the end of the processor.  In particular, avoiding ``Tensor.item()`` here
    prevents one host/GPU synchronization per row per generated token.
    """

    def __init__(
        self,
        *,
        generators: Sequence[Any],
        config: RolloutSamplingConfig,
        pad_token_id: int,
    ) -> None:
        self.generators = tuple(generators)
        self.config = config
        self.pad_token_id = int(pad_token_id)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        logits = scores.clone()
        sampled_tokens: list[Any] = []
        for row_index in range(logits.shape[0]):
            row = logits[row_index]
            history = input_ids[row_index]

            if self.config.repetition_penalty != 1.0:
                penalty = float(self.config.repetition_penalty)
                token_ids = torch.unique(history[history != self.pad_token_id])
                if token_ids.numel():
                    selected = row[token_ids]
                    adjusted = torch.where(
                        selected < 0,
                        selected * penalty,
                        selected / penalty,
                    )
                    row[token_ids] = adjusted

            if self.config.do_sample:
                if self.config.temperature != 1.0:
                    row = row / float(self.config.temperature)

                top_k = int(self.config.top_k)
                if top_k > 0 and top_k < row.numel():
                    cutoff = torch.topk(row, top_k).values[-1]
                    row = row.masked_fill(row < cutoff, -torch.inf)

                top_p = float(self.config.top_p)
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(row, descending=True)
                    sorted_probs = torch.softmax(sorted_logits, dim=-1)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative > top_p
                    # Keep the first token that crosses the threshold, matching
                    # the usual nucleus-sampling convention.
                    remove[1:] = remove[:-1].clone()
                    remove[0] = False
                    row = row.clone()
                    row[sorted_indices[remove]] = -torch.inf

                probabilities = torch.softmax(row, dim=-1)
                sampled_tokens.append(
                    torch.multinomial(
                        probabilities,
                        num_samples=1,
                        generator=self.generators[row_index],
                    )
                )

        if self.config.do_sample:
            token_ids = torch.cat(sampled_tokens, dim=0).reshape(-1, 1)
        else:
            token_ids = torch.argmax(logits, dim=-1, keepdim=True)

        processed = torch.full_like(scores, -torch.inf)
        processed.scatter_(1, token_ids, 0.0)
        return processed


def _torch_generator(seed: int, *, device: Any) -> Any:
    import torch

    if device.type == "cuda":
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def _left_padded_batch(
    states: Sequence[_ActiveState],
    *,
    context_length: int,
    generation_budget: int,
    pad_token_id: int,
    device: Any,
) -> tuple[Any, Any, int]:
    import torch

    maximum_input = int(context_length) - int(generation_budget)
    if maximum_input < 1:
        raise ValueError("generation chunk leaves no room for model input")

    effective_rows: list[tuple[int, ...]] = []
    for state in states:
        logical = (*state.request.prompt_token_ids, *state.generated)
        input_start = max(0, len(logical) - maximum_input)
        state.prompt_tokens_removed_max = max(
            state.prompt_tokens_removed_max,
            input_start,
        )
        effective_rows.append(tuple(int(value) for value in logical[input_start:]))

    width = max(len(row) for row in effective_rows)

    # Construct variable-length rows in host memory and transfer the complete
    # rectangular batch once.  The previous implementation created and copied
    # one CUDA tensor per row, which becomes expensive for thousands of active
    # trajectories.  The length-derived attention mask preserves the old
    # semantics even if a literal PAD token appears inside a logical row.
    host_input_ids = torch.full(
        (len(effective_rows), width),
        int(pad_token_id),
        dtype=torch.long,
        device="cpu",
    )
    lengths: list[int] = []
    for row_index, row in enumerate(effective_rows):
        row_length = len(row)
        lengths.append(row_length)
        host_input_ids[row_index, width - row_length :] = torch.as_tensor(
            row,
            dtype=torch.long,
        )

    input_ids = host_input_ids.to(device=device)
    row_lengths = torch.as_tensor(lengths, dtype=torch.long, device=device).unsqueeze(1)
    positions = torch.arange(width, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = (positions >= (width - row_lengths)).to(dtype=torch.long)
    return input_ids, attention_mask, width


def _model_generate_or_oom(model: Any, **kwargs: Any) -> tuple[Any | None, bool]:
    """Run one HF generate call while containing CUDA OOM traceback frames.

    A CUDA OOM traceback can retain large model-forward temporaries for as long
    as the exception is alive.  Adaptive callers intentionally catch OOM and
    retry, so propagating that original traceback can pin nearly all GPU memory
    across retries.  Catch the OOM in this short-lived helper and return a
    sentinel instead.  When this helper returns, the failed model-forward frame
    chain is released before the caller raises a small fresh OOM for its normal
    backoff path.
    """

    import torch

    try:
        return model.generate(**kwargs), False
    except torch.OutOfMemoryError:
        return None, True


def generate_chunked_batch(
    *,
    bundle: SeekModelBundle,
    requests: Sequence[GenerationRequest],
    config: RolloutSamplingConfig,
    chunk_new_tokens: int,
    batch_size: int,
    matcher: GenerationMatcher,
) -> tuple[GenerationResult, ...]:
    """Generate requests with dynamic refill at generation-chunk boundaries.

    This is intentionally not a serving framework.  It keeps the existing SEEK
    chunk/sliding-window behavior, but batches each ``model.generate`` call and
    refills freed slots between chunks.  ``batch_size=1`` is the qualification
    reference for the new execution path.
    """

    import torch
    from transformers import LogitsProcessorList

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if chunk_new_tokens < 1:
        raise ValueError("chunk_new_tokens must be positive")
    if config.max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not requests:
        return ()

    pad_id = bundle.vocabulary.token_id("[PAD]")
    eos_id = bundle.vocabulary.token_id("[TIMELINE_END]")

    pending = deque(requests)
    active: list[_ActiveState] = []
    completed: list[GenerationResult] = []

    def refill() -> None:
        while pending and len(active) < batch_size:
            request = pending.popleft()
            active.append(
                _ActiveState(
                    request=request,
                    generator=_torch_generator(request.seed, device=bundle.device),
                )
            )

    refill()
    with torch.inference_mode():
        while active:
            remaining = [int(config.max_new_tokens) - len(state.generated) for state in active]
            budget = min(
                int(chunk_new_tokens),
                min(remaining),
                int(bundle.context_length) - 1,
            )
            input_ids, attention_mask, input_width = _left_padded_batch(
                active,
                context_length=bundle.context_length,
                generation_budget=budget,
                pad_token_id=pad_id,
                device=bundle.device,
            )
            processor = _IndependentSamplingProcessor(
                generators=[state.generator for state in active],
                config=config,
                pad_token_id=pad_id,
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
                # Raise only after the helper has returned so the original
                # model-forward traceback and its CUDA tensors are no longer
                # retained by the exception caught by the adaptive executor.
                raise torch.OutOfMemoryError(
                    "CUDA out of memory during batched model.generate; "
                    "failed forward frames were released before retry"
                )
            chunk_elapsed = time.perf_counter() - started

            # Copy the generated rectangular chunk back to host once.  Calling
            # ``tolist()`` separately for every CUDA row forces repeated device
            # synchronization and is especially costly for 4k-sized batches.
            chunk_rows = output.sequences[:, input_width:].detach().cpu().tolist()

            survivors: list[_ActiveState] = []
            for row_index, state in enumerate(active):
                state.elapsed_seconds += chunk_elapsed
                row = chunk_rows[row_index]
                new_ids = [int(value) for value in row]
                # HF pads a row after it reaches EOS while other rows continue.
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
            refill()

    order = {request.request_id: index for index, request in enumerate(requests)}
    completed.sort(key=lambda value: order[value.request_id])
    return tuple(completed)
