"""Reproducible causal rollouts from a loaded SEEK model bundle."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from seek.inference.loading import SeekModelBundle
from seek.inference.schemas import (
    EncounterBoundaryPolicy,
    EncounterCase,
    RawRollout,
    RolloutPrompt,
    RolloutSamplingConfig,
    TokenStoppingRule,
)
from seek.inference.vocabulary import SeekVocabulary


def _optional_token_id(vocabulary: SeekVocabulary, token: str) -> int | None:
    try:
        return vocabulary.token_id(token)
    except KeyError:
        return None


def encounter_completion_stopping_rule_for_type(
    encounter_type: str,
    *,
    vocabulary: SeekVocabulary,
    policy: EncounterBoundaryPolicy = "strict_encounter",
) -> TokenStoppingRule:
    """Build the boundary rule for one expected encounter type."""

    expected_end = vocabulary.token_id(
        f"ENCOUNTER_END//{encounter_type}"
    )
    if policy == "any_encounter_end":
        return TokenStoppingRule(
            name="any_encounter_end",
            token_ids=vocabulary.ids_for_category("encounter_end"),
        )
    if policy == "matching_end":
        expected_start = vocabulary.token_id(
            f"ENCOUNTER_START//{encounter_type}"
        )
        return TokenStoppingRule(
            name="matching_encounter_end",
            token_ids=frozenset({expected_end}),
            increment_token_ids=frozenset({expected_start}),
            initial_depth=1,
        )
    if policy != "strict_encounter":
        raise ValueError(f"Unsupported encounter boundary policy: {policy}")

    mismatched_ends = (
        vocabulary.ids_for_category("encounter_end") - frozenset({expected_end})
    )
    failure_rules: list[tuple[str, frozenset[int]]] = []
    if mismatched_ends:
        failure_rules.append(("mismatched_encounter_end", mismatched_ends))
    encounter_starts = vocabulary.ids_for_category("encounter_start")
    if encounter_starts:
        failure_rules.append(("nested_encounter_start", encounter_starts))
    for reason, token in (
        ("timeline_end_before_encounter_end", "[TIMELINE_END]"),
        ("death_before_encounter_end", "[DEATH]"),
        ("patient_boundary_before_encounter_end", "[PATIENT_SEPARATOR]"),
    ):
        token_id = _optional_token_id(vocabulary, token)
        if token_id is not None:
            failure_rules.append((reason, frozenset({token_id})))

    return TokenStoppingRule(
        name="matching_encounter_end",
        token_ids=frozenset({expected_end}),
        failure_rules=tuple(failure_rules),
    )


def encounter_completion_stopping_rule(
    case: EncounterCase,
    *,
    vocabulary: SeekVocabulary,
    policy: EncounterBoundaryPolicy = "strict_encounter",
) -> TokenStoppingRule:
    """Build the boundary rule for an encounter-completion case."""

    return encounter_completion_stopping_rule_for_type(
        case.encounter_type,
        vocabulary=vocabulary,
        policy=policy,
    )


def encounter_end_stopping_rule(
    case: EncounterCase,
    *,
    bundle: SeekModelBundle,
    match_encounter_type: bool = True,
    policy: EncounterBoundaryPolicy | None = None,
) -> TokenStoppingRule:
    """Backward-compatible wrapper around encounter-completion boundaries."""

    resolved_policy: EncounterBoundaryPolicy
    if policy is not None:
        resolved_policy = policy
    elif match_encounter_type:
        resolved_policy = "matching_end"
    else:
        resolved_policy = "any_encounter_end"
    return encounter_completion_stopping_rule(
        case,
        vocabulary=bundle.vocabulary,
        policy=resolved_policy,
    )


def _stopping_criteria(
    *,
    prompt_length: int,
    stopping_rule: TokenStoppingRule,
) -> Any:
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _StopOnTokenSet(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            if int(input_ids.shape[1]) <= prompt_length:
                return False
            generated = tuple(
                int(value) for value in input_ids[0, prompt_length:].tolist()
            )
            match = stopping_rule.first_match(generated)
            return match is not None and match[0] == len(generated) - 1

    return StoppingCriteriaList([_StopOnTokenSet()])


def _seed_torch(seed: int, *, device: Any) -> None:
    import torch

    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.manual_seed(int(seed))


@contextmanager
def _seeded_rng(seed: int, *, device: Any) -> Iterator[None]:
    """Seed one rollout while restoring CPU/CUDA RNG state afterward."""

    import torch

    if device.type == "cuda":
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        with torch.random.fork_rng(devices=[index]):
            _seed_torch(seed, device=device)
            yield
        return
    if device.type == "cpu":
        with torch.random.fork_rng():
            _seed_torch(seed, device=device)
            yield
        return

    # torch.random.fork_rng does not manage MPS state in all supported PyTorch
    # versions. Seed MPS explicitly. This is deterministic, but it advances the
    # process-wide MPS generator.
    _seed_torch(seed, device=device)
    yield


def _prompt_for_generation(
    prompt_token_ids: Sequence[int],
    *,
    context_length: int,
    max_new_tokens: int,
    context_policy: str,
) -> tuple[tuple[int, ...], int]:
    maximum_prompt = context_length - max_new_tokens
    if maximum_prompt < 1:
        raise ValueError(
            "max_new_tokens must be smaller than the model context length"
        )
    prompt = tuple(int(value) for value in prompt_token_ids)
    if len(prompt) <= maximum_prompt:
        return prompt, 0
    if context_policy == "error":
        raise ValueError(
            f"Prompt has {len(prompt)} tokens but only {maximum_prompt} fit before "
            "the requested generation budget"
        )
    start = len(prompt) - maximum_prompt
    return prompt[start:], start


def _selected_log_probabilities(
    scores: Sequence[Any],
    generated_ids: Sequence[int],
) -> tuple[float, ...]:
    import torch

    values: list[float] = []
    for score, token_id in zip(scores, generated_ids):
        log_probabilities = torch.log_softmax(score[0].float(), dim=-1)
        values.append(float(log_probabilities[int(token_id)].item()))
    return tuple(values)


def generate_rollouts(
    *,
    bundle: SeekModelBundle,
    case: EncounterCase | RolloutPrompt,
    stopping_rule: TokenStoppingRule,
    config: RolloutSamplingConfig,
) -> tuple[RawRollout, ...]:
    import torch

    prompt, prompt_start_index = _prompt_for_generation(
        case.prompt_token_ids,
        context_length=bundle.context_length,
        max_new_tokens=config.max_new_tokens,
        context_policy=config.context_policy,
    )
    input_ids = torch.tensor(
        [prompt],
        dtype=torch.long,
        device=bundle.device,
    )
    attention_mask = torch.ones_like(input_ids)
    eos_id = bundle.vocabulary.token_id("[TIMELINE_END]")
    pad_id = bundle.vocabulary.token_id("[PAD]")
    criteria = _stopping_criteria(
        prompt_length=len(prompt),
        stopping_rule=stopping_rule,
    )

    common: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.do_sample,
        "repetition_penalty": config.repetition_penalty,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "use_cache": True,
        "stopping_criteria": criteria,
        "return_dict_in_generate": True,
        "output_scores": config.include_token_log_probabilities,
    }
    if config.do_sample:
        common.update(
            {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
            }
        )

    results: list[RawRollout] = []
    for rollout_id in range(config.num_rollouts):
        seed = int(config.base_seed) + rollout_id
        arguments = dict(common)

        started = time.perf_counter()
        with _seeded_rng(seed, device=bundle.device), torch.inference_mode():
            output = bundle.model.generate(**arguments)
        elapsed = time.perf_counter() - started

        sequence = output.sequences[0]
        generated = tuple(int(value) for value in sequence[len(prompt) :].tolist())
        stop_token_id = None
        stop_reason = "max_new_tokens"
        reached_requested_stop = False
        match = stopping_rule.first_match(generated)
        if match is not None:
            terminal_index, stop_reason, stop_token_id, reached_requested_stop = match
            # Defensive cropping keeps persisted artifacts task-bounded even if a
            # backend returns tokens beyond the stopping-criteria boundary.
            generated = generated[: terminal_index + 1]
        else:
            eos_index = next(
                (
                    index
                    for index, token_id in enumerate(generated)
                    if token_id == eos_id
                ),
                None,
            )
            if eos_index is not None:
                stop_token_id = eos_id
                stop_reason = "timeline_end"
                generated = generated[: eos_index + 1]

        log_probabilities = None
        if config.include_token_log_probabilities:
            log_probabilities = _selected_log_probabilities(
                output.scores[: len(generated)],
                generated,
            )

        results.append(
            RawRollout(
                evaluation_case_id=case.evaluation_case_id,
                rollout_id=rollout_id,
                seed=seed,
                prompt_token_count=len(prompt),
                prompt_start_index=prompt_start_index,
                generated_token_ids=generated,
                token_log_probabilities=log_probabilities,
                stop_reason=stop_reason,
                stop_token_id=stop_token_id,
                reached_requested_stop=reached_requested_stop,
                elapsed_seconds=elapsed,
            )
        )
    return tuple(results)
