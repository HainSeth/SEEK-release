"""Qwen2 model construction for the SEEK medical event model family."""

from __future__ import annotations

from typing import Any, Mapping

from transformers import Qwen2Config, Qwen2ForCausalLM


def estimate_qwen2_parameters(
    *,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_hidden_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    tie_word_embeddings: bool,
) -> int:
    """Return the exact parameter count for the Transformers Qwen2 layout.

    Qwen2 uses biased Q/K/V projections, an unbiased output projection, three
    unbiased SwiGLU MLP matrices, two RMSNorm vectors per layer, a final
    RMSNorm, token embeddings, and an optional untied language-model head.
    """

    head_dimension = hidden_size // num_attention_heads
    key_value_dimension = head_dimension * num_key_value_heads
    embeddings = vocab_size * hidden_size
    language_head = 0 if tie_word_embeddings else vocab_size * hidden_size
    attention = (
        hidden_size * hidden_size
        + hidden_size
        + hidden_size * key_value_dimension
        + key_value_dimension
        + hidden_size * key_value_dimension
        + key_value_dimension
        + hidden_size * hidden_size
    )
    mlp = 3 * hidden_size * intermediate_size
    layer_norms = 2 * hidden_size
    per_layer = attention + mlp + layer_norms
    final_norm = hidden_size
    return (
        embeddings
        + language_head
        + num_hidden_layers * per_layer
        + final_norm
    )


def build_model(
    model_profile: Mapping[str, Any],
    *,
    vocab_size: int,
    pad_token_id: int,
    eos_token_id: int,
    attention_implementation: str = "auto",
) -> Qwen2ForCausalLM:
    implementation = str(attention_implementation).lower()
    if implementation not in {"auto", "eager", "sdpa", "flash_attention_2"}:
        raise ValueError(
            "attention_implementation must be auto, eager, sdpa, or "
            "flash_attention_2"
        )

    configuration = Qwen2Config(
        vocab_size=int(vocab_size),
        hidden_size=int(model_profile["hidden_size"]),
        intermediate_size=int(model_profile["intermediate_size"]),
        num_hidden_layers=int(model_profile["num_hidden_layers"]),
        num_attention_heads=int(model_profile["num_attention_heads"]),
        num_key_value_heads=int(model_profile["num_key_value_heads"]),
        hidden_act=str(model_profile.get("hidden_act", "silu")),
        max_position_embeddings=int(model_profile["max_position_embeddings"]),
        initializer_range=float(model_profile.get("initializer_range", 0.02)),
        rms_norm_eps=float(model_profile.get("rms_norm_eps", 1.0e-6)),
        use_cache=bool(model_profile.get("use_cache", False)),
        tie_word_embeddings=bool(model_profile.get("tie_word_embeddings", True)),
        rope_theta=float(model_profile.get("rope_theta", 10000.0)),
        attention_dropout=float(model_profile.get("attention_dropout", 0.0)),
        pad_token_id=int(pad_token_id),
        eos_token_id=int(eos_token_id),
        bos_token_id=None,
    )
    if implementation != "auto":
        configuration._attn_implementation = implementation
    model = Qwen2ForCausalLM(configuration)

    expected = estimate_qwen2_parameters(
        vocab_size=vocab_size,
        hidden_size=int(model_profile["hidden_size"]),
        intermediate_size=int(model_profile["intermediate_size"]),
        num_hidden_layers=int(model_profile["num_hidden_layers"]),
        num_attention_heads=int(model_profile["num_attention_heads"]),
        num_key_value_heads=int(model_profile["num_key_value_heads"]),
        tie_word_embeddings=bool(model_profile.get("tie_word_embeddings", True)),
    )
    observed = sum(parameter.numel() for parameter in model.parameters())
    if expected != observed:
        raise AssertionError(
            f"Qwen2 parameter accounting mismatch: expected {expected:,}, "
            f"observed {observed:,}"
        )
    return model
