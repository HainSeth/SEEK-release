"""Load any saved SEEK model artifact through one reusable interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from seek.inference.artifacts import (
    load_run_metadata,
    resolve_artifact,
    resolve_run_root,
    validate_artifact_identity,
)
from seek.inference.schemas import ArtifactReference, RunMetadata
from seek.inference.vocabulary import SeekVocabulary


@dataclass(slots=True)
class SeekModelBundle:
    model: Any
    vocabulary: SeekVocabulary
    metadata: RunMetadata
    artifact: ArtifactReference
    device: Any
    dtype: Any

    @property
    def context_length(self) -> int:
        return int(self.model.config.max_position_embeddings)

    @property
    def run_name(self) -> str:
        return self.metadata.run_name

    @property
    def execution_metadata(self) -> dict[str, Any]:
        """Return normalized runtime settings that can affect generated outputs."""

        implementation = getattr(self.model.config, "_attn_implementation", None)
        if implementation is None:
            implementation = getattr(
                self.model.config, "_attn_implementation_internal", None
            )
        dtype_name = str(self.dtype)
        if dtype_name.startswith("torch."):
            dtype_name = dtype_name[len("torch.") :]
        return {
            "device_type": str(self.device.type),
            "dtype": dtype_name,
            "attention_implementation": (
                "unknown" if implementation is None else str(implementation)
            ),
        }


def resolve_device(requested: str = "auto") -> Any:
    import torch

    value = str(requested).lower()
    if value == "auto":
        if torch.cuda.is_available():
            value = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            value = "mps"
        else:
            value = "cpu"
    if value not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if value == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available")
    return torch.device(value)


def resolve_dtype(requested: str, *, device: Any) -> Any | None:
    import torch

    value = str(requested).lower()
    if value == "auto":
        return None
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if value not in mapping:
        raise ValueError(
            "dtype must be auto, float32, float16, or bfloat16"
        )
    dtype = mapping[value]
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("float16 inference is not supported reliably on CPU")
    return dtype


def _checkpoint_state_dict(path: Path) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    safe_path = path / "model.safetensors"
    binary_path = path / "pytorch_model.bin"
    if safe_path.exists():
        state = load_file(str(safe_path), device="cpu")
    elif binary_path.exists():
        loaded = torch.load(binary_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise ValueError(f"Checkpoint state is not a mapping: {binary_path}")
        state = loaded
    else:
        raise FileNotFoundError(
            "Raw checkpoint loading currently requires model.safetensors or "
            f"pytorch_model.bin under {path}"
        )

    normalized: dict[str, Any] = {}
    for key, value in state.items():
        name = str(key)
        for prefix in ("_orig_mod.", "module."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        normalized[name] = value
    return normalized


def _load_exported_model(
    artifact: ArtifactReference,
    *,
    dtype: Any | None,
    attention_implementation: str,
) -> Any:
    from transformers import Qwen2ForCausalLM

    kwargs: dict[str, Any] = {"local_files_only": True}
    if dtype is not None:
        kwargs["torch_dtype"] = dtype
    if attention_implementation != "auto":
        kwargs["attn_implementation"] = attention_implementation
    return Qwen2ForCausalLM.from_pretrained(artifact.path, **kwargs)


def _load_training_checkpoint(
    artifact: ArtifactReference,
    *,
    metadata: RunMetadata,
    vocabulary: SeekVocabulary,
    attention_implementation: str,
) -> Any:
    from seek.training.model import build_model

    model_profile = dict(metadata.resolved_training_config["model"])
    model = build_model(
        model_profile,
        vocab_size=len(vocabulary),
        pad_token_id=vocabulary.token_id("[PAD]"),
        eos_token_id=vocabulary.token_id("[TIMELINE_END]"),
        attention_implementation=attention_implementation,
    )
    state = _checkpoint_state_dict(artifact.path)
    missing, unexpected = model.load_state_dict(state, strict=False)

    allowed_missing: set[str] = set()
    if bool(model.config.tie_word_embeddings):
        allowed_missing.add("lm_head.weight")
    disallowed_missing = sorted(set(missing) - allowed_missing)
    if disallowed_missing or unexpected:
        raise ValueError(
            "Checkpoint state does not match the reconstructed model. "
            f"Missing: {disallowed_missing}; unexpected: {sorted(unexpected)}"
        )
    model.tie_weights()
    return model


def _validate_loaded_model(
    bundle: SeekModelBundle,
) -> None:
    config = bundle.model.config
    bundle.vocabulary.validate_model_vocabulary_size(config.vocab_size)
    expected = bundle.metadata.resolved_training_config["model"]
    fields = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
        "tie_word_embeddings",
    )
    mismatches: list[str] = []
    for field in fields:
        observed = getattr(config, field)
        wanted = expected[field]
        if observed != wanted:
            mismatches.append(f"{field}: {observed!r} != {wanted!r}")
    if mismatches:
        raise ValueError(
            "Loaded model does not match the saved resolved configuration: "
            + "; ".join(mismatches)
        )
    if int(config.pad_token_id) != bundle.vocabulary.token_id("[PAD]"):
        raise ValueError("Model pad_token_id does not match the saved vocabulary")
    if int(config.eos_token_id) != bundle.vocabulary.token_id("[TIMELINE_END]"):
        raise ValueError("Model eos_token_id does not match [TIMELINE_END]")


def load_model_bundle(
    *,
    model_root: Path,
    run: str | Path,
    artifact: str | Path = "best",
    device: str = "auto",
    dtype: str = "auto",
    attention_implementation: str = "auto",
    verify_hashes: bool = True,
) -> SeekModelBundle:
    """Load an exported artifact or an arbitrary Accelerate checkpoint."""

    run_root = resolve_run_root(model_root, run)
    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
    reference = resolve_artifact(run_root, artifact)
    validate_artifact_identity(reference, metadata)
    vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
    vocabulary.require_tokens(
        {
            "[PAD]",
            "[UNK]",
            "[PATIENT_SEPARATOR]",
            "[TIMELINE_START]",
            "[TIMELINE_END]",
        }
    )
    vocabulary.validate_model_vocabulary_size(
        int(metadata.run_manifest["vocabulary_size"])
    )

    target_device = resolve_device(device)
    target_dtype = resolve_dtype(dtype, device=target_device)
    implementation = str(attention_implementation).lower()
    if implementation not in {"auto", "eager", "sdpa", "flash_attention_2"}:
        raise ValueError(
            "attention_implementation must be auto, eager, sdpa, or "
            "flash_attention_2"
        )

    if reference.kind == "exported":
        model = _load_exported_model(
            reference,
            dtype=target_dtype,
            attention_implementation=implementation,
        )
    else:
        model = _load_training_checkpoint(
            reference,
            metadata=metadata,
            vocabulary=vocabulary,
            attention_implementation=implementation,
        )
        if target_dtype is not None:
            model = model.to(dtype=target_dtype)

    model = model.to(target_device)
    model.eval()
    model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True
        model.generation_config.pad_token_id = vocabulary.token_id("[PAD]")
        model.generation_config.eos_token_id = vocabulary.token_id(
            "[TIMELINE_END]"
        )

    bundle = SeekModelBundle(
        model=model,
        vocabulary=vocabulary,
        metadata=metadata,
        artifact=reference,
        device=target_device,
        dtype=next(model.parameters()).dtype,
    )
    _validate_loaded_model(bundle)
    return bundle
