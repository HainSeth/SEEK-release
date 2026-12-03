"""Utilities for preparing SEEK checkpoints for isolated vLLM qualification.

This module does not import vLLM. It runs in the normal SEEK environment and
creates two lightweight artifacts under reports/:

* a Hugging Face-compatible model view consisting of a generated ``config.json``
  plus symlinks to the existing checkpoint weights; and
* a raw-token disease workload JSONL containing the frozen prompts and simple
  deterministic per-request seeds.

The resulting directory can be consumed from a separate vLLM virtual
environment without modifying the working SEEK/PyTorch environment.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from seek.evaluation.benchmark import load_benchmark_spec
from seek.evaluation.future_cohort import load_future_forecast_cohort
from seek.inference.artifacts import (
    load_run_metadata,
    resolve_artifact,
    resolve_run_root,
    validate_artifact_identity,
)
from seek.inference.vocabulary import SeekVocabulary


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _replace_link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        destination.unlink()
    destination.symlink_to(source.resolve())


def _checkpoint_weight_files(artifact_root: Path) -> tuple[Path, ...]:
    candidates: list[Path] = []
    for pattern in (
        "model.safetensors",
        "model.safetensors.index.json",
        "model-*.safetensors",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "pytorch_model-*.bin",
    ):
        candidates.extend(sorted(artifact_root.glob(pattern)))
    return tuple(dict.fromkeys(path.resolve() for path in candidates))


def _validate_safetensor_key_prefixes(weight_files: tuple[Path, ...]) -> None:
    """Fail fast if a raw checkpoint needs key normalization before vLLM load."""

    safe_files = [path for path in weight_files if path.suffix == ".safetensors"]
    if not safe_files:
        return
    try:
        from safetensors import safe_open
    except ImportError:
        return

    bad: list[str] = []
    for path in safe_files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("_orig_mod.") or key.startswith("module."):
                    bad.append(key)
                    if len(bad) >= 5:
                        break
        if bad:
            break
    if bad:
        raise ValueError(
            "Checkpoint contains compiled/DDP key prefixes and cannot be exposed "
            "to vLLM by symlink alone. Example keys: " + ", ".join(bad)
        )


def prepare_vllm_model_view(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
    artifact: str,
    output_root: Path,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Create a no-copy Hugging Face model directory for vLLM."""

    from transformers import Qwen2Config

    project_root = Path(project_root).resolve()
    run_root = resolve_run_root(_resolve(project_root, model_root), model_run)
    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
    reference = resolve_artifact(run_root, artifact)
    validate_artifact_identity(reference, metadata)
    vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
    vocabulary.require_tokens({"[PAD]", "[TIMELINE_END]"})

    profile = dict(metadata.resolved_training_config["model"])
    config = Qwen2Config(
        vocab_size=len(vocabulary),
        hidden_size=int(profile["hidden_size"]),
        intermediate_size=int(profile["intermediate_size"]),
        num_hidden_layers=int(profile["num_hidden_layers"]),
        num_attention_heads=int(profile["num_attention_heads"]),
        num_key_value_heads=int(profile["num_key_value_heads"]),
        hidden_act=str(profile.get("hidden_act", "silu")),
        max_position_embeddings=int(profile["max_position_embeddings"]),
        initializer_range=float(profile.get("initializer_range", 0.02)),
        rms_norm_eps=float(profile.get("rms_norm_eps", 1.0e-6)),
        use_cache=True,
        tie_word_embeddings=bool(profile.get("tie_word_embeddings", True)),
        rope_theta=float(profile.get("rope_theta", 10000.0)),
        attention_dropout=float(profile.get("attention_dropout", 0.0)),
        pad_token_id=vocabulary.token_id("[PAD]"),
        eos_token_id=vocabulary.token_id("[TIMELINE_END]"),
        bos_token_id=None,
    )
    config.architectures = ["Qwen2ForCausalLM"]

    model_view = Path(output_root).resolve() / "model"
    model_view.mkdir(parents=True, exist_ok=True)
    config.to_json_file(model_view / "config.json", use_diff=False)

    weight_files = _checkpoint_weight_files(reference.path)
    if not weight_files:
        raise FileNotFoundError(f"No checkpoint weights found under {reference.path}")
    _validate_safetensor_key_prefixes(weight_files)
    for source in weight_files:
        _replace_link(source, model_view / source.name)

    payload = {
        "format_version": "seek-vllm-model-view-v1",
        "run_name": metadata.run_name,
        "artifact": reference.name,
        "artifact_path": str(reference.path),
        "model_view": str(model_view),
        "architecture": "Qwen2ForCausalLM",
        "parameter_count": int(metadata.run_manifest.get("parameter_count") or 0),
        "vocabulary_size": len(vocabulary),
        "context_length": int(config.max_position_embeddings),
        "pad_token_id": int(config.pad_token_id),
        "eos_token_id": int(config.eos_token_id),
        "weight_files": [path.name for path in weight_files],
        "links_only": True,
    }
    (model_view / "seek_vllm_model_view.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def prepare_disease_raw_workload(
    *,
    project_root: Path,
    spec_path: Path,
    output_root: Path,
    limit: int,
    raw_max_tokens: int,
) -> dict[str, Any]:
    """Write repeated frozen disease prompts for raw-token engine benchmarking."""

    if int(limit) < 1 or int(raw_max_tokens) < 1:
        raise ValueError("limit and raw_max_tokens must be positive")

    project_root = Path(project_root).resolve()
    spec = load_benchmark_spec(_resolve(project_root, spec_path))
    common = dict(spec["future_forecasting"]["common_generation"])
    disease = dict(spec["future_forecasting"]["disease_risk"])
    cohort_root = _resolve(project_root, disease["cohort"]["path"])
    cohort_manifest, cases, _ = load_future_forecast_cohort(cohort_root)
    cases = cases[: int(limit)]
    rollout_count = int(common["num_rollouts"])
    base_seed = int(common["base_seed"])

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    workload = root / "workload.jsonl"
    lengths: list[int] = []
    with workload.open("w", encoding="utf-8") as handle:
        for case_index, case in enumerate(cases):
            prompt = [int(value) for value in case["prompt_token_ids"]]
            lengths.append(len(prompt))
            case_id = str(case["evaluation_case_id"])
            for rollout_id in range(rollout_count):
                # Simple deterministic request identity -> seed mapping. This is
                # reproducible/debuggable without making batch layout part of the
                # sampling contract.
                seed = base_seed + case_index * rollout_count + rollout_id
                row = {
                    "request_id": f"{case_id}::{rollout_id}",
                    "evaluation_case_id": case_id,
                    "rollout_id": int(rollout_id),
                    "seed": int(seed),
                    "prompt_token_ids": prompt,
                }
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    payload = {
        "format_version": "seek-vllm-raw-workload-v1",
        "benchmark": str(spec["benchmark"]["name"]),
        "cohort": str(cohort_manifest.get("name")),
        "case_count": len(cases),
        "rollouts_per_case": rollout_count,
        "request_count": len(cases) * rollout_count,
        "base_seed": base_seed,
        "seed_policy": "base_seed + case_index * rollouts_per_case + rollout_id",
        "raw_max_tokens": int(raw_max_tokens),
        "ignore_eos_for_benchmark": True,
        "sampling": {
            "temperature": float(common["temperature"]),
            "top_p": float(common["top_p"]),
            "top_k": int(common["top_k"]),
            "repetition_penalty": float(common["repetition_penalty"]),
        },
        "prompt_tokens": {
            "min": min(lengths),
            "median": float(statistics.median(lengths)),
            "max": max(lengths),
            "mean": float(statistics.fmean(lengths)),
        },
        "workload": str(workload),
    }
    (root / "workload_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
