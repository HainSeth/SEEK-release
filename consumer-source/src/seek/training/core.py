"""Shared configuration and provenance utilities for SEEK model training."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_SPLITS = ("train", "tuning", "held_out")

# These settings affect monitoring, checkpoint retention, or when one process
# stops. They may change between invocations without changing optimizer updates
# or the scientific identity of the training trajectory.
LEGACY_NON_IDENTITY_RUNTIME_FIELDS = {
    "stop_after_step",
    "full_tuning_at_end",
}

NON_IDENTITY_RUNTIME_FIELDS = LEGACY_NON_IDENTITY_RUNTIME_FIELDS | {
    "log_every_steps",
    "evaluate_every_steps",
    "checkpoint_every_steps",
    "keep_last_checkpoints",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing configuration file: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_yaml(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        yaml.safe_dump(dict(value), sort_keys=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    output = deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in output
            and isinstance(output[key], dict)
            and isinstance(value, Mapping)
        ):
            output[key] = deep_merge(output[key], value)
        else:
            output[key] = deepcopy(value)
    return output


def resolve_training_configuration(
    config: Mapping[str, Any],
    *,
    model_name: str,
    runtime_profile: str,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    models = config.get("models", {})
    profiles = config.get("runtime_profiles", {})
    if model_name not in models:
        raise ValueError(
            f"Unknown model profile {model_name!r}; available: {sorted(models)}"
        )
    if runtime_profile not in profiles:
        raise ValueError(
            f"Unknown runtime profile {runtime_profile!r}; available: {sorted(profiles)}"
        )

    runtime = deep_merge(
        config.get("runtime_defaults", {}),
        profiles[runtime_profile],
    )
    if overrides:
        runtime = deep_merge(runtime, overrides)

    model = deep_merge(config.get("model_defaults", {}), models[model_name])
    context_length = int(runtime["context_length"])
    maximum = int(model["max_position_embeddings"])
    if not 1 < context_length <= maximum:
        raise ValueError(
            f"context_length must be in [2, {maximum}], found {context_length}"
        )
    if int(model["hidden_size"]) % int(model["num_attention_heads"]) != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    heads = int(model["num_attention_heads"])
    key_value_heads = int(model["num_key_value_heads"])
    if heads % key_value_heads != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

    peak = runtime.get("peak_learning_rate")
    if peak is None:
        peak = model.get("recommended_peak_learning_rate")
    if peak is None or float(peak) <= 0:
        raise ValueError("A positive peak learning rate is required")
    runtime["peak_learning_rate"] = float(peak)

    ratio = float(runtime["minimum_learning_rate_ratio"])
    if not 0 <= ratio <= 1:
        raise ValueError("minimum_learning_rate_ratio must be in [0, 1]")
    warmup_ratio = float(runtime["warmup_ratio"])
    if not 0 <= warmup_ratio < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")

    positive_integer_fields = (
        "epochs",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "cpu_threads",
        "log_every_steps",
        "evaluate_every_steps",
        "checkpoint_every_steps",
        "periodic_tuning_batches",
        "keep_last_checkpoints",
    )
    for field in positive_integer_fields:
        if int(runtime[field]) <= 0:
            raise ValueError(f"{field} must be positive")

    for field in ("planned_total_steps", "stop_after_step"):
        if runtime.get(field) is not None and int(runtime[field]) <= 0:
            raise ValueError(f"{field} must be positive when specified")

    if int(runtime["dataloader_workers"]) < 0:
        raise ValueError("dataloader_workers cannot be negative")
    if float(runtime["weight_decay"]) < 0:
        raise ValueError("weight_decay cannot be negative")
    if float(runtime["max_grad_norm"]) < 0:
        raise ValueError("max_grad_norm cannot be negative")

    return {
        "model_name": model_name,
        "runtime_profile": runtime_profile,
        "model": model,
        "runtime": runtime,
    }


def resolve_step_plan(
    runtime: Mapping[str, Any],
    *,
    updates_per_epoch: int,
) -> dict[str, int]:
    """Resolve the immutable schedule horizon and this invocation's stop point.

    ``planned_total_steps`` controls the learning-rate schedule and belongs to
    the scientific run identity. ``stop_after_step`` is an absolute global step
    at which the current invocation pauses and can be changed when resuming.
    """

    updates_per_epoch = int(updates_per_epoch)
    if updates_per_epoch <= 0:
        raise ValueError("updates_per_epoch must be positive")

    configured_plan = runtime.get("planned_total_steps")
    if configured_plan is None:
        planned_total_steps = updates_per_epoch * int(runtime["epochs"])
    else:
        planned_total_steps = int(configured_plan)
    if planned_total_steps <= 0:
        raise ValueError("planned_total_steps must be positive")

    configured_stop = runtime.get("stop_after_step")
    stop_after_step = (
        planned_total_steps if configured_stop is None else int(configured_stop)
    )
    if stop_after_step <= 0:
        raise ValueError("stop_after_step must be positive")
    if stop_after_step > planned_total_steps:
        raise ValueError(
            "stop_after_step cannot exceed planned_total_steps: "
            f"{stop_after_step} > {planned_total_steps}"
        )

    return {
        "planned_total_steps": planned_total_steps,
        "stop_after_step": stop_after_step,
    }


def _runtime_identity_configuration(
    runtime: Mapping[str, Any],
    *,
    planned_total_steps: int,
    excluded_fields: set[str],
) -> dict[str, Any]:
    identity = {
        key: deepcopy(value)
        for key, value in runtime.items()
        if key not in excluded_fields
    }
    identity.pop("epochs", None)
    identity["planned_total_steps"] = int(planned_total_steps)
    return identity


def scientific_runtime_configuration(
    runtime: Mapping[str, Any],
    *,
    planned_total_steps: int,
) -> dict[str, Any]:
    """Return settings that define the optimizer trajectory.

    Logging, evaluation cadence, checkpoint cadence, checkpoint retention,
    optional final evaluation, and an invocation's pause point are operational
    controls. They can change on resume without changing the underlying model
    update sequence.
    """

    return _runtime_identity_configuration(
        runtime,
        planned_total_steps=planned_total_steps,
        excluded_fields=NON_IDENTITY_RUNTIME_FIELDS,
    )


def legacy_scientific_runtime_configuration(
    runtime: Mapping[str, Any],
    *,
    planned_total_steps: int,
) -> dict[str, Any]:
    """Reproduce the version-0.3 run identity for resume compatibility."""

    return _runtime_identity_configuration(
        runtime,
        planned_total_steps=planned_total_steps,
        excluded_fields=LEGACY_NON_IDENTITY_RUNTIME_FIELDS,
    )


def resolve_device_kind(requested: str = "auto") -> str:
    requested = requested.lower()
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        for candidate in ("cuda", "mps", "cpu"):
            if available[candidate]:
                return candidate
        raise AssertionError("CPU should always be available")
    if requested not in available:
        raise ValueError("device must be one of auto, cuda, mps, or cpu")
    if not available[requested]:
        raise RuntimeError(f"Requested device is unavailable: {requested}")
    return requested


def resolve_mixed_precision(value: str, *, device_kind: str) -> str:
    normalized = str(value).lower()
    if normalized == "auto":
        if device_kind == "cuda":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        if device_kind == "mps":
            return "fp16"
        return "no"
    if normalized not in {"no", "fp16", "bf16"}:
        raise ValueError("mixed_precision must be auto, no, fp16, or bf16")
    if device_kind == "cpu" and normalized == "fp16":
        raise ValueError("fp16 training is not supported by this CPU profile")
    return normalized


def resolve_pin_memory(value: Any, *, device_kind: str) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).lower() == "auto":
        return device_kind == "cuda"
    raise ValueError("pin_memory must be true, false, or auto")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_commit(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_summary(*, device_kind: str, mixed_precision: str) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "created_at_utc": utc_now_iso(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_kind": device_kind,
        "mixed_precision": mixed_precision,
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
    }
    if torch.cuda.is_available():
        summary["cuda"] = {
            "version": torch.version.cuda,
            "devices": [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                }
                for index in range(torch.cuda.device_count())
            ],
        }
    return summary
