"""Training, evaluation, benchmarking, and checkpointing for SEEK models."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import polars as pl
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset
from transformers import Qwen2ForCausalLM

from seek.training.core import (
    environment_summary,
    git_commit,
    legacy_scientific_runtime_configuration,
    load_yaml,
    resolve_device_kind,
    resolve_mixed_precision,
    resolve_pin_memory,
    resolve_step_plan,
    scientific_runtime_configuration,
    seed_everything,
    sha256_file,
    sha256_json,
    utc_now_iso,
    write_json,
    write_yaml,
)
from seek.training.dataset import EpochRandomSampler, PackedTokenDataset
from seek.training.model import build_model, estimate_qwen2_parameters
from seek.training.packing import load_vocabulary

LOGGER = logging.getLogger(__name__)


def _load_stream_manifest(stream_root: Path) -> dict[str, Any]:
    path = stream_root / "stream_manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing prepared stream manifest: {path}. Run the prepare command first."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "passed":
        raise ValueError(f"Prepared stream manifest is not valid: {path}")
    return manifest


def _stream_dataset(
    *,
    stream_root: Path,
    stream_manifest: Mapping[str, Any],
    split: str,
    context_length: int,
    evaluation: bool,
) -> PackedTokenDataset:
    split_manifest = stream_manifest["splits"][split]
    return PackedTokenDataset(
        stream_root / split_manifest["stream_path"],
        token_count=int(split_manifest["stream_token_count"]),
        context_length=context_length,
        pad_token_id=int(stream_manifest["pad_token_id"]),
        evaluation=evaluation,
    )


def _optimizer(model: torch.nn.Module, runtime: Mapping[str, Any]) -> AdamW:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return AdamW(
        [
            {"params": decay, "weight_decay": float(runtime["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(runtime["peak_learning_rate"]),
        betas=(float(runtime["adam_beta1"]), float(runtime["adam_beta2"])),
        eps=float(runtime["adam_epsilon"]),
    )


def _scheduler(
    optimizer: AdamW,
    *,
    total_steps: int,
    warmup_ratio: float,
    minimum_ratio: float,
) -> LambdaLR:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup_steps = int(round(total_steps * warmup_ratio))

    def multiplier(step: int) -> float:
        # LambdaLR evaluates step 0 during construction. Using step + 1 avoids
        # making the first optimizer update effectively zero during warmup.
        if warmup_steps and step < warmup_steps:
            return min(1.0, (step + 1) / warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=multiplier)


def _causal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    reduction: str,
) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        reduction=reduction,
    )


def _format_duration(seconds: float | int | None) -> str:
    if seconds is None or not math.isfinite(float(seconds)) or float(seconds) < 0:
        return "unknown"
    remaining = int(round(float(seconds)))
    days, remaining = divmod(remaining, 86_400)
    hours, remaining = divmod(remaining, 3_600)
    minutes, secs = divmod(remaining, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def _estimated_completion_at_utc(remaining_seconds: float) -> str:
    estimated = datetime.now(timezone.utc) + timedelta(seconds=max(0.0, remaining_seconds))
    return estimated.isoformat(timespec="seconds")


def _progress_snapshot(
    *,
    completed: int,
    total: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    completed = int(completed)
    total = int(total)
    elapsed_seconds = max(0.0, float(elapsed_seconds))
    if total <= 0:
        raise ValueError("Progress total must be positive")
    if not 0 <= completed <= total:
        raise ValueError(f"Progress completed must be in [0, {total}]")
    rate = completed / elapsed_seconds if elapsed_seconds > 0 and completed > 0 else 0.0
    remaining = total - completed
    eta_seconds = remaining / rate if rate > 0 else None
    return {
        "completed": completed,
        "total": total,
        "progress_fraction": completed / total,
        "progress_percent": 100.0 * completed / total,
        "elapsed_seconds": elapsed_seconds,
        "units_per_second": rate,
        "remaining_units": remaining,
        "eta_seconds": eta_seconds,
        "estimated_completion_at_utc": (
            None if eta_seconds is None else _estimated_completion_at_utc(eta_seconds)
        ),
    }


def _synchronize_for_timing(accelerator: Accelerator) -> None:
    device_type = accelerator.device.type
    if device_type == "cuda":
        torch.cuda.synchronize(accelerator.device)
    elif device_type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


@torch.no_grad()
def evaluate_loader(
    *,
    accelerator: Accelerator,
    model: torch.nn.Module,
    loader: DataLoader,
    max_batches: int | None,
    progress_label: str | None = None,
    progress_every_batches: int | None = None,
    exact_distributed_count: bool = False,
) -> dict[str, Any]:
    if max_batches is not None and int(max_batches) <= 0:
        raise ValueError("max_batches must be positive when specified")
    if progress_every_batches is not None and int(progress_every_batches) <= 0:
        raise ValueError("progress_every_batches must be positive when specified")

    try:
        available_batches = len(loader)
    except TypeError:
        available_batches = None
    if available_batches is None:
        total_batches = None if max_batches is None else int(max_batches)
    elif max_batches is None:
        total_batches = int(available_batches)
    else:
        total_batches = min(int(available_batches), int(max_batches))
    if total_batches is not None and total_batches <= 0:
        raise ValueError("Evaluation loader does not contain any batches")

    progress_interval: int | None = None
    if progress_label is not None:
        if progress_every_batches is not None:
            progress_interval = int(progress_every_batches)
        elif total_batches is not None:
            progress_interval = max(1, math.ceil(total_batches / 10))
        else:
            progress_interval = 10
        if accelerator.is_main_process:
            bounded_description = (
                "unknown" if total_batches is None else f"{total_batches:,}"
            )
            LOGGER.info(
                "%s: starting evaluation over %s batch(es) per process",
                progress_label,
                bounded_description,
            )

    was_training = model.training
    model.eval()
    sum_dtype = torch.float64 if accelerator.device.type != "mps" else torch.float32
    local_loss_sum = torch.zeros((), device=accelerator.device, dtype=sum_dtype)
    local_token_count = torch.zeros((), device=accelerator.device, dtype=torch.int64)
    batches = 0
    started = time.perf_counter()

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= int(max_batches):
            break
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        labels = batch["labels"]
        if exact_distributed_count and accelerator.num_processes > 1:
            # Accelerate may pad the last distributed batch. Gather per-example
            # statistics so it can truncate those padded examples at the tail.
            losses = F.cross_entropy(
                outputs.logits.float().reshape(-1, outputs.logits.shape[-1]), labels.reshape(-1),
                ignore_index=-100, reduction="none",
            ).reshape_as(labels)
            sums, counts = accelerator.gather_for_metrics(
                (losses.sum(dim=1, dtype=sum_dtype), (labels != -100).sum(dim=1))
            )
            local_loss_sum += sums.sum()
            local_token_count += counts.sum()
        else:
            local_loss_sum += _causal_loss(outputs.logits.float(), labels, reduction="sum").to(sum_dtype)
            local_token_count += (labels != -100).sum()
        batches += 1

        should_report = (
            progress_label is not None
            and progress_interval is not None
            and (
                batches == 1
                or batches % progress_interval == 0
                or (total_batches is not None and batches >= total_batches)
            )
        )
        if should_report:
            _synchronize_for_timing(accelerator)
            elapsed = max(1.0e-9, time.perf_counter() - started)
            if accelerator.is_main_process:
                if total_batches is None:
                    LOGGER.info(
                        "%s: %s batch(es), elapsed=%s, rate=%.3f batches/s",
                        progress_label,
                        f"{batches:,}",
                        _format_duration(elapsed),
                        batches / elapsed,
                    )
                else:
                    progress = _progress_snapshot(
                        completed=batches,
                        total=total_batches,
                        elapsed_seconds=elapsed,
                    )
                    LOGGER.info(
                        "%s: %s/%s batches (%.1f%%), elapsed=%s, ETA=%s, finish≈%s",
                        progress_label,
                        f"{batches:,}",
                        f"{total_batches:,}",
                        progress["progress_percent"],
                        _format_duration(elapsed),
                        _format_duration(progress["eta_seconds"]),
                        progress["estimated_completion_at_utc"],
                    )

    _synchronize_for_timing(accelerator)
    elapsed_seconds = max(1.0e-9, time.perf_counter() - started)
    if exact_distributed_count and accelerator.num_processes > 1:
        loss_sum, token_count = local_loss_sum, local_token_count
    else:
        loss_sum = accelerator.reduce(local_loss_sum, reduction="sum")
        token_count = accelerator.reduce(local_token_count, reduction="sum")
    count = int(token_count.item())
    if count <= 0:
        raise ValueError("Evaluation did not include any target tokens")
    mean_loss = float((loss_sum / token_count).item())
    perplexity = math.exp(mean_loss) if mean_loss < 80 else float("inf")
    if was_training:
        model.train()
    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "predicted_tokens": count,
        "batches_per_process": batches,
        "max_batches_per_process": (
            None if max_batches is None else int(max_batches)
        ),
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": count / elapsed_seconds,
        "batches_per_second_per_process": batches / elapsed_seconds,
    }


def _checkpoint_directories(run_root: Path) -> list[Path]:
    return sorted(
        [path for path in (run_root / "checkpoints").glob("step_*") if (path / "trainer_state.json").is_file()]
    )


def resolve_checkpoint(run_root: Path, value: str | Path) -> Path:
    if str(value) == "latest":
        checkpoints = _checkpoint_directories(run_root)
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoints found under {run_root}")
        return checkpoints[-1]
    path = Path(value)
    if not path.is_absolute():
        candidate = run_root / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    return path.resolve()


def _save_model_artifact(
    *,
    accelerator: Accelerator,
    model: torch.nn.Module,
    destination: Path,
    artifact_manifest: Mapping[str, Any],
) -> None:
    temporary = destination.with_name(f".{destination.name}.saving")
    if accelerator.is_main_process:
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    if hasattr(unwrapped, "_orig_mod"):
        unwrapped = unwrapped._orig_mod
    unwrapped.save_pretrained(
        temporary,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
        safe_serialization=True,
    )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        write_json(temporary / "artifact_manifest.json", artifact_manifest)
        shutil.rmtree(destination, ignore_errors=True)
        os.replace(temporary, destination)
    accelerator.wait_for_everyone()


def _save_checkpoint(
    *,
    accelerator: Accelerator,
    run_root: Path,
    trainer_state: Mapping[str, Any],
    keep_last: int,
) -> Path:
    global_step = int(trainer_state["global_step"])
    destination = run_root / "checkpoints" / f"step_{global_step:08d}"
    destination.mkdir(parents=True, exist_ok=True)
    accelerator.save_state(str(destination))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        write_json(destination / "trainer_state.json", trainer_state)
        checkpoints = _checkpoint_directories(run_root)
        for old in checkpoints[:-max(1, keep_last)]:
            shutil.rmtree(old, ignore_errors=True)
    accelerator.wait_for_everyone()
    return destination


def _append_metric(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), sort_keys=True, default=str) + "\n")


def _create_summary_writer(report_root: Path) -> Any | None:
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=str(report_root / "tensorboard"))
    except Exception as exc:  # pragma: no cover, optional reporting dependency
        LOGGER.warning("TensorBoard writer unavailable: %s", exc)
        return None


def _run_identity(
    *,
    size: str,
    resolved: Mapping[str, Any],
    planned_total_steps: int,
    process_count: int,
    stream_manifest: Mapping[str, Any],
    vocabulary_sha256: str,
    legacy_monitoring_identity: bool = False,
) -> str:
    runtime_identity = (
        legacy_scientific_runtime_configuration(
            resolved["runtime"],
            planned_total_steps=planned_total_steps,
        )
        if legacy_monitoring_identity
        else scientific_runtime_configuration(
            resolved["runtime"],
            planned_total_steps=planned_total_steps,
        )
    )
    return sha256_json(
        {
            "size": size,
            "model_name": resolved["model_name"],
            "model": resolved["model"],
            "runtime": runtime_identity,
            "process_count": int(process_count),
            "stream_source_fingerprint": stream_manifest["source_fingerprint"],
            "vocabulary_sha256": vocabulary_sha256,
        }
    )


def _same_scientific_configuration(
    current: Mapping[str, Any],
    original: Mapping[str, Any],
    *,
    planned_total_steps: int,
) -> bool:
    return (
        current.get("model_name") == original.get("model_name")
        and current.get("model") == original.get("model")
        and scientific_runtime_configuration(
            current["runtime"],
            planned_total_steps=planned_total_steps,
        )
        == scientific_runtime_configuration(
            original["runtime"],
            planned_total_steps=planned_total_steps,
        )
    )


def _write_training_summary_markdown(path: Path, summary: Mapping[str, Any]) -> None:
    full_tuning = summary.get("full_tuning") or {}
    lines = [
        "# SEEK foundation-model training report",
        "",
        f"Generated: `{summary['completed_at_utc']}`",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| status | {summary['status']} |",
        f"| model | {summary['model_display_name']} |",
        f"| dataset size | {summary['size']} |",
        f"| runtime profile | {summary['runtime_profile']} |",
        f"| parameters | {int(summary['parameter_count']):,} |",
        f"| optimizer steps completed | {int(summary['global_steps']):,} |",
        f"| planned optimizer steps | {int(summary['planned_total_steps']):,} |",
        f"| current invocation stop step | {int(summary['stop_after_step']):,} |",
        f"| training log cadence | every {int(summary['log_every_steps']):,} steps |",
        f"| periodic tuning cadence | every {int(summary['evaluate_every_steps']):,} steps |",
        f"| checkpoint cadence | every {int(summary['checkpoint_every_steps']):,} steps |",
        f"| remaining optimizer steps | {int(summary['remaining_steps']):,} |",
        f"| predicted training tokens | {int(summary['tokens_seen']):,} |",
        f"| invocation elapsed seconds | {float(summary['invocation_elapsed_seconds']):.3f} |",
        f"| cumulative elapsed seconds | {float(summary['cumulative_elapsed_seconds']):.3f} |",
        f"| invocation throughput (tokens/s) | {float(summary['invocation_tokens_per_second']):.3f} |",
        f"| cumulative throughput (tokens/s) | {float(summary['cumulative_tokens_per_second']):.3f} |",
        f"| invocation number | {int(summary['invocation_number']):,} |",
        f"| best periodic tuning loss | {summary.get('best_tuning_loss')} |",
        f"| best step | {summary.get('best_step')} |",
        f"| held-out used during training | {summary['held_out_used_during_training']} |",
    ]
    if full_tuning:
        lines.extend(
            [
                f"| final full tuning loss | {float(full_tuning['loss']):.6f} |",
                f"| final full tuning perplexity | {float(full_tuning['perplexity']):.6f} |",
                f"| full tuning predicted tokens | {int(full_tuning['predicted_tokens']):,} |",
            ]
        )
    lines.extend(
        [
            "",
            "The optimization and checkpoint-selection loop reads only train and tuning. Held-out evaluation occurs only through the explicit evaluation command.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total <= 0:
        raise ValueError("Dataset must contain at least one block")
    count = max(1, min(int(count), total))
    if count == 1:
        return [total // 2]
    return [
        (index * (total - 1)) // (count - 1)
        for index in range(count)
    ]


def _periodic_tuning_indices(
    dataset: PackedTokenDataset,
    *,
    requested_blocks: int,
) -> list[int]:
    """Select deterministic full-context tuning blocks only."""

    if dataset.full_window_count <= 0:
        raise ValueError(
            "Periodic tuning requires at least one complete context-length block"
        )
    return _evenly_spaced_indices(
        dataset.full_window_count,
        requested_blocks,
    )


def _timed_trainer_state(
    trainer_state: Mapping[str, Any],
    *,
    invocation_started: float,
    previous_cumulative_elapsed: float,
    invocation_number: int,
) -> dict[str, Any]:
    current = dict(trainer_state)
    invocation_elapsed = max(0.0, time.perf_counter() - invocation_started)
    current.update(
        {
            "invocation_count": int(invocation_number),
            "last_invocation_elapsed_seconds": invocation_elapsed,
            "cumulative_elapsed_seconds": (
                float(previous_cumulative_elapsed) + invocation_elapsed
            ),
        }
    )
    return current


def train_model(
    *,
    project_root: Path,
    size: str,
    resolved: Mapping[str, Any],
    tokenized_root: Path,
    stream_root: Path,
    run_root: Path,
    report_root: Path,
    device_request: str,
    resume: str | Path | None,
    force: bool,
) -> dict[str, Any]:
    runtime = dict(resolved["runtime"])
    model_profile = dict(resolved["model"])
    device_kind = resolve_device_kind(device_request)
    mixed_precision = resolve_mixed_precision(
        str(runtime["mixed_precision"]),
        device_kind=device_kind,
    )
    cpu_threads = max(1, int(runtime["cpu_threads"]))
    torch.set_num_threads(min(cpu_threads, os.cpu_count() or cpu_threads))
    seed = int(runtime["seed"])
    seed_everything(seed)

    stream_manifest = _load_stream_manifest(stream_root)
    vocabulary_path = tokenized_root / "metadata" / "vocabulary.parquet"
    tokenizer_manifest_path = tokenized_root / "metadata" / "tokenizer_manifest.json"
    vocabulary, token_ids = load_vocabulary(vocabulary_path)
    if int(stream_manifest["vocabulary_size"]) != vocabulary.height:
        raise ValueError("Prepared stream vocabulary does not match tokenized metadata")
    if stream_manifest["source"]["vocabulary"]["sha256"] != sha256_file(vocabulary_path):
        raise ValueError("Prepared streams were built from a different vocabulary")
    if (
        stream_manifest["source"]["tokenizer_manifest"]["sha256"]
        != sha256_file(tokenizer_manifest_path)
    ):
        raise ValueError("Prepared streams were built from a different tokenizer manifest")

    parameter_count = estimate_qwen2_parameters(
        vocab_size=vocabulary.height,
        hidden_size=int(model_profile["hidden_size"]),
        intermediate_size=int(model_profile["intermediate_size"]),
        num_hidden_layers=int(model_profile["num_hidden_layers"]),
        num_attention_heads=int(model_profile["num_attention_heads"]),
        num_key_value_heads=int(model_profile["num_key_value_heads"]),
        tie_word_embeddings=bool(model_profile["tie_word_embeddings"]),
    )

    accelerator = Accelerator(
        cpu=(device_kind == "cpu"),
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=int(runtime["gradient_accumulation_steps"]),
    )
    if accelerator.is_main_process:
        if run_root.exists() and resume is None:
            if not force:
                raise FileExistsError(
                    f"Training run already exists: {run_root}. Use --force or --resume."
                )
            shutil.rmtree(run_root)
            shutil.rmtree(report_root, ignore_errors=True)
        run_root.mkdir(parents=True, exist_ok=True)
        report_root.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    context_length = int(runtime["context_length"])
    train_dataset = _stream_dataset(
        stream_root=stream_root,
        stream_manifest=stream_manifest,
        split="train",
        context_length=context_length,
        evaluation=bool(runtime.get("include_final_partial_window", False)),
    )
    release_pass = bool(runtime.get("release_full_pass", False))
    if release_pass:
        if set(stream_manifest["splits"]) != {"train", "held_out"}:
            raise ValueError("Release training requires exactly train and held_out splits")
        if not runtime.get("include_final_partial_window") or runtime.get("planned_total_steps") is not None:
            raise ValueError("Release training requires every window and an epoch-based step plan")
        if runtime.get("full_tuning_at_end") or int(runtime["epochs"]) != 1:
            raise ValueError("Release profile trains one complete epoch without tuning")
    train_sampler = EpochRandomSampler(train_dataset, seed=seed)
    pin_memory = resolve_pin_memory(runtime["pin_memory"], device_kind=device_kind)
    loader_arguments = {
        "batch_size": int(runtime["micro_batch_size"]),
        "num_workers": int(runtime["dataloader_workers"]),
        "pin_memory": pin_memory,
    }
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        drop_last=False,
        **loader_arguments,
    )
    periodic_tuning_indices: list[int] = []
    tuning_loader = periodic_tuning_loader = None
    if not release_pass:
        tuning_dataset = _stream_dataset(
            stream_root=stream_root,
            stream_manifest=stream_manifest,
            split="tuning",
            context_length=context_length,
            evaluation=True,
        )
        tuning_loader = DataLoader(
            tuning_dataset,
            shuffle=False,
            drop_last=False,
            **loader_arguments,
        )
        requested_periodic_blocks = (
            int(runtime["periodic_tuning_batches"])
            * int(runtime["micro_batch_size"])
            * accelerator.num_processes
        )
        periodic_tuning_indices = _periodic_tuning_indices(
            tuning_dataset,
            requested_blocks=requested_periodic_blocks,
        )
        periodic_tuning_loader = DataLoader(
            Subset(tuning_dataset, periodic_tuning_indices),
            shuffle=False,
            drop_last=False,
            **loader_arguments,
        )

    model = build_model(
        model_profile,
        vocab_size=vocabulary.height,
        pad_token_id=int(token_ids["[PAD]"]),
        eos_token_id=int(token_ids["[TIMELINE_END]"]),
        attention_implementation=str(runtime["attention_implementation"]),
    )
    if bool(runtime["gradient_checkpointing"]):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if bool(runtime["torch_compile"]):
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is unavailable in this PyTorch build")
        model = torch.compile(model)

    optimizer = _optimizer(model, runtime)
    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    if not release_pass:
        tuning_loader, periodic_tuning_loader = accelerator.prepare(tuning_loader, periodic_tuning_loader)

    updates_per_epoch = math.ceil(
        len(train_loader) / int(runtime["gradient_accumulation_steps"])
    )
    step_plan = resolve_step_plan(
        runtime,
        updates_per_epoch=updates_per_epoch,
    )
    planned_total_steps = int(step_plan["planned_total_steps"])
    stop_after_step = int(step_plan["stop_after_step"])
    release_milestones = (
        {math.ceil(planned_total_steps * fraction / 100) for fraction in (1, 3, 10, 30)}
        if release_pass else set()
    )


    scheduler = _scheduler(
        optimizer,
        total_steps=planned_total_steps,
        warmup_ratio=float(runtime["warmup_ratio"]),
        minimum_ratio=float(runtime["minimum_learning_rate_ratio"]),
    )
    accelerator.register_for_checkpointing(scheduler)

    run_identity = _run_identity(
        size=size,
        resolved=resolved,
        planned_total_steps=planned_total_steps,
        process_count=accelerator.num_processes,
        stream_manifest=stream_manifest,
        vocabulary_sha256=sha256_file(vocabulary_path),
    )

    existing_manifest_path = run_root / "run_manifest.json"
    existing_run_manifest: dict[str, Any] | None = None
    if resume is not None:
        if not existing_manifest_path.exists():
            raise FileNotFoundError(
                f"Cannot resume without a run manifest: {existing_manifest_path}"
            )
        existing_run_manifest = json.loads(
            existing_manifest_path.read_text(encoding="utf-8")
        )
        existing_identity = existing_run_manifest.get("run_identity")
        if existing_identity != run_identity:
            # Version 0.3 included logging/evaluation/checkpoint cadence in the
            # run identity. Accept those existing runs when all optimizer-
            # defining settings still match, then preserve their original hash
            # so saved checkpoints remain loadable.
            original_resolved_path = run_root / "resolved_training_config.yaml"
            if not original_resolved_path.exists():
                raise ValueError(
                    "The resume request changed the run identity and the original "
                    "resolved configuration is unavailable for compatibility checks"
                )
            original_resolved = load_yaml(original_resolved_path)
            legacy_identity = _run_identity(
                size=size,
                resolved=original_resolved,
                planned_total_steps=planned_total_steps,
                process_count=accelerator.num_processes,
                stream_manifest=stream_manifest,
                vocabulary_sha256=sha256_file(vocabulary_path),
                legacy_monitoring_identity=True,
            )
            compatible_legacy_run = (
                existing_identity == legacy_identity
                and _same_scientific_configuration(
                    resolved,
                    original_resolved,
                    planned_total_steps=planned_total_steps,
                )
            )
            if not compatible_legacy_run:
                raise ValueError(
                    "The resume request does not match the original dataset, model, "
                    "planned schedule, optimizer configuration, process count, or "
                    "vocabulary"
                )
            run_identity = str(existing_identity)
            LOGGER.info(
                "Preserving legacy run identity while applying updated monitoring "
                "or checkpoint cadence"
            )
        else:
            run_identity = str(existing_identity)

    trainer_state: dict[str, Any] = {
        "global_step": 0,
        "epoch": 0,
        "batches_consumed_in_epoch": 0,
        "tokens_seen": 0,
        "best_tuning_loss": None,
        "best_step": None,
        "planned_total_steps": planned_total_steps,
        "run_identity": run_identity,
        "invocation_count": 0,
        "last_invocation_elapsed_seconds": 0.0,
        "cumulative_elapsed_seconds": 0.0,
    }
    if resume is not None:
        checkpoint = resolve_checkpoint(run_root, resume)
        accelerator.load_state(str(checkpoint))
        state_path = checkpoint / "trainer_state.json"
        if not state_path.exists():
            raise FileNotFoundError(f"Checkpoint lacks trainer_state.json: {checkpoint}")
        trainer_state.update(json.loads(state_path.read_text(encoding="utf-8")))
        if trainer_state.get("run_identity") != run_identity:
            raise ValueError("Checkpoint run identity does not match this run")
        if int(trainer_state.get("planned_total_steps", -1)) != planned_total_steps:
            raise ValueError("Checkpoint planned_total_steps does not match this run")
        LOGGER.info("Resumed from %s at step %s", checkpoint, trainer_state["global_step"])

    global_step = int(trainer_state["global_step"])
    finalize_checkpoint = (
        global_step == planned_total_steps and resume is not None
        and (not (run_root / "final" / "artifact_manifest.json").exists()
             or existing_run_manifest.get("status") != "passed")
    )
    if global_step >= planned_total_steps and not finalize_checkpoint:
        raise ValueError(
            f"Training run is already complete at step {global_step}/{planned_total_steps}"
        )
    if stop_after_step <= global_step and not finalize_checkpoint:
        raise ValueError(
            "stop_after_step must be greater than the resumed global step: "
            f"{stop_after_step} <= {global_step}"
        )

    invocation_number = int(trainer_state.get("invocation_count", 0)) + 1
    invocation_dir = report_root / "invocations" / f"invocation_{invocation_number:04d}"

    if accelerator.is_main_process:
        shutil.copy2(vocabulary_path, run_root / "vocabulary.parquet")
        shutil.copy2(tokenizer_manifest_path, run_root / "tokenizer_manifest.json")
        resolved_path = run_root / "resolved_training_config.yaml"
        if not resolved_path.exists():
            write_yaml(resolved_path, resolved)
        write_yaml(invocation_dir / "resolved_invocation_config.yaml", resolved)

        run_manifest = {
            **(existing_run_manifest or {}),
            "status": "running",
            "created_at_utc": (
                existing_run_manifest.get("created_at_utc")
                if existing_run_manifest
                else utc_now_iso()
            ),
            "last_started_at_utc": utc_now_iso(),
            "run_identity": run_identity,
            "size": size,
            "model_name": resolved["model_name"],
            "model_display_name": model_profile["display_name"],
            "runtime_profile": resolved["runtime_profile"],
            "source_tokenized_root": str(tokenized_root),
            "source_stream_root": str(stream_root),
            "stream_source_fingerprint": stream_manifest["source_fingerprint"],
            "vocabulary_size": vocabulary.height,
            "parameter_count": parameter_count,
            "train_stream_tokens": int(
                stream_manifest["splits"]["train"]["stream_token_count"]
            ),
            "training_tokens_per_parameter_for_one_stream_pass": (
                int(stream_manifest["splits"]["train"]["stream_token_count"])
                / parameter_count
            ),
            "vocabulary_sha256": sha256_file(vocabulary_path),
            "tokenizer_manifest_sha256": sha256_file(tokenizer_manifest_path),
            "git_commit": git_commit(Path(__file__).resolve().parents[3] if release_pass else project_root),
            "held_out_used_during_training": False,
            "process_count": accelerator.num_processes,
            "updates_per_epoch": updates_per_epoch,
            "planned_total_steps": planned_total_steps,
            "current_stop_after_step": stop_after_step,
            "current_log_every_steps": int(runtime["log_every_steps"]),
            "current_evaluate_every_steps": int(runtime["evaluate_every_steps"]),
            "current_checkpoint_every_steps": int(runtime["checkpoint_every_steps"]),
            "invocation_count": invocation_number,
            "effective_sequences_per_optimizer_step": (
                int(runtime["micro_batch_size"])
                * int(runtime["gradient_accumulation_steps"])
                * accelerator.num_processes
            ),
            "effective_tokens_per_optimizer_step": (
                int(runtime["context_length"])
                * int(runtime["micro_batch_size"])
                * int(runtime["gradient_accumulation_steps"])
                * accelerator.num_processes
            ),
            "periodic_tuning_full_blocks": len(periodic_tuning_indices),
        }
        write_json(run_root / "run_manifest.json", run_manifest)
        invocation_environment = environment_summary(
            device_kind=device_kind,
            mixed_precision=mixed_precision,
        )
        write_json(invocation_dir / "environment.json", invocation_environment)
        initial_environment = report_root / "environment.json"
        if not initial_environment.exists():
            write_json(initial_environment, invocation_environment)
    accelerator.wait_for_everyone()

    metrics_path = report_root / "metrics.jsonl"
    writer = _create_summary_writer(report_root) if accelerator.is_main_process else None
    invocation_started = time.perf_counter()
    invocation_start_step = int(trainer_state["global_step"])
    invocation_start_tokens = int(trainer_state["tokens_seen"])
    previous_cumulative_elapsed = float(
        trainer_state.get("cumulative_elapsed_seconds", 0.0)
    )
    tokens_seen = invocation_start_tokens
    best_loss = trainer_state.get("best_tuning_loss")
    best_step = trainer_state.get("best_step")
    start_epoch = int(trainer_state["epoch"])
    start_batch = int(trainer_state["batches_consumed_in_epoch"])
    maximum_epochs = max(
        int(runtime["epochs"]),
        math.ceil(planned_total_steps / max(1, updates_per_epoch)),
    )
    logging_loss_sum = 0.0
    logging_tokens = 0
    model.train()
    stop_checkpoint: Path | None = None

    invocation_steps_planned = stop_after_step - invocation_start_step
    if accelerator.is_main_process:
        if invocation_start_step > 0 and previous_cumulative_elapsed > 0:
            historical_seconds_per_step = (
                previous_cumulative_elapsed / invocation_start_step
            )
            initial_eta_seconds = (
                invocation_steps_planned * historical_seconds_per_step
            )
            LOGGER.info(
                "invocation=%s step=%s->%s (%s steps), prior pace=%.1f s/step, "
                "estimated duration=%s, finish≈%s",
                invocation_number,
                invocation_start_step,
                stop_after_step,
                f"{invocation_steps_planned:,}",
                historical_seconds_per_step,
                _format_duration(initial_eta_seconds),
                _estimated_completion_at_utc(initial_eta_seconds),
            )
        else:
            LOGGER.info(
                "invocation=%s step=%s->%s (%s steps); ETA will appear after "
                "the first progress update",
                invocation_number,
                invocation_start_step,
                stop_after_step,
                f"{invocation_steps_planned:,}",
            )

    for epoch in range(start_epoch, start_epoch if finalize_checkpoint else maximum_epochs):
        train_sampler.set_epoch(epoch)
        resume_batch = start_batch if epoch == start_epoch else 0
        epoch_loader = (
            accelerator.skip_first_batches(train_loader, resume_batch)
            if resume_batch else train_loader
        )
        for batch_index, batch in enumerate(epoch_loader, start=resume_batch):

            valid_tokens_local = (batch["labels"] != -100).sum()
            with accelerator.accumulate(model):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
                loss = _causal_loss(outputs.logits, batch["labels"], reduction="mean")
                accelerator.backward(loss)
                if accelerator.sync_gradients and float(runtime["max_grad_norm"]) > 0:
                    accelerator.clip_grad_norm_(
                        model.parameters(),
                        float(runtime["max_grad_norm"]),
                    )
                optimizer.step()
                optimizer.zero_grad()

            global_tokens = accelerator.reduce(valid_tokens_local, reduction="sum")
            batch_tokens = int(global_tokens.item())
            tokens_seen += batch_tokens
            local_loss_sum = loss.detach().float() * valid_tokens_local.float()
            global_loss_sum = accelerator.reduce(local_loss_sum, reduction="sum")
            logging_loss_sum += float(global_loss_sum.item())
            logging_tokens += batch_tokens

            if not accelerator.sync_gradients:
                continue

            scheduler.step()
            global_step += 1
            trainer_state.update(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "batches_consumed_in_epoch": batch_index + 1,
                    "tokens_seen": tokens_seen,
                    "best_tuning_loss": best_loss,
                    "best_step": best_step,
                    "planned_total_steps": planned_total_steps,
                    "run_identity": run_identity,
                }
            )

            if (
                global_step % int(runtime["log_every_steps"]) == 0
                or global_step == 1
                or global_step == stop_after_step
            ):
                train_loss = logging_loss_sum / max(1, logging_tokens)
                invocation_elapsed = max(
                    1.0e-9,
                    time.perf_counter() - invocation_started,
                )
                invocation_tokens = tokens_seen - invocation_start_tokens
                cumulative_elapsed = previous_cumulative_elapsed + invocation_elapsed
                invocation_steps_completed = global_step - invocation_start_step
                progress = _progress_snapshot(
                    completed=invocation_steps_completed,
                    total=invocation_steps_planned,
                    elapsed_seconds=invocation_elapsed,
                )
                row = {
                    "type": "train",
                    "created_at_utc": utc_now_iso(),
                    "invocation_number": invocation_number,
                    "step": global_step,
                    "planned_total_steps": planned_total_steps,
                    "stop_after_step": stop_after_step,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "tokens_seen": tokens_seen,
                    "invocation_tokens_seen": invocation_tokens,
                    "tokens_per_second": invocation_tokens / invocation_elapsed,
                    "invocation_tokens_per_second": (
                        invocation_tokens / invocation_elapsed
                    ),
                    "cumulative_tokens_per_second": (
                        tokens_seen / max(cumulative_elapsed, 1.0e-9)
                    ),
                    "invocation_elapsed_seconds": invocation_elapsed,
                    "invocation_steps_completed": invocation_steps_completed,
                    "invocation_steps_planned": invocation_steps_planned,
                    "seconds_per_optimizer_step": (
                        invocation_elapsed / max(1, invocation_steps_completed)
                    ),
                    "invocation_progress_percent": progress["progress_percent"],
                    "eta_seconds_to_stop": progress["eta_seconds"],
                    "estimated_stop_at_utc": progress[
                        "estimated_completion_at_utc"
                    ],
                    "overall_progress_percent": (
                        100.0 * global_step / planned_total_steps
                    ),
                }
                if accelerator.is_main_process:
                    _append_metric(metrics_path, row)
                    LOGGER.info(
                        "step=%s/%s loss=%.6f lr=%.3e tokens=%s "
                        "rate=%.1f tok/s elapsed=%s ETA(step %s)=%s finish≈%s",
                        global_step,
                        planned_total_steps,
                        train_loss,
                        row["learning_rate"],
                        f"{tokens_seen:,}",
                        row["invocation_tokens_per_second"],
                        _format_duration(invocation_elapsed),
                        stop_after_step,
                        _format_duration(progress["eta_seconds"]),
                        progress["estimated_completion_at_utc"],
                    )
                    if writer is not None:
                        writer.add_scalar("train/loss", train_loss, global_step)
                        writer.add_scalar(
                            "train/learning_rate",
                            row["learning_rate"],
                            global_step,
                        )
                        writer.add_scalar(
                            "train/invocation_tokens_per_second",
                            row["invocation_tokens_per_second"],
                            global_step,
                        )
                        writer.add_scalar(
                            "train/cumulative_tokens_per_second",
                            row["cumulative_tokens_per_second"],
                            global_step,
                        )
                        writer.add_scalar(
                            "train/eta_seconds_to_stop",
                            0.0
                            if progress["eta_seconds"] is None
                            else float(progress["eta_seconds"]),
                            global_step,
                        )
                logging_loss_sum = 0.0
                logging_tokens = 0

            reached_invocation_stop = global_step >= stop_after_step
            reached_training_end = global_step >= planned_total_steps
            should_evaluate = (
                global_step % int(runtime["evaluate_every_steps"]) == 0
                or reached_invocation_stop
                or reached_training_end
            )
            if should_evaluate and not release_pass:
                tuning = evaluate_loader(
                    accelerator=accelerator,
                    model=model,
                    loader=periodic_tuning_loader,
                    max_batches=None,
                    progress_label=None,
                )
                tuning_row = {
                    "type": "tuning_periodic",
                    "created_at_utc": utc_now_iso(),
                    "invocation_number": invocation_number,
                    "step": global_step,
                    "full_context_blocks": len(periodic_tuning_indices),
                    **tuning,
                }
                if accelerator.is_main_process:
                    _append_metric(metrics_path, tuning_row)
                    LOGGER.info(
                        "tuning step=%s loss=%.6f perplexity=%.3f tokens=%s "
                        "elapsed=%s rate=%.1f tok/s",
                        global_step,
                        tuning["loss"],
                        tuning["perplexity"],
                        f"{tuning['predicted_tokens']:,}",
                        _format_duration(tuning["elapsed_seconds"]),
                        tuning["tokens_per_second"],
                    )
                    if writer is not None:
                        writer.add_scalar("tuning/loss", tuning["loss"], global_step)
                        writer.add_scalar(
                            "tuning/perplexity",
                            tuning["perplexity"],
                            global_step,
                        )
                if best_loss is None or float(tuning["loss"]) < float(best_loss):
                    best_loss = float(tuning["loss"])
                    best_step = global_step
                    trainer_state["best_tuning_loss"] = best_loss
                    trainer_state["best_step"] = best_step
                    _save_model_artifact(
                        accelerator=accelerator,
                        model=model,
                        destination=run_root / "best",
                        artifact_manifest={
                            "artifact": "best",
                            "selected_on": "periodic_tuning_loss",
                            "step": global_step,
                            "tuning": tuning,
                            "run_identity": run_identity,
                        },
                    )

            if global_step in release_milestones and not reached_training_end:
                _save_model_artifact(
                    accelerator=accelerator, model=model,
                    destination=run_root / "milestones" / f"step_{global_step:08d}",
                    artifact_manifest={"artifact": "milestone", "step": global_step,
                                       "tokens_seen": tokens_seen, "run_identity": run_identity},
                )

            should_checkpoint = (
                global_step % int(runtime["checkpoint_every_steps"]) == 0
                or reached_invocation_stop
                or reached_training_end
            )
            if should_checkpoint:
                trainer_state.update(
                    {
                        "best_tuning_loss": best_loss,
                        "best_step": best_step,
                        "status": (
                            "complete" if reached_training_end else "paused"
                        ),
                    }
                )
                trainer_state = _timed_trainer_state(
                    trainer_state,
                    invocation_started=invocation_started,
                    previous_cumulative_elapsed=previous_cumulative_elapsed,
                    invocation_number=invocation_number,
                )
                checkpoint_path = _save_checkpoint(
                    accelerator=accelerator,
                    run_root=run_root,
                    trainer_state=trainer_state,
                    keep_last=int(runtime["keep_last_checkpoints"]),
                )
                if reached_invocation_stop or reached_training_end:
                    stop_checkpoint = checkpoint_path

            if reached_invocation_stop or reached_training_end:
                break

        if global_step >= stop_after_step or global_step >= planned_total_steps:
            break
        start_batch = 0
        trainer_state["epoch"] = epoch + 1
        trainer_state["batches_consumed_in_epoch"] = 0

    completed = global_step >= planned_total_steps
    status = "passed" if completed else "paused"

    full_tuning: dict[str, Any] | None = None
    if completed and bool(runtime["full_tuning_at_end"]):
        full_tuning = evaluate_loader(
            accelerator=accelerator,
            model=model,
            loader=tuning_loader,
            max_batches=None,
            progress_label=f"full tuning at step {global_step}",
        )
        if accelerator.is_main_process:
            _append_metric(
                metrics_path,
                {
                    "type": "tuning_full",
                    "created_at_utc": utc_now_iso(),
                    "invocation_number": invocation_number,
                    "step": global_step,
                    **full_tuning,
                },
            )

    if completed and release_pass:
        if global_step != updates_per_epoch or trainer_state["batches_consumed_in_epoch"] != len(train_loader):
            raise ValueError("A release run must consume every batch of the shuffled training epoch")
        if tokens_seen < train_dataset.possible_targets:
            raise ValueError("Final exposure is smaller than a complete stream pass")
    if completed:
        final_manifest = {
            "artifact": "final",
            "step": global_step,
            "tokens_seen": tokens_seen,
            "full_tuning": full_tuning,
            "run_identity": run_identity,
        }
        if release_pass:
            # EpochRandomSampler is a permutation. Accelerate may repeat a few
            # examples to pad the last distributed batch; those are extra work.
            final_manifest["coverage"] = {
                "completed_passes": 1,
                "unique_stream_targets": train_dataset.possible_targets,
                "unique_windows": len(train_dataset),
                "extra_targets_from_batch_padding": tokens_seen - train_dataset.possible_targets,
            }
        _save_model_artifact(
            accelerator=accelerator,
            model=model,
            destination=run_root / "final",
            artifact_manifest=final_manifest,
        )

    invocation_elapsed = max(0.0, time.perf_counter() - invocation_started)
    invocation_tokens = tokens_seen - invocation_start_tokens
    cumulative_elapsed = previous_cumulative_elapsed + invocation_elapsed
    trainer_state.update(
        {
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "best_tuning_loss": best_loss,
            "best_step": best_step,
            "planned_total_steps": planned_total_steps,
            "status": "complete" if completed else "paused",
            "invocation_count": invocation_number,
            "last_invocation_elapsed_seconds": invocation_elapsed,
            "cumulative_elapsed_seconds": cumulative_elapsed,
        }
    )

    # Refresh the lightweight trainer-state JSON in the stopping checkpoint so
    # cumulative timing includes final evaluation and artifact/report overhead.
    if stop_checkpoint is not None and accelerator.is_main_process:
        write_json(stop_checkpoint / "trainer_state.json", trainer_state)
    accelerator.wait_for_everyone()

    summary = {
        "status": status,
        "completed_at_utc": utc_now_iso(),
        "size": size,
        "model_name": resolved["model_name"],
        "model_display_name": model_profile["display_name"],
        "runtime_profile": resolved["runtime_profile"],
        "parameter_count": parameter_count,
        "global_steps": global_step,
        "planned_total_steps": planned_total_steps,
        "stop_after_step": stop_after_step,
        "log_every_steps": int(runtime["log_every_steps"]),
        "evaluate_every_steps": int(runtime["evaluate_every_steps"]),
        "checkpoint_every_steps": int(runtime["checkpoint_every_steps"]),
        "remaining_steps": max(0, planned_total_steps - global_step),
        "tokens_seen": tokens_seen,
        "invocation_tokens_seen": invocation_tokens,
        "invocation_number": invocation_number,
        "invocation_elapsed_seconds": invocation_elapsed,
        "cumulative_elapsed_seconds": cumulative_elapsed,
        "invocation_tokens_per_second": (
            invocation_tokens / max(invocation_elapsed, 1.0e-9)
        ),
        "cumulative_tokens_per_second": (
            tokens_seen / max(cumulative_elapsed, 1.0e-9)
        ),
        # Backward-compatible aliases now use cumulative values.
        "elapsed_seconds": cumulative_elapsed,
        "tokens_per_second": tokens_seen / max(cumulative_elapsed, 1.0e-9),
        "best_tuning_loss": best_loss,
        "best_step": best_step,
        "full_tuning": full_tuning,
        "held_out_used_during_training": False,
        "run_identity": run_identity,
        "checkpoint": None if stop_checkpoint is None else str(stop_checkpoint),
        "final_artifact_written": completed,
    }
    if accelerator.is_main_process:
        write_json(report_root / "training.json", summary)
        write_json(invocation_dir / "summary.json", summary)
        _write_training_summary_markdown(
            report_root / "training_summary.md",
            summary,
        )
        manifest_path = run_root / "run_manifest.json"
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_manifest.update(
            {
                "status": status,
                "last_updated_at_utc": summary["completed_at_utc"],
                "completed_at_utc": (
                    summary["completed_at_utc"] if completed else None
                ),
                "paused_at_utc": (
                    None if completed else summary["completed_at_utc"]
                ),
                "global_steps": global_step,
                "planned_total_steps": planned_total_steps,
                "current_stop_after_step": stop_after_step,
                "current_log_every_steps": int(runtime["log_every_steps"]),
                "current_evaluate_every_steps": int(runtime["evaluate_every_steps"]),
                "current_checkpoint_every_steps": int(runtime["checkpoint_every_steps"]),
                "remaining_steps": summary["remaining_steps"],
                "tokens_seen": tokens_seen,
                "best_step": best_step,
                "best_tuning_loss": best_loss,
                "invocation_count": invocation_number,
                "cumulative_elapsed_seconds": cumulative_elapsed,
                "cumulative_tokens_per_second": summary[
                    "cumulative_tokens_per_second"
                ],
            }
        )
        write_json(manifest_path, run_manifest)
        if writer is not None:
            writer.flush()
            writer.close()
    accelerator.wait_for_everyone()
    return summary


def evaluate_artifact(
    *,
    run_root: Path,
    report_root: Path,
    stream_root: Path,
    split: str,
    artifact: str,
    device_request: str,
    batch_size: int | None,
    max_batches: int | None,
    progress_every_batches: int | None,
) -> dict[str, Any]:
    if split not in {"tuning", "held_out"}:
        raise ValueError("Evaluation split must be tuning or held_out")
    if max_batches is not None and int(max_batches) <= 0:
        raise ValueError("max_batches must be positive when specified")
    if progress_every_batches is not None and int(progress_every_batches) <= 0:
        raise ValueError("progress_every_batches must be positive when specified")

    resolved_path = run_root / "resolved_training_config.yaml"
    if not resolved_path.exists():
        raise FileNotFoundError(f"Missing resolved training config: {resolved_path}")
    import yaml

    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    runtime = resolved["runtime"]
    device_kind = resolve_device_kind(device_request)
    mixed_precision = resolve_mixed_precision(
        str(runtime["mixed_precision"]),
        device_kind=device_kind,
    )
    accelerator = Accelerator(
        cpu=(device_kind == "cpu"),
        mixed_precision=mixed_precision,
    )
    stream_manifest = _load_stream_manifest(stream_root)
    run_manifest_path = run_root / "run_manifest.json"
    if not run_manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {run_manifest_path}")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if (
        run_manifest.get("stream_source_fingerprint")
        != stream_manifest.get("source_fingerprint")
    ):
        raise ValueError(
            "The prepared evaluation streams do not match the streams used by "
            "this training run"
        )
    dataset = _stream_dataset(
        stream_root=stream_root,
        stream_manifest=stream_manifest,
        split=split,
        context_length=int(runtime["context_length"]),
        evaluation=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size or runtime["micro_batch_size"]),
        shuffle=False,
        num_workers=int(runtime["dataloader_workers"]),
        pin_memory=resolve_pin_memory(runtime["pin_memory"], device_kind=device_kind),
    )
    artifact_root = run_root / artifact
    if not artifact_root.exists():
        raise FileNotFoundError(f"Model artifact does not exist: {artifact_root}")
    run_vocabulary = run_root / "vocabulary.parquet"
    if stream_manifest["source"]["vocabulary"]["sha256"] != sha256_file(run_vocabulary):
        raise ValueError(
            "The prepared evaluation stream does not use the vocabulary saved with this run"
        )
    model = Qwen2ForCausalLM.from_pretrained(
        artifact_root,
        local_files_only=True,
    )
    model, loader = accelerator.prepare(model, loader)
    metrics = evaluate_loader(
        accelerator=accelerator,
        model=model,
        loader=loader,
        max_batches=max_batches,
        progress_label=f"evaluate {artifact}/{split}",
        progress_every_batches=progress_every_batches,
        exact_distributed_count=bool(runtime.get("release_full_pass")),
    )
    if runtime.get("release_full_pass") and max_batches is None and metrics["predicted_tokens"] != dataset.possible_targets:
        raise ValueError("Release evaluation did not count every held-out stream target exactly once")
    report = {
        "status": "passed",
        "created_at_utc": utc_now_iso(),
        "run_root": str(run_root),
        "artifact": artifact,
        "split": split,
        "bounded": max_batches is not None,
        "requested_max_batches_per_process": (
            None if max_batches is None else int(max_batches)
        ),
        **metrics,
    }
    if accelerator.is_main_process and runtime.get("release_full_pass"):
        report.update({
            "run_identity": run_manifest["run_identity"],
            "stream_source_fingerprint": stream_manifest["source_fingerprint"],
            "evaluated_weights": {p.name: sha256_file(p) for p in sorted(artifact_root.glob("*.safetensors"))},
        })
    if accelerator.is_main_process:
        suffix = "full" if max_batches is None else f"first_{int(max_batches)}_batches"
        write_json(
            report_root / f"evaluation_{artifact}_{split}_{suffix}.json",
            report,
        )
    accelerator.wait_for_everyone()
    return report


def inspect_profiles(
    *,
    config: Mapping[str, Any],
    tokenized_root: Path,
) -> dict[str, Any]:
    vocabulary, token_ids = load_vocabulary(
        tokenized_root / "metadata" / "vocabulary.parquet"
    )
    default = config["model_defaults"]
    models: list[dict[str, Any]] = []
    for name, values in config["models"].items():
        profile = {**default, **values}
        parameters = estimate_qwen2_parameters(
            vocab_size=vocabulary.height,
            hidden_size=int(profile["hidden_size"]),
            intermediate_size=int(profile["intermediate_size"]),
            num_hidden_layers=int(profile["num_hidden_layers"]),
            num_attention_heads=int(profile["num_attention_heads"]),
            num_key_value_heads=int(profile["num_key_value_heads"]),
            tie_word_embeddings=bool(profile["tie_word_embeddings"]),
        )
        models.append(
            {
                "name": name,
                "display_name": profile["display_name"],
                "parameters": parameters,
                "parameters_millions": parameters / 1_000_000,
                "layers": int(profile["num_hidden_layers"]),
                "hidden_size": int(profile["hidden_size"]),
                "attention_heads": int(profile["num_attention_heads"]),
                "key_value_heads": int(profile["num_key_value_heads"]),
                "intermediate_size": int(profile["intermediate_size"]),
                "max_position_embeddings": int(profile["max_position_embeddings"]),
            }
        )
    return {
        "tokenized_root": str(tokenized_root),
        "vocabulary_size": vocabulary.height,
        "special_token_ids": {
            token: int(token_ids[token])
            for token in config["special_tokens"].values()
            if token in token_ids
        },
        "missing_special_tokens": sorted(
            set(config["special_tokens"].values()) - set(token_ids)
        ),
        "models": models,
        "runtime_profiles": config["runtime_profiles"],
    }


def _autocast_context(device_kind: str, mixed_precision: str) -> Any:
    if mixed_precision == "no":
        return nullcontext()
    dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16
    return torch.autocast(device_type=device_kind, dtype=dtype)


def benchmark_model(
    *,
    model_profile: Mapping[str, Any],
    runtime: Mapping[str, Any],
    stream_root: Path,
    tokenized_root: Path,
    context_lengths: Iterable[int],
    steps: int,
    device_request: str,
) -> list[dict[str, Any]]:
    if steps <= 0:
        raise ValueError("Benchmark steps must be positive")
    device_kind = resolve_device_kind(device_request)
    mixed_precision = resolve_mixed_precision(
        str(runtime["mixed_precision"]),
        device_kind=device_kind,
    )
    device = torch.device(device_kind)
    stream_manifest = _load_stream_manifest(stream_root)
    vocabulary_path = tokenized_root / "metadata" / "vocabulary.parquet"
    vocabulary, token_ids = load_vocabulary(vocabulary_path)
    if stream_manifest["source"]["vocabulary"]["sha256"] != sha256_file(vocabulary_path):
        raise ValueError("Prepared streams were built from a different vocabulary")
    output: list[dict[str, Any]] = []
    for context_length in context_lengths:
        if context_length > int(model_profile["max_position_embeddings"]):
            raise ValueError("Benchmark context exceeds model maximum")
        dataset = _stream_dataset(
            stream_root=stream_root,
            stream_manifest=stream_manifest,
            split="train",
            context_length=int(context_length),
            evaluation=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(runtime["micro_batch_size"]),
            shuffle=False,
            num_workers=0,
        )
        model = build_model(
            model_profile,
            vocab_size=vocabulary.height,
            pad_token_id=int(token_ids["[PAD]"]),
            eos_token_id=int(token_ids["[TIMELINE_END]"]),
            attention_implementation=str(runtime["attention_implementation"]),
        ).to(device)

        if bool(runtime.get("gradient_checkpointing", False)):
            model.gradient_checkpointing_enable()
            model.config.use_cache = False

        optimizer = _optimizer(model, runtime)
        iterator = iter(loader)
        measured_tokens = 0
        warmup = min(2, max(0, steps // 4))
        measured_start: float | None = time.perf_counter() if warmup == 0 else None
        model.train()
        for index in range(warmup + steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device_kind, mixed_precision):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
                loss = _causal_loss(outputs.logits, batch["labels"], reduction="mean")
            loss.backward()
            optimizer.step()
            if device_kind == "cuda":
                torch.cuda.synchronize()
            elif device_kind == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            if index + 1 == warmup:
                measured_start = time.perf_counter()
            if index >= warmup:
                measured_tokens += int((batch["labels"] != -100).sum().item())
        if measured_start is None:
            raise AssertionError("Benchmark timer was not initialized")
        elapsed = time.perf_counter() - measured_start
        result = {
            "context_length": int(context_length),
            "steps": int(steps),
            "micro_batch_size": int(runtime["micro_batch_size"]),
            "tokens": measured_tokens,
            "elapsed_seconds": elapsed,
            "tokens_per_second": measured_tokens / max(elapsed, 1.0e-9),
            "last_loss": float(loss.detach().float().item()),
            "device": device_kind,
            "mixed_precision": mixed_precision,
            "gradient_checkpointing": bool(
                runtime.get("gradient_checkpointing", False)
            ),
            "attention_implementation": str(runtime["attention_implementation"]),
        }
        if device_kind == "cuda":
            result["maximum_allocated_bytes"] = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        output.append(result)
        del optimizer, model, loader, dataset
        if device_kind == "cuda":
            torch.cuda.empty_cache()
    return output
