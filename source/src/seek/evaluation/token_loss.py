"""Token-level held-out loss decomposition for SEEK foundation models."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from seek.evaluation.contract import build_evaluation_contract, write_evaluation_contract
from seek.evaluation.taxonomy import (
    CLINICAL_FAMILIES,
    CLINICAL_ROLE,
    FAMILY_ORDER,
    ROLE_DEFINITION,
    ROLE_ORDER,
    STRUCTURAL_ROLES,
    TAXONOMY_VERSION,
    token_evaluation_role,
)
from seek.inference.loading import load_model_bundle
from seek.inference.vocabulary import SeekVocabulary, VocabularyEntry, sha256_file
from seek.training.dataset import PackedTokenDataset


TOKEN_LOSS_SAMPLE_VERSION = "0.1"

HEADLINE_BOOTSTRAP_GROUPS = (
    ("overall_nll", "overall", "overall"),
    ("structural_nll", "composite", "structural_scaffolding"),
    ("clinical_nll", "composite", "clinical_content"),
    ("encounter_context_nll", "role", "encounter_context"),
)

CLINICAL_FAMILIES = (
    "diagnosis",
    "medication",
    "procedure",
    "numeric_lab",
    "quantile",
)


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_token_loss_sample_manifest(
    *,
    name: str,
    split: str,
    stream_source_fingerprint: str,
    vocabulary_sha256: str,
    context_length: int,
    available_full_windows: int,
    sample_size: int,
    seed: int = 1729,
    created_for_run: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic frozen sample of full packed-stream windows.

    Full windows are used so every sampling unit has exactly ``context_length``
    prediction targets. The sample identity is data-centric and can therefore be
    reused across model runs that share the same stream, vocabulary, and context
    length.
    """

    if not name.strip():
        raise ValueError("Token-loss sample name must not be empty")
    if split not in {"tuning", "held_out"}:
        raise ValueError("Token-loss sample split must be tuning or held_out")
    if int(context_length) < 2:
        raise ValueError("context_length must be at least two")
    if int(available_full_windows) <= 0:
        raise ValueError("No full packed-stream windows are available")
    if int(sample_size) <= 0:
        raise ValueError("sample_size must be positive")
    if int(sample_size) > int(available_full_windows):
        raise ValueError(
            f"sample_size {sample_size} exceeds {available_full_windows} available full windows"
        )

    rng = np.random.default_rng(int(seed))
    indices = np.sort(
        rng.choice(int(available_full_windows), size=int(sample_size), replace=False)
    ).astype(np.int64)
    identity_payload = {
        "format_version": TOKEN_LOSS_SAMPLE_VERSION,
        "split": split,
        "stream_source_fingerprint": str(stream_source_fingerprint),
        "vocabulary_sha256": str(vocabulary_sha256),
        "context_length": int(context_length),
        "window_indices": indices.tolist(),
    }
    return {
        "status": "passed",
        "format_version": TOKEN_LOSS_SAMPLE_VERSION,
        "name": name.strip(),
        "identity": _canonical_sha256(identity_payload),
        "created_at_utc": _utc_now_iso(),
        "created_for_run": created_for_run,
        "split": split,
        "stream_source_fingerprint": str(stream_source_fingerprint),
        "vocabulary_sha256": str(vocabulary_sha256),
        "context_length": int(context_length),
        "selection": {
            "method": "uniform_without_replacement_full_windows",
            "seed": int(seed),
            "sample_size": int(sample_size),
            "available_full_windows": int(available_full_windows),
            "target_tokens_per_window": int(context_length),
        },
        "window_indices": indices.tolist(),
    }


def build_token_loss_sample(
    *,
    name: str,
    stream_root: Path,
    split: str,
    context_length: int,
    vocabulary_sha256: str,
    sample_size: int,
    seed: int = 1729,
    created_for_run: str | None = None,
) -> dict[str, Any]:
    """Build a frozen token-loss sample directly from a prepared stream."""

    stream_manifest = _read_stream_manifest(Path(stream_root))
    if split not in stream_manifest.get("splits", {}):
        raise ValueError(f"Prepared stream manifest does not contain split {split!r}")
    expected_vocabulary_hash = str(stream_manifest["source"]["vocabulary"]["sha256"])
    if expected_vocabulary_hash != str(vocabulary_sha256):
        raise ValueError("Prepared stream vocabulary does not match the selected run")
    split_manifest = stream_manifest["splits"][split]
    token_count = int(split_manifest["stream_token_count"])
    available_full_windows = (token_count - 1) // int(context_length)
    return build_token_loss_sample_manifest(
        name=name,
        split=split,
        stream_source_fingerprint=str(stream_manifest["source_fingerprint"]),
        vocabulary_sha256=str(vocabulary_sha256),
        context_length=int(context_length),
        available_full_windows=available_full_windows,
        sample_size=int(sample_size),
        seed=int(seed),
        created_for_run=created_for_run,
    )


def write_token_loss_sample(*, manifest: Mapping[str, Any], output_root: Path) -> Path:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "sample_manifest.json"
    path.write_text(
        json.dumps(dict(manifest), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def load_token_loss_sample(path: Path) -> dict[str, Any]:
    root = Path(path)
    manifest_path = root / "sample_manifest.json" if root.is_dir() else root
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing token-loss sample manifest: {manifest_path}")
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("status") != "passed":
        raise ValueError(f"Invalid token-loss sample manifest: {manifest_path}")
    if not value.get("window_indices"):
        raise ValueError("Token-loss sample does not contain any window indices")
    value["_source_path"] = str(manifest_path.resolve())
    return value


class _IndexedPackedWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """Expose selected packed windows while retaining their source indices."""

    def __init__(self, base: PackedTokenDataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = tuple(int(index) for index in indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        source_index = self.indices[index]
        item = dict(self.base[source_index])
        item["window_index"] = torch.tensor(source_index, dtype=torch.int64)
        return item


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_perplexity(mean_nll: float | None) -> float | None:
    if mean_nll is None:
        return None
    return math.exp(mean_nll) if mean_nll < 80 else float("inf")


def _ordered_names(values: Iterable[str], preferred: Sequence[str]) -> list[str]:
    observed = set(values)
    output = [name for name in preferred if name in observed]
    output.extend(sorted(observed - set(output)))
    return output


def _group_rows(
    *,
    entries: Sequence[VocabularyEntry],
    token_rows: Sequence[dict[str, Any]],
    key_name: str,
    key_values: Sequence[str],
) -> list[dict[str, Any]]:
    total_count = sum(int(row["target_count"]) for row in token_rows)
    total_loss = sum(float(row["loss_sum"]) for row in token_rows)
    if total_count <= 0:
        raise ValueError("Token-loss summary does not contain any target tokens")

    grouped: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"target_count": 0, "loss_sum": 0.0}
    )
    for row in token_rows:
        group = str(row[key_name])
        grouped[group]["target_count"] = int(grouped[group]["target_count"]) + int(
            row["target_count"]
        )
        grouped[group]["loss_sum"] = float(grouped[group]["loss_sum"]) + float(
            row["loss_sum"]
        )

    rows: list[dict[str, Any]] = []
    for value in key_values:
        count = int(grouped[value]["target_count"])
        loss_sum = float(grouped[value]["loss_sum"])
        mean_nll = None if count == 0 else loss_sum / count
        rows.append(
            {
                key_name: value,
                "target_count": count,
                "target_fraction": count / total_count,
                "loss_sum": loss_sum,
                "mean_nll": mean_nll,
                "perplexity": _safe_perplexity(mean_nll),
                "overall_nll_contribution": loss_sum / total_count,
                "loss_share": None if total_loss <= 0 else loss_sum / total_loss,
            }
        )
    return rows


def summarize_token_losses(
    *,
    vocabulary: SeekVocabulary,
    loss_sum_by_token: Sequence[float],
    count_by_token: Sequence[int],
) -> dict[str, Any]:
    """Convert per-token accumulators into token/family/role summaries."""

    if len(loss_sum_by_token) != len(vocabulary):
        raise ValueError("loss_sum_by_token length must match the vocabulary")
    if len(count_by_token) != len(vocabulary):
        raise ValueError("count_by_token length must match the vocabulary")

    total_count = int(sum(int(value) for value in count_by_token))
    total_loss = float(sum(float(value) for value in loss_sum_by_token))
    if total_count <= 0:
        raise ValueError("Evaluation did not include any target tokens")
    overall_nll = total_loss / total_count

    token_rows: list[dict[str, Any]] = []
    for entry, loss_sum, count in zip(
        vocabulary.entries,
        loss_sum_by_token,
        count_by_token,
        strict=True,
    ):
        count = int(count)
        loss_sum = float(loss_sum)
        mean_nll = None if count == 0 else loss_sum / count
        token_rows.append(
            {
                "token_id": entry.token_id,
                "token": entry.token,
                "family": entry.category,
                "role": token_evaluation_role(entry),
                "target_count": count,
                "target_fraction": count / total_count,
                "loss_sum": loss_sum,
                "mean_nll": mean_nll,
                "perplexity": _safe_perplexity(mean_nll),
                "overall_nll_contribution": loss_sum / total_count,
                "loss_share": None if total_loss <= 0 else loss_sum / total_loss,
                "train_count": entry.train_count,
                "is_predefined": entry.is_predefined,
            }
        )

    observed_families = _ordered_names(
        (row["family"] for row in token_rows), FAMILY_ORDER
    )
    observed_roles = _ordered_names((row["role"] for row in token_rows), ROLE_ORDER)
    family_rows = _group_rows(
        entries=vocabulary.entries,
        token_rows=token_rows,
        key_name="family",
        key_values=observed_families,
    )
    role_rows = _group_rows(
        entries=vocabulary.entries,
        token_rows=token_rows,
        key_name="role",
        key_values=observed_roles,
    )

    role_lookup = {row["role"]: row for row in role_rows}
    structural_count = sum(
        int(role_lookup[role]["target_count"])
        for role in STRUCTURAL_ROLES
        if role in role_lookup
    )
    structural_loss = sum(
        float(role_lookup[role]["loss_sum"])
        for role in STRUCTURAL_ROLES
        if role in role_lookup
    )
    clinical = role_lookup.get(CLINICAL_ROLE)
    clinical_count = 0 if clinical is None else int(clinical["target_count"])
    clinical_loss = 0.0 if clinical is None else float(clinical["loss_sum"])
    non_structural_count = total_count - structural_count
    non_structural_loss = total_loss - structural_loss

    def composite(count: int, loss_sum: float) -> dict[str, Any]:
        mean_nll = None if count <= 0 else loss_sum / count
        return {
            "target_count": count,
            "target_fraction": count / total_count,
            "loss_sum": loss_sum,
            "mean_nll": mean_nll,
            "perplexity": _safe_perplexity(mean_nll),
            "overall_nll_contribution": loss_sum / total_count,
            "loss_share": None if total_loss <= 0 else loss_sum / total_loss,
        }

    return {
        "overall": {
            "target_count": total_count,
            "loss_sum": total_loss,
            "mean_nll": overall_nll,
            "perplexity": _safe_perplexity(overall_nll),
        },
        "composites": {
            "structural_scaffolding": composite(structural_count, structural_loss),
            "clinical_content": composite(clinical_count, clinical_loss),
            "non_structural": composite(non_structural_count, non_structural_loss),
        },
        "role_metrics": role_rows,
        "family_metrics": family_rows,
        "token_metrics": token_rows,
    }


def _read_stream_manifest(stream_root: Path) -> dict[str, Any]:
    path = Path(stream_root) / "stream_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing prepared stream manifest: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("status") != "passed":
        raise ValueError(f"Prepared stream manifest is not valid: {path}")
    return value


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _validate_token_loss_sample(
    sample: Mapping[str, Any],
    *,
    split: str,
    manifest: Mapping[str, Any],
    vocabulary_sha256: str,
    context_length: int,
    dataset: PackedTokenDataset,
) -> tuple[int, ...]:
    if str(sample.get("split")) != split:
        raise ValueError("Token-loss sample split does not match requested split")
    if str(sample.get("stream_source_fingerprint")) != str(
        manifest.get("source_fingerprint")
    ):
        raise ValueError("Token-loss sample stream fingerprint does not match evaluation stream")
    if str(sample.get("vocabulary_sha256")) != str(vocabulary_sha256):
        raise ValueError("Token-loss sample vocabulary does not match model vocabulary")
    if int(sample.get("context_length", -1)) != int(context_length):
        raise ValueError("Token-loss sample context length does not match model context length")
    indices = tuple(int(value) for value in sample.get("window_indices", []))
    if not indices:
        raise ValueError("Token-loss sample contains no window indices")
    if len(set(indices)) != len(indices):
        raise ValueError("Token-loss sample window indices must be unique")
    if min(indices) < 0 or max(indices) >= dataset.full_window_count:
        raise ValueError(
            "Token-loss sample indices must refer to full packed-stream windows"
        )
    return indices


def _window_metric_rows(
    *,
    window_index: int,
    target_ids: np.ndarray,
    losses: np.ndarray,
    role_index_by_token: np.ndarray,
    family_index_by_token: np.ndarray,
    role_names: Sequence[str],
    family_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Create sufficient statistics for one packed evaluation window."""

    target_ids = np.asarray(target_ids, dtype=np.int64)
    losses = np.asarray(losses, dtype=np.float64)
    if target_ids.ndim != 1 or losses.ndim != 1 or len(target_ids) != len(losses):
        raise ValueError("target_ids and losses must be aligned one-dimensional arrays")
    total_count = int(target_ids.size)
    if total_count <= 0:
        return []
    total_loss = float(losses.sum(dtype=np.float64))

    role_ids = role_index_by_token[target_ids]
    family_ids = family_index_by_token[target_ids]
    role_counts = np.bincount(role_ids, minlength=len(role_names)).astype(np.int64)
    role_losses = np.bincount(
        role_ids, weights=losses, minlength=len(role_names)
    ).astype(np.float64)
    family_counts = np.bincount(
        family_ids, minlength=len(family_names)
    ).astype(np.int64)
    family_losses = np.bincount(
        family_ids, weights=losses, minlength=len(family_names)
    ).astype(np.float64)

    def row(group_type: str, group_value: str, count: int, loss_sum: float) -> dict[str, Any]:
        return {
            "window_index": int(window_index),
            "group_type": group_type,
            "group_value": group_value,
            "target_count": int(count),
            "loss_sum": float(loss_sum),
            "mean_nll": None if int(count) <= 0 else float(loss_sum) / int(count),
        }

    rows = [row("overall", "overall", total_count, total_loss)]
    role_lookup = {name: index for index, name in enumerate(role_names)}
    structural_indices = [
        role_lookup[name] for name in STRUCTURAL_ROLES if name in role_lookup
    ]
    structural_count = int(role_counts[structural_indices].sum())
    structural_loss = float(role_losses[structural_indices].sum())
    clinical_index = role_lookup.get(CLINICAL_ROLE)
    clinical_count = 0 if clinical_index is None else int(role_counts[clinical_index])
    clinical_loss = 0.0 if clinical_index is None else float(role_losses[clinical_index])
    rows.extend(
        (
            row("composite", "structural_scaffolding", structural_count, structural_loss),
            row("composite", "clinical_content", clinical_count, clinical_loss),
            row(
                "composite",
                "non_structural",
                total_count - structural_count,
                total_loss - structural_loss,
            ),
        )
    )
    rows.extend(
        row("role", name, int(role_counts[index]), float(role_losses[index]))
        for index, name in enumerate(role_names)
    )
    rows.extend(
        row("family", name, int(family_counts[index]), float(family_losses[index]))
        for index, name in enumerate(family_names)
    )
    return rows


@torch.inference_mode()
def evaluate_token_loss(
    *,
    model_root: Path,
    run: str | Path,
    artifact: str | Path,
    stream_root: Path,
    split: str = "held_out",
    device: str = "auto",
    dtype: str = "auto",
    attention_implementation: str = "auto",
    batch_size: int | None = None,
    max_batches: int | None = None,
    progress_every_batches: int | None = None,
    sample: Mapping[str, Any] | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Evaluate exact next-token NLL and decompose it by token family and role.

    When ``sample`` is provided, evaluation is restricted to the exact frozen
    packed-window indices in that manifest. Window-level sufficient statistics
    are retained so checkpoint comparisons can use paired cluster bootstraps.
    """

    if split not in {"tuning", "held_out"}:
        raise ValueError("Token-loss split must be tuning or held_out")
    if batch_size is not None and int(batch_size) <= 0:
        raise ValueError("batch_size must be positive when specified")
    if max_batches is not None and int(max_batches) <= 0:
        raise ValueError("max_batches must be positive when specified")
    if progress_every_batches is not None and int(progress_every_batches) <= 0:
        raise ValueError("progress_every_batches must be positive when specified")
    if sample is not None and max_batches is not None:
        raise ValueError(
            "Do not combine a frozen token-loss sample with --max-batches; "
            "the sample already defines the evaluation targets"
        )

    bundle = load_model_bundle(
        model_root=Path(model_root),
        run=run,
        artifact=artifact,
        device=device,
        dtype=dtype,
        attention_implementation=attention_implementation,
        verify_hashes=verify_hashes,
    )
    manifest = _read_stream_manifest(Path(stream_root))
    run_fingerprint = bundle.metadata.run_manifest.get("stream_source_fingerprint")
    if run_fingerprint != manifest.get("source_fingerprint"):
        raise ValueError(
            "The prepared evaluation streams do not match the streams used by this run"
        )
    expected_vocabulary_hash = manifest["source"]["vocabulary"]["sha256"]
    observed_vocabulary_hash = sha256_file(bundle.metadata.vocabulary_path)
    if expected_vocabulary_hash != observed_vocabulary_hash:
        raise ValueError(
            "The prepared evaluation stream does not use the vocabulary saved with this run"
        )
    if split not in manifest.get("splits", {}):
        raise ValueError(f"Prepared stream manifest does not contain split {split!r}")

    split_manifest = manifest["splits"][split]
    base_dataset = PackedTokenDataset(
        Path(stream_root) / split_manifest["stream_path"],
        token_count=int(split_manifest["stream_token_count"]),
        context_length=bundle.context_length,
        pad_token_id=bundle.vocabulary.token_id("[PAD]"),
        evaluation=True,
    )
    if sample is None:
        selected_indices: Sequence[int] = range(len(base_dataset))
        sample_metadata = None
    else:
        selected_indices = _validate_token_loss_sample(
            sample,
            split=split,
            manifest=manifest,
            vocabulary_sha256=observed_vocabulary_hash,
            context_length=bundle.context_length,
            dataset=base_dataset,
        )
        sample_metadata = {
            "name": sample.get("name"),
            "identity": sample.get("identity"),
            "source_path": sample.get("_source_path"),
            "selection": sample.get("selection"),
        }

    indexed_dataset = _IndexedPackedWindowDataset(base_dataset, selected_indices)
    runtime = bundle.metadata.resolved_training_config["runtime"]
    loader = DataLoader(
        indexed_dataset,
        batch_size=int(batch_size or runtime.get("micro_batch_size", 1)),
        shuffle=False,
        num_workers=0,
    )

    available_batches = len(loader)
    requested_batches = (
        available_batches
        if max_batches is None
        else min(available_batches, int(max_batches))
    )
    if requested_batches <= 0:
        raise ValueError("Evaluation loader does not contain any batches")
    progress_interval = (
        int(progress_every_batches)
        if progress_every_batches is not None
        else max(1, math.ceil(requested_batches / 10))
    )

    vocab_size = len(bundle.vocabulary)
    role_names = _ordered_names(
        (token_evaluation_role(entry) for entry in bundle.vocabulary.entries),
        ROLE_ORDER,
    )
    family_names = _ordered_names(
        (entry.category for entry in bundle.vocabulary.entries), FAMILY_ORDER
    )
    role_to_index = {name: index for index, name in enumerate(role_names)}
    family_to_index = {name: index for index, name in enumerate(family_names)}
    role_index_by_token = np.asarray(
        [role_to_index[token_evaluation_role(entry)] for entry in bundle.vocabulary.entries],
        dtype=np.int16,
    )
    family_index_by_token = np.asarray(
        [family_to_index[entry.category] for entry in bundle.vocabulary.entries],
        dtype=np.int16,
    )

    loss_sum_by_token = torch.zeros(vocab_size, dtype=torch.float64)
    count_by_token = torch.zeros(vocab_size, dtype=torch.int64)
    window_metrics: list[dict[str, Any]] = []
    evaluated_window_indices: list[int] = []
    batches = 0
    started = time.perf_counter()

    for batch_index, batch in enumerate(loader):
        if batch_index >= requested_batches:
            break
        window_indices = [int(value) for value in batch["window_index"].tolist()]
        input_ids = batch["input_ids"].to(bundle.device)
        labels = batch["labels"].to(bundle.device)
        attention_mask = batch["attention_mask"].to(bundle.device)
        outputs = bundle.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        flat_labels = labels.reshape(-1)
        flat_logits = outputs.logits.reshape(-1, outputs.logits.shape[-1])
        flat_losses = F.cross_entropy(
            flat_logits.float(),
            flat_labels,
            reduction="none",
            ignore_index=-100,
        )
        loss_matrix = flat_losses.reshape(labels.shape)
        valid = flat_labels != -100
        target_ids = flat_labels[valid]
        losses = flat_losses[valid]

        target_ids_cpu = target_ids.detach().to("cpu", dtype=torch.int64)
        losses_cpu = losses.detach().to("cpu", dtype=torch.float64)
        count_by_token += torch.bincount(target_ids_cpu, minlength=vocab_size)
        loss_sum_by_token += torch.bincount(
            target_ids_cpu,
            weights=losses_cpu,
            minlength=vocab_size,
        )

        labels_numpy = labels.detach().to("cpu", dtype=torch.int64).numpy()
        losses_numpy = loss_matrix.detach().to("cpu", dtype=torch.float64).numpy()
        for row_index, window_index in enumerate(window_indices):
            row_valid = labels_numpy[row_index] != -100
            window_metrics.extend(
                _window_metric_rows(
                    window_index=window_index,
                    target_ids=labels_numpy[row_index][row_valid],
                    losses=losses_numpy[row_index][row_valid],
                    role_index_by_token=role_index_by_token,
                    family_index_by_token=family_index_by_token,
                    role_names=role_names,
                    family_names=family_names,
                )
            )
            evaluated_window_indices.append(window_index)
        batches += 1

        if (
            batches == 1
            or batches % progress_interval == 0
            or batches == requested_batches
        ):
            _synchronize(bundle.device)
            elapsed = max(1.0e-9, time.perf_counter() - started)
            pct = 100.0 * batches / requested_batches
            seconds_per_batch = elapsed / batches
            eta_seconds = max(0.0, requested_batches - batches) * seconds_per_batch
            print(
                f"token-loss {bundle.artifact.name}/{split}: "
                f"{batches:,}/{requested_batches:,} batches ({pct:.1f}%), "
                f"elapsed={elapsed:.1f}s, {seconds_per_batch:.1f}s/batch, "
                f"ETA={eta_seconds:.1f}s"
            )

    _synchronize(bundle.device)
    elapsed_seconds = max(1.0e-9, time.perf_counter() - started)
    summary = summarize_token_losses(
        vocabulary=bundle.vocabulary,
        loss_sum_by_token=loss_sum_by_token.tolist(),
        count_by_token=count_by_token.tolist(),
    )
    predicted_tokens = int(summary["overall"]["target_count"])
    window_identity = _canonical_sha256(
        {
            "split": split,
            "stream_source_fingerprint": manifest.get("source_fingerprint"),
            "context_length": bundle.context_length,
            "window_indices": evaluated_window_indices,
        }
    )

    return {
        "status": "passed",
        "created_at_utc": _utc_now_iso(),
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "dataset_size": bundle.metadata.dataset_size,
        "artifact": bundle.artifact.to_dict(),
        "split": split,
        "stream_source_fingerprint": manifest.get("source_fingerprint"),
        "vocabulary_sha256": bundle.vocabulary.source_sha256,
        "context_length": bundle.context_length,
        "batch_size": int(loader.batch_size or 1),
        "bounded": max_batches is not None or sample is not None,
        "selection_mode": (
            "frozen_sample" if sample is not None else "prefix" if max_batches is not None else "full"
        ),
        "token_loss_sample": sample_metadata,
        "evaluation_window_identity": window_identity,
        "requested_max_batches": None if max_batches is None else int(max_batches),
        "evaluated_batches": batches,
        "evaluated_windows": len(evaluated_window_indices),
        "source_available_windows": len(base_dataset),
        "source_available_full_windows": base_dataset.full_window_count,
        "available_batches": available_batches,
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": predicted_tokens / elapsed_seconds,
        "taxonomy": {
            "version": TAXONOMY_VERSION,
            "structural_roles": sorted(STRUCTURAL_ROLES),
            "clinical_role": CLINICAL_ROLE,
            "clinical_families": list(CLINICAL_FAMILIES),
            "role_definition": dict(ROLE_DEFINITION),
        },
        "window_metrics": window_metrics,
        **summary,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _format_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    numeric = float(value)
    if not math.isfinite(numeric):
        return "inf"
    return f"{numeric:.{digits}f}"


def render_token_loss_markdown(result: Mapping[str, Any]) -> str:
    overall = result["overall"]
    composites = result["composites"]
    artifact = result["artifact"]
    lines = [
        "# SEEK token-loss decomposition",
        "",
        f"- Run: `{result['run_name']}`",
        f"- Artifact: `{artifact['name']}`",
        f"- Step: `{artifact.get('step')}`",
        f"- Split: `{result['split']}`",
        f"- Predicted tokens: `{int(overall['target_count']):,}`",
        f"- Evaluated batches: `{int(result['evaluated_batches']):,}`",
        f"- Evaluated packed windows: `{int(result.get('evaluated_windows', result['evaluated_batches'])):,}`",
        f"- Overall NLL: `{_format_metric(overall['mean_nll'], 6)}`",
        f"- Overall perplexity: `{_format_metric(overall['perplexity'], 4)}`",
        "",
        "## Headline decomposition",
        "",
        "| group | target fraction | mean NLL | perplexity | contribution to overall NLL |",
        "|---|---:|---:|---:|---:|",
    ]
    sample = result.get("token_loss_sample") or {}
    if sample.get("name"):
        lines[6:6] = [
            f"- Frozen token-loss sample: `{sample['name']}`",
            f"- Sample identity: `{sample.get('identity', 'NA')}`",
        ]

    for name in ("structural_scaffolding", "clinical_content", "non_structural"):
        row = composites[name]
        lines.append(
            f"| {name} | {100.0 * float(row['target_fraction']):.2f}% | "
            f"{_format_metric(row['mean_nll'])} | {_format_metric(row['perplexity'])} | "
            f"{_format_metric(row['overall_nll_contribution'])} |"
        )

    lines.extend(
        [
            "",
            "Structural scaffolding is defined as packed-stream mechanics, timeline/encounter boundary syntax, and elapsed-time tokens. Demographics and encounter context are shown separately rather than being silently counted as either structure or clinical content.",
            "",
            "## Evaluation roles",
            "",
            "| role | targets | target fraction | mean NLL | perplexity | contribution to overall NLL |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["role_metrics"]:
        lines.append(
            f"| {row['role']} | {int(row['target_count']):,} | "
            f"{100.0 * float(row['target_fraction']):.2f}% | "
            f"{_format_metric(row['mean_nll'])} | {_format_metric(row['perplexity'])} | "
            f"{_format_metric(row['overall_nll_contribution'])} |"
        )

    lines.extend(
        [
            "",
            "## Token families",
            "",
            "| family | targets | target fraction | mean NLL | perplexity | contribution to overall NLL |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["family_metrics"]:
        lines.append(
            f"| {row['family']} | {int(row['target_count']):,} | "
            f"{100.0 * float(row['target_fraction']):.2f}% | "
            f"{_format_metric(row['mean_nll'])} | {_format_metric(row['perplexity'])} | "
            f"{_format_metric(row['overall_nll_contribution'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_token_loss_evaluation(
    *,
    result: Mapping[str, Any],
    output_root: Path,
) -> dict[str, Path]:
    """Persist machine-readable and human-readable token-loss artifacts."""

    import polars as pl

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_json = output_root / "summary.json"
    summary_md = output_root / "summary.md"
    role_path = output_root / "role_metrics.parquet"
    family_path = output_root / "family_metrics.parquet"
    token_path = output_root / "token_metrics.parquet"
    window_path = output_root / "window_metrics.parquet"

    persisted = dict(result)
    window_rows = list(persisted.pop("window_metrics", []))
    if window_rows:
        persisted["window_metrics_file"] = window_path.name
    summary_json.write_text(
        json.dumps(_json_safe(persisted), indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )
    summary_md.write_text(render_token_loss_markdown(result), encoding="utf-8")
    pl.DataFrame(result["role_metrics"]).write_parquet(role_path)
    pl.DataFrame(result["family_metrics"]).write_parquet(family_path)
    pl.DataFrame(result["token_metrics"]).write_parquet(token_path)
    files = {
        "summary_json": summary_json,
        "summary_markdown": summary_md,
        "role_metrics": role_path,
        "family_metrics": family_path,
        "token_metrics": token_path,
    }
    if window_rows:
        pl.DataFrame(window_rows, infer_schema_length=None).write_parquet(
            window_path, compression="zstd", statistics=True
        )
        files["window_metrics"] = window_path
    sample = result.get("token_loss_sample") or {}
    artifact = result.get("artifact") or {}
    contract = build_evaluation_contract(
        evaluation_type="token_loss",
        run_name=result.get("run_name"), run_identity=result.get("run_identity"),
        artifact_name=artifact.get("name"), artifact_step=artifact.get("step"),
        vocabulary_sha256=result.get("vocabulary_sha256"),
        sample_name=sample.get("name"), sample_identity=sample.get("identity"),
        context_identity=result.get("evaluation_window_identity"),
        extra={"split": result.get("split"), "selection_mode": result.get("selection_mode")},
    )
    files["evaluation_contract"] = write_evaluation_contract(contract, output_root)
    return files


def load_token_loss_evaluation(
    path: Path,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    root = Path(path)
    summary_path = root / "summary.json" if root.is_dir() else root
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing token-loss evaluation: {summary_path}")
    result = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected token-loss JSON object: {summary_path}")
    result["_source_path"] = str(summary_path.resolve())
    result["_label"] = label or str(result.get("artifact", {}).get("name") or root.name)
    window_file = result.get("window_metrics_file")
    if window_file:
        window_path = summary_path.parent / str(window_file)
        if not window_path.exists():
            raise FileNotFoundError(f"Missing token-loss window metrics: {window_path}")
        try:
            import polars as pl
        except ImportError as exc:
            raise RuntimeError(
                "Loading window-level token-loss metrics requires Polars"
            ) from exc
        result["window_metrics"] = pl.read_parquet(window_path).to_dicts()
    return result


def _metric_lookup(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Mapping[str, Any]]:
    return {str(row[key]): row for row in rows}


def _validate_comparable(evaluations: Sequence[Mapping[str, Any]]) -> None:
    if len(evaluations) < 2:
        raise ValueError("At least two token-loss evaluations are required")
    baseline = evaluations[0]
    baseline_identity = baseline.get("run_identity")
    baseline_window_identity = baseline.get("evaluation_window_identity")
    if baseline_window_identity is not None:
        baseline_signature = (
            baseline.get("split"),
            baseline.get("stream_source_fingerprint"),
            baseline.get("context_length"),
            baseline_window_identity,
            baseline.get("overall", {}).get("target_count"),
        )
    else:
        # Backward compatibility for pre-window-metrics evaluations. These were
        # deterministic prefix evaluations, so batch bound remains part of the
        # comparison signature.
        baseline_signature = (
            baseline.get("split"),
            baseline.get("stream_source_fingerprint"),
            baseline.get("context_length"),
            baseline.get("evaluated_batches"),
            baseline.get("overall", {}).get("target_count"),
        )
    baseline_family_counts = {
        str(row["family"]): int(row["target_count"])
        for row in baseline["family_metrics"]
    }
    baseline_role_counts = {
        str(row["role"]): int(row["target_count"])
        for row in baseline["role_metrics"]
    }
    for evaluation in evaluations[1:]:
        if baseline_identity is not None and evaluation.get("run_identity") != baseline_identity:
            raise ValueError("Token-loss comparison currently requires one training run identity")
        if baseline_window_identity is not None:
            signature = (
                evaluation.get("split"),
                evaluation.get("stream_source_fingerprint"),
                evaluation.get("context_length"),
                evaluation.get("evaluation_window_identity"),
                evaluation.get("overall", {}).get("target_count"),
            )
        else:
            signature = (
                evaluation.get("split"),
                evaluation.get("stream_source_fingerprint"),
                evaluation.get("context_length"),
                evaluation.get("evaluated_batches"),
                evaluation.get("overall", {}).get("target_count"),
            )
        if signature != baseline_signature:
            raise ValueError(
                "Token-loss inputs must evaluate the same split, stream, context length, "
                "and exact target windows"
            )
        family_counts = {
            str(row["family"]): int(row["target_count"])
            for row in evaluation["family_metrics"]
        }
        role_counts = {
            str(row["role"]): int(row["target_count"])
            for row in evaluation["role_metrics"]
        }
        if family_counts != baseline_family_counts or role_counts != baseline_role_counts:
            raise ValueError("Token-family/role target counts differ across evaluations")


def _window_metric_lookup(
    evaluation: Mapping[str, Any],
) -> dict[tuple[str, str], dict[int, tuple[int, float]]]:
    grouped: dict[tuple[str, str], dict[int, tuple[int, float]]] = defaultdict(dict)
    for row in evaluation.get("window_metrics", []):
        key = (str(row["group_type"]), str(row["group_value"]))
        grouped[key][int(row["window_index"])] = (
            int(row["target_count"]),
            float(row["loss_sum"]),
        )
    return grouped


def _bootstrap_quantiles(
    values: np.ndarray, confidence_level: float
) -> tuple[float, float]:
    alpha = (1.0 - float(confidence_level)) / 2.0
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    lower, upper = np.quantile(finite, [alpha, 1.0 - alpha], method="linear")
    return float(lower), float(upper)


def _comparison_pairs(
    evaluations: Sequence[Mapping[str, Any]],
) -> list[tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    baseline = evaluations[0]
    pairs: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for current in evaluations[1:]:
        scope = "baseline_and_sequential" if current is evaluations[1] else "baseline"
        pairs.append((scope, baseline, current))
    for index, (previous, current) in enumerate(
        zip(evaluations[:-1], evaluations[1:], strict=True)
    ):
        if index == 0:
            continue
        pairs.append(("sequential", previous, current))
    return pairs


def _bootstrap_token_loss(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    """Paired packed-window bootstrap for NLL curves and checkpoint changes."""

    if int(bootstrap_samples) <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if not 0.0 < float(confidence_level) < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    if not all(evaluation.get("window_metrics") for evaluation in evaluations):
        return {
            "checkpoint_bootstrap": [],
            "family_bootstrap": [],
            "paired_checkpoint_deltas": [],
            "structural_share_bootstrap": [],
        }

    lookups = [_window_metric_lookup(evaluation) for evaluation in evaluations]
    overall_key = ("overall", "overall")
    baseline_windows = sorted(lookups[0].get(overall_key, {}))
    if not baseline_windows:
        return {
            "checkpoint_bootstrap": [],
            "family_bootstrap": [],
            "paired_checkpoint_deltas": [],
            "structural_share_bootstrap": [],
        }
    for lookup in lookups[1:]:
        if sorted(lookup.get(overall_key, {})) != baseline_windows:
            raise ValueError("Window-level token-loss metrics are not aligned across checkpoints")

    n_windows = len(baseline_windows)
    rng = np.random.default_rng(int(bootstrap_seed))
    resamples = rng.integers(0, n_windows, size=(int(bootstrap_samples), n_windows))

    def arrays(
        lookup: Mapping[tuple[str, str], Mapping[int, tuple[int, float]]],
        key: tuple[str, str],
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = lookup.get(key, {})
        counts = np.asarray([rows.get(index, (0, 0.0))[0] for index in baseline_windows], dtype=float)
        losses = np.asarray([rows.get(index, (0, 0.0))[1] for index in baseline_windows], dtype=float)
        return counts, losses

    def boot_ratio(counts: np.ndarray, losses: np.ndarray) -> np.ndarray:
        boot_counts = counts[resamples].sum(axis=1)
        boot_losses = losses[resamples].sum(axis=1)
        return np.divide(
            boot_losses,
            boot_counts,
            out=np.full(boot_losses.shape, np.nan, dtype=float),
            where=boot_counts > 0,
        )

    checkpoint_bootstrap: list[dict[str, Any]] = []
    family_bootstrap: list[dict[str, Any]] = []
    boot_by_checkpoint_metric: dict[tuple[int, str], np.ndarray] = {}

    for evaluation_index, (evaluation, lookup) in enumerate(zip(evaluations, lookups, strict=True)):
        label = str(evaluation["_label"])
        step = evaluation["artifact"].get("step")
        for metric, group_type, group_value in HEADLINE_BOOTSTRAP_GROUPS:
            counts, losses = arrays(lookup, (group_type, group_value))
            distribution = boot_ratio(counts, losses)
            estimate = None if counts.sum() <= 0 else float(losses.sum() / counts.sum())
            lower, upper = _bootstrap_quantiles(distribution, confidence_level)
            checkpoint_bootstrap.append(
                {
                    "label": label,
                    "artifact_step": step,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence_level": float(confidence_level),
                    "bootstrap_samples": int(bootstrap_samples),
                    "bootstrap_seed": int(bootstrap_seed),
                    "resampling_unit": "packed_window",
                    "windows": n_windows,
                }
            )
            boot_by_checkpoint_metric[(evaluation_index, metric)] = distribution

        for family in CLINICAL_FAMILIES:
            counts, losses = arrays(lookup, ("family", family))
            if counts.sum() <= 0:
                continue
            distribution = boot_ratio(counts, losses)
            lower, upper = _bootstrap_quantiles(distribution, confidence_level)
            family_bootstrap.append(
                {
                    "label": label,
                    "artifact_step": step,
                    "family": family,
                    "estimate": float(losses.sum() / counts.sum()),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence_level": float(confidence_level),
                    "bootstrap_samples": int(bootstrap_samples),
                    "bootstrap_seed": int(bootstrap_seed),
                    "resampling_unit": "packed_window",
                    "windows": n_windows,
                }
            )

    evaluation_index = {id(evaluation): index for index, evaluation in enumerate(evaluations)}
    paired_checkpoint_deltas: list[dict[str, Any]] = []
    for scope, previous, current in _comparison_pairs(evaluations):
        previous_index = evaluation_index[id(previous)]
        current_index = evaluation_index[id(current)]
        for metric, _, _ in HEADLINE_BOOTSTRAP_GROUPS:
            before = boot_by_checkpoint_metric[(previous_index, metric)]
            after = boot_by_checkpoint_metric[(current_index, metric)]
            improvement = before - after
            lower, upper = _bootstrap_quantiles(improvement, confidence_level)
            previous_point = next(
                row["estimate"]
                for row in checkpoint_bootstrap
                if row["label"] == str(previous["_label"]) and row["metric"] == metric
            )
            current_point = next(
                row["estimate"]
                for row in checkpoint_bootstrap
                if row["label"] == str(current["_label"]) and row["metric"] == metric
            )
            paired_checkpoint_deltas.append(
                {
                    "comparison_scope": scope,
                    "from_label": str(previous["_label"]),
                    "to_label": str(current["_label"]),
                    "from_step": previous["artifact"].get("step"),
                    "to_step": current["artifact"].get("step"),
                    "metric": metric,
                    "from_estimate": previous_point,
                    "to_estimate": current_point,
                    "nll_improvement": float(previous_point) - float(current_point),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence_level": float(confidence_level),
                    "bootstrap_samples": int(bootstrap_samples),
                    "bootstrap_seed": int(bootstrap_seed),
                    "resampling_unit": "paired_packed_window",
                }
            )

    structural_share_bootstrap: list[dict[str, Any]] = []
    for scope, previous, current in _comparison_pairs(evaluations):
        previous_lookup = lookups[evaluation_index[id(previous)]]
        current_lookup = lookups[evaluation_index[id(current)]]
        _, previous_total_losses = arrays(previous_lookup, overall_key)
        _, current_total_losses = arrays(current_lookup, overall_key)
        _, previous_structural_losses = arrays(
            previous_lookup, ("composite", "structural_scaffolding")
        )
        _, current_structural_losses = arrays(
            current_lookup, ("composite", "structural_scaffolding")
        )
        boot_total_improvement_loss = (
            previous_total_losses[resamples].sum(axis=1)
            - current_total_losses[resamples].sum(axis=1)
        )
        boot_structural_improvement_loss = (
            previous_structural_losses[resamples].sum(axis=1)
            - current_structural_losses[resamples].sum(axis=1)
        )
        share_distribution = np.divide(
            boot_structural_improvement_loss,
            boot_total_improvement_loss,
            out=np.full(boot_total_improvement_loss.shape, np.nan, dtype=float),
            where=np.abs(boot_total_improvement_loss) > 1.0e-12,
        )
        share_lower, share_upper = _bootstrap_quantiles(
            share_distribution, confidence_level
        )
        point_total_improvement_loss = float(
            previous_total_losses.sum() - current_total_losses.sum()
        )
        point_structural_improvement_loss = float(
            previous_structural_losses.sum() - current_structural_losses.sum()
        )
        structural_share = (
            None
            if abs(point_total_improvement_loss) <= 1.0e-12
            else point_structural_improvement_loss / point_total_improvement_loss
        )
        structural_share_bootstrap.append(
            {
                "comparison_scope": scope,
                "from_label": str(previous["_label"]),
                "to_label": str(current["_label"]),
                "from_step": previous["artifact"].get("step"),
                "to_step": current["artifact"].get("step"),
                "estimate": structural_share,
                "ci_lower": share_lower,
                "ci_upper": share_upper,
                "confidence_level": float(confidence_level),
                "bootstrap_samples": int(bootstrap_samples),
                "bootstrap_seed": int(bootstrap_seed),
                "resampling_unit": "paired_packed_window",
                "fraction_of_bootstraps_with_overall_improvement": float(
                    np.mean(boot_total_improvement_loss > 0)
                ),
            }
        )
    return {
        "checkpoint_bootstrap": checkpoint_bootstrap,
        "family_bootstrap": family_bootstrap,
        "paired_checkpoint_deltas": paired_checkpoint_deltas,
        "structural_share_bootstrap": structural_share_bootstrap,
    }


def _checkpoint_row(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    roles = _metric_lookup(evaluation["role_metrics"], "role")
    composites = evaluation["composites"]
    artifact = evaluation["artifact"]
    return {
        "label": str(evaluation["_label"]),
        "artifact_name": artifact.get("name"),
        "artifact_step": artifact.get("step"),
        "overall_nll": evaluation["overall"]["mean_nll"],
        "overall_perplexity": evaluation["overall"]["perplexity"],
        "structural_nll": composites["structural_scaffolding"]["mean_nll"],
        "structural_perplexity": composites["structural_scaffolding"]["perplexity"],
        "clinical_nll": composites["clinical_content"]["mean_nll"],
        "clinical_perplexity": composites["clinical_content"]["perplexity"],
        "encounter_context_nll": roles.get("encounter_context", {}).get("mean_nll"),
        "demographics_nll": roles.get("demographics", {}).get("mean_nll"),
        "temporal_structure_nll": roles.get("temporal_structure", {}).get("mean_nll"),
        "target_count": evaluation["overall"]["target_count"],
    }


def _change_rows(
    *,
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    rows_key: str,
    group_key: str,
    comparison_kind: str,
) -> list[dict[str, Any]]:
    previous_rows = _metric_lookup(previous[rows_key], group_key)
    current_rows = _metric_lookup(current[rows_key], group_key)
    previous_overall = float(previous["overall"]["mean_nll"])
    current_overall = float(current["overall"]["mean_nll"])
    total_improvement = previous_overall - current_overall

    output: list[dict[str, Any]] = []
    names = _ordered_names(
        set(previous_rows) | set(current_rows),
        ROLE_ORDER if group_key == "role" else FAMILY_ORDER,
    )
    for name in names:
        before = previous_rows[name]
        after = current_rows[name]
        before_nll = before.get("mean_nll")
        after_nll = after.get("mean_nll")
        if before_nll is None or after_nll is None:
            group_improvement = None
            weighted = None
            fraction = None
        else:
            group_improvement = float(before_nll) - float(after_nll)
            weighted = float(before["target_fraction"]) * group_improvement
            fraction = (
                None if total_improvement <= 0 else weighted / total_improvement
            )
        output.append(
            {
                "comparison_kind": comparison_kind,
                "from_label": str(previous["_label"]),
                "to_label": str(current["_label"]),
                "from_step": previous["artifact"].get("step"),
                "to_step": current["artifact"].get("step"),
                group_key: name,
                "target_count": int(before["target_count"]),
                "target_fraction": float(before["target_fraction"]),
                "from_mean_nll": before_nll,
                "to_mean_nll": after_nll,
                "nll_improvement": group_improvement,
                "weighted_overall_nll_improvement": weighted,
                "fraction_of_total_nll_improvement": fraction,
                "total_overall_nll_improvement": total_improvement,
            }
        )
    return output


def compare_token_loss_evaluations(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compare identical token targets across two or more checkpoints."""

    _validate_comparable(evaluations)
    baseline = evaluations[0]
    checkpoint_summary = [_checkpoint_row(item) for item in evaluations]
    family_checkpoint_summary: list[dict[str, Any]] = []
    for evaluation in evaluations:
        for row in evaluation["family_metrics"]:
            family_checkpoint_summary.append(
                {
                    "label": str(evaluation["_label"]),
                    "artifact_step": evaluation["artifact"].get("step"),
                    "family": str(row["family"]),
                    "target_count": int(row["target_count"]),
                    "target_fraction": float(row["target_fraction"]),
                    "mean_nll": row.get("mean_nll"),
                    "perplexity": row.get("perplexity"),
                }
            )
    role_changes: list[dict[str, Any]] = []
    family_changes: list[dict[str, Any]] = []

    for current in evaluations[1:]:
        role_changes.extend(
            _change_rows(
                previous=baseline,
                current=current,
                rows_key="role_metrics",
                group_key="role",
                comparison_kind="baseline",
            )
        )
        family_changes.extend(
            _change_rows(
                previous=baseline,
                current=current,
                rows_key="family_metrics",
                group_key="family",
                comparison_kind="baseline",
            )
        )
    for previous, current in zip(evaluations[:-1], evaluations[1:], strict=True):
        role_changes.extend(
            _change_rows(
                previous=previous,
                current=current,
                rows_key="role_metrics",
                group_key="role",
                comparison_kind="sequential",
            )
        )
        family_changes.extend(
            _change_rows(
                previous=previous,
                current=current,
                rows_key="family_metrics",
                group_key="family",
                comparison_kind="sequential",
            )
        )

    latest = evaluations[-1]
    latest_baseline_roles = [
        row
        for row in role_changes
        if row["comparison_kind"] == "baseline"
        and row["to_label"] == str(latest["_label"])
    ]
    structural_improvement = sum(
        float(row["weighted_overall_nll_improvement"] or 0.0)
        for row in latest_baseline_roles
        if row["role"] in STRUCTURAL_ROLES
    )
    total_improvement = float(baseline["overall"]["mean_nll"]) - float(
        latest["overall"]["mean_nll"]
    )
    structural_fraction = (
        None if total_improvement <= 0 else structural_improvement / total_improvement
    )
    bootstrap = _bootstrap_token_loss(
        evaluations,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    share_rows = bootstrap["structural_share_bootstrap"]
    share_bootstrap = next(
        (
            row
            for row in share_rows
            if row["from_label"] == str(baseline["_label"])
            and row["to_label"] == str(latest["_label"])
        ),
        None,
    )

    return {
        "status": "passed",
        "created_at_utc": _utc_now_iso(),
        "run_name": baseline["run_name"],
        "run_identity": baseline.get("run_identity"),
        "split": baseline["split"],
        "baseline_label": str(baseline["_label"]),
        "latest_label": str(latest["_label"]),
        "target_count": baseline["overall"]["target_count"],
        "evaluation_window_identity": baseline.get("evaluation_window_identity"),
        "token_loss_sample": baseline.get("token_loss_sample"),
        "structural_roles": sorted(STRUCTURAL_ROLES),
        "bootstrap": {
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "confidence_level": float(confidence_level),
            "resampling_unit": "packed_window",
            "available": bool(bootstrap["checkpoint_bootstrap"]),
        },
        "baseline_to_latest": {
            "overall_nll_improvement": total_improvement,
            "structural_weighted_nll_improvement": structural_improvement,
            "fraction_of_total_nll_improvement_from_structural_scaffolding": structural_fraction,
            "structural_share_ci_lower": (
                None if share_bootstrap is None else share_bootstrap.get("ci_lower")
            ),
            "structural_share_ci_upper": (
                None if share_bootstrap is None else share_bootstrap.get("ci_upper")
            ),
        },
        "inputs": [
            {
                "label": str(item["_label"]),
                "source_path": item.get("_source_path"),
                "artifact": item["artifact"],
            }
            for item in evaluations
        ],
        "checkpoint_summary": checkpoint_summary,
        "family_checkpoint_summary": family_checkpoint_summary,
        "checkpoint_bootstrap": bootstrap["checkpoint_bootstrap"],
        "family_bootstrap": bootstrap["family_bootstrap"],
        "paired_checkpoint_deltas": bootstrap["paired_checkpoint_deltas"],
        "structural_share_bootstrap": share_rows,
        "role_changes": role_changes,
        "family_changes": family_changes,
    }


def render_token_loss_comparison_markdown(result: Mapping[str, Any]) -> str:
    headline = result["baseline_to_latest"]
    fraction = headline[
        "fraction_of_total_nll_improvement_from_structural_scaffolding"
    ]
    share_lower = headline.get("structural_share_ci_lower")
    share_upper = headline.get("structural_share_ci_upper")
    sample = result.get("token_loss_sample") or {}
    lines = [
        "# SEEK token-loss checkpoint comparison",
        "",
        f"- Run: `{result['run_name']}`",
        f"- Split: `{result['split']}`",
        f"- Baseline: `{result['baseline_label']}`",
        f"- Latest: `{result['latest_label']}`",
        f"- Identical target tokens: `{int(result['target_count']):,}`",
    ]
    if sample.get("name"):
        lines.append(
            f"- Frozen token-loss sample: `{sample['name']}` (`{sample.get('identity', 'NA')}`)"
        )
    lines.extend(
        [
            "",
            "## Headline result",
            "",
            f"Overall NLL improvement from baseline to latest: `{_format_metric(headline['overall_nll_improvement'], 6)}`.",
        ]
    )
    if fraction is None:
        lines.append(
            "Structural share of improvement is undefined because overall NLL did not improve."
        )
    elif share_lower is not None and share_upper is not None:
        lines.append(
            "Fraction of total NLL improvement attributable to structural scaffolding: "
            f"`{100.0 * float(fraction):.2f}%` "
            f"(95% paired packed-window bootstrap CI "
            f"`{100.0 * float(share_lower):.2f}%` to `{100.0 * float(share_upper):.2f}%`)."
        )
    else:
        lines.append(
            "Fraction of total NLL improvement attributable to structural scaffolding: "
            f"`{100.0 * float(fraction):.2f}%`."
        )
    lines.extend(
        [
            "",
            "Structural scaffolding includes packed-stream mechanics, timeline/encounter boundaries, and elapsed-time tokens. Demographics and encounter context are kept separate.",
            "",
            "## Checkpoint metrics",
            "",
            "| checkpoint | step | overall NLL | PPL | structural NLL | clinical NLL | encounter-context NLL |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["checkpoint_summary"]:
        lines.append(
            f"| {row['label']} | {row.get('artifact_step')} | "
            f"{_format_metric(row['overall_nll'])} | {_format_metric(row['overall_perplexity'])} | "
            f"{_format_metric(row['structural_nll'])} | {_format_metric(row['clinical_nll'])} | "
            f"{_format_metric(row['encounter_context_nll'])} |"
        )

    bootstrap_rows = result.get("checkpoint_bootstrap", [])
    if bootstrap_rows:
        lines.extend(
            [
                "",
                "## Packed-window bootstrap intervals",
                "",
                "The sampling unit is one frozen packed context window; paired checkpoint deltas resample the same windows on both checkpoints.",
                "",
                "| checkpoint | metric | estimate | 95% CI |",
                "|---|---|---:|---:|",
            ]
        )
        for row in bootstrap_rows:
            lines.append(
                f"| {row['label']} | {row['metric']} | {_format_metric(row['estimate'])} | "
                f"{_format_metric(row['ci_lower'])} to {_format_metric(row['ci_upper'])} |"
            )

    delta_rows = result.get("paired_checkpoint_deltas", [])
    if delta_rows:
        lines.extend(
            [
                "",
                "## Paired checkpoint NLL improvements",
                "",
                "Positive values mean the later checkpoint has lower NLL.",
                "",
                "| comparison | scope | metric | improvement | 95% CI |",
                "|---|---|---|---:|---:|",
            ]
        )
        for row in delta_rows:
            lines.append(
                f"| {row['from_label']} → {row['to_label']} | {row['comparison_scope']} | "
                f"{row['metric']} | {_format_metric(row['nll_improvement'])} | "
                f"{_format_metric(row['ci_lower'])} to {_format_metric(row['ci_upper'])} |"
            )

    share_rows = result.get("structural_share_bootstrap", [])
    if share_rows:
        lines.extend(
            [
                "",
                "## Structural share across checkpoint intervals",
                "",
                "This asks what fraction of each checkpoint-to-checkpoint reduction in total NLL came from structural scaffolding. The ratio is not clipped; values below 0% or above 100% are possible when other roles move in the opposite direction.",
                "",
                "| comparison | scope | structural share | 95% CI | P(overall improvement) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in share_rows:
            estimate = row.get("estimate")
            lower = row.get("ci_lower")
            upper = row.get("ci_upper")
            estimate_text = "NA" if estimate is None else f"{100.0 * float(estimate):.2f}%"
            ci_text = (
                "NA"
                if lower is None or upper is None
                else f"{100.0 * float(lower):.2f}% to {100.0 * float(upper):.2f}%"
            )
            lines.append(
                f"| {row['from_label']} → {row['to_label']} | {row['comparison_scope']} | "
                f"{estimate_text} | {ci_text} | "
                f"{100.0 * float(row['fraction_of_bootstraps_with_overall_improvement']):.1f}% |"
            )

    latest_label = result["latest_label"]
    rows = [
        row
        for row in result["role_changes"]
        if row["comparison_kind"] == "baseline" and row["to_label"] == latest_label
    ]
    lines.extend(
        [
            "",
            "## Baseline to latest contribution by role",
            "",
            "Positive values mean that role contributed to the reduction in overall NLL.",
            "",
            "| role | target fraction | NLL improvement | weighted contribution | share of total improvement |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        share = row["fraction_of_total_nll_improvement"]
        lines.append(
            f"| {row['role']} | {100.0 * float(row['target_fraction']):.2f}% | "
            f"{_format_metric(row['nll_improvement'])} | "
            f"{_format_metric(row['weighted_overall_nll_improvement'])} | "
            f"{'NA' if share is None else f'{100.0 * float(share):.2f}%'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_comparison_plots(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = Path(output_root) / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    checkpoints = list(result["checkpoint_summary"])
    x = np.asarray(
        [
            index if row.get("artifact_step") is None else int(row["artifact_step"])
            for index, row in enumerate(checkpoints)
        ],
        dtype=float,
    )
    bootstrap_lookup = {
        (str(row["label"]), str(row["metric"])): row
        for row in result.get("checkpoint_bootstrap", [])
    }

    curve_path = plots / "token_loss_curve.png"
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    series = (
        ("overall_nll", "Overall", "o", "-"),
        ("structural_nll", "Structural scaffolding", "s", "--"),
        ("clinical_nll", "Clinical content", "^", "-"),
        ("encounter_context_nll", "Encounter context", "D", ":"),
    )
    for metric, label, marker, linestyle in series:
        y = np.asarray(
            [np.nan if row.get(metric) is None else float(row[metric]) for row in checkpoints],
            dtype=float,
        )
        if not np.isfinite(y).any():
            continue
        lower: list[float] = []
        upper: list[float] = []
        has_ci = True
        for row, estimate in zip(checkpoints, y, strict=True):
            ci = bootstrap_lookup.get((str(row["label"]), metric))
            if ci is None or not np.isfinite(estimate):
                has_ci = False
                break
            lower.append(max(0.0, estimate - float(ci["ci_lower"])))
            upper.append(max(0.0, float(ci["ci_upper"]) - estimate))
        if has_ci:
            ax.errorbar(
                x,
                y,
                yerr=np.asarray([lower, upper]),
                marker=marker,
                linestyle=linestyle,
                linewidth=2.1,
                markersize=6,
                capsize=4,
                label=label,
            )
        else:
            ax.plot(
                x,
                y,
                marker=marker,
                linestyle=linestyle,
                linewidth=2.1,
                markersize=6,
                label=label,
            )
    ax.set_xticks(x, [f"{int(value):,}" for value in x])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean next-token NLL")
    ax.set_title("SEEK held-out token loss by information role", pad=12)
    if result.get("checkpoint_bootstrap"):
        ax.text(
            0.0,
            1.01,
            "95% packed-window bootstrap confidence intervals",
            transform=ax.transAxes,
            fontsize=9.5,
            color="0.42",
            va="bottom",
        )
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(curve_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    family_path = plots / "clinical_family_token_loss_curve.png"
    family_rows = list(result.get("family_checkpoint_summary", []))
    family_bootstrap = {
        (str(row["label"]), str(row["family"])): row
        for row in result.get("family_bootstrap", [])
    }
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    family_markers = ("o", "s", "^", "D", "v")
    plotted = 0
    for family_index, family in enumerate(CLINICAL_FAMILIES):
        by_label = {
            str(row["label"]): row
            for row in family_rows
            if str(row.get("family")) == family and row.get("mean_nll") is not None
        }
        if not by_label:
            continue
        y = np.asarray(
            [
                np.nan
                if str(checkpoint["label"]) not in by_label
                else float(by_label[str(checkpoint["label"])]["mean_nll"])
                for checkpoint in checkpoints
            ],
            dtype=float,
        )
        if not np.isfinite(y).any():
            continue
        lower: list[float] = []
        upper: list[float] = []
        has_ci = True
        for checkpoint, estimate in zip(checkpoints, y, strict=True):
            ci = family_bootstrap.get((str(checkpoint["label"]), family))
            if ci is None or not np.isfinite(estimate):
                has_ci = False
                break
            lower.append(max(0.0, estimate - float(ci["ci_lower"])))
            upper.append(max(0.0, float(ci["ci_upper"]) - estimate))
        kwargs = {
            "marker": family_markers[family_index % len(family_markers)],
            "linewidth": 1.9,
            "markersize": 5.5,
            "label": family.replace("_", " ").title(),
        }
        if has_ci:
            ax.errorbar(x, y, yerr=np.asarray([lower, upper]), capsize=3, **kwargs)
        else:
            ax.plot(x, y, **kwargs)
        plotted += 1
    ax.set_xticks(x, [f"{int(value):,}" for value in x])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean next-token NLL")
    ax.set_title("Clinical token-family loss", pad=12)
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    if plotted:
        ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(family_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    contribution_path = plots / "baseline_to_latest_loss_contributions.png"
    rows = [
        row
        for row in result["role_changes"]
        if row["comparison_kind"] == "baseline"
        and row["to_label"] == result["latest_label"]
    ]
    names = [row["role"].replace("_", " ").title() for row in rows]
    values = np.asarray(
        [float(row["weighted_overall_nll_improvement"] or 0.0) for row in rows],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bars = ax.barh(names, values)
    ax.axvline(0.0, linewidth=1.0, color="0.35")
    ax.set_xlabel("Contribution to reduction in overall NLL")
    ax.set_title(
        f"Where did NLL improvement come from?  {result['baseline_label']} → {result['latest_label']}",
        pad=12,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.18)
    for bar, value in zip(bars, values, strict=True):
        offset = 0.004 * max(1.0e-9, float(np.max(np.abs(values))))
        ax.text(
            value + (offset if value >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(contribution_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {
        "token_loss_curve": curve_path,
        "clinical_family_token_loss_curve": family_path,
        "baseline_to_latest_loss_contributions": contribution_path,
    }


def write_token_loss_comparison(
    *,
    result: Mapping[str, Any],
    output_root: Path,
) -> dict[str, Path]:
    import polars as pl

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_json = output_root / "summary.json"
    summary_md = output_root / "summary.md"

    summary_json.write_text(
        json.dumps(_json_safe(dict(result)), indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )
    summary_md.write_text(
        render_token_loss_comparison_markdown(result), encoding="utf-8"
    )
    files: dict[str, Path] = {
        "summary_json": summary_json,
        "summary_markdown": summary_md,
    }
    for name in (
        "checkpoint_summary",
        "family_checkpoint_summary",
        "checkpoint_bootstrap",
        "family_bootstrap",
        "paired_checkpoint_deltas",
        "structural_share_bootstrap",
        "role_changes",
        "family_changes",
    ):
        rows = list(result.get(name, []))
        if not rows:
            continue
        path = output_root / f"{name}.parquet"
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(
            path, compression="zstd", statistics=True
        )
        files[name] = path
    files.update(_write_comparison_plots(result, output_root))
    return files


def load_token_loss_comparison(path: Path) -> dict[str, Any]:
    """Load a persisted token-loss checkpoint comparison for Explorer reuse."""

    root = Path(path)
    summary_path = root / "summary.json" if root.is_dir() else root
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing token-loss comparison: {summary_path}")
    value = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("status") != "passed":
        raise ValueError(f"Invalid token-loss comparison: {summary_path}")
    value["_source_path"] = str(summary_path.resolve())
    return value

