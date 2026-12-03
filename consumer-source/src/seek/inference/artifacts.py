"""Discovery and validation of exported models and training checkpoints."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from seek.inference.schemas import ArtifactReference, RunMetadata
from seek.inference.vocabulary import sha256_file

_STEP_PATTERN = re.compile(r"^step_(\d+)$")


def _read_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def resolve_run_root(model_root: Path, run: str | Path) -> Path:
    candidate = Path(run)
    if candidate.exists():
        resolved = candidate.resolve()
    else:
        resolved = (Path(model_root) / candidate).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Model run does not exist: {resolved}")
    return resolved


def _has_model_weights(path: Path) -> bool:
    return any(
        candidate.exists()
        for candidate in (
            path / "model.safetensors",
            path / "model.safetensors.index.json",
            path / "pytorch_model.bin",
            path / "pytorch_model.bin.index.json",
        )
    )


def _step_from_name(path: Path) -> int | None:
    match = _STEP_PATTERN.match(path.name)
    return None if match is None else int(match.group(1))


def _artifact_metadata(path: Path) -> tuple[int | None, str | None]:
    for filename in ("artifact_manifest.json", "trainer_state.json"):
        candidate = path / filename
        if not candidate.exists():
            continue
        payload = _read_json(candidate)
        step = payload.get("step", payload.get("global_step"))
        run_identity = payload.get("run_identity")
        return (
            _step_from_name(path) if step is None else int(step),
            None if run_identity is None else str(run_identity),
        )
    return _step_from_name(path), None


def _reference(run_root: Path, selector: str, path: Path) -> ArtifactReference:
    if not _has_model_weights(path):
        raise FileNotFoundError(f"Artifact has no model weights: {path}")
    kind = "exported" if (path / "config.json").exists() else "checkpoint"
    step, run_identity = _artifact_metadata(path)
    return ArtifactReference(
        run_root=run_root,
        selector=selector,
        path=path.resolve(),
        kind=kind,
        name=path.name,
        step=step,
        run_identity=run_identity,
    )


def list_artifacts(run_root: Path) -> tuple[ArtifactReference, ...]:
    run_root = Path(run_root).resolve()
    paths: list[Path] = []
    for name in ("best", "final"):
        path = run_root / name
        if path.is_dir() and _has_model_weights(path):
            paths.append(path)
    for parent_name in ("milestones", "checkpoints"):
        parent = run_root / parent_name
        if parent.is_dir():
            paths.extend(
                path
                for path in sorted(parent.glob("step_*"))
                if path.is_dir() and _has_model_weights(path)
            )
    return tuple(_reference(run_root, path.name, path) for path in paths)


def _latest_rank(reference: ArtifactReference) -> tuple[int, int]:
    preference = {
        "best": 0,
        "checkpoint": 1,
        "milestone": 2,
        "final": 3,
    }
    if reference.name == "final":
        kind = "final"
    elif reference.name == "best":
        kind = "best"
    elif reference.path.parent.name == "milestones":
        kind = "milestone"
    else:
        kind = "checkpoint"
    return (-1 if reference.step is None else reference.step, preference[kind])


def resolve_artifact(run_root: Path, selector: str | Path) -> ArtifactReference:
    run_root = Path(run_root).resolve()
    raw = str(selector)
    explicit = Path(selector)
    if explicit.exists():
        path = explicit.resolve()
        if path.is_file():
            path = path.parent
        return _reference(run_root, raw, path)

    if raw in {"best", "final"}:
        return _reference(run_root, raw, run_root / raw)

    artifacts = list_artifacts(run_root)
    if raw == "latest":
        if not artifacts:
            raise FileNotFoundError(f"No model artifacts found under {run_root}")
        return max(artifacts, key=_latest_rank)

    normalized = raw
    if raw.isdigit():
        normalized = f"step_{int(raw):08d}"
    elif raw.startswith("step_"):
        match = _STEP_PATTERN.match(raw)
        if match:
            normalized = f"step_{int(match.group(1)):08d}"

    matches = [reference for reference in artifacts if reference.name == normalized]
    if not matches:
        raise FileNotFoundError(
            f"Artifact selector {raw!r} was not found under {run_root}"
        )
    if len(matches) > 1:
        matches.sort(
            key=lambda reference: reference.path.parent.name == "milestones",
            reverse=True,
        )
    return matches[0]


def load_run_metadata(
    run_root: Path,
    *,
    verify_hashes: bool = True,
) -> RunMetadata:
    run_root = Path(run_root).resolve()
    required = {
        "run_manifest": run_root / "run_manifest.json",
        "resolved_training_config": run_root / "resolved_training_config.yaml",
        "tokenizer_manifest": run_root / "tokenizer_manifest.json",
        "vocabulary": run_root / "vocabulary.parquet",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Run {run_root.name} is missing required artifacts: {missing}"
        )

    metadata = RunMetadata(
        run_root=run_root,
        run_manifest=_read_json(required["run_manifest"]),
        resolved_training_config=_read_yaml(required["resolved_training_config"]),
        tokenizer_manifest=_read_json(required["tokenizer_manifest"]),
        vocabulary_path=required["vocabulary"].resolve(),
    )
    _validate_run_metadata(metadata, verify_hashes=verify_hashes)
    return metadata


def _validate_run_metadata(
    metadata: RunMetadata,
    *,
    verify_hashes: bool,
) -> None:
    run_manifest = metadata.run_manifest
    resolved = metadata.resolved_training_config
    tokenizer = metadata.tokenizer_manifest

    if str(run_manifest.get("model_name")) != str(resolved.get("model_name")):
        raise ValueError("Run manifest and resolved config disagree on model_name")
    if int(run_manifest["vocabulary_size"]) != int(tokenizer["vocabulary_size"]):
        raise ValueError(
            "Run manifest and tokenizer manifest disagree on vocabulary size"
        )
    if verify_hashes:
        expected_vocabulary = run_manifest.get("vocabulary_sha256")
        observed_vocabulary = sha256_file(metadata.vocabulary_path)
        if expected_vocabulary and expected_vocabulary != observed_vocabulary:
            raise ValueError("Saved vocabulary hash does not match the run manifest")
        tokenizer_path = metadata.run_root / "tokenizer_manifest.json"
        expected_tokenizer = run_manifest.get("tokenizer_manifest_sha256")
        observed_tokenizer = sha256_file(tokenizer_path)
        if expected_tokenizer and expected_tokenizer != observed_tokenizer:
            raise ValueError(
                "Saved tokenizer-manifest hash does not match the run manifest"
            )


def validate_artifact_identity(
    artifact: ArtifactReference,
    metadata: RunMetadata,
) -> None:
    if (
        artifact.run_identity is not None
        and metadata.run_identity is not None
        and artifact.run_identity != metadata.run_identity
    ):
        raise ValueError(
            "Artifact run identity does not match the containing run manifest"
        )


def inspect_artifact(
    *,
    model_root: Path,
    run: str | Path,
    selector: str | Path,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    run_root = resolve_run_root(model_root, run)
    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
    artifact = resolve_artifact(run_root, selector)
    validate_artifact_identity(artifact, metadata)
    return {
        "run": metadata.run_name,
        "model_name": metadata.run_manifest.get("model_name"),
        "model_display_name": metadata.run_manifest.get("model_display_name"),
        "dataset_size": metadata.dataset_size,
        "parameter_count": metadata.run_manifest.get("parameter_count"),
        "vocabulary_size": metadata.run_manifest.get("vocabulary_size"),
        "context_length": metadata.resolved_training_config["runtime"].get(
            "context_length"
        ),
        "artifact": artifact.to_dict(),
    }
