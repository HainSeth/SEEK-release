"""Load and validate version-controlled SEEK experiment specifications."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from seek.training.core import load_yaml


REQUIRED_TOP_LEVEL = (
    "experiment",
    "benchmark",
    "data",
    "models",
    "training",
    "evaluation",
)


def validate_experiment_spec(spec: Mapping[str, Any]) -> None:
    """Validate the structural contract for an experiment specification.

    This validator intentionally checks experiment metadata and orchestration
    intent only. Model architecture, benchmark scientific semantics, and runtime
    execution settings remain validated by their owning packages.
    """

    missing = [key for key in REQUIRED_TOP_LEVEL if key not in spec]
    if missing:
        raise ValueError("Experiment spec missing required keys: " + ", ".join(missing))

    experiment = spec["experiment"]
    if not isinstance(experiment, Mapping):
        raise ValueError("experiment must be a mapping")
    for key in ("name", "version", "status"):
        if not experiment.get(key):
            raise ValueError(f"experiment.{key} is required")

    benchmark = spec["benchmark"]
    if not isinstance(benchmark, Mapping):
        raise ValueError("benchmark must be a mapping")
    if not benchmark.get("spec") or not benchmark.get("name"):
        raise ValueError("benchmark.name and benchmark.spec are required")

    data = spec["data"]
    if not isinstance(data, Mapping) or not data.get("size"):
        raise ValueError("data.size is required")

    models = spec["models"]
    if not isinstance(models, list) or len(models) < 2:
        raise ValueError("models must contain at least two model entries")
    seen_run_names: set[str] = set()
    for index, model in enumerate(models):
        if not isinstance(model, Mapping):
            raise ValueError(f"models[{index}] must be a mapping")
        for key in ("label", "model_profile", "run_name"):
            if not model.get(key):
                raise ValueError(f"models[{index}].{key} is required")
        run_name = str(model["run_name"])
        if run_name in seen_run_names:
            raise ValueError(f"Duplicate model run_name: {run_name}")
        seen_run_names.add(run_name)

    training = spec["training"]
    if not isinstance(training, Mapping):
        raise ValueError("training must be a mapping")
    if training.get("budget_policy") not in {
        "matched_tokens",
        "compute_scaled",
        "model_specific",
        "undecided",
    }:
        raise ValueError(
            "training.budget_policy must be matched_tokens, compute_scaled, "
            "model_specific, or undecided"
        )

    evaluation = spec["evaluation"]
    if not isinstance(evaluation, Mapping):
        raise ValueError("evaluation must be a mapping")
    if evaluation.get("protocol") != "frozen":
        raise ValueError("evaluation.protocol must be frozen for scaling experiments")
    if not evaluation.get("artifact_policy"):
        raise ValueError("evaluation.artifact_policy is required")


def load_experiment_spec(path: Path) -> dict[str, Any]:
    """Load a YAML experiment spec and enforce its structural contract."""

    value = load_yaml(Path(path).resolve())
    if not isinstance(value, dict):
        raise ValueError(f"Expected experiment YAML mapping: {path}")
    validate_experiment_spec(value)
    return value
