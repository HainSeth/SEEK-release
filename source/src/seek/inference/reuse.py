"""Compatibility checks for reusing persisted SEEK rollout artifacts."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from seek.inference.schemas import RolloutSamplingConfig

_SAMPLING_COMPATIBILITY_FIELDS = (
    "num_rollouts",
    "max_new_tokens",
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "base_seed",
    "context_policy",
    "include_token_log_probabilities",
)


def rollout_manifest_compatibility_errors(
    manifest: dict[str, Any],
    *,
    run_name: str,
    artifact_name: str,
    evaluation_case_id: str,
    sampling: RolloutSamplingConfig,
    boundary_policy: str,
    execution_config: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return reasons an existing case artifact cannot be reused.

    Cohort provenance is intentionally ignored. A rollout case is reusable
    across any cohort when the model artifact, evaluation case, sampling
    configuration, encounter boundary policy, and (when supplied) execution
    settings are identical.
    """

    errors: list[str] = []
    expected_scalars = {
        "run_name": run_name,
        "artifact_name": artifact_name,
        "evaluation_case_id": evaluation_case_id,
    }
    for name, expected in expected_scalars.items():
        observed = manifest.get(name)
        if observed != expected:
            errors.append(f"{name}: existing={observed!r}, requested={expected!r}")

    existing_sampling = manifest.get("sampling")
    if not isinstance(existing_sampling, dict):
        errors.append("sampling: existing rollout manifest has no sampling mapping")
        return errors

    requested_sampling = asdict(sampling)
    for name in _SAMPLING_COMPATIBILITY_FIELDS:
        observed = existing_sampling.get(name)
        expected = requested_sampling[name]
        if observed != expected:
            errors.append(
                f"sampling.{name}: existing={observed!r}, requested={expected!r}"
            )

    observed_policy = existing_sampling.get("encounter_boundary_policy")
    if observed_policy != boundary_policy:
        errors.append(
            "sampling.encounter_boundary_policy: "
            f"existing={observed_policy!r}, requested={boundary_policy!r}"
        )

    if execution_config is not None:
        observed_execution = manifest.get("execution")
        expected_execution = dict(execution_config)
        if observed_execution != expected_execution:
            errors.append(
                "execution: "
                f"existing={observed_execution!r}, requested={expected_execution!r}"
            )
    return errors
