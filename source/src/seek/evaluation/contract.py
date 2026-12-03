"""Shared provenance/compatibility contract for SEEK evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from seek.evaluation.taxonomy import TAXONOMY_VERSION

EVALUATION_CONTRACT_VERSION = "seek-evaluation-contract-v1"


def build_evaluation_contract(
    *,
    evaluation_type: str,
    run_name: str | None,
    run_identity: str | None,
    artifact_name: str | None,
    artifact_step: int | None,
    vocabulary_sha256: str | None,
    sample_name: str | None = None,
    sample_identity: str | None = None,
    cohort_name: str | None = None,
    cohort_identity: str | None = None,
    context_identity: str | None = None,
    bootstrap_samples: int | None = None,
    bootstrap_seed: int | None = None,
    confidence_level: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "contract_version": EVALUATION_CONTRACT_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "evaluation_type": str(evaluation_type),
        "model": {
            "run_name": run_name,
            "run_identity": run_identity,
            "artifact_name": artifact_name,
            "artifact_step": artifact_step,
        },
        "data": {
            "vocabulary_sha256": vocabulary_sha256,
            "sample_name": sample_name,
            "sample_identity": sample_identity,
            "cohort_name": cohort_name,
            "cohort_identity": cohort_identity,
            "context_identity": context_identity,
        },
        "inference": {
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": bootstrap_seed,
            "confidence_level": confidence_level,
        },
        "extra": dict(extra or {}),
    }


def write_evaluation_contract(contract: Mapping[str, Any], output_root: Path) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "evaluation_contract.json"
    path.write_text(json.dumps(dict(contract), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def load_evaluation_contract(path: Path) -> dict[str, Any]:
    value_path = Path(path)
    if value_path.is_dir():
        value_path = value_path / "evaluation_contract.json"
    if not value_path.exists():
        raise FileNotFoundError(f"Missing evaluation contract: {value_path}")
    value = json.loads(value_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {value_path}")
    return value


def compatibility_issues(left: Mapping[str, Any], right: Mapping[str, Any]) -> tuple[str, ...]:
    """Return cross-evaluation incompatibilities that would invalidate joint plots."""

    issues: list[str] = []
    if left.get("contract_version") != right.get("contract_version"):
        issues.append("evaluation contract version differs")
    if left.get("taxonomy_version") != right.get("taxonomy_version"):
        issues.append("clinical taxonomy version differs")
    lmodel = left.get("model") or {}
    rmodel = right.get("model") or {}
    if lmodel.get("run_name") and rmodel.get("run_name") and lmodel.get("run_name") != rmodel.get("run_name"):
        issues.append("model run differs")
    ldata = left.get("data") or {}
    rdata = right.get("data") or {}
    if ldata.get("vocabulary_sha256") and rdata.get("vocabulary_sha256") and ldata.get("vocabulary_sha256") != rdata.get("vocabulary_sha256"):
        issues.append("vocabulary identity differs")
    return tuple(issues)
