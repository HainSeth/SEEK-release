"""SEEK Evaluation protocol loading, validation, locking, and orchestration."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from seek.evaluation.cohort import TargetLengthBin, load_encounter_cohort, write_encounter_cohort
from seek.evaluation.future_cohort import load_future_forecast_cohort
from seek.evaluation.future_evaluation import NEXT_TIME_BINS
from seek.evaluation.taxonomy import ROLLOUT_CLINICAL_EVENT_TYPES, TAXONOMY_VERSION
from seek.evaluation.contract import EVALUATION_CONTRACT_VERSION
from seek.inference.artifacts import load_run_metadata, resolve_artifact, resolve_run_root
from seek.inference.vocabulary import SeekVocabulary, sha256_file

BENCHMARK_MANIFEST_FORMAT_VERSION = "seek-evaluation-benchmark-lock-v1"


def _normalized_time_bins(rows: Sequence[Sequence[Any]]) -> tuple[tuple[str, float, float], ...]:
    normalized: list[tuple[str, float, float]] = []
    for row in rows:
        if len(row) != 3:
            raise ValueError(f"Each next-encounter time bin must have [name, lower_days, upper_days]: {row!r}")
        name, lower, upper = row
        normalized.append((str(name), float(lower), float("inf") if upper is None else float(upper)))
    return tuple(normalized)


def validate_protocol_semantics(spec: Mapping[str, Any]) -> None:
    """Fail closed when the YAML protocol and implemented scientific semantics diverge."""

    benchmark = spec.get("benchmark") or {}
    errors: list[str] = []
    if str(benchmark.get("taxonomy_version")) != TAXONOMY_VERSION:
        errors.append(f"taxonomy_version={benchmark.get('taxonomy_version')!r}, implementation={TAXONOMY_VERSION!r}")
    if str(benchmark.get("evaluation_contract_version")) != EVALUATION_CONTRACT_VERSION:
        errors.append(
            f"evaluation_contract_version={benchmark.get('evaluation_contract_version')!r}, implementation={EVALUATION_CONTRACT_VERSION!r}"
        )
    encounter = spec.get("encounter_completion") or {}
    observed_types = frozenset(str(value) for value in encounter.get("scored_event_types", ()))
    if observed_types != ROLLOUT_CLINICAL_EVENT_TYPES:
        errors.append(
            f"encounter scored_event_types={sorted(observed_types)!r}, implementation={sorted(ROLLOUT_CLINICAL_EVENT_TYPES)!r}"
        )
    configured_bins = _normalized_time_bins((spec.get("future_forecasting") or {}).get("next_encounter", {}).get("time_bins_days", ()))
    if configured_bins != tuple(NEXT_TIME_BINS):
        errors.append(f"next-encounter time bins differ from implemented bins: {configured_bins!r} != {tuple(NEXT_TIME_BINS)!r}")
    next_cohort = (
        (spec.get("future_forecasting") or {})
        .get("next_encounter", {})
        .get("cohort", {})
    )
    benchmark_name = str(benchmark.get("name"))
    if benchmark_name in {
        "seek-foundation-v1.0.1",
        "seek-foundation-v1.0.2",
    }:
        if str(next_cohort.get("selection_policy")) != "clean_completed_boundary_v1_0_1":
            errors.append(
                f"{benchmark_name} requires "
                "next_encounter.cohort.selection_policy=clean_completed_boundary_v1_0_1"
            )
    local_smoke = spec.get("local_smoke") or {}
    smoke_token = local_smoke.get("token_loss_sample") or {}
    if not smoke_token.get("path") or not smoke_token.get("expected_identity"):
        errors.append("local_smoke.token_loss_sample path/expected_identity must be frozen")
    smoke_history = local_smoke.get("history_sample") or {}
    if (
        not smoke_history.get("path")
        or not smoke_history.get("expected_identity")
        or not smoke_history.get("expected_context_identity")
    ):
        errors.append(
            "local_smoke.history_sample path/expected_identity/expected_context_identity must be frozen"
        )
    stats = spec.get("statistics") or {}
    if int(stats.get("bootstrap_samples", 0)) < 1:
        errors.append("statistics.bootstrap_samples must be >= 1")
    if not 0.0 < float(stats.get("confidence_level", 0.0)) < 1.0:
        errors.append("statistics.confidence_level must be in (0, 1)")
    for section_name in ("encounter_completion", "future_forecasting"):
        section = spec.get(section_name) or {}
        generation = section.get("generation") if section_name == "encounter_completion" else section.get("common_generation")
        if not generation:
            errors.append(f"{section_name} generation settings missing")
            continue
        counts = section.get("rollout_count_convergence") or ()
        primary_n = int(generation.get("num_rollouts", 0))
        if primary_n < 1 or primary_n not in [int(v) for v in counts]:
            errors.append(f"{section_name} primary num_rollouts must be included in rollout_count_convergence")
    if errors:
        raise ValueError("SEEK Evaluation protocol/code mismatch:\n  - " + "\n  - ".join(errors))


def load_benchmark_spec(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    benchmark = value.get("benchmark") or {}
    benchmark_name = str(benchmark.get("name") or "")
    if re.fullmatch(r"seek-foundation-v[1-9][0-9]*(?:\.[0-9]+\.[0-9]+)?", benchmark_name) is None:
        raise ValueError(
            "SEEK Evaluation requires benchmark.name=seek-foundation-vN or seek-foundation-vN.x.y"
        )
    if benchmark.get("status") != "protocol_locked":
        raise ValueError("Benchmark protocol must be marked protocol_locked")
    validate_protocol_semantics(value)
    return value


def benchmark_protocol_sha256(path: Path) -> str:
    return sha256_file(Path(path).resolve())


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def canonicalize_encounter_cohort(
    *,
    source: Path,
    output_root: Path,
    name: str,
    vocabulary_path: Path,
    tokenizer_manifest_path: Path | None,
) -> dict[str, Any]:
    """Create a named canonical cohort from an already frozen case list.

    No case is resampled.  The source identity is recorded in the new selection
    parameters, giving the benchmark a semantically appropriate name without
    repeating expensive candidate profiling.
    """

    source_manifest, cases = load_encounter_cohort(source)
    bins = tuple(
        TargetLengthBin(str(row["name"]), int(row["minimum"]), None if row.get("maximum") is None else int(row["maximum"]))
        for row in source_manifest["target_length_bins"]
    )
    vocabulary = SeekVocabulary.from_parquet(vocabulary_path)
    parameters = dict(source_manifest.get("parameters") or {})
    parameters.update(
        {
            "canonicalized_from_name": source_manifest.get("name"),
            "canonicalized_from_identity": source_manifest.get("cohort_identity"),
            "resampled": False,
        }
    )
    return write_encounter_cohort(
        output_root=output_root,
        name=name,
        cases=cases,
        bins=bins,
        parameters=parameters,
        vocabulary_path=vocabulary_path,
        tokenizer_manifest_path=tokenizer_manifest_path,
        vocabulary=vocabulary,
    )


def _artifact_training_metadata(run_root: Path, selector: str | int) -> dict[str, Any]:
    reference = resolve_artifact(run_root, str(selector))
    payload: dict[str, Any] = {}
    for filename in ("artifact_manifest.json", "trainer_state.json"):
        path = reference.path / filename
        if path.exists():
            payload.update(_json(path))
    return {
        "selector": str(selector),
        "artifact_name": reference.name,
        "artifact_step": reference.step,
        "tokens_seen": payload.get("tokens_seen"),
        "cumulative_elapsed_seconds": payload.get("cumulative_elapsed_seconds"),
        "status": payload.get("status"),
    }


def _model_benchmark_state(*, project_root: Path, model_run: str) -> dict[str, Any]:
    model_root = project_root / "models" / "foundation"
    run_root = resolve_run_root(model_root, model_run)
    metadata = load_run_metadata(run_root)
    tokenizer_manifest = run_root / "tokenizer_manifest.json"
    return {
        "run_name": metadata.run_name,
        "run_identity": metadata.run_identity,
        "parameter_count": metadata.run_manifest.get("parameter_count"),
        "runtime_profile": metadata.run_manifest.get("runtime_profile"),
        "hardware": metadata.run_manifest.get("hardware") or metadata.run_manifest.get("hardware_summary"),
        "world_size": metadata.run_manifest.get("world_size"),
        "dataset_size": metadata.dataset_size,
        "context_length": int(metadata.resolved_training_config["runtime"]["context_length"]),
        "vocabulary_sha256": sha256_file(metadata.vocabulary_path),
        "tokenizer_manifest_sha256": sha256_file(tokenizer_manifest) if tokenizer_manifest.exists() else None,
    }


def validate_model_against_lock(*, project_root: Path, model_run: str, lock_root: Path) -> dict[str, Any]:
    """Validate that a T/S/M/L run uses the locked tokenizer/data semantics."""

    lock = _json(Path(lock_root) / "benchmark_manifest.json")
    reference = lock.get("reference_model") or {}
    observed = _model_benchmark_state(project_root=project_root, model_run=model_run)
    issues: list[str] = []
    for key in ("vocabulary_sha256", "dataset_size", "context_length"):
        expected = reference.get(key)
        if expected is not None and observed.get(key) != expected:
            issues.append(f"{key}: observed={observed.get(key)!r}, locked={expected!r}")
    if issues:
        raise ValueError(
            f"Model run {model_run!r} is incompatible with SEEK Evaluation:\n  - " + "\n  - ".join(issues)
        )
    return observed


def _frozen_input_state(spec: Mapping[str, Any], *, project_root: Path) -> dict[str, Any]:
    frozen = spec["frozen_inputs"]
    token_root = _resolve(project_root, frozen["token_loss_sample"]["path"])
    history_root = _resolve(project_root, frozen["history_sample"]["path"])
    source_root = _resolve(project_root, frozen["encounter_source_cohort"]["path"])
    token_manifest = _json(token_root / "sample_manifest.json")
    history_manifest = _json(history_root / "sample_manifest.json")
    source_manifest = _json(source_root / "cohort_manifest.json")
    checks = [
        (
            "token_loss_sample",
            token_manifest.get("identity") or token_manifest.get("sample_identity"),
            frozen["token_loss_sample"].get("expected_identity"),
        ),
        (
            "history_sample",
            history_manifest.get("identity") or history_manifest.get("sample_identity"),
            frozen["history_sample"].get("expected_identity"),
        ),
        (
            "history_context",
            history_manifest.get("context_identity"),
            frozen["history_sample"].get("expected_context_identity"),
        ),
        (
            "encounter_source_cohort",
            source_manifest.get("cohort_identity"),
            frozen["encounter_source_cohort"].get("expected_identity"),
        ),
    ]
    errors = [f"{name}: observed={observed}, expected={expected}" for name, observed, expected in checks if expected and str(observed) != str(expected)]
    if errors:
        raise ValueError("Frozen SEEK Evaluation input identity mismatch:\n  - " + "\n  - ".join(errors))
    return {
        "token_loss_sample": {
            "name": token_manifest.get("name"),
            "identity": token_manifest.get("identity") or token_manifest.get("sample_identity"),
            "path": str(frozen["token_loss_sample"]["path"]),
        },
        "history_sample": {
            "name": history_manifest.get("name"),
            "identity": history_manifest.get("identity") or history_manifest.get("sample_identity"),
            "context_identity": history_manifest.get("context_identity"),
            "path": str(frozen["history_sample"]["path"]),
        },
        "encounter_source_cohort": {
            "name": source_manifest.get("name"), "identity": source_manifest.get("cohort_identity"), "path": str(frozen["encounter_source_cohort"]["path"])
        },
    }


def _compare_expected(errors: list[str], label: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        errors.append(f"{label}: observed={observed!r}, expected={expected!r}")


def validate_benchmark_inputs(
    *,
    spec: Mapping[str, Any],
    project_root: Path,
    require_future_cohorts: bool = False,
) -> dict[str, Any]:
    """Validate frozen input identities and every task-specific cohort contract."""

    inputs = _frozen_input_state(spec, project_root=project_root)
    errors: list[str] = []
    encounter_cfg = spec["encounter_completion"]["cohort"]
    encounter_root = _resolve(project_root, encounter_cfg["path"])
    missing: list[str] = []
    if encounter_root.exists():
        encounter_manifest, encounter_cases = load_encounter_cohort(encounter_root)
        _compare_expected(errors, "encounter cohort name", encounter_manifest.get("name"), encounter_cfg["name"])
        _compare_expected(errors, "encounter cohort case count", len(encounter_cases), int(encounter_cfg["cases"]))
        params = encounter_manifest.get("parameters") or {}
        _compare_expected(errors, "encounter cohort resampled", params.get("resampled"), False)
        _compare_expected(
            errors,
            "encounter canonical source identity",
            params.get("canonicalized_from_identity"),
            inputs["encounter_source_cohort"]["identity"],
        )
        encounter = {
            "name": encounter_manifest["name"],
            "identity": encounter_manifest["cohort_identity"],
            "case_count": len(encounter_cases),
            "path": str(encounter_cfg["path"]),
        }
    else:
        encounter = None
        missing.append("encounter_completion.cohort")

    future: dict[str, Any] = {}
    for task_name, cfg in spec["future_forecasting"].items():
        if task_name in {"common_generation", "event_universe", "rollout_count_convergence"}:
            continue
        cohort_cfg = cfg["cohort"]
        root = _resolve(project_root, cohort_cfg["path"])
        if not root.exists():
            future[task_name] = None
            missing.append(f"future_forecasting.{task_name}.cohort")
            continue
        manifest, cases, outcomes = load_future_forecast_cohort(root)
        params = manifest.get("parameters") or {}
        _compare_expected(errors, f"{task_name} cohort name", manifest.get("name"), cohort_cfg["name"])
        _compare_expected(errors, f"{task_name} task", manifest.get("task"), task_name)
        _compare_expected(errors, f"{task_name} case count", len(cases), int(cohort_cfg["size"]))
        _compare_expected(errors, f"{task_name} subject count", len({int(row["subject_id"]) for row in cases}), int(cohort_cfg["size"]))
        expected_parameters = {
            "task": task_name,
            "split": spec["benchmark"]["held_out_split"],
            "target_size": int(cohort_cfg["size"]),
            "candidate_subjects": int(cohort_cfg["candidate_subjects"]),
            "seed": int(cohort_cfg["seed"]),
            "minimum_prior_encounters": int(cohort_cfg["minimum_prior_encounters"]),
            "horizons_days": [int(value) for value in cfg.get("horizons_days", [])],
            "balance_encounter_types": bool(cohort_cfg.get("balance_index_encounter_types", False)),
            "require_max_horizon_ascertainment": bool(cohort_cfg.get("require_max_horizon_ascertainment", False)),
        }
        if task_name == "next_encounter" and cohort_cfg.get("selection_policy"):
            expected_parameters["next_encounter_selection_policy"] = str(
                cohort_cfg["selection_policy"]
            )
        if task_name == "disease_risk":
            outcome = cfg["outcome"]
            expected_parameters.update({
                "outcome_name": outcome["name"],
                "outcome_code_prefixes": list(outcome.get("code_prefixes", [])),
                "outcome_exact_codes": list(outcome.get("exact_codes", [])),
            })
        else:
            expected_parameters.update({
                "outcome_name": None,
                "outcome_code_prefixes": [],
                "outcome_exact_codes": [],
            })
        for key, expected in expected_parameters.items():
            _compare_expected(errors, f"{task_name} parameter {key}", params.get(key), expected)
        if bool(cohort_cfg.get("require_max_horizon_ascertainment", False)):
            censored = sum(1 for row in outcomes if row.get("status") == "censored" or row.get("label") is None)
            if censored:
                errors.append(f"{task_name}: {censored} outcome rows are censored despite required max-horizon ascertainment")
        if task_name == "next_encounter":
            missing_next = sum(
                1
                for row in cases
                if row.get("next_encounter_type") is None or row.get("next_delay_days") is None
            )
            if missing_next:
                errors.append(f"next_encounter: {missing_next} cases lack a fully observed next encounter")
            negative_delay = sum(
                1
                for row in cases
                if row.get("next_delay_days") is not None and float(row["next_delay_days"]) < 0
            )
            if negative_delay:
                errors.append(
                    f"next_encounter: {negative_delay} cases have negative next-encounter delay"
                )
            bad_timestamp_order = sum(
                1
                for row in cases
                if row.get("index_time") is not None
                and row.get("next_encounter_start_time") is not None
                and row["next_encounter_start_time"] < row["index_time"]
            )
            if bad_timestamp_order:
                errors.append(
                    f"next_encounter: {bad_timestamp_order} cases start before the completed index encounter ends"
                )
        if task_name == "disease_risk":
            minimum_positive = int(cfg.get("minimum_positive_cases", 1))
            minimum_negative = int(cfg.get("minimum_negative_cases", 1))
            for horizon in [int(value) for value in cfg.get("horizons_days", [])]:
                horizon_rows = [row for row in outcomes if row.get("horizon_days") is not None and int(row["horizon_days"]) == horizon]
                positives = sum(int(row.get("label") == 1) for row in horizon_rows)
                negatives = sum(int(row.get("label") == 0) for row in horizon_rows)
                if positives < minimum_positive:
                    errors.append(f"disease_risk horizon {horizon}d has only {positives} positives; minimum={minimum_positive}")
                if negatives < minimum_negative:
                    errors.append(f"disease_risk horizon {horizon}d has only {negatives} negatives; minimum={minimum_negative}")
        future[task_name] = {
            "name": manifest["name"],
            "identity": manifest["cohort_identity"],
            "case_count": len(cases),
            "outcome_rows": len(outcomes),
            "path": str(cohort_cfg["path"]),
            "index_encounter_type_counts": manifest.get("index_encounter_type_counts") or {},
            "horizon_status_counts": manifest.get("horizon_status_counts") or {},
            "horizon_label_counts": manifest.get("horizon_label_counts") or {},
            "clinical_event_family_case_coverage": manifest.get("clinical_event_family_case_coverage") or {},
            "candidate_index_exclusion_counts": manifest.get("candidate_index_exclusion_counts") or {},
            "subject_exclusion_counts": manifest.get("subject_exclusion_counts") or {},
        }

    if errors:
        raise ValueError("SEEK Evaluation cohort contract mismatch:\n  - " + "\n  - ".join(errors))
    if require_future_cohorts and missing:
        raise FileNotFoundError("SEEK Evaluation is not ready to lock; missing: " + ", ".join(missing))
    return {"frozen_inputs": inputs, "encounter_cohort": encounter, "future_cohorts": future, "missing": missing}



def validate_local_smoke_inputs(*, spec: Mapping[str, Any], project_root: Path) -> dict[str, Any]:
    """Validate small frozen artifacts used only for local benchmark qualification."""

    smoke = spec.get("local_smoke") or {}

    token_cfg = smoke.get("token_loss_sample") or {}
    if not token_cfg.get("path"):
        raise ValueError("local_smoke.token_loss_sample.path is required")
    token_root = _resolve(project_root, token_cfg["path"])
    token_manifest_path = token_root / "sample_manifest.json"
    if not token_manifest_path.exists():
        raise FileNotFoundError(
            f"Frozen Evaluation smoke token-loss sample is missing: {token_manifest_path}"
        )
    token_manifest = _json(token_manifest_path)
    observed_token_name = token_manifest.get("name")
    expected_token_name = token_cfg.get("name")
    if expected_token_name and str(observed_token_name) != str(expected_token_name):
        raise ValueError(
            "Frozen Evaluation smoke token-loss sample name mismatch: "
            f"observed={observed_token_name}, expected={expected_token_name}"
        )
    observed_token_identity = token_manifest.get("identity") or token_manifest.get("sample_identity")
    expected_token_identity = token_cfg.get("expected_identity")
    if expected_token_identity and str(observed_token_identity) != str(expected_token_identity):
        raise ValueError(
            "Frozen Evaluation smoke token-loss sample identity mismatch: "
            f"observed={observed_token_identity}, expected={expected_token_identity}"
        )

    history_cfg = smoke.get("history_sample") or {}
    if not history_cfg.get("path"):
        raise ValueError("local_smoke.history_sample.path is required")
    history_root = _resolve(project_root, history_cfg["path"])
    history_manifest_path = history_root / "sample_manifest.json"
    if not history_manifest_path.exists():
        raise FileNotFoundError(
            f"Frozen Evaluation smoke history sample is missing: {history_manifest_path}"
        )
    history_manifest = _json(history_manifest_path)
    observed_history_name = history_manifest.get("name")
    expected_history_name = history_cfg.get("name")
    if expected_history_name and str(observed_history_name) != str(expected_history_name):
        raise ValueError(
            "Frozen Evaluation smoke history sample name mismatch: "
            f"observed={observed_history_name}, expected={expected_history_name}"
        )
    observed_history_identity = history_manifest.get("identity") or history_manifest.get("sample_identity")
    expected_history_identity = history_cfg.get("expected_identity")
    if expected_history_identity and str(observed_history_identity) != str(expected_history_identity):
        raise ValueError(
            "Frozen Evaluation smoke history sample identity mismatch: "
            f"observed={observed_history_identity}, expected={expected_history_identity}"
        )
    observed_context_identity = history_manifest.get("context_identity")
    expected_context_identity = history_cfg.get("expected_context_identity")
    if expected_context_identity and str(observed_context_identity) != str(expected_context_identity):
        raise ValueError(
            "Frozen Evaluation v1 smoke history context identity mismatch: "
            f"observed={observed_context_identity}, expected={expected_context_identity}"
        )

    return {
        "token_loss_sample": {
            "name": token_manifest.get("name"),
            "identity": observed_token_identity,
            "path": str(token_cfg["path"]),
        },
        "history_sample": {
            "name": history_manifest.get("name"),
            "identity": observed_history_identity,
            "context_identity": observed_context_identity,
            "case_count": history_manifest.get("case_count"),
            "context_count": history_manifest.get("context_count"),
            "path": str(history_cfg["path"]),
        },
    }


def smoke_validation_root(*, spec: Mapping[str, Any], project_root: Path, model_run: str, artifact: str) -> Path:
    artifact_label = f"step_{int(artifact):08d}" if str(artifact).isdigit() else str(artifact)
    return project_root / "reports/evaluation/smoke" / str(spec["benchmark"]["name"]) / model_run / artifact_label


def write_smoke_validation(
    *,
    spec_path: Path,
    project_root: Path,
    model_run: str,
    artifact: str,
    commands: Sequence[Mapping[str, Any]],
) -> Path:
    spec = load_benchmark_spec(spec_path)
    root = smoke_validation_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact)
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": "seek-evaluation-smoke-validation-v1",
        "benchmark_name": spec["benchmark"]["name"],
        "protocol_version": spec["benchmark"]["protocol_version"],
        "protocol_sha256": benchmark_protocol_sha256(spec_path),
        "model_run": model_run,
        "artifact": str(artifact),
        "completed_stages": [str(row["stage"]) for row in commands],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
    }
    path = root / "smoke_validation.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def validate_required_smoke(*, spec_path: Path, project_root: Path) -> dict[str, Any]:
    spec = load_benchmark_spec(spec_path)
    validate_local_smoke_inputs(spec=spec, project_root=project_root)
    smoke = spec["local_smoke"]
    model_run = str(smoke["reference_model_run"])
    artifact = str(smoke["reference_artifact"])
    root = smoke_validation_root(spec=spec, project_root=project_root, model_run=model_run, artifact=artifact)
    path = root / "smoke_validation.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Required local Evaluation smoke has not passed: {path}. "
            f"Run run-suite --model-run {model_run} --artifact {artifact} --mode smoke --execute first."
        )
    payload = _json(path)
    issues: list[str] = []
    if payload.get("status") != "passed":
        issues.append("smoke status is not passed")
    if payload.get("protocol_sha256") != benchmark_protocol_sha256(spec_path):
        issues.append("smoke was run against a different benchmark protocol hash")
    if str(payload.get("model_run")) != model_run or str(payload.get("artifact")) != artifact:
        issues.append("smoke reference model/artifact differs from the locked protocol")
    if issues:
        raise ValueError("Required Evaluation smoke is stale or invalid: " + "; ".join(issues))
    return payload

def lock_evaluation_suite(
    *,
    spec_path: Path,
    project_root: Path,
    output_root: Path,
    reference_model_run: str | None = None,
) -> dict[str, Any]:
    spec_path = Path(spec_path).resolve()
    spec = load_benchmark_spec(spec_path)
    smoke_validation = validate_required_smoke(spec_path=spec_path, project_root=project_root)
    state = validate_benchmark_inputs(spec=spec, project_root=project_root, require_future_cohorts=True)
    if state["encounter_cohort"] is None:
        raise FileNotFoundError("Canonical encounter cohort has not been created")
    run_name = reference_model_run or spec["scaling"]["reference_model_run"]
    model_root = project_root / "models" / "foundation"
    run_root = resolve_run_root(model_root, run_name)
    reference_artifacts = [
        _artifact_training_metadata(run_root, selector)
        for selector in spec["scaling"]["reference_artifacts"]
    ]
    missing_tokens = [row["selector"] for row in reference_artifacts if row.get("tokens_seen") is None]
    if missing_tokens:
        raise ValueError(f"Reference artifacts lack tokens_seen metadata: {missing_tokens}")
    reference_model = _model_benchmark_state(project_root=project_root, model_run=run_name)
    reference_model["artifacts"] = reference_artifacts
    payload = {
        "format_version": BENCHMARK_MANIFEST_FORMAT_VERSION,
        "benchmark_name": spec["benchmark"]["name"],
        "protocol_version": spec["benchmark"]["protocol_version"],
        "protocol_sha256": benchmark_protocol_sha256(spec_path),
        "protocol_path": str(Path("config/evaluation") / spec_path.name),
        "protocol_snapshot": spec_path.name,
        "taxonomy_version": spec["benchmark"]["taxonomy_version"],
        "evaluation_contract_version": spec["benchmark"]["evaluation_contract_version"],
        "frozen_artifacts": state,
        "local_smoke_validation": smoke_validation,
        "reference_model": reference_model,
        "scientific_change_policy": "Implementation fixes that do not alter scientific outputs may preserve a locked version. An artifact-construction correction needed to enforce the already-stated protocol must use a new patch release, new affected artifact identity, fresh smoke qualification, and a new immutable lock. A scientific-contract change requires a new major evaluation version.",
    }
    output_root = Path(output_root).resolve(); output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "benchmark_manifest.json"
    snapshot_path = output_root / spec_path.name
    protocol_bytes = spec_path.read_bytes()
    if path.exists():
        existing = _json(path)
        if existing != payload:
            raise ValueError(
                f"An evaluation lock already exists and differs: {path}. "
                "SEEK Evaluation locks are immutable; create a new patch release for a protocol-conformance artifact correction or a new major version for a scientific-contract change."
            )
        if snapshot_path.exists() and snapshot_path.read_bytes() != protocol_bytes:
            raise ValueError(f"Locked protocol snapshot differs from the current protocol: {snapshot_path}")
        if not snapshot_path.exists():
            snapshot_path.write_bytes(protocol_bytes)
        return payload
    snapshot_path.write_bytes(protocol_bytes)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return payload


def validate_locked_suite(*, spec_path: Path, project_root: Path, lock_root: Path) -> dict[str, Any]:
    spec = load_benchmark_spec(spec_path)
    current = validate_benchmark_inputs(spec=spec, project_root=project_root, require_future_cohorts=True)
    lock = _json(Path(lock_root) / "benchmark_manifest.json")
    issues: list[str] = []
    observed_sha = benchmark_protocol_sha256(spec_path)
    if lock.get("protocol_sha256") != observed_sha:
        issues.append("benchmark protocol YAML hash changed")
    snapshot_name = lock.get("protocol_snapshot")
    if snapshot_name:
        snapshot_path = Path(lock_root) / str(snapshot_name)
        if not snapshot_path.exists():
            issues.append("locked protocol snapshot is missing")
        elif sha256_file(snapshot_path) != observed_sha:
            issues.append("locked protocol snapshot hash differs from protocol SHA")
    locked_state = lock.get("frozen_artifacts") or {}
    if locked_state != current:
        issues.append("one or more frozen cohort/sample identities changed")
    return {"status": "passed" if not issues else "failed", "issues": issues, "protocol_sha256": observed_sha, "frozen_artifacts": current}


def _q(value: Any) -> str:
    return shlex.quote(str(value))


def suite_commands(
    *,
    spec_path: Path,
    project_root: Path,
    model_run: str,
    artifact: str,
    mode: str,
    device: str,
    dtype: str,
    attention_implementation: str,
) -> list[dict[str, Any]]:
    """Return the deterministic command plan for one benchmark model artifact."""

    spec = load_benchmark_spec(spec_path)
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be smoke or full")
    py = _q(sys.executable)
    eval_cli = _q(project_root / "src/seek/evaluation/foundation_model_evaluation.py")
    infer_cli = _q(project_root / "src/seek/inference/rollout.py")
    stats = spec["statistics"]
    encounter = spec["encounter_completion"]
    encounter_cohort = _resolve(project_root, encounter["cohort"]["path"])
    primary_token_sample = _resolve(project_root, spec["frozen_inputs"]["token_loss_sample"]["path"])
    smoke_token_cfg = (spec.get("local_smoke") or {}).get("token_loss_sample") or {}
    token_sample = (
        _resolve(project_root, smoke_token_cfg["path"])
        if mode == "smoke"
        else primary_token_sample
    )
    primary_history_sample = _resolve(project_root, spec["frozen_inputs"]["history_sample"]["path"])
    smoke_history_cfg = (spec.get("local_smoke") or {}).get("history_sample") or {}
    history_sample = (
        _resolve(project_root, smoke_history_cfg["path"])
        if mode == "smoke"
        else primary_history_sample
    )
    limit = 2 if mode == "smoke" else None
    rollout_count = 2 if mode == "smoke" else int(encounter["generation"]["num_rollouts"])
    commands: list[dict[str, Any]] = []
    artifact_label = f"step_{int(artifact):08d}" if str(artifact).isdigit() else str(artifact)
    smoke_root = project_root / "reports/evaluation/smoke" / spec["benchmark"]["name"] / model_run / artifact_label
    full_eval_root = project_root / "reports/evaluation/benchmarks" / spec["benchmark"]["name"] / "runs" / model_run / artifact_label
    full_infer_root = project_root / "reports/inference/benchmarks" / spec["benchmark"]["name"] / model_run / artifact_label

    token_command = f"{py} {eval_cli} token-loss --model-run {_q(model_run)} --artifact {_q(artifact)} --split held_out --sample {_q(token_sample)} --device {_q(device)} --dtype {_q(dtype)} --attention-implementation {_q(attention_implementation)}"
    if mode == "smoke":
        token_command += f" --output-root {_q(smoke_root / 'evaluation/token_loss')}"
    else:
        token_command += f" --output-root {_q(full_eval_root / 'token_loss')}"
    commands.append({"stage": "token_loss", "command": token_command})
    current_output = (
        smoke_root / "inference/current_encounter"
        if mode == "smoke"
        else full_infer_root / "current_encounter"
    )
    generation = encounter["generation"]
    scored_event_types = [str(value) for value in encounter["scored_event_types"]]
    scored_event_args = "".join(f" --scored-event-type {_q(value)}" for value in scored_event_types)
    sampling_mode_arg = " --do-sample" if bool(generation.get("do_sample", True)) else " --greedy"
    command = (
        f"{py} {infer_cli} run-cohort --model-run {_q(model_run)} --artifact {_q(artifact)} "
        f"--cohort {_q(encounter_cohort)} --num-rollouts {rollout_count} --max-new-tokens {generation['max_new_tokens']} "
        f"--temperature {generation['temperature']} --top-p {generation['top_p']} --top-k {generation['top_k']} "
        f"--repetition-penalty {generation['repetition_penalty']} --base-seed {generation['base_seed']} "
        f"--context-policy {_q(generation['context_policy'])}{sampling_mode_arg} "
        f"--boundary-policy {generation['boundary_policy']} "
        f"--device {_q(device)} --dtype {_q(dtype)} --attention-implementation {_q(attention_implementation)} "
        f"--output-root {_q(current_output)}"
    )
    if limit is not None: command += f" --limit {limit}"
    commands.append({"stage": "encounter_rollouts", "command": command})
    encounter_eval = (
        smoke_root / "evaluation/current_encounter"
        if mode == "smoke"
        else full_eval_root / "current_encounter"
    )
    commands.append({
        "stage": "encounter_summary",
        "command": (
            f"{py} {eval_cli} summarize-cohort --cohort {_q(encounter_cohort)} --inference-root {_q(current_output)} "
            f"--output-root {_q(encounter_eval)} --no-write-cases --boundary-policy {_q(generation['boundary_policy'])}"
            f"{scored_event_args}" + (" --allow-missing" if mode == "smoke" else "")
        ),
    })
    current_calibration_command = (
        f"{py} {eval_cli} forecast-calibration --input {_q(encounter_eval)} "
        f"--reliability-bins {stats['reliability_bins']} --bootstrap-samples {stats['bootstrap_samples']} "
        f"--bootstrap-seed {stats['bootstrap_seed']} --confidence-level {stats['confidence_level']}"
    )
    if mode == "smoke":
        current_calibration_command += f" --output-root {_q(encounter_eval / 'forecast_calibration')}"
    commands.append({"stage": "current_calibration", "command": current_calibration_command})
    convergence_counts = [1, 2] if mode == "smoke" else [int(value) for value in encounter["rollout_count_convergence"]]
    convergence_args = "".join(f" --rollout-count {value}" for value in convergence_counts)
    commands.append({
        "stage": "current_rollout_convergence",
        "command": (
            f"{py} {eval_cli} rollout-convergence --cohort {_q(encounter_cohort)} "
            f"--inference-root {_q(current_output)} --output-root {_q(encounter_eval / 'rollout_convergence')}{convergence_args} "
            f"--bootstrap-samples {stats['bootstrap_samples']} --bootstrap-seed {stats['bootstrap_seed']} "
            f"--confidence-level {stats['confidence_level']} --boundary-policy {_q(generation['boundary_policy'])}"
            f"{scored_event_args}"
            + (" --limit 2" if mode == "smoke" else "")
        ),
    })
    history_command = (
        f"{py} {eval_cli} history-ablation --model-run {_q(model_run)} --artifact {_q(artifact)} "
        f"--sample {_q(history_sample)} --device {_q(device)} --dtype {_q(dtype)} --attention-implementation {_q(attention_implementation)} "
        f"--bootstrap-samples {stats['bootstrap_samples']} --bootstrap-seed {stats['bootstrap_seed']} "
        f"--confidence-level {stats['confidence_level']}"
    )
    if mode == "smoke":
        history_command += f" --output-root {_q(smoke_root / 'evaluation/history')}"
    else:
        history_command += f" --output-root {_q(full_eval_root / 'history')}"
    commands.append({"stage": "history", "command": history_command})

    common = spec["future_forecasting"]["common_generation"]
    minimum_event_cases = 1 if mode == "smoke" else int(spec["future_forecasting"]["event_universe"]["minimum_observed_cases"])
    for task_name in ("next_encounter", "short_horizon", "disease_risk"):
        cfg = spec["future_forecasting"][task_name]
        cohort = _resolve(project_root, cfg["cohort"]["path"])
        total_tokens = int(cfg["rollout"]["max_new_tokens"])
        future_rollouts = (
            smoke_root / "inference/future" / cfg["cohort"]["name"]
            if mode == "smoke"
            else full_infer_root / "future" / cfg["cohort"]["name"]
        )
        future_n = 2 if mode == "smoke" else int(common["num_rollouts"])
        future_sampling_arg = " --do-sample" if bool(common.get("do_sample", True)) else " --greedy"
        command = (
            f"{py} {eval_cli} run-future-rollouts --model-run {_q(model_run)} --artifact {_q(artifact)} "
            f"--cohort {_q(cohort)} --num-rollouts {future_n} --max-new-tokens {total_tokens} "
            f"--chunk-new-tokens {common['chunk_new_tokens']} --temperature {common['temperature']} "
            f"--top-p {common['top_p']} --top-k {common['top_k']} --repetition-penalty {common['repetition_penalty']} "
            f"--base-seed {common['base_seed']} --context-policy {_q(common['context_policy'])}{future_sampling_arg} "
            f"--device {_q(device)} --dtype {_q(dtype)} --attention-implementation {_q(attention_implementation)} --output-root {_q(future_rollouts)}"
        )
        if limit is not None: command += f" --limit {limit}"
        commands.append({"stage": f"{task_name}_rollouts", "command": command})
        future_eval = (
            smoke_root / "evaluation/future" / cfg["cohort"]["name"]
            if mode == "smoke"
            else full_eval_root / "future" / cfg["cohort"]["name"]
        )
        commands.append({"stage": f"{task_name}_evaluation", "command": f"{py} {eval_cli} evaluate-future-forecast --cohort {_q(cohort)} --rollouts {_q(future_rollouts)} --output-root {_q(future_eval)} --minimum-event-cases {minimum_event_cases} --bootstrap-samples {stats['bootstrap_samples']} --bootstrap-seed {stats['bootstrap_seed']} --confidence-level {stats['confidence_level']} --reliability-bins {stats['reliability_bins']}"})
        future_counts = [1, 2] if mode == "smoke" else [int(value) for value in spec["future_forecasting"]["rollout_count_convergence"]]
        future_count_args = "".join(f" --rollout-count {value}" for value in future_counts)
        commands.append({
            "stage": f"{task_name}_rollout_convergence",
            "command": (
                f"{py} {eval_cli} future-rollout-convergence --cohort {_q(cohort)} --rollouts {_q(future_rollouts)} "
                f"--output-root {_q(future_eval / 'rollout_convergence')}{future_count_args} "
                f"--minimum-event-cases {minimum_event_cases} "
                f"--bootstrap-samples {stats['bootstrap_samples']} --bootstrap-seed {stats['bootstrap_seed']} "
                f"--confidence-level {stats['confidence_level']} --reliability-bins {stats['reliability_bins']}"
            ),
        })
    return commands


SUITE_RUN_STATE_FORMAT_VERSION = "seek-evaluation-suite-run-state-v1"


def suite_run_state_path(
    *,
    spec: Mapping[str, Any],
    project_root: Path,
    model_run: str,
    artifact: str,
    mode: str,
) -> Path:
    """Return the durable stage-checkpoint path for one suite execution."""

    artifact_label = f"step_{int(artifact):08d}" if str(artifact).isdigit() else str(artifact)
    benchmark_name = str(spec["benchmark"]["name"])
    if mode == "smoke":
        root = project_root / "reports/evaluation/smoke" / benchmark_name / model_run / artifact_label
    elif mode == "full":
        root = project_root / "reports/evaluation/benchmarks" / benchmark_name / "runs" / model_run / artifact_label
    else:
        raise ValueError("mode must be smoke or full")
    return root / "suite_run_state.json"


def _write_suite_run_state(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def execute_suite_commands(
    commands: Sequence[Mapping[str, Any]],
    *,
    dry_run: bool = False,
    state_path: Path | None = None,
    state_metadata: Mapping[str, Any] | None = None,
    resume: bool = False,
    from_stage: str | None = None,
) -> None:
    """Execute a deterministic suite plan with durable stage-level checkpoints.

    ``--resume`` restarts at the first stage not recorded as completed in the
    run-state file. ``--from-stage`` is the explicit bootstrap path for runs
    created before stage checkpointing existed (or when an operator has
    independently verified earlier stages).
    """

    if resume and from_stage is not None:
        raise ValueError("Use either resume or from_stage, not both")
    stages = [str(row["stage"]) for row in commands]
    if len(stages) != len(set(stages)):
        raise ValueError("Suite stage names must be unique for resumable execution")

    metadata = dict(state_metadata or {})
    start_index = 0
    completed: list[str] = []
    state: dict[str, Any] = {
        "format_version": SUITE_RUN_STATE_FORMAT_VERSION,
        **metadata,
        "completed_stages": completed,
        "status": "planned" if dry_run else "running",
    }

    if from_stage is not None:
        if from_stage not in stages:
            raise ValueError(f"Unknown --from-stage {from_stage!r}; choose one of: {', '.join(stages)}")
        start_index = stages.index(from_stage)
        completed = stages[:start_index]
        state["completed_stages"] = list(completed)
        state["resumed_from_stage"] = from_stage
        state["resume_source"] = "operator_from_stage"
    elif resume:
        if state_path is None or not Path(state_path).exists():
            raise FileNotFoundError(
                "No suite run-state file exists to resume. For a run that failed before stage checkpointing "
                "was available, use --from-stage <stage> once; later failures can use --resume."
            )
        observed = json.loads(Path(state_path).read_text(encoding="utf-8"))
        if observed.get("format_version") != SUITE_RUN_STATE_FORMAT_VERSION:
            raise ValueError(f"Unsupported suite run-state format: {observed.get('format_version')!r}")
        for key, expected in metadata.items():
            if observed.get(key) != expected:
                raise ValueError(
                    f"Suite run-state {key} mismatch: observed={observed.get(key)!r}, expected={expected!r}"
                )
        completed = [str(value) for value in observed.get("completed_stages", [])]
        if completed != stages[: len(completed)]:
            raise ValueError(
                "Suite run-state completed stages are not a prefix of the current deterministic plan; "
                "do not resume across a changed stage plan."
            )
        start_index = len(completed)
        state = dict(observed)
        state["status"] = "running" if not dry_run else "planned"
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
        state["resumed_at_utc"] = datetime.now(timezone.utc).isoformat()
        state.pop("failed_returncode", None)
        state.pop("failed_at_utc", None)
        state["failed_stage"] = None

    if state_path is not None and not dry_run:
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_suite_run_state(Path(state_path), state)

    if start_index >= len(commands):
        print("Suite run state already records every stage as completed; nothing to resume.")
        return
    if start_index > 0:
        print(
            f"Resuming suite at stage {start_index + 1}/{len(commands)}: {stages[start_index]} "
            f"({start_index} earlier stages preserved)"
        )
        if state_path is not None:
            print(f"Suite run state: {state_path}")

    for zero_index, row in enumerate(commands):
        index = zero_index + 1
        stage = str(row["stage"])
        if zero_index < start_index:
            print(f"\n=== [{index}/{len(commands)}] {stage} (preserved) ===")
            continue
        print(f"\n=== [{index}/{len(commands)}] {stage} ===")
        print(row["command"])
        if dry_run:
            continue

        if state_path is not None:
            state["status"] = "running"
            state["current_stage"] = stage
            state["current_stage_index"] = index
            state["stage_started_at_utc"] = datetime.now(timezone.utc).isoformat()
            state["updated_at_utc"] = state["stage_started_at_utc"]
            _write_suite_run_state(Path(state_path), state)
        try:
            subprocess.run(str(row["command"]), shell=True, check=True)
        except subprocess.CalledProcessError as exc:
            if state_path is not None:
                state["status"] = "failed"
                state["failed_stage"] = stage
                state["failed_stage_index"] = index
                state["failed_returncode"] = int(exc.returncode)
                state["failed_at_utc"] = datetime.now(timezone.utc).isoformat()
                state["updated_at_utc"] = state["failed_at_utc"]
                _write_suite_run_state(Path(state_path), state)
                print(f"\nSuite stopped at stage {index}/{len(commands)} ({stage}).")
                print(f"Run state saved to: {state_path}")
                print("After fixing the cause, rerun the same run-suite command with --resume.")
            raise

        completed.append(stage)
        state["completed_stages"] = list(completed)
        state["last_completed_stage"] = stage
        state["last_completed_stage_index"] = index
        state["stage_completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        state["updated_at_utc"] = state["stage_completed_at_utc"]
        state.pop("current_stage", None)
        state.pop("current_stage_index", None)
        state.pop("failed_stage", None)
        state.pop("failed_stage_index", None)
        if state_path is not None:
            _write_suite_run_state(Path(state_path), state)

    if state_path is not None and not dry_run:
        state["status"] = "passed"
        state["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        state["updated_at_utc"] = state["completed_at_utc"]
        _write_suite_run_state(Path(state_path), state)
        print(f"\nSuite run completed. Run state: {state_path}")


def preparation_commands(
    *,
    spec_path: Path,
    project_root: Path,
    model_run: str,
) -> list[dict[str, Any]]:
    """Return deterministic no-model-forward commands that materialize benchmark cohorts."""

    spec = load_benchmark_spec(spec_path)
    py = _q(sys.executable)
    eval_cli = _q(project_root / "src/seek/evaluation/foundation_model_evaluation.py")
    commands: list[dict[str, Any]] = []

    encounter = spec["encounter_completion"]["cohort"]
    commands.append({
        "stage": "canonical_encounter_cohort",
        "command": (
            f"{py} {eval_cli} canonicalize-cohort "
            f"--source {_q(_resolve(project_root, encounter['canonicalize_from']))} "
            f"--name {_q(encounter['name'])} --model-run {_q(model_run)} "
            f"--output-root {_q(_resolve(project_root, encounter['path']))}"
        ),
    })

    for task_name in ("next_encounter", "short_horizon", "disease_risk"):
        cfg = spec["future_forecasting"][task_name]
        cohort = cfg["cohort"]
        command = (
            f"{py} {eval_cli} build-future-cohort --name {_q(cohort['name'])} "
            f"--task {_q(task_name)} --model-run {_q(model_run)} --split {_q(spec['benchmark']['held_out_split'])} "
            f"--size {int(cohort['size'])} --candidate-subjects {int(cohort['candidate_subjects'])} "
            f"--seed {int(cohort['seed'])} --min-prior-encounters {int(cohort['minimum_prior_encounters'])} "
            f"--output-root {_q(_resolve(project_root, cohort['path']))} --progress-interval-seconds 10"
        )
        for horizon in cfg.get("horizons_days", []):
            command += f" --horizon-days {int(horizon)}"
        if task_name == "next_encounter":
            selection_policy = str(
                cohort.get("selection_policy", "legacy_immediate_start_order_v1")
            )
            command += f" --next-encounter-selection-policy {_q(selection_policy)}"
        if bool(cohort.get("balance_index_encounter_types")):
            command += " --balance-encounter-types"
        if not bool(cohort.get("require_max_horizon_ascertainment", False)):
            command += " --allow-incomplete-max-horizon"
        if task_name == "disease_risk":
            outcome = cfg["outcome"]
            command += f" --outcome-name {_q(outcome['name'])}"
            for code in outcome.get("code_prefixes", []):
                command += f" --outcome-code-prefix {_q(code)}"
            for code in outcome.get("exact_codes", []):
                command += f" --outcome-exact-code {_q(code)}"
        commands.append({"stage": f"build_{task_name}_cohort", "command": command})
    return commands
