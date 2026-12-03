"""Restartable checkpoint evaluation orchestration for SEEK scaling jobs."""

from __future__ import annotations

import importlib.metadata
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.evaluation.benchmark import benchmark_protocol_sha256
from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.experiments.checkpoint_state import (
    CHECKPOINT_STAGES,
    begin_stage,
    complete_stage,
    fail_stage,
    load_or_create_checkpoint_state,
    next_stage,
)
from seek.inference.artifacts import (
    load_run_metadata,
    resolve_artifact,
    resolve_run_root,
    validate_artifact_identity,
)
from seek.inference.vllm_runtime import resolve_vllm_python
from seek.inference.vocabulary import sha256_file
from seek.workflows.evaluation_gpu_persistent import persistent_gpu_suite_commands

CORE_BENCHMARK = "seek-foundation-v1.0.2"
FUTURE_BENCHMARK = "seek-foundation-v1.1.0"
DEFAULT_CORE_SPEC = Path("config/evaluation/seek_foundation_v1_0_2.yaml")
DEFAULT_FUTURE_COHORT_ROOT = Path("benchmarks/seek-foundation-v1.1.0/cohorts")
CORE_SCORING_STAGES = (
    "encounter_summary",
    "current_calibration",
    "current_rollout_convergence",
    "next_encounter_evaluation",
    "next_encounter_rollout_convergence",
)
EVALUATION_TIERS = ("fast", "full")
FAST_CHECKPOINT_STAGES = (
    "TRAINED",
    "CORE_HF_COMPLETE",
    "COMPLETE",
)


def evaluation_stage_plan(*, evaluation_tier: str, retain_raw: bool) -> tuple[str, ...]:
    """Return the durable stage plan for one scientific evaluation tier.

    FAST is intentionally not a reduced-rollout version of the locked v1.1
    protocol. It runs the inherited HF core lane only, targeting approximately
    ten A100 minutes based on the scaling PoC. FULL retains the complete locked
    v1.0.2-core + v1.1 pipeline.
    """

    tier = str(evaluation_tier).lower()
    if tier not in EVALUATION_TIERS:
        raise ValueError(f"Unknown evaluation tier {evaluation_tier!r}")
    if tier == "fast":
        return FAST_CHECKPOINT_STAGES
    return tuple(
        stage
        for stage in CHECKPOINT_STAGES
        if not (retain_raw and stage == "PRUNED")
    )


def _resolve(project_root: Path, value: Path) -> Path:
    value = Path(value)
    return value.resolve() if value.is_absolute() else (project_root / value).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _artifact_metadata_hash(path: Path) -> tuple[str | None, str | None]:
    for name in ("artifact_manifest.json", "trainer_state.json"):
        candidate = path / name
        if candidate.exists():
            return name, sha256_file(candidate)
    return None, None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _interpreter_versions(python: Path) -> dict[str, str | None]:
    probe = "\n".join(
        [
            "import importlib.metadata",
            "import json",
            "import sys",
            "def v(name):",
            "    try:",
            "        return importlib.metadata.version(name)",
            "    except importlib.metadata.PackageNotFoundError:",
            "        return None",
            "print(json.dumps({\"python\": sys.version.split()[0], \"vllm\": v(\"vllm\"), \"torch\": v(\"torch\")}))",
        ]
    )
    result = subprocess.run(
        [str(python), "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    value = json.loads(result.stdout.strip())
    if not isinstance(value, dict):
        raise ValueError(f"Unexpected runtime probe output from {python}")
    return {str(key): None if val is None else str(val) for key, val in value.items()}


def _artifact_label(step: int | None, name: str) -> str:
    return name if step is None else f"step_{int(step):08d}"


def checkpoint_paths(
    *,
    project_root: Path,
    model_run: str,
    artifact_label: str,
    state_root: Path | None = None,
) -> dict[str, Path]:
    scaling_root = (
        state_root.resolve()
        if state_root is not None
        else project_root / "reports/scaling" / model_run / artifact_label
    )
    return {
        "state": scaling_root / "evaluation_job_state.json",
        "hf_state": (
            project_root
            / "reports/evaluation"
            / CORE_BENCHMARK
            / "runs"
            / model_run
            / artifact_label
            / "hf_core_lane_state.json"
        ),
        "next_workspace": (
            project_root
            / "reports/inference"
            / CORE_BENCHMARK
            / model_run
            / artifact_label
            / "vllm_next_encounter_lane"
        ),
        "future_workspace": (
            project_root
            / "reports/evaluation"
            / FUTURE_BENCHMARK
            / model_run
            / artifact_label
            / "vllm_shared_panel_lane"
        ),
    }


def build_job_context(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
    artifact: str,
    core_spec: Path = DEFAULT_CORE_SPEC,
    future_cohort_root: Path = DEFAULT_FUTURE_COHORT_ROOT,
    state_root: Path | None = None,
    verify_hashes: bool = True,
    evaluation_tier: str = "full",
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    model_root = _resolve(project_root, model_root)
    core_spec = _resolve(project_root, core_spec)
    future_cohort_root = _resolve(project_root, future_cohort_root)
    evaluation_tier = str(evaluation_tier).lower()
    if evaluation_tier not in EVALUATION_TIERS:
        raise ValueError(f"Unknown evaluation tier {evaluation_tier!r}")

    run_root = resolve_run_root(model_root, model_run)
    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
    reference = resolve_artifact(run_root, artifact)
    validate_artifact_identity(reference, metadata)
    if reference.step is None:
        raise ValueError(
            f"Scaling evaluation requires a step-addressed artifact, found {reference.name!r}"
        )
    metadata_name, metadata_sha = _artifact_metadata_hash(reference.path)
    label = _artifact_label(reference.step, reference.name)
    paths = checkpoint_paths(
        project_root=project_root,
        model_run=metadata.run_name,
        artifact_label=label,
        state_root=state_root,
    )

    cohort_lock = future_cohort_root / "cohort_set_manifest.json"
    if evaluation_tier == "full" and not cohort_lock.exists():
        raise FileNotFoundError(f"Missing frozen v1.1 cohort lock: {cohort_lock}")

    vllm_python = resolve_vllm_python(project_root=project_root)
    vllm_versions = _interpreter_versions(vllm_python)
    env_commit_path = Path.home() / ".ai-research-env/vllm-repo-commit"
    ai_env_commit = (
        env_commit_path.read_text(encoding="utf-8").strip()
        if env_commit_path.exists()
        else None
    )

    identity = {
        "experiment": "seek-scaling",
        "evaluation_tier": evaluation_tier,
        "model_run": metadata.run_name,
        "run_identity": metadata.run_identity,
        "artifact_name": reference.name,
        "artifact_step": reference.step,
        "artifact_path": str(reference.path),
        "artifact_metadata_file": metadata_name,
        "artifact_metadata_sha256": metadata_sha,
        "vocabulary_sha256": metadata.run_manifest.get("vocabulary_sha256"),
        "tokenizer_manifest_sha256": metadata.run_manifest.get("tokenizer_manifest_sha256"),
        "core_benchmark": CORE_BENCHMARK,
        "core_protocol_sha256": benchmark_protocol_sha256(core_spec),
        "future_benchmark": FUTURE_BENCHMARK if evaluation_tier == "full" else None,
        "future_cohort_set_sha256": (
            sha256_file(cohort_lock) if evaluation_tier == "full" else None
        ),
        "core_python_version": sys.version.split()[0],
        "core_torch_version": _package_version("torch"),
        "vllm_python": str(vllm_python),
        "vllm_python_version": vllm_versions.get("python"),
        "vllm_version": vllm_versions.get("vllm"),
        "vllm_torch_version": vllm_versions.get("torch"),
        "ai_research_env_vllm_commit": ai_env_commit,
    }
    return {
        "project_root": project_root,
        "model_root": model_root,
        "model_run": metadata.run_name,
        "artifact": reference,
        "artifact_label": label,
        "core_spec": core_spec,
        "future_cohort_root": future_cohort_root,
        "vllm_python": vllm_python,
        "evaluation_tier": evaluation_tier,
        "identity": identity,
        "paths": paths,
        "verify_hashes": bool(verify_hashes),
    }


def core_scoring_commands(context: Mapping[str, Any]) -> list[list[str]]:
    rows = persistent_gpu_suite_commands(
        spec_path=Path(context["core_spec"]),
        project_root=Path(context["project_root"]),
        model_run=str(context["model_run"]),
        artifact=str(context["artifact"].name),
    )
    by_stage = {str(row["stage"]): str(row["command"]) for row in rows}
    missing = [stage for stage in CORE_SCORING_STAGES if stage not in by_stage]
    if missing:
        raise ValueError("Missing inherited core scoring stage(s): " + ", ".join(missing))
    return [shlex.split(by_stage[stage]) for stage in CORE_SCORING_STAGES]


def stage_commands(context: Mapping[str, Any], stage: str) -> list[list[str]]:
    project_root = Path(context["project_root"])
    artifact = context["artifact"]
    common = ["--model-run", str(context["model_run"]), "--artifact", str(artifact.name)]
    if stage == "TRAINED" or stage == "COMPLETE":
        return []
    if stage == "CORE_HF_COMPLETE":
        return [[
            sys.executable,
            str(project_root / "scripts/run_persistent_hf_core_lane.py"),
            "--project-root", str(project_root),
            "--spec", str(context["core_spec"]),
            "--model-root", str(context["model_root"]),
            *common,
        ]]
    if stage == "CORE_NEXT_GENERATION_COMPLETE":
        return [[
            sys.executable,
            str(project_root / "scripts/run_vllm_next_encounter_suite.py"),
            "--project-root", str(project_root),
            "--spec", str(context["core_spec"]),
            "--model-root", str(context["model_root"]),
            *common,
        ]]
    if stage == "CORE_SCORING_COMPLETE":
        return core_scoring_commands(context)
    workspace = Path(context["paths"]["future_workspace"])
    if stage == "FUTURE_GENERATION_COMPLETE":
        return [[
            sys.executable,
            str(project_root / "scripts/run_vllm_shared_panel_suite.py"),
            "--project-root", str(project_root),
            "--model-root", str(context["model_root"]),
            *common,
            "--cohort-root", str(context["future_cohort_root"]),
            "--workspace-root", str(workspace),
        ]]
    if stage == "SCORING_COMPLETE":
        return [[
            sys.executable,
            str(project_root / "scripts/score_vllm_shared_panel_suite.py"),
            "--project-root", str(project_root),
            "--workspace-root", str(workspace),
        ]]
    if stage == "AUDIT_PASS":
        return [[
            sys.executable,
            str(project_root / "scripts/audit_vllm_shared_panel_qualification.py"),
            "--workspace-root", str(workspace),
        ]]
    if stage == "FINALIZED":
        return [[
            sys.executable,
            str(project_root / "scripts/finalize_vllm_shared_panel_results.py"),
            "--workspace-root", str(workspace),
        ]]
    if stage == "PRUNED":
        return [[
            sys.executable,
            str(project_root / "scripts/finalize_vllm_shared_panel_results.py"),
            "--workspace-root", str(workspace),
            "--prune-raw",
        ]]
    raise ValueError(f"Unsupported checkpoint evaluation stage: {stage}")


def _require(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} missing after successful stage command: {path}")


def stage_outputs(context: Mapping[str, Any], stage: str) -> dict[str, Any]:
    paths = context["paths"]
    workspace = Path(paths["future_workspace"])
    if stage == "TRAINED":
        _require(Path(context["artifact"].path), "checkpoint")
        return {"checkpoint": str(context["artifact"].path)}
    if stage == "CORE_HF_COMPLETE":
        marker = Path(paths["hf_state"])
        _require(marker, "HF core state")
        return {"state": str(marker)}
    if stage == "CORE_NEXT_GENERATION_COMPLETE":
        marker = Path(paths["next_workspace"]) / "vllm_next_encounter_suite_complete.json"
        _require(marker, "next-encounter suite marker")
        return {"marker": str(marker)}
    if stage == "CORE_SCORING_COMPLETE":
        return {"stages": list(CORE_SCORING_STAGES)}
    if stage == "FUTURE_GENERATION_COMPLETE":
        marker = workspace / "lane_result.json"
        _require(marker, "v1.1 lane result")
        return {"lane_result": str(marker)}
    if stage == "SCORING_COMPLETE":
        marker = workspace / "scoring/summary.json"
        _require(marker, "v1.1 scoring summary")
        return {"summary": str(marker)}
    if stage == "AUDIT_PASS":
        return {"workspace": str(workspace)}
    if stage in {"FINALIZED", "PRUNED"}:
        marker = workspace / "finalized/retention_manifest.json"
        _require(marker, "v1.1 retention manifest")
        manifest = _read_json(marker)
        if stage == "PRUNED" and not bool(manifest.get("raw_pruned")):
            raise ValueError(
                "PRUNED stage completed but retention manifest does not mark raw_pruned"
            )
        return {
            "retention_manifest": str(marker),
            "raw_pruned": bool(manifest.get("raw_pruned")),
        }
    if stage == "COMPLETE":
        return {"state": str(paths["state"])}
    return {}


def _matching_finalized_manifest(context: Mapping[str, Any]) -> dict[str, Any] | None:
    marker = (
        Path(context["paths"]["future_workspace"])
        / "finalized/retention_manifest.json"
    )
    if not marker.exists():
        return None
    manifest = _read_json(marker)
    model = manifest.get("model") or {}
    expected = context["identity"]
    try:
        observed_step = int(model.get("artifact_step"))
        expected_step = int(expected["artifact_step"])
    except (TypeError, ValueError):
        return None
    checks = {
        "benchmark": manifest.get("benchmark") == FUTURE_BENCHMARK,
        "run_name": str(model.get("run_name")) == str(expected["model_run"]),
        "artifact": str(model.get("artifact")) == str(expected["artifact_name"]),
        "artifact_step": observed_step == expected_step,
        "run_identity": str(model.get("run_identity")) == str(expected["run_identity"]),
    }
    if not all(checks.values()):
        return None
    return manifest


def recover_completed_v1_1_stages(
    *,
    state_path: Path,
    state: dict[str, Any],
    context: Mapping[str, Any],
) -> list[str]:
    manifest = _matching_finalized_manifest(context)
    if manifest is None:
        return []
    recovered: list[str] = []
    target = [
        "FUTURE_GENERATION_COMPLETE",
        "SCORING_COMPLETE",
        "AUDIT_PASS",
        "FINALIZED",
    ]
    if bool(manifest.get("raw_pruned")) and "PRUNED" in state["stage_plan"]:
        target.append("PRUNED")
    marker = (
        Path(context["paths"]["future_workspace"])
        / "finalized/retention_manifest.json"
    )
    while next_stage(state) in target:
        stage = str(next_stage(state))
        complete_stage(
            state_path,
            state,
            stage=stage,
            outputs={
                "recovered_from": str(marker),
                "raw_pruned": bool(manifest.get("raw_pruned")),
            },
        )
        recovered.append(stage)
    return recovered


def _run_commands(commands: Sequence[Sequence[str]], *, cwd: Path) -> None:
    for command in commands:
        rendered = shlex.join([str(part) for part in command])
        print(f"\n$ {rendered}", flush=True)
        subprocess.run([str(part) for part in command], cwd=str(cwd), check=True)


def run_evaluation_job(
    *,
    context: Mapping[str, Any],
    retain_raw: bool = False,
    stop_after_stage: str | None = None,
    dry_run: bool = False,
    evaluation_tier: str | None = None,
) -> dict[str, Any]:
    tier = str(evaluation_tier or context.get("evaluation_tier") or "full").lower()
    state_path = Path(context["paths"]["state"])
    stages = evaluation_stage_plan(evaluation_tier=tier, retain_raw=retain_raw)
    if stop_after_stage is not None and stop_after_stage not in stages:
        raise ValueError(
            f"stop_after_stage={stop_after_stage!r} is not part of the {tier} stage plan"
        )
    project_root = Path(context["project_root"])
    if dry_run:
        for stage in stages:
            commands = stage_commands(context, stage)
            print(f"\n=== {stage} ===")
            if not commands:
                print("(validation/state transition only)")
            for command in commands:
                print(f"$ {shlex.join([str(part) for part in command])}")
            if stop_after_stage == stage:
                break
        return {
            "status": "DRY_RUN",
            "evaluation_tier": tier,
            "stage_plan": list(stages),
            "completed_stages": [],
        }

    state = load_or_create_checkpoint_state(
        state_path,
        identity=context["identity"],
        stages=stages,
    )
    process_start = time.perf_counter()

    while (stage := next_stage(state)) is not None:
        if tier == "full":
            recovered = recover_completed_v1_1_stages(
                state_path=state_path,
                state=state,
                context=context,
            )
            if recovered:
                print(
                    "Recovered existing v1.1 stages: " + ", ".join(recovered),
                    flush=True,
                )
                if stop_after_stage in recovered:
                    break
                stage = next_stage(state)
                if stage is None:
                    break

        stage = str(stage)
        commands = stage_commands(context, stage)
        command_record = [
            shlex.join([str(part) for part in command]) for command in commands
        ]
        begin_stage(
            state_path,
            state,
            stage=stage,
            command=command_record,
        )
        measurement = PhaseMeasurement(
            name=f"scaling_checkpoint_{stage.lower()}",
            scope="job_stage",
            category="evaluation_orchestration",
            backend="subprocess" if commands else "validation",
        )
        try:
            with measure_phase(measurement):
                _run_commands(commands, cwd=project_root)
                outputs = stage_outputs(context, stage)
                measurement.work = {"commands": len(commands)}
        except BaseException as exc:
            fail_stage(state_path, state, stage=stage, error=exc)
            raise
        complete_stage(
            state_path,
            state,
            stage=stage,
            outputs=outputs,
            telemetry=measurement.record,
        )
        if stop_after_stage == stage:
            break

    state["job_wall_seconds"] = time.perf_counter() - process_start
    return state
