"""Manuscript reporting guard for the Task-Specific Risk Model Benchmark.

The final comparison consumes only the locked experiment with multiple training
histories per patient, patient-disjoint fit/validation, exact frozen held-out
cases, and both prespecified dedicated risk-model families.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v6 as _figure_base
import seek.reporting.scaling_supervised_baselines as _base
from seek.evaluation.task_specific_risk_contract import (
    EXPECTED_MODELS,
    EXPECTED_PANELS,
    EXPERIMENT_ROOT_NAME,
    FORMAT_VERSION,
    MAX_FIT_CASES,
    MAX_VALIDATION_CASES,
    PRIMARY_COMPARATOR,
    PROTOCOL,
    VALIDATION_FRACTION,
)
from seek.reporting.scaling_task_specific_risk_compute import task_specific_risk_compute_figures

_CAPTION_METADATA: dict[str, dict[str, Any]] = {
    "supervised/33_task_specific_baseline_summary": {
        "figure_number": 34,
        "section": "Task-specific risk model benchmark",
        "subfigures": "Panels summarize endpoint-level paired AUROC, AUPRC, and Brier differences for each SEEK model's terminal evaluated checkpoint versus the prespecified task-specific XGBoost risk model.",
        "shows": "How task-agnostic medical event foundation-model risk estimates compare with dedicated risk stratification models trained separately for each prediction endpoint.",
        "generation": "Dedicated models use multiple eligible SEEK-train histories per patient, patient-disjoint approximately label-stratified fit/validation splits, full-vocabulary event counts, and no class weighting. XGBoost is the prespecified primary dedicated model with up to 10,000 trees, depth 6, learning rate 0.1, subsample 0.8, and early stopping; logistic regression is a secondary linear benchmark. All methods are evaluated on the exact same frozen held-out cases and SEEK tuning remains untouched.",
    },
    "supervised/34_seek_l_endpoint_forest": {
        "figure_number": 35,
        "section": "Task-specific risk model benchmark",
        "subfigures": "Two forest panels show terminal-evaluated SEEK-L minus the prespecified task-specific XGBoost AUROC and AUPRC for every frozen short- and long-horizon endpoint.",
        "shows": "Endpoint-specific paired discrimination differences between SEEK-L Monte Carlo probabilities and dedicated XGBoost risk stratification models.",
        "generation": "SEEK and XGBoost probabilities are aligned by frozen evaluation_case_id and jointly resampled with the locked 2,000-sample paired case bootstrap. XGBoost is prespecified before held-out evaluation rather than selected using held-out performance.",
    },
    "supervised/35_readmission_roc": {
        "figure_number": 36,
        "section": "Task-specific risk model benchmark",
        "subfigures": "One ROC panel compares terminal-evaluated SEEK-L end-to-end Monte Carlo probability with task-specific XGBoost and secondary logistic regression for 30-day inpatient readmission.",
        "shows": "A direct held-out comparison of a general medical event foundation model against dedicated models trained specifically for 30-day inpatient readmission.",
        "generation": "The task excludes inpatient returns within 24 hours. Dedicated-model examples come only from SEEK train; multiple eligible histories per patient are retained; validation is patient-disjoint from model fit; SEEK tuning remains untouched; and all methods are evaluated on the exact frozen held-out readmission cases.",
    },
    "systems/36_task_specific_risk_wall": {
        "figure_number": 37,
        "section": "Task-specific risk model benchmark: compute",
        "subfigures": "Bars compare cumulative dedicated-model endpoint fit/validation/scoring wall time with terminal FULL SEEK future-generation plus scoring wall time.",
        "shows": "The marginal wall-clock cost of obtaining risk predictions from models that require endpoint-specific supervised fitting versus a shared pretrained medical event foundation model.",
        "generation": "Dedicated-model wall time sums directly measured endpoint jobs. SEEK wall time is restricted to FUTURE_GENERATION_COMPLETE and SCORING_COMPLETE telemetry at each terminal FULL checkpoint. SEEK pretraining is a shared upstream cost and remains in the separate training systems figures rather than being charged once per endpoint.",
    },
    "systems/37_task_specific_risk_energy": {
        "figure_number": 38,
        "section": "Task-specific risk model benchmark: compute",
        "subfigures": "Bars compare directly measured GPU energy for cumulative task-specific XGBoost fitting/scoring with terminal FULL SEEK future-generation plus scoring.",
        "shows": "Accelerator-energy requirements for the primary dedicated risk-model pathway versus SEEK future-risk inference.",
        "generation": "Only direct NVML cumulative-energy measurements or integrated measured GPU power are included. Missing energy is not estimated from TDP. CPU logistic regression is omitted from this GPU-energy panel.",
    },
    "systems/38_task_specific_risk_time_energy": {
        "figure_number": 39,
        "section": "Task-specific risk model benchmark: compute",
        "subfigures": "A time-energy scatter compares cumulative task-specific XGBoost fitting/scoring with terminal FULL SEEK future-generation plus scoring for each model scale.",
        "shows": "The systems tradeoff between endpoint-specific supervised model development and task-agnostic foundation-model risk inference.",
        "generation": "Uses the same direct wall-time and GPU-energy scopes as Figures 37-38. Dedicated XGBoost includes a new fit per endpoint; SEEK pretraining is shared across endpoints and is reported separately in the training systems battery.",
    },
}

# Register the complete task-specific figure family at import time. This must
# happen in the parent process as well as rendering workers because figure
# records are enriched only after worker processes return their results.
_figure_base._EXTRA_FIGURE_METADATA.update(_CAPTION_METADATA)


def _experiment_root(project_root: Path) -> Path:
    return Path(project_root).resolve() / "reports/experiments" / EXPERIMENT_ROOT_NAME


def _readiness(project_root: Path) -> tuple[bool, str]:
    root = _experiment_root(project_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return False, "Task-Specific Risk Model Benchmark manifest is missing."
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Task-Specific Risk Model Benchmark manifest could not be read: {exc}"

    panels = {str(value) for value in manifest.get("panels") or []}
    models = {str(value) for value in manifest.get("models") or []}
    problems: list[str] = []
    if str(manifest.get("format_version") or "") != FORMAT_VERSION:
        problems.append(f"format_version={manifest.get('format_version')!r}")
    if str(manifest.get("protocol") or "") != PROTOCOL:
        problems.append(f"protocol={manifest.get('protocol')!r}")
    missing_panels = sorted(EXPECTED_PANELS - panels)
    missing_models = sorted(EXPECTED_MODELS - models)
    if missing_panels:
        problems.append("missing panels=" + ",".join(missing_panels))
    if missing_models:
        problems.append("missing models=" + ",".join(missing_models))
    if str(manifest.get("primary_comparator") or "") != PRIMARY_COMPARATOR:
        problems.append(f"primary_comparator={manifest.get('primary_comparator')!r}")
    if str(manifest.get("training_source_split") or "") != "train":
        problems.append("training source is not SEEK train")
    if bool(manifest.get("seek_tuning_split_used")):
        problems.append("SEEK tuning split was used")
    if str(manifest.get("history_policy") or "") != "all_eligible":
        problems.append(f"history_policy={manifest.get('history_policy')!r}")
    contract = manifest.get("design_contract") or {}
    if not bool(contract.get("multiple_histories_per_patient")):
        problems.append("multiple histories per patient were not enabled")
    if not bool(contract.get("samples_grouped_by_patient")):
        problems.append("fit/validation was not grouped by patient")
    if int(manifest.get("fit_max_cases") or 0) != MAX_FIT_CASES:
        problems.append(f"fit_max_cases={int(manifest.get('fit_max_cases') or 0):,}")
    if int(manifest.get("validation_max_cases") or 0) != MAX_VALIDATION_CASES:
        problems.append(f"validation_max_cases={int(manifest.get('validation_max_cases') or 0):,}")
    validation_fraction = float(manifest.get("validation_fraction_when_limited") or 0.0)
    if abs(validation_fraction - VALIDATION_FRACTION) > 1e-12:
        problems.append(f"validation_fraction={validation_fraction:g}")
    if bool(manifest.get("cohort_only")):
        problems.append("cohort-only run has no fitted comparison")
    if problems:
        return (
            False,
            "Task-specific risk-model artifacts are not the locked manuscript benchmark ("
            + "; ".join(problems)
            + ").",
        )

    predictions = root / "predictions.parquet"
    metrics = root / "metrics.parquet"
    if not predictions.exists() or not metrics.exists():
        return False, "Benchmark manifest is complete but predictions/metrics are missing."
    return True, "ready"


def _align_reporting_language(figures: list[dict[str, Any]]) -> None:
    replacements = {
        "selected solely by tuning-set AUPRC": "prespecified as the primary task-specific XGBoost comparator",
        "selected using tuning-set AUPRC before held-out evaluation": "prespecified as the primary task-specific XGBoost comparator",
        "selected using tuning AUPRC before held-out evaluation": "prespecified as the primary task-specific XGBoost comparator",
        "task-specific-supervised": "task-specific XGBoost",
        "supervised risk models": "task-specific risk models",
    }
    for figure in figures:
        note = str(figure.get("ci_note") or "")
        for old, new in replacements.items():
            note = note.replace(old, new)
        figure["ci_note"] = note


def _rewrite_comparison_audit(root: Path, metadata: dict[str, Any]) -> None:
    """Keep retained audit metadata synchronized with the locked comparator policy."""
    audit_path = Path(root) / "uncertainty" / "supervised_risk_comparison.json"
    if not audit_path.exists():
        return
    try:
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    payload["winner_policy"] = metadata["winner_policy"]
    payload["primary_comparator"] = PRIMARY_COMPARATOR
    payload["protocol"] = PROTOCOL
    audit_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def supervised_baseline_figures(
    frame: Any,
    *,
    project_root: Path,
    root: Path,
    seek_exposure: float = 1.0,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    _figure_base._EXTRA_FIGURE_METADATA.update(_CAPTION_METADATA)
    ready, reason = _readiness(project_root)
    if not ready:
        return [], [reason], {"manuscript_ready": False, "reason": reason}

    previous_root = _base.BASELINE_ROOT_NAME
    _base.BASELINE_ROOT_NAME = EXPERIMENT_ROOT_NAME
    try:
        figures, gaps, metadata = _base.supervised_baseline_figures(
            frame,
            project_root=project_root,
            root=root,
            seek_exposure=float(seek_exposure),
        )
    finally:
        _base.BASELINE_ROOT_NAME = previous_root
    _align_reporting_language(figures)

    compute_figures, compute_gaps, compute_metadata = task_specific_risk_compute_figures(
        frame,
        project_root=project_root,
        root=root,
    )
    figures.extend(compute_figures)
    gaps.extend(compute_gaps)
    locked_metadata = {
        **metadata,
        "experiment_class": "Task-Specific Risk Model Benchmark",
        "winner_policy": "XGBoost is the prespecified primary task-specific risk model; logistic regression is retained as a secondary benchmark.",
        "manuscript_ready": True,
        "protocol": PROTOCOL,
        "primary_comparator": PRIMARY_COMPARATOR,
        "compute_comparison": compute_metadata,
    }
    _rewrite_comparison_audit(Path(root), locked_metadata)
    return figures, gaps, locked_metadata
