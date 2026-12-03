"""Active v9 SEEK manuscript reporting entrypoint.

Builds on the v8 artifact/statistics orchestration, installs the next reviewed
presentation contract, and conditionally adds Curiosity-style supervised-risk
comparison figures when their persisted CPU experiment artifacts are present.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v6 as _base
import seek.reporting.scaling_figures_v8_entry as _v8_entry
import seek.reporting.scaling_plots_revision as _revision
from seek.reporting.scaling_overview_v9 import overview_figure
from seek.reporting.scaling_plots_v9 import (
    encounter_learning,
    evaluation_systems,
    history_figures,
    performance_vs_training_loss,
    token_decomposition,
    token_families,
    training_loss_figure,
)
from seek.reporting.scaling_supervised_baselines import supervised_baseline_figures


_V9_CAPTION_OVERRIDES: dict[str, dict[str, Any]] = {
    "overview/00_seek_overview": {
        "figure_number": 1,
        "section": "Overview",
        "subfigures": "A vertical five-stage flow shows (1) a long pre-index clinical timeline plus demographics, (2) exact frozen SEEK prompt tokens with explicit multi-token ICD/ATC factor groups, (3) a code-drawn neural-network glyph for the autoregressive model, (4) full-width retained simulated trajectories 1-4 and 32 when raw token IDs remain available, and (5) multiple clinical questions answered from the same retained Monte Carlo probability table.",
        "shows": "How one longitudinal synthetic patient history becomes a serialized medical-event prompt, conditions SEEK, produces multiple possible futures, and supports several probability questions without task-specific prompting.",
        "generation": "The example is selected deterministically from frozen v1.1 cases, prioritizing a long-history inpatient-discharge case with retained probabilities. Demographics come from frozen header tokens, timeline events are sampled across the complete pre-index MEDS record, hierarchical medical codes are shown as their actual adjacent SEEK factor tokens, and all displayed answers are read from one retained case_probabilities.parquet artifact for the same evaluation_case_id. The sibling HTML uses the identical payload.",
    },
    "core/02_current_encounter_learning": {
        "figure_number": 4,
        "section": "Current encounter",
        "subfigures": "Panels show (A) usable rollout fraction on 0.75-0.90, (B) macro task score on 0.25-0.60, (C) end-to-end macro case F1 on 0.30-0.65, and (D) conditional-usable macro case F1 on 0.30-0.65.",
        "shows": "Structural completion/coverage and clinical-content accuracy of current-encounter generation across training exposure.",
        "generation": "The frozen current-encounter cohort requests 32 continuations per case. The reviewed panel limits are display-only; the underlying estimates and prespecified case-clustered bootstrap intervals are unchanged. Multi-model exposure series retain the shared display-only x offsets and capless CI convention.",
    },
    "core/02b_downstream_vs_training_loss": {
        "figure_number": 5,
        "section": "Core sequence modeling",
        "subfigures": "Top-row panels show short- and long-horizon mean AUROC on a shared 0.60-0.90 axis; bottom-row panels show current-encounter F1 and next-encounter Brier skill on one shared data-driven axis. Model is color and nearest evaluation checkpoint is marker shape.",
        "shows": "Whether downstream frozen-evaluation performance tracks the optimization loss reached by the same model run.",
        "generation": "Each evaluation checkpoint is paired to the nearest persisted trainer-loss log. Training NLL decreases to the right. Short/long AUROCs are descriptive means over frozen endpoints; checkpoint-marker identity is shared and appears in black in the legend.",
    },
    "token/03_decomposition_by_model": {
        "figure_number": 6,
        "section": "Token decomposition",
        "subfigures": "SEEK-T/S/M/L use a common 2x2 frame, identical model-label inset, shared axes, completed top/right outer border, and within-model line/marker encodings for overall, clinical, structural, and encounter-context NLL.",
        "shows": "How held-out sequence-modeling loss differs across clinically meaningful and structural target-token roles.",
        "generation": "Conditional subgroup NLLs and overall NLL use the same frozen packed-window evaluation. Native paired packed-window bootstrap 95% intervals are capless; subgroup means are not additive components of overall NLL.",
    },
    "token/04_family_nll_by_model": {
        "figure_number": 7,
        "section": "Token decomposition",
        "subfigures": "SEEK-T/S/M/L use the exact same 2x2 outer-frame/model-label convention as Figure 6; clinical token family is encoded by line style and marker shape within each model.",
        "shows": "Held-out NLL for diagnosis, medication, procedure, numeric-lab, and quantile token families as training exposure increases.",
        "generation": "Family-specific conditional mean NLLs and native packed-window bootstrap intervals come from the frozen token-loss artifact. All model panels share axes.",
    },
    "history/05_history_effects": {
        "figure_number": 8,
        "section": "Longitudinal history",
        "subfigures": "The reviewed primary ordering and original-order alternate are both retained, but panel titles use the original semantic effect names. The primary C panel displays the requested reversed no-history versus wrong-history contrast while keeping the title Wrong-history interference.",
        "shows": "Paired clinical-token NLL effects of removing, truncating, or replacing a patient's prior longitudinal history.",
        "generation": "The controlled ablation holds the patient header, temporal bridge, and target encounter fixed while changing prior history. Exact equations are printed in every panel; native paired-case 95% bootstrap intervals are shown and y=0 is the visible null-reference axis.",
    },
    "supervised/33_task_specific_baseline_summary": {
        "figure_number": 34,
        "section": "Task-specific supervised comparison",
        "subfigures": "Panels summarize endpoint-level paired differences in AUROC, AUPRC, and Brier score for SEEK-T/S/M/L versus a task-specific supervised risk model; faint points are individual frozen endpoints and colored segments are medians across endpoints.",
        "shows": "Whether zero-shot Monte Carlo probabilities from each full-exposure SEEK model match or exceed task-specific supervised risk stratification models trained explicitly for each endpoint.",
        "generation": "Supervised models use sparse full-vocabulary bag-of-token counts at the same prediction boundary and are trained independently per endpoint on train/tuning splits. The primary supervised comparator is selected using tuning AUPRC only, then evaluated on the exact frozen held-out evaluation_case_ids used by SEEK. Median endpoint summaries are descriptive rather than inferential.",
    },
    "supervised/34_seek_l_endpoint_forest": {
        "figure_number": 35,
        "section": "Task-specific supervised comparison",
        "subfigures": "Two forest panels show SEEK-L minus supervised AUROC and AUPRC for every frozen short- and long-horizon endpoint.",
        "shows": "Task-level discrimination and ranking differences between full-exposure SEEK-L Monte Carlo probabilities and task-specific supervised risk models.",
        "generation": "Probabilities are aligned by evaluation_case_id and resampled jointly with the locked 2,000-sample paired case bootstrap. The supervised model is chosen on tuning AUPRC before held-out evaluation; positive differences favor SEEK-L.",
    },
    "supervised/35_readmission_roc": {
        "figure_number": 36,
        "section": "Task-specific supervised comparison",
        "subfigures": "One ROC panel compares full-exposure SEEK-L end-to-end Monte Carlo probability with task-specific logistic regression and XGBoost for 30-day inpatient readmission.",
        "shows": "A direct analogue of Curiosity's readmission-risk comparison using the frozen SEEK inpatient-discharge cohort.",
        "generation": "Logistic regression and XGBoost are trained on train-split analogues of the frozen task, tuned without held-out data, and evaluated on the same 30-day readmission evaluation_case_ids as SEEK-L.",
    },
}


def _project_root_from_figure_root(root: Path) -> Path:
    root = Path(root).resolve()
    for parent in (root, *root.parents):
        if (parent / "config/training/seek.yaml").exists():
            return parent
    return root.parents[4]


def _install_v9_components() -> None:
    _v8_entry._install_v8_components()

    _base.overview_figure = overview_figure
    _base.training_loss_figure = training_loss_figure
    _base.performance_vs_training_loss = performance_vs_training_loss
    _base.token_decomposition = token_decomposition
    _base.token_families = token_families
    _base.history_figures = history_figures
    _base.evaluation_systems = evaluation_systems
    _revision.encounter_learning = encounter_learning

    # The v6 orchestrator already has one list-valued diagnostics hook. Extend it
    # rather than duplicating the entire report builder: v1.1 ROC/calibration
    # curves remain first, and supervised comparison figures are appended only
    # when the separately generated CPU experiment artifacts exist.
    existing_task_curves = _base.task_curve_figures

    def task_curves_plus_supervised(frame: Any, root: Path, matched_exposure: float) -> list[dict[str, Any]]:
        records = list(existing_task_curves(frame, root, matched_exposure))
        project_root = _project_root_from_figure_root(root)
        supervised, gaps, _metadata = supervised_baseline_figures(
            frame,
            project_root=project_root,
            root=root,
            seek_exposure=1.0,
        )
        if supervised:
            print(f"[scaling-figures] added {len(supervised)} task-specific supervised-comparison figures", flush=True)
            records.extend(supervised)
        elif gaps:
            print(f"[scaling-figures] supervised comparison not rendered: {gaps[0]}", flush=True)
        return records

    _base.task_curve_figures = task_curves_plus_supervised
    _base._EXTRA_FIGURE_METADATA.update(_V9_CAPTION_OVERRIDES)


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 0.25,
    build_review_packet: bool = True,
) -> dict[str, Any]:
    _install_v9_components()
    return _base.build_scaling_figure_battery(
        results_path=results_path,
        output_root=output_root,
        version=version,
        matched_exposure=matched_exposure,
        build_review_packet=build_review_packet,
    )
