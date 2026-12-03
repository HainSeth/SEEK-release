"""Active v10 SEEK manuscript reporting entrypoint.

Preserves the v9 artifact/statistics machinery while installing the reviewed
v10 visual layer, using 100% matched exposure by default for cross-model matched
analyses, and preventing partial supervised-baseline qualification artifacts from
entering manuscript figures.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v6 as _base
import seek.reporting.scaling_figures_v9_entry as _v9
import seek.reporting.scaling_figures_v9_review_entry as _v9_review
import seek.reporting.scaling_plots_revision as _revision
import seek.reporting.scaling_supervised_baselines as _supervised_base
from seek.reporting.scaling_future_v10 import future_matrix, rollout_convergence_figure
from seek.reporting.scaling_overview_v10 import overview_figure
from seek.reporting.scaling_plots_v10 import (
    encounter_learning,
    evaluation_systems,
    history_figures,
    performance_vs_training_loss,
    token_decomposition,
    token_families,
    training_loss_figure,
)
from seek.reporting.scaling_review_packet_v10 import build_review_packets
from seek.reporting.scaling_supervised_baselines_v10 import supervised_baseline_figures


_V10_CAPTION_OVERRIDES: dict[str, dict[str, Any]] = {
    "overview/00_seek_overview": {
        "figure_number": 1,
        "section": "Overview",
        "subfigures": "A vertical five-stage flow shows (1) demographics and actual upstream MEDS history plus the corresponding serialized prompt ribbon, (2) the complete prompt as one colored stripe per separate token with enlarged exact-text regions and hierarchical-code factors, (3) the shared decoder-only Transformer prediction mechanism, (4) retained generated trajectories as full token ribbons with enlarged endpoint neighborhoods, and (5) an aligned grid of clinical questions answered from the same Monte Carlo futures.",
        "shows": "How one longitudinal synthetic patient record becomes a dense SEEK token sequence, conditions a decoder-only medical-event foundation model, produces possible future trajectories, and supports multiple clinical probability questions.",
        "generation": "The example is selected deterministically from frozen v1.1 cases, prioritizing a long-history inpatient-discharge case with retained probabilities. History is read from canonical MEDS; every ribbon stripe represents one actual serialized/generated token; enlarged callouts print complete token strings without abbreviation; generated endpoint matches are outlined and zoomed only when retained raw token IDs exist. All displayed answers are read from one retained case_probabilities.parquet artifact for the same evaluation_case_id. The sibling HTML uses the identical payload.",
    },
    "core/01b_training_nll_learning": {
        "figure_number": 3,
        "section": "Core sequence modeling",
        "subfigures": "Single panel; faint traces are persisted trainer-loss logs and emphasized traces are five-log moving averages. The model legend is inside the upper-right plot area. A SEEK-S/M/L-only alternate remains separately lettered.",
        "shows": "Optimization negative log-likelihood as a function of training-token exposure.",
        "generation": "Loss values are read from persisted trainer metrics and shown on the reviewed 0.5-1.5 NLL range. No evaluation forwards or pseudo-confidence intervals are generated for stochastic minibatch logs.",
    },
    "core/02_current_encounter_learning": {
        "figure_number": 4,
        "section": "Current encounter",
        "subfigures": "Panels show (A) usable rollout fraction on 0.75-1.00, (B) macro task score on 0.25-0.60, (C) end-to-end macro case F1 on 0.30-0.65, and (D) conditional-usable macro case F1 on 0.30-0.65.",
        "shows": "Structural completion/coverage and clinical-content accuracy of current-encounter generation across training exposure.",
        "generation": "The frozen cohort requests 32 continuations per case. Reviewed panel limits are display-only; estimates and prespecified case-clustered bootstrap intervals are unchanged.",
    },
    "token/03_decomposition_by_model": {
        "figure_number": 6,
        "section": "Token decomposition",
        "subfigures": "SEEK-T/S/M/L use a common zero-gutter 2x2 frame with shared axes, no redundant right-column y tick labels, equal model-label inset, and completed top/right outer borders.",
        "shows": "Held-out sequence-modeling loss across overall, clinical-content, structural-scaffolding, and encounter-context token roles.",
        "generation": "Role-specific conditional NLLs use the same frozen packed-window evaluation; native paired packed-window bootstrap 95% intervals are shown with shared within-model line/marker encodings.",
    },
    "token/04_family_nll_by_model": {
        "figure_number": 7,
        "section": "Token decomposition",
        "subfigures": "SEEK-T/S/M/L use the identical zero-gutter outer-frame convention as Figure 6, including suppressed right-column y labels and completed top/right borders; token family is line style plus marker within a model.",
        "shows": "Held-out NLL for diagnosis, medication, procedure, numeric-lab, and quantile token families.",
        "generation": "Family-specific conditional NLLs and native packed-window bootstrap intervals come from the frozen token-loss artifact and all model panels share axes.",
    },
    "history/05_history_effects": {
        "figure_number": 8,
        "section": "Longitudinal history",
        "subfigures": "The reviewed primary ordering and original-order/sign alternate are both retained. Panel effect names and exact NLL equations are restored to standard titles/subtitles above each graph rather than being printed inside the plotting field.",
        "shows": "Paired clinical-token NLL effects of removing, truncating, or replacing prior longitudinal history.",
        "generation": "The controlled ablation holds patient header, temporal bridge, and target encounter fixed while changing prior history. Native paired-case 95% bootstrap intervals are shown and y=0 is the visible null reference.",
    },
    "history/06_history_depth_response": {
        "figure_number": 9,
        "section": "Longitudinal history",
        "subfigures": "Single panel shows 0, 1, 3, 5, and 10 retained prior encounters using each model's checkpoint nearest matched 100% training exposure.",
        "shows": "Clinical-token NLL penalty relative to full longitudinal history as progressively more prior encounters are retained near completion of the matched-token training run.",
        "generation": "Values and native paired-case 95% bootstrap intervals come from the persisted history-depth response artifact. A model is omitted if no evaluation lies within three percentage points of 100%; the actual used exposure and measured mean full-history depth are stated in the generated caption.",
    },
    "history/07b_history_depth_incremental_normalized": {
        "figure_number": 11,
        "section": "Longitudinal history",
        "subfigures": "Panels correspond to SEEK-T/S/M/L. Bottom-right model labels retain their vertical position and are centered horizontally at 94% of the plotting width.",
        "shows": "The relative share of total longitudinal-history benefit attributable to successive history-depth increments.",
        "generation": "This is a deterministic normalization of the retained paired incremental NLL table and requires no additional model inference.",
    },
    "future/08_long_horizon_metric_matrix": {
        "figure_number": 12,
        "section": "Long-horizon forecasting",
        "subfigures": "Outcome rows are crossed with AUROC, AUPRC, Brier score, Brier skill, ECE, and coverage columns at matched 100% training exposure. Brier score and Brier skill are separated by an explicit spacer; metric direction appears in a dedicated footer row.",
        "shows": "Long-horizon discrimination, probability error, calibration, and trajectory coverage near completion of the matched-token run.",
        "generation": "Metrics use locked v1.1 end-to-end rollout probabilities. Each metric has one shared y scale across outcomes; native/recoverable uncertainty is shown where supported and no missing interval is fabricated.",
    },
    "future/09_short_horizon_metric_matrix": {
        "figure_number": 13,
        "section": "Short-horizon forecasting",
        "subfigures": "Short-horizon task rows are crossed with AUROC, AUPRC, Brier score, Brier skill, ECE, and coverage columns at matched 100% training exposure. Brier score and Brier skill are separated by an explicit spacer; metric direction appears in a dedicated footer row.",
        "shows": "Short-horizon discrimination, probability error, calibration, and trajectory coverage near completion of the matched-token run.",
        "generation": "Metrics use locked v1.1 end-to-end rollout probabilities. Each metric has one shared y scale across outcomes; native/recoverable uncertainty is shown where supported.",
    },
    "future/09b_rollout_convergence": {
        "figure_number": 14,
        "section": "Simulation convergence",
        "subfigures": "The primary violin view retains nested N=1,2,4,8,16 probability deviations from N=32. Lettered alternates include the reviewed y-range views plus 2x2 by-model empirical PDFs and CDFs for the same retained deviation distributions.",
        "shows": "How the entire distribution of Monte Carlo probability error contracts as simulated trajectories per case increase.",
        "generation": "All views are reconstructed from retained compact_rollouts/case-probability artifacts at matched 100% training exposure; N=32 is the reference and no additional generation is performed.",
    },
    "supervised/33_task_specific_baseline_summary": {
        "figure_number": 34,
        "section": "Task-specific supervised comparison",
        "subfigures": "Panels summarize endpoint-level paired AUROC, AUPRC, and Brier differences for each SEEK model's terminal evaluated checkpoint versus the task-specific supervised comparator selected by tuning AUPRC.",
        "shows": "How zero-shot Monte Carlo risk estimates compare with supervised models explicitly fit for each endpoint.",
        "generation": "The manuscript comparison is rendered only after the persisted baseline manifest covers all four v1.1 panels and both logistic regression and XGBoost. Partial qualification runs are intentionally excluded. Held-out labels are never used for supervised model selection.",
    },
    "supervised/34_seek_l_endpoint_forest": {
        "figure_number": 35,
        "section": "Task-specific supervised comparison",
        "subfigures": "Two forest panels show terminal-evaluated SEEK-L minus task-specific supervised AUROC and AUPRC for every frozen short- and long-horizon endpoint.",
        "shows": "Endpoint-specific paired discrimination differences between SEEK-L Monte Carlo probabilities and bespoke supervised risk models.",
        "generation": "Probabilities are aligned by evaluation_case_id and jointly resampled with the locked 2,000-sample paired case bootstrap. The supervised comparator is selected on tuning AUPRC before held-out evaluation.",
    },
    "supervised/35_readmission_roc": {
        "figure_number": 36,
        "section": "Task-specific supervised comparison",
        "subfigures": "One ROC panel compares terminal-evaluated SEEK-L end-to-end Monte Carlo probability with task-specific logistic regression and XGBoost for 30-day inpatient readmission.",
        "shows": "A direct Curiosity-style foundation-model versus task-specific risk-stratification comparison on the frozen inpatient-discharge cohort.",
        "generation": "Logistic regression and XGBoost are trained on train-split task analogues, tuned without held-out data, and evaluated on the same frozen readmission cases as SEEK-L. Partial baseline qualification artifacts cannot populate this manuscript figure.",
    },
}


def _replace_matched_25_metadata() -> None:
    """Keep inherited paired/diagnostic captions synchronized with v10's 100% default."""
    keys = (
        "paired/22_current_f1",
        "paired/23_future_forest",
        "diagnostic/29_short_roc_curves",
        "diagnostic/30_long_roc_curves",
        "diagnostic/31_short_calibration_curves",
        "diagnostic/32_long_calibration_curves",
    )
    for key in keys:
        metadata = _base._EXTRA_FIGURE_METADATA.get(key)
        if metadata is None:
            continue
        for field in ("subfigures", "shows", "generation"):
            value = str(metadata.get(field) or "")
            replacements = (
                ("matched approximately 25% training exposure", "matched 100% training exposure"),
                ("matched 25% exposure", "matched 100% exposure"),
                ("matched 25% training exposure", "matched 100% training exposure"),
                ("matched 25%", "matched 100%"),
                ("nearest matched 25% exposure", "nearest matched 100% exposure"),
            )
            for old, new in replacements:
                value = value.replace(old, new)
            metadata[field] = value


def _install_v10_components() -> None:
    # Start from the complete v9 installation so ROC/calibration diagnostics and
    # supervised-comparison orchestration remain available.
    _v9._install_v9_components()

    # The v9 task-curve wrapper resolves this module-global function at runtime,
    # so swapping it after installation safely adds manuscript-readiness checks.
    _v9.supervised_baseline_figures = supervised_baseline_figures

    # Preserve reviewed v9 supervised-source semantics: compare each trained SEEK
    # model at its terminal retained evaluation, independently of matched panels.
    _supervised_base._nearest_source = _v9_review._maximum_evaluated_source

    _base.overview_figure = overview_figure
    _base.training_loss_figure = training_loss_figure
    _base.performance_vs_training_loss = performance_vs_training_loss
    _base.token_decomposition = token_decomposition
    _base.token_families = token_families
    _base.history_figures = history_figures
    _base.future_matrix = future_matrix
    _base.rollout_convergence_figure = rollout_convergence_figure
    _base.evaluation_systems = evaluation_systems
    _base.build_review_packets = build_review_packets
    _revision.encounter_learning = encounter_learning

    _base._EXTRA_FIGURE_METADATA.update(_V10_CAPTION_OVERRIDES)
    _replace_matched_25_metadata()


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 1.0,
    build_review_packet: bool = True,
) -> dict[str, Any]:
    _install_v10_components()
    return _base.build_scaling_figure_battery(
        results_path=results_path,
        output_root=output_root,
        version=version,
        matched_exposure=float(matched_exposure),
        build_review_packet=build_review_packet,
    )
