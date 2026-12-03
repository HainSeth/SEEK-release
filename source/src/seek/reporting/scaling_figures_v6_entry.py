"""v6 entrypoint preserving accepted v5 presentation refinements.

The v6 battery owns new inference/tables/figures.  This thin layer keeps the
unmodified v5 presentation for figures that were already accepted in review,
while v6 overrides only the figures explicitly revised in the second pass.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v6 as _base
import seek.reporting.scaling_plots_v6 as _plots_v6
import seek.reporting.scaling_tables_v6 as _tables_v6
from seek.reporting.scaling_evaluation_systems_v6 import evaluation_systems as revised_evaluation_systems
from seek.reporting.scaling_manuscript_assets_v5 import overview_figure
from seek.reporting.scaling_plots_v5 import (
    evaluation_systems as _v5_evaluation_systems,
    history_figures as _v5_history_figures,
    performance_vs_training_loss,
    token_decomposition,
    token_families,
)
from seek.reporting.scaling_population_v6 import hierarchical_group_examples, population_counts
from seek.reporting.scaling_rollout_violin_v6 import rollout_convergence_figure
from seek.reporting.scaling_table_layout_v6 import (
    population_outcome_table as revised_population_outcome_table,
    tokenization_table as revised_tokenization_table,
)


_V6_CAPTION_OVERRIDES = {
    "history/06_history_depth_response": {
        "figure_number": 9,
        "section": "Longitudinal history",
        "subfigures": "Single panel shows the measured 0, 1, 3, 5, and 10-prior-encounter conditions at approximately matched 25% training exposure.",
        "shows": "Clinical-token NLL penalty relative to full history as progressively more longitudinal context is retained.",
        "generation": "The full-history point is intentionally not placed on the x-axis; its measured mean prior-encounter count for each model is reported as an in-figure note. Values and intervals come from the persisted paired-case history-depth evaluation.",
    },
    "future/08_long_horizon_metric_matrix": {
        "figure_number": 12,
        "section": "Long-horizon forecasting",
        "subfigures": "Rows correspond to CKD stage 3+, heart failure, major ASCVD event, and type 2 diabetes; columns show AUROC, AUPRC, Brier skill, Brier score, and ECE across 2-, 5-, and 10-year horizons.",
        "shows": "Long-horizon discrimination, probability accuracy, and calibration at matched exposure; trajectory coverage is summarized in the caption rather than a redundant plot column.",
        "generation": "Metrics use the locked shared-future v1.1 scorer and end-to-end rollout probabilities. Both future matrices use the same physical figure size and metric order; recovered case-bootstrap confidence intervals are drawn where retained case probabilities permit.",
    },
    "future/09_short_horizon_metric_matrix": {
        "figure_number": 13,
        "section": "Short-horizon forecasting",
        "subfigures": "Rows correspond to five utilization/readmission tasks; columns show AUROC, AUPRC, Brier skill, Brier score, and ECE across 30-, 60-, and 90-day horizons.",
        "shows": "Short-horizon discrimination, probability accuracy, and calibration at matched exposure; trajectory coverage is summarized in the caption rather than a redundant plot column.",
        "generation": "Metrics use the locked shared-future v1.1 scorer and end-to-end rollout probabilities. Both future matrices use the same physical figure size and metric order; recovered case-bootstrap confidence intervals are drawn where retained case probabilities permit.",
    },
    "future/09b_rollout_convergence": {
        "figure_number": 14,
        "section": "Simulation convergence",
        "subfigures": "Grouped violin distributions show N=1,2,4,8,16 simulated trajectories per case; N=32 is the reference distribution and is not plotted as a zero-valued baseline.",
        "shows": "The distribution of absolute per-case/outcome probability error introduced by reducing the Monte Carlo rollout budget.",
        "generation": "Distributions are reconstructed from retained compact rollouts restricted to the exact scored case/outcome/horizon set recorded in case_probabilities.parquet. Violin medians and full-distribution means are shown without connecting lines; the primary and both requested 0–0.2 and 0–0.1 y-axis alternates are saved and included in the review PDF.",
    },
    "systems/15_evaluation_model_time_energy": {
        "figure_number": 21,
        "section": "Evaluation systems performance",
        "subfigures": "Panels show FAST evaluations and FULL evaluations separately; faint points are individual completed checkpoints and large points summarize each model.",
        "shows": "Mean evaluation wall time versus measured GPU energy per completed checkpoint without pooling the two scientific evaluation workloads.",
        "generation": "Values are arithmetic means of durable completed-checkpoint telemetry within FAST and FULL tiers; horizontal and vertical bars are ±1 SD descriptive checkpoint-to-checkpoint spread rather than inferential run-to-run confidence intervals.",
    },
}


def _install_preserved_v5_components() -> None:
    # Figure 1 and Figures 5-7 already incorporated accepted v5 review changes.
    _base.overview_figure = overview_figure
    _base.performance_vs_training_loss = performance_vs_training_loss
    _base.token_decomposition = token_decomposition
    _base.token_families = token_families

    # Figure 14 reuses v5's exact scored-case reconstruction but applies the v6
    # violin/no-N32 presentation requested in the second review pass.
    _base.rollout_convergence_figure = rollout_convergence_figure

    # The v6 history/evaluation wrappers replace only Figures 8/9 and 18/19.
    # Feed them the v5 implementations so Figures 10/11 and 20-22 retain the
    # accepted v5 layout/log-scale/descriptive-spread changes before the targeted
    # v6 evaluation-systems replacements are applied.
    _plots_v6._old_history_figures = _v5_history_figures
    _plots_v6._old_evaluation_systems = _v5_evaluation_systems
    _base.evaluation_systems = revised_evaluation_systems

    # Table 1 was blank in v5 because the local tokenized shard layout was not
    # discovered. Search both current and historical layouts recursively. Table
    # 2 uses the same robust discovery for real adjacent ICD/ATC factor groups.
    _tables_v6._population_counts = population_counts
    _tables_v6._hierarchical_group_examples = hierarchical_group_examples

    # Add review-specific table sizing and a documented hierarchy fallback when
    # local frozen shards do not expose an observed contiguous ICD/ATC example.
    _base.population_outcome_table = revised_population_outcome_table
    _base.tokenization_table = revised_tokenization_table

    # The base registry describes the pre-review layouts for revised assets. Keep
    # stable numbering while making the generated captions describe v6 exactly.
    _base._EXTRA_FIGURE_METADATA.update(_V6_CAPTION_OVERRIDES)


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 0.25,
    build_review_packet: bool = True,
) -> dict[str, Any]:
    _install_preserved_v5_components()
    return _base.build_scaling_figure_battery(
        results_path=results_path,
        output_root=output_root,
        version=version,
        matched_exposure=matched_exposure,
        build_review_packet=build_review_packet,
    )