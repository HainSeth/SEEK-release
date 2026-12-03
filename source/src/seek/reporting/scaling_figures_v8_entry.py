"""Active v8 reporting entrypoint.

The v6 orchestration owns artifact discovery/statistics.  This layer installs one
coherent reviewed presentation contract so later wrappers cannot accidentally
revert accepted figure styling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v6 as _base
import seek.reporting.scaling_figures_v6_entry as _v6_entry
import seek.reporting.scaling_plots_revision as _revision
from seek.reporting.scaling_overview_v8 import overview_figure
from seek.reporting.scaling_plots_v8 import (
    encounter_learning,
    evaluation_systems,
    history_figures,
    performance_vs_training_loss,
    token_decomposition,
    training_loss_figure,
)
from seek.reporting.scaling_review_packet_v8 import build_review_packets


_V8_CAPTION_OVERRIDES: dict[str, dict[str, Any]] = {
    "overview/00_seek_overview": {
        "figure_number": 1,
        "section": "Overview",
        "subfigures": "Panels show (1) a readable longitudinal event timeline, (2) the exact frozen SEEK token stream with semantic-family colors and hierarchical factors, (3) a code-drawn neural-network representation of SEEK, (4) retained simulated futures when raw generated token IDs remain available, and (5) clinical questions with an observed Monte Carlo answer when a matching retained case probability is available.",
        "shows": "How a longitudinal synthetic patient record is serialized, conditioned on by SEEK, extended through autoregressive simulation, and converted into clinically interpretable probability questions.",
        "generation": "The timeline and token stream use one deterministic synthetic held-out subject. The static figure and sibling interactive HTML are generated from the same artifact-backed payload. Raw simulated sequences are displayed only when retained generated_token_ids can be recovered; otherwise the figure explicitly marks that panel unavailable rather than inventing trajectories. Identifiers and absolute dates are suppressed.",
    },
    "core/01b_training_nll_learning": {
        "figure_number": 3,
        "section": "Core sequence modeling",
        "subfigures": "Single panel; faint traces are raw persisted trainer-loss logs and emphasized model-colored traces are five-log moving averages. A requested SEEK-S/M/L-only alternate is included as a separately lettered review figure.",
        "shows": "Optimization negative log-likelihood as a function of matched training-token exposure for each model size.",
        "generation": "Loss values are read from persisted reports/training/<run>/metrics.jsonl and plotted on the reviewed 0.5-1.5 NLL range. No evaluation forwards or pseudo-confidence intervals are generated for stochastic minibatch logs.",
    },
    "core/02_current_encounter_learning": {
        "figure_number": 4,
        "section": "Current encounter",
        "subfigures": "Panels show (A) usable rollout fraction, (B) macro task score, (C) end-to-end macro case F1, and (D) conditional-usable macro case F1; panel letters appear inside the lower-right plot field rather than repeating metric titles.",
        "shows": "Structural completion/coverage and clinical-content accuracy of current-encounter generation across training exposure.",
        "generation": "The frozen current-encounter cohort requests 32 continuations per case. Usable fraction is usable/requested continuations after strict structural-boundary evaluation. Macro task score multiplies case-level conditional rollout F1 by usable/requested, while end-to-end macro case F1 assigns zero to a clinically scoreable case with no usable completion and conditional-usable F1 excludes such undefined cases. Supported 95% intervals use the prespecified case-clustered bootstrap.",
    },
    "core/02b_downstream_vs_training_loss": {
        "figure_number": 5,
        "section": "Core sequence modeling",
        "subfigures": "Top-row panels show mean short- and long-horizon AUROC; bottom-row panels show current-encounter F1 and next-encounter Brier skill. Model is encoded by color and nearest scientific training-exposure checkpoint by marker shape.",
        "shows": "Whether downstream frozen-evaluation performance tracks the optimization loss reached by the same model run.",
        "generation": "Each evaluation checkpoint is paired to the nearest persisted trainer-loss log. The Training NLL axis is reversed so lower NLL lies to the right. Short/long AUROCs are descriptive means over frozen endpoints; marker-shape checkpoint identity is shared and rendered in black in the legend.",
    },
    "token/03_decomposition_by_model": {
        "figure_number": 6,
        "section": "Token decomposition",
        "subfigures": "Panels correspond to SEEK-T/S/M/L and share both axes; within each panel, line style and marker distinguish overall, clinical-content, structural-scaffolding, and encounter-context NLL.",
        "shows": "How held-out sequence-modeling loss differs across clinically meaningful and structural target-token roles as training exposure increases.",
        "generation": "Role-specific conditional mean NLLs are computed on the same frozen packed-window evaluation. They are not additive components of overall loss; overall NLL is target-frequency weighted. Native paired packed-window bootstrap 95% intervals are shown with capless CI lines.",
    },
    "history/05_history_effects": {
        "figure_number": 8,
        "section": "Longitudinal history",
        "subfigures": "The primary reviewed ordering groups history benefit and contrast logic; one panel flips the wrong-versus-no-history contrast to NLL(no prior history) − NLL(wrong-patient history). An alternate retaining the original order/sign is included as a separately lettered review figure.",
        "shows": "Paired clinical-token NLL effects of removing, truncating, or replacing a patient's prior longitudinal history.",
        "generation": "The controlled ablation holds the patient header, temporal bridge, and current target encounter fixed while changing prior history. Every panel prints its exact NLL contrast; native paired-case 95% bootstrap intervals are shown and y=0 is the visible null-reference axis.",
    },
    "history/06_history_depth_response": {
        "figure_number": 9,
        "section": "Longitudinal history",
        "subfigures": "Single panel shows 0, 1, 3, 5, and 10 retained prior encounters at the checkpoint nearest 25% training exposure.",
        "shows": "Clinical-token NLL penalty relative to full longitudinal history as progressively more prior encounters are retained.",
        "generation": "Values and native paired-case 95% bootstrap intervals come from the persisted history-depth response artifact. The full-history point is intentionally omitted from the x-axis; its measured mean prior-encounter depth for each model is reported in the caption. Zero is the horizontal axis.",
    },
    "history/07_history_depth_incremental": {
        "figure_number": 10,
        "section": "Longitudinal history",
        "subfigures": "Panels correspond to SEEK-T/S/M/L. Stacked bars show successive 0→1, 1→3, 3→5, 5→10, and 10→full-history paired NLL improvements at each exposure checkpoint.",
        "shows": "The absolute contribution of successive increments of longitudinal context.",
        "generation": "Segments are read from the native paired-case history-depth incremental table. Segment CIs remain in the source artifact but are not overlaid because stacked interval bars would not represent uncertainty of the stack total.",
    },
    "history/07b_history_depth_incremental_normalized": {
        "figure_number": 11,
        "section": "Longitudinal history",
        "subfigures": "Panels correspond to SEEK-T/S/M/L. Each stacked segment is the corresponding history-depth increment divided by the summed successive 0→full improvement for that model/checkpoint.",
        "shows": "The relative share of total longitudinal-history benefit attributable to early versus more distant encounters.",
        "generation": "This is a deterministic normalization of the retained paired incremental NLL table and does not require any additional model inference.",
    },
    "systems/14_evaluation_time_energy": {
        "figure_number": 20,
        "section": "Evaluation systems performance",
        "subfigures": "Panels separate FAST and FULL completed checkpoint evaluations. Each point is a completed model/checkpoint evaluation; model is encoded by color and training exposure by marker shape.",
        "shows": "Evaluation wall time versus directly measured GPU energy while preserving the distinction between the two prespecified scientific evaluation workloads.",
        "generation": "Wall time and GPU energy are read from durable stage telemetry for checkpoints marked COMPLETE. Marker shape replaces redundant percent text labels. These are direct single-run systems measurements and no inferential run-to-run CI is fabricated.",
    },
}


def _install_v8_components() -> None:
    # First install the accepted v5/v6 components, then override only this review
    # pass.  This order prevents old wrappers from silently taking precedence.
    _v6_entry._install_preserved_v5_components()

    _base.overview_figure = overview_figure
    _base.training_loss_figure = training_loss_figure
    _base.performance_vs_training_loss = performance_vs_training_loss
    _base.token_decomposition = token_decomposition
    _base.history_figures = history_figures
    _base.evaluation_systems = evaluation_systems
    _base.build_review_packets = build_review_packets

    # Figure 4 is dynamically looked up from this module in the orchestration.
    _revision.encounter_learning = encounter_learning

    _base._EXTRA_FIGURE_METADATA.update(_V8_CAPTION_OVERRIDES)


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 0.25,
    build_review_packet: bool = True,
) -> dict[str, Any]:
    _install_v8_components()
    return _base.build_scaling_figure_battery(
        results_path=results_path,
        output_root=output_root,
        version=version,
        matched_exposure=matched_exposure,
        build_review_packet=build_review_packet,
    )
