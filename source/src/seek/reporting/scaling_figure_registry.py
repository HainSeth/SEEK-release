"""Stable metadata and descriptive captions for SEEK manuscript figures."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScalingFigureSpec:
    number: int
    key: str
    section: str
    title: str
    subfigures: str
    shows: str
    generation: str


FIGURE_SPECS = (
    ScalingFigureSpec(
        1, "overview/00_seek_overview", "Overview",
        "SEEK tokenization, pretraining, and simulation-based inference",
        "Schematic panels show longitudinal tokenization, SEEK conditioning, autoregressive future simulation, and aggregation of simulated trajectories into clinical questions.",
        "The end-to-end conceptual workflow used by SEEK without asserting a numerical prediction for any example patient.",
        "The diagram is generated entirely in code from SEEK's tokenizer/evaluation contracts; example token strings are illustrative and contain no patient identifiers.",
    ),
    ScalingFigureSpec(
        2, "core/01_heldout_nll_learning", "Core sequence modeling",
        "Held-out token loss vs training exposure",
        "Single panel; model color and marker identify SEEK-T, SEEK-S, SEEK-M, and SEEK-L.",
        "Held-out mean negative log-likelihood across scientific training-exposure checkpoints.",
        "Token-loss estimates use the frozen held-out packed-window sample and the prespecified paired packed-window bootstrap where available.",
    ),
    ScalingFigureSpec(
        3, "core/01b_training_nll_learning", "Core sequence modeling",
        "Training loss vs training exposure",
        "Single panel; faint traces show logged training-loss windows and thick traces show a five-log moving average for each model size.",
        "Optimization loss throughout the matched-token training run.",
        "Values are read directly from each run's persisted reports/training/<run>/metrics.jsonl; no new model forwards are performed.",
    ),
    ScalingFigureSpec(
        4, "core/02_current_encounter_learning", "Current encounter",
        "Current-encounter completion",
        "Panels show (A) end-to-end macro case F1, (B) conditional-usable macro case F1, (C) usable rollout fraction, and (D) macro task score.",
        "Current-encounter generation performance across scientific training-exposure checkpoints for each model size.",
        "Metrics use the frozen current-encounter cohort; supported confidence intervals use the prespecified case-clustered bootstrap.",
    ),
    ScalingFigureSpec(
        5, "core/02b_downstream_vs_training_loss", "Core sequence modeling",
        "Downstream performance vs training loss",
        "Panels show current-encounter F1, next-encounter Brier skill, short-horizon mean AUROC, and long-horizon mean AUROC against logged training NLL.",
        "Whether improvements in generic sequence-model optimization track downstream clinical evaluation performance.",
        "Each point joins a frozen evaluation checkpoint to the nearest persisted trainer-loss log; this is inspired by the loss-versus-downstream analysis in the Curiosity/CoMET scaling study and requires no additional inference.",
    ),
    ScalingFigureSpec(
        6, "token/03_decomposition_by_model", "Token decomposition",
        "Clinical vs structural token-loss decomposition",
        "Panels correspond to (A) SEEK-T, (B) SEEK-S, (C) SEEK-M, and (D) SEEK-L; line style and marker distinguish overall, clinical-content, structural-scaffolding, and encounter-context NLL.",
        "How held-out sequence-modeling loss differs across clinically meaningful and structural token roles as training exposure increases.",
        "Role-specific estimates use the frozen packed-window evaluation and paired packed-window bootstrap. All panels share x/y scales.",
    ),
    ScalingFigureSpec(
        7, "token/04_family_nll_by_model", "Token decomposition",
        "Clinical token-family sequence modeling",
        "Panels correspond to (A) SEEK-T, (B) SEEK-S, (C) SEEK-M, and (D) SEEK-L; line style and marker distinguish diagnosis, medication, procedure, numeric-lab, and quantile token families.",
        "Held-out negative log-likelihood for major clinical token families across training exposure.",
        "Family-specific estimates use the frozen packed-window evaluation and paired packed-window bootstrap. All panels share x/y scales.",
    ),
    ScalingFigureSpec(
        8, "history/05_history_effects", "Longitudinal history",
        "Patient-history ablation effects",
        "Panels show (A) NLL(no history)-NLL(true history), (B) NLL(wrong patient)-NLL(true history), (C) NLL(wrong patient)-NLL(no history), and (D) NLL(recent 3)-NLL(full history).",
        "Clinical-token NLL contrasts under controlled longitudinal-history ablations across training exposure.",
        "Contrasts use the frozen history-ablation cohort; error bars use native paired-case bootstrap intervals when available and each equation is printed in its panel.",
    ),
    ScalingFigureSpec(
        9, "history/06_history_depth_response", "Longitudinal history",
        "History-depth response",
        "Single panel; one series per model and x positions represent the measured mean number of prior encounters actually retained, including full history.",
        "Clinical-token NLL penalty relative to full history as progressively more longitudinal context is retained at approximately matched 25% exposure.",
        "Values and confidence intervals come from the persisted history-depth response table and paired-case bootstrap.",
    ),
    ScalingFigureSpec(
        10, "history/07_history_depth_incremental", "Longitudinal history",
        "Incremental benefit of additional prior encounters",
        "Panels correspond to SEEK-T/S/M/L. Stacked segments show successive history transitions (0→1, 1→3, 3→5, 5→10, and 10→full) for each training-exposure checkpoint.",
        "Absolute clinical-token NLL improvement contributed by each additional increment of longitudinal history.",
        "Segment values are read from the native paired-case history-depth incremental table. Segment-level CIs remain available in the source table but are not overlaid on stacked bars.",
    ),
    ScalingFigureSpec(
        11, "history/07b_history_depth_incremental_normalized", "Longitudinal history",
        "Normalized incremental history benefit",
        "Panels correspond to SEEK-T/S/M/L. Stacked segments show each history-depth transition as a share of the summed 0→full improvement at each exposure.",
        "How the relative contribution of early versus more distant prior encounters changes across training and model scale.",
        "Each absolute incremental NLL improvement is divided by the sum of successive increments for that model/checkpoint; no new model inference is performed.",
    ),
    ScalingFigureSpec(
        12, "future/08_long_horizon_metric_matrix", "Long-horizon forecasting",
        "Long-horizon forecasting at matched training exposure",
        "Rows correspond to CKD stage 3+, heart failure, major ASCVD event, and type 2 diabetes; columns show AUROC, AUPRC, Brier score, Brier skill, ECE, and trajectory coverage across 2-, 5-, and 10-year horizons.",
        "Long-horizon discrimination, probability accuracy, calibration, and trajectory coverage at matched exposure.",
        "Metrics use the locked shared-future v1.1 scorer and end-to-end rollout probabilities. Each metric column has one shared y scale across outcome rows and its direction is stated in the header.",
    ),
    ScalingFigureSpec(
        13, "future/09_short_horizon_metric_matrix", "Short-horizon forecasting",
        "Short-horizon forecasting at matched training exposure",
        "Rows correspond to five utilization/readmission tasks; columns show AUROC, AUPRC, Brier score, Brier skill, ECE, and trajectory coverage across 30-, 60-, and 90-day horizons.",
        "Short-horizon discrimination, probability accuracy, calibration, and trajectory coverage at matched exposure.",
        "Metrics use the locked shared-future v1.1 scorer and end-to-end rollout probabilities. Each metric column has one shared y scale across outcome rows and its direction is stated in the header.",
    ),
    ScalingFigureSpec(
        14, "future/09b_rollout_convergence", "Simulation convergence",
        "Monte Carlo rollout convergence",
        "Single panel; one curve per model across nested N=1,2,4,8,16,32 simulated trajectories per case.",
        "Mean absolute deviation of event-probability estimates from the N=32 estimate as test-time simulation budget increases.",
        "Values come from the retained v1.1 rollout_convergence tables using the prespecified nested simulation counts and primary end-to-end probability definition.",
    ),
    ScalingFigureSpec(
        15, "systems/10_training_time_throughput", "Training systems performance",
        "Training time-throughput tradeoff",
        "Single scatter panel; each point is one SEEK model size.",
        "Observed wall time required for the matched training token budget versus achieved training throughput.",
        "Wall time and token throughput are read directly from completed training runs and are single-run systems measurements.",
    ),
    ScalingFigureSpec(
        16, "systems/11_training_energy", "Training systems performance",
        "Training GPU energy",
        "Panels show directly measured GPU energy in kWh and measured energy intensity in kWh per 100 million instrumented tokens; telemetry coverage is labeled.",
        "Direct GPU energy use for training runs with hardware telemetry.",
        "Energy is read from runtime telemetry; missing runs are not extrapolated and no replicate-run confidence intervals are fabricated.",
    ),
    ScalingFigureSpec(
        17, "systems/11b_training_time_energy", "Training systems performance",
        "Training time-energy relationship",
        "Single scatter panel; each point is one model with available GPU-energy telemetry and its telemetry coverage is labeled.",
        "Observed training wall time versus directly measured GPU energy use.",
        "Wall time and GPU energy are read from completed-run/runtime telemetry and energy is expressed in kWh.",
    ),
    ScalingFigureSpec(
        18, "systems/12_evaluation_cumulative_wall", "Evaluation systems performance",
        "Cumulative evaluation wall time",
        "Single panel; one line per model and actual training exposure on the x-axis.",
        "Cumulative wall time across completed evaluation checkpoints as training progresses.",
        "Stage wall times are read from durable evaluation telemetry and summed only for checkpoints marked COMPLETE.",
    ),
    ScalingFigureSpec(
        19, "systems/13_evaluation_cumulative_energy", "Evaluation systems performance",
        "Cumulative evaluation GPU energy",
        "Single panel; one line per model and actual training exposure on the x-axis.",
        "Cumulative measured GPU energy in kWh across completed evaluation checkpoints.",
        "GPU energy is read from durable evaluation telemetry and summed only for checkpoints marked COMPLETE.",
    ),
    ScalingFigureSpec(
        20, "systems/14_evaluation_time_energy", "Evaluation systems performance",
        "Evaluation time-energy relationship by checkpoint tier",
        "Panels show FAST and FULL checkpoints; each point is one completed model-checkpoint evaluation and labels show exposure.",
        "Evaluation wall time versus measured GPU energy while separating the two scientific workloads.",
        "Values are direct durable completed-checkpoint telemetry in hours and kWh.",
    ),
    ScalingFigureSpec(
        21, "systems/15_evaluation_model_time_energy", "Evaluation systems performance",
        "Evaluation time-energy tradeoff by model",
        "Panels show all completed evaluations and FULL evaluations only; one point represents each model size and n is labeled.",
        "Mean evaluation wall time versus mean GPU energy per completed checkpoint for each model.",
        "Values are arithmetic means of durable completed-checkpoint telemetry; panel B provides the like-for-like FULL-workload comparison.",
    ),
    ScalingFigureSpec(
        22, "systems/16_evaluation_stage_time_energy", "Evaluation systems performance",
        "FULL evaluation stage time-energy profile",
        "Single scatter panel; model color identifies SEEK-T/S/M/L and marker shape identifies substantive evaluation stage.",
        "Mean wall time and mean GPU energy for each model-stage combination across completed FULL checkpoints.",
        "Stage-level durable telemetry is used; administrative marker stages are omitted and GPU energy is shown on a logarithmic y-axis.",
    ),
    ScalingFigureSpec(
        23, "compute/18_loss_vs_training_flops", "Scaling and compute",
        "Held-out loss vs approximate training compute",
        "Single panel; one trajectory per model with a logarithmic compute axis.",
        "Held-out NLL as cumulative approximate algorithmic training compute increases.",
        "Compute is FLOPs≈6ND, where N is trainable parameter count and D is cumulative training tokens; this is a standard comparison proxy rather than an accelerator hardware counter.",
    ),
)

FIGURE_SPEC_BY_KEY = {spec.key: spec for spec in FIGURE_SPECS}


def caption_for(spec: ScalingFigureSpec, ci_note: str | None = None) -> str:
    parts = [
        f"Figure {spec.number}. {spec.title}.",
        spec.subfigures,
        spec.shows,
        spec.generation,
    ]
    note = str(ci_note or "").strip()
    if note and note not in spec.generation:
        parts.append(note)
    return " ".join(part.strip() for part in parts if part.strip())


def enrich_figure_record(record: dict[str, str]) -> dict[str, object]:
    key = str(record["key"])
    spec = FIGURE_SPEC_BY_KEY.get(key)
    if spec is None:
        raise KeyError(f"Missing scaling figure registry entry for {key!r}")
    return {
        **record,
        "figure_number": spec.number,
        "section": spec.section,
        "subfigures": spec.subfigures,
        "shows": spec.shows,
        "generation": spec.generation,
        "caption": caption_for(spec, record.get("ci_note")),
    }
