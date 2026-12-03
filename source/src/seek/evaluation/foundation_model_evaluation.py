#!/usr/bin/env python3
"""Run reproducible post-training evaluations for SEEK foundation models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import yaml

from seek.evaluation.benchmark import (
    benchmark_protocol_sha256,
    canonicalize_encounter_cohort,
    execute_suite_commands,
    load_benchmark_spec,
    lock_evaluation_suite,
    preparation_commands,
    suite_commands,
    suite_run_state_path,
    validate_benchmark_inputs,
    validate_locked_suite,
    validate_local_smoke_inputs,
    validate_model_against_lock,
    write_smoke_validation,
)
from seek.evaluation.future_cohort import (
    NEXT_ENCOUNTER_SELECTION_POLICIES,
    FUTURE_TASKS,
    build_future_forecast_cohort,
    migrate_future_cohort_audit_metadata,
    normalize_future_cohort_audit_fields,
    load_future_forecast_cohort,
    write_future_forecast_cohort,
)
from seek.evaluation.future_evaluation import (
    compare_future_forecasts,
    evaluate_future_forecast,
    evaluate_future_rollout_convergence,
    load_future_forecast_evaluation,
    write_future_forecast_comparison,
    write_future_forecast_evaluation,
    write_future_rollout_convergence,
)
from seek.evaluation.future_rollout import (
    future_rollout_shard_root,
    merge_future_forecast_rollout_shards,
    run_future_forecast_rollouts,
    write_future_forecast_rollouts,
)
from seek.evaluation.scaling import summarize_scaling_evaluations, write_scaling_summary
from seek.evaluation.rollout_convergence import (
    evaluate_encounter_rollout_convergence,
    write_rollout_convergence,
)
from seek.evaluation.checkpoint_comparison import (
    compare_encounter_evaluations,
    load_encounter_evaluation,
    write_checkpoint_comparison,
)
from seek.evaluation.cohort import (
    TargetLengthBin,
    build_encounter_cohort,
    load_cohort_records,
    parse_target_length_bin,
    write_encounter_cohort,
)
from seek.evaluation.cohort_comparison import (
    compare_cohort_evaluations,
    load_cohort_evaluation,
    write_cohort_comparison,
)
from seek.evaluation.cohort_evaluation import (
    aggregate_cohort_results,
    write_cohort_evaluation,
)
from seek.evaluation.encounter_completion import (
    DEFAULT_SCORED_EVENT_TYPES,
    evaluate_encounter_rollouts,
    write_encounter_evaluation,
)
from seek.evaluation.forecast_calibration import (
    compare_forecast_calibrations,
    evaluate_forecast_calibration,
    load_cohort_calibration_inputs,
    load_forecast_calibration,
    load_forecast_calibration_comparison,
    write_forecast_calibration,
    write_forecast_calibration_comparison,
)
from seek.evaluation.history_ablation import (
    HISTORY_CONDITIONS,
    history_depth_condition,
    PRIMARY_HISTORY_CONDITIONS,
    build_history_ablation_sample,
    evaluate_history_ablation,
    history_case_target_profile,
    prepare_history_ablation_contexts,
    refresh_history_ablation_result,
    write_history_ablation,
    write_history_ablation_sample,
)
from seek.evaluation.history_ablation_comparison import (
    compare_history_ablation_evaluations,
    load_history_ablation_comparison,
    load_history_ablation_evaluation,
    write_history_ablation_comparison,
)
from seek.evaluation.progress import ProgressReporter
from seek.evaluation.suite_summary import (
    summarize_evaluation_suite,
    write_evaluation_suite_summary,
)
from seek.evaluation.token_loss import (
    build_token_loss_sample,
    compare_token_loss_evaluations,
    evaluate_token_loss,
    load_token_loss_comparison,
    load_token_loss_evaluation,
    load_token_loss_sample,
    write_token_loss_comparison,
    write_token_loss_evaluation,
    write_token_loss_sample,
)
from seek.inference.artifacts import load_run_metadata, resolve_run_root
from seek.inference.loading import load_model_bundle
from seek.inference.schemas import RolloutSamplingConfig
from seek.inference.vocabulary import SeekVocabulary, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "evaluation" / "seek.yaml"
DEFAULT_BENCHMARK_SPEC = PROJECT_ROOT / "config" / "evaluation" / "seek_foundation_v1.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def _progress_interval(args: argparse.Namespace, config: Mapping[str, Any]) -> float:
    value = getattr(args, "progress_interval_seconds", None)
    if value is None:
        value = (config.get("progress") or {}).get("interval_seconds", 20.0)
    value = float(value)
    if value <= 0:
        raise ValueError("progress interval must be positive")
    return value


def _history_conditions(args: argparse.Namespace, defaults: Mapping[str, Any]) -> tuple[str, ...]:
    base = list(getattr(args, "condition", None) or PRIMARY_HISTORY_CONDITIONS)
    depths = getattr(args, "history_depth", None)
    if depths is None:
        depths = defaults.get("history_depths", ())
    recent = int(
        getattr(args, "recent_encounters", None)
        if getattr(args, "recent_encounters", None) is not None
        else defaults.get("recent_encounters", 3)
    )
    for raw in depths or ():
        depth = int(raw)
        if depth < 1:
            raise ValueError("--history-depth values must be at least one")
        # recent_history already supplies the configured N=recent condition.
        if depth == recent and "recent_history" in base:
            continue
        base.append(history_depth_condition(depth))
    if "true_history" not in base:
        base.insert(0, "true_history")
    return tuple(dict.fromkeys(base))


def _read_manifest(input_root: Path) -> dict[str, Any]:
    path = input_root / "rollout_manifest.json"
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    encounter = subparsers.add_parser(
        "summarize-encounter",
        help="Evaluate and summarize one saved encounter rollout directory.",
    )
    encounter.add_argument("--input", type=Path, required=True)
    encounter.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    encounter.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    encounter.add_argument("--vocabulary", type=Path)
    encounter.add_argument("--output-root", type=Path)
    encounter.add_argument(
        "--scored-event-type",
        action="append",
        dest="scored_event_types",
        help=(
            "Clinical event type to score. Repeat to override the configured "
            "defaults."
        ),
    )
    encounter.add_argument(
        "--boundary-policy",
        choices=("strict_encounter", "matching_end", "any_encounter_end"),
        help=(
            "Evaluation boundary policy. Defaults to the configured strict "
            "encounter-completion policy."
        ),
    )
    encounter.add_argument(
        "--print-rollouts",
        type=int,
        default=4,
        help="Print this many raw generated token sequences.",
    )
    encounter.add_argument(
        "--no-write",
        action="store_true",
        help="Print the evaluation without writing report artifacts.",
    )

    cohort_parser = subparsers.add_parser(
        "build-cohort",
        help="Build and freeze a deterministic stratified encounter cohort.",
    )
    cohort_parser.add_argument("--name", required=True)
    cohort_parser.add_argument("--model-run", required=True)
    cohort_parser.add_argument("--split", default="held_out")
    cohort_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cohort_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cohort_parser.add_argument("--tokenized-root", type=Path)
    cohort_parser.add_argument("--meds-root", type=Path)
    cohort_parser.add_argument("--without-meds", action="store_true")
    cohort_parser.add_argument("--size", type=int)
    cohort_parser.add_argument("--candidate-subjects", type=int)
    cohort_parser.add_argument("--seed", type=int)
    cohort_parser.add_argument("--max-cases-per-subject", type=int)
    cohort_parser.add_argument("--encounter-type", action="append")
    cohort_parser.add_argument(
        "--target-bin",
        action="append",
        help="Repeat NAME:MIN-MAX, for example short:2-5 or long:16-*.",
    )
    cohort_parser.add_argument("--min-prompt-tokens", type=int)
    cohort_parser.add_argument("--max-prompt-tokens", type=int)
    cohort_parser.add_argument("--min-target-clinical-events", type=int)
    cohort_parser.add_argument("--min-target-unique-clinical-events", type=int)
    cohort_parser.add_argument("--min-target-event-types", type=int)
    clinical_group = cohort_parser.add_mutually_exclusive_group()
    clinical_group.add_argument(
        "--require-clinical-target",
        dest="require_clinical_target",
        action="store_true",
        help="Require at least one valid scored event in every hidden target.",
    )
    clinical_group.add_argument(
        "--allow-empty-clinical-target",
        dest="require_clinical_target",
        action="store_false",
        help="Allow targets with no scored clinical events.",
    )
    cohort_parser.set_defaults(require_clinical_target=None)
    cohort_parser.add_argument("--output-root", type=Path)
    cohort_parser.add_argument("--allow-shortfall", action="store_true")
    cohort_parser.add_argument("--skip-hash-verification", action="store_true")
    cohort_parser.add_argument("--progress-interval-seconds", type=float)

    cohort_eval = subparsers.add_parser(
        "summarize-cohort",
        help="Evaluate every available rollout case in a frozen cohort.",
    )
    cohort_eval.add_argument("--cohort", type=Path, required=True)
    cohort_eval.add_argument("--inference-root", type=Path, required=True)
    cohort_eval.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cohort_eval.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cohort_eval.add_argument("--vocabulary", type=Path)
    cohort_eval.add_argument("--output-root", type=Path)
    cohort_eval.add_argument("--allow-missing", action="store_true")
    cohort_eval.add_argument("--no-write-cases", action="store_true")
    cohort_eval.add_argument("--no-write", action="store_true")
    cohort_eval.add_argument("--progress-interval-seconds", type=float)
    cohort_eval.add_argument(
        "--scored-event-type",
        action="append",
        dest="scored_event_types",
    )
    cohort_eval.add_argument(
        "--boundary-policy",
        choices=("strict_encounter", "matching_end", "any_encounter_end"),
    )

    compare_parser = subparsers.add_parser(
        "compare-encounters",
        help=(
            "Compare two or more persisted encounter-completion evaluations "
            "for the same frozen case."
        ),
    )
    compare_parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help=(
            "Encounter-completion evaluation directory. Repeat at least twice; "
            "the first input is the baseline."
        ),
    )
    compare_parser.add_argument(
        "--label",
        action="append",
        help=(
            "Optional label corresponding positionally to each --input. "
            "Repeat once per input."
        ),
    )
    compare_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    compare_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    compare_parser.add_argument("--output-root", type=Path)
    compare_parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print the comparison without writing report artifacts.",
    )

    compare_cohort_parser = subparsers.add_parser(
        "compare-cohorts",
        help=(
            "Compare two or more persisted evaluations of the same frozen "
            "encounter cohort."
        ),
    )
    compare_cohort_parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help=(
            "Cohort encounter-completion evaluation directory. Repeat at "
            "least twice; the first input is the baseline."
        ),
    )
    compare_cohort_parser.add_argument(
        "--label",
        action="append",
        help="Optional positional labels, one per --input.",
    )
    compare_cohort_parser.add_argument(
        "--project-root", type=Path, default=PROJECT_ROOT
    )
    compare_cohort_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    compare_cohort_parser.add_argument("--output-root", type=Path)
    compare_cohort_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Case-level bootstrap replicates for checkpoint CIs and paired deltas.",
    )
    compare_cohort_parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=1729,
        help="Deterministic seed for case-level bootstrap resampling.",
    )
    compare_cohort_parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Percentile bootstrap confidence level, e.g. 0.95.",
    )
    compare_cohort_parser.add_argument(
        "--token-loss-comparison",
        type=Path,
        help=(
            "Optional persisted token-loss comparison to embed in the SEEK Explorer."
        ),
    )
    compare_cohort_parser.add_argument(
        "--history-ablation-comparison",
        type=Path,
        help=(
            "Optional persisted history-ablation comparison to embed in the SEEK Explorer."
        ),
    )
    compare_cohort_parser.add_argument(
        "--forecast-calibration-comparison",
        type=Path,
        help=(
            "Optional persisted forecast-calibration comparison to embed in the SEEK Explorer."
        ),
    )
    compare_cohort_parser.add_argument("--no-write", action="store_true")

    token_loss_sample_parser = subparsers.add_parser(
        "build-token-loss-sample",
        help=(
            "Build and freeze a deterministic random sample of full packed "
            "windows for matched token-loss evaluation."
        ),
    )
    token_loss_sample_parser.add_argument("--name", required=True)
    token_loss_sample_parser.add_argument("--model-run", required=True)
    token_loss_sample_parser.add_argument(
        "--split", default="held_out", choices=("tuning", "held_out")
    )
    token_loss_sample_parser.add_argument(
        "--size",
        type=int,
        help="Number of full packed windows to freeze. Defaults to config.",
    )
    token_loss_sample_parser.add_argument(
        "--seed",
        type=int,
        help="Deterministic sampling seed. Defaults to config.",
    )
    token_loss_sample_parser.add_argument(
        "--project-root", type=Path, default=PROJECT_ROOT
    )
    token_loss_sample_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    token_loss_sample_parser.add_argument("--stream-root", type=Path)
    token_loss_sample_parser.add_argument("--output-root", type=Path)
    token_loss_sample_parser.add_argument("--skip-hash-verification", action="store_true")

    token_loss_parser = subparsers.add_parser(
        "token-loss",
        help=(
            "Evaluate next-token NLL on a frozen stream and decompose it into "
            "structural, contextual, and clinical token families."
        ),
    )
    token_loss_parser.add_argument("--model-run", required=True)
    token_loss_parser.add_argument(
        "--artifact",
        default="best",
        help=(
            "Saved artifact selector, e.g. best, final, latest, 1500, "
            "step_00001500, or an explicit artifact path."
        ),
    )
    token_loss_parser.add_argument(
        "--split", default="held_out", choices=("tuning", "held_out")
    )
    token_loss_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    token_loss_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    token_loss_parser.add_argument("--stream-root", type=Path)
    token_loss_parser.add_argument(
        "--sample",
        type=Path,
        help=(
            "Frozen token-loss sample directory or sample_manifest.json. "
            "When provided, exactly those packed windows are evaluated."
        ),
    )
    token_loss_parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "cuda", "mps")
    )
    token_loss_parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
    )
    token_loss_parser.add_argument(
        "--attention-implementation",
        default="auto",
        choices=("auto", "eager", "sdpa", "flash_attention_2"),
    )
    token_loss_parser.add_argument("--batch-size", type=int)
    token_loss_parser.add_argument(
        "--max-batches",
        type=int,
        help="Evaluate only the first N deterministic packed-stream batches.",
    )
    token_loss_parser.add_argument("--progress-every-batches", type=int)
    token_loss_parser.add_argument("--output-root", type=Path)
    token_loss_parser.add_argument("--skip-hash-verification", action="store_true")
    token_loss_parser.add_argument("--no-write", action="store_true")

    compare_token_loss_parser = subparsers.add_parser(
        "compare-token-loss",
        help="Compare token-loss decompositions across two or more checkpoints.",
    )
    compare_token_loss_parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Token-loss evaluation directory. Repeat at least twice.",
    )
    compare_token_loss_parser.add_argument(
        "--label",
        action="append",
        help="Optional positional labels, one per --input.",
    )
    compare_token_loss_parser.add_argument(
        "--project-root", type=Path, default=PROJECT_ROOT
    )
    compare_token_loss_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    compare_token_loss_parser.add_argument("--output-root", type=Path)
    compare_token_loss_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        help="Packed-window bootstrap replicates for NLL CIs and paired deltas. Defaults to config.",
    )
    compare_token_loss_parser.add_argument(
        "--bootstrap-seed",
        type=int,
        help="Deterministic seed for packed-window bootstrap resampling. Defaults to config.",
    )
    compare_token_loss_parser.add_argument(
        "--confidence-level",
        type=float,
        help="Percentile bootstrap confidence level, e.g. 0.95. Defaults to config.",
    )
    compare_token_loss_parser.add_argument("--no-write", action="store_true")

    history_sample = subparsers.add_parser(
        "build-history-ablation-sample",
        help=(
            "Freeze exact history-ablation prompts and immutable targets for "
            "matched checkpoint evaluation."
        ),
    )
    history_sample.add_argument("--name", required=True)
    history_sample.add_argument("--model-run", required=True)
    history_sample.add_argument("--cohort", type=Path, required=True)
    history_sample.add_argument(
        "--split", default="held_out", choices=("tuning", "held_out")
    )
    history_sample.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    history_sample.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    history_sample.add_argument("--tokenized-root", type=Path)
    history_sample.add_argument("--limit", type=int)
    history_sample.add_argument("--min-prior-encounters", type=int)
    history_sample.add_argument("--min-clinical-target-tokens", type=int)
    history_sample.add_argument("--recent-encounters", type=int)
    history_sample.add_argument("--donor-pool-size", type=int)
    history_sample.add_argument("--donor-seed", type=int)
    history_sample.add_argument("--wrong-history-donors", type=int)
    history_sample.add_argument("--donor-length-tolerance-fraction", type=float)
    history_sample.add_argument(
        "--condition", action="append", choices=HISTORY_CONDITIONS
    )
    history_sample.add_argument(
        "--history-depth", action="append", type=int,
        help="Add a controlled context containing the last N prior encounters. Repeat for a dose-response curve.",
    )
    history_sample.add_argument("--allow-unmatched-wrong-history", action="store_true")
    history_sample.add_argument("--output-root", type=Path)
    history_sample.add_argument("--skip-hash-verification", action="store_true")
    history_sample.add_argument("--progress-interval-seconds", type=float)

    history_inspect = subparsers.add_parser(
        "inspect-history-ablation",
        help=(
            "Construct paired patient-history ablation contexts without running "
            "model inference."
        ),
    )
    history_inspect.add_argument("--model-run", required=True)
    history_inspect.add_argument("--cohort", type=Path, required=True)
    history_inspect.add_argument(
        "--split", default="held_out", choices=("tuning", "held_out")
    )
    history_inspect.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    history_inspect.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    history_inspect.add_argument("--tokenized-root", type=Path)
    history_inspect.add_argument("--limit", type=int, default=2)
    history_inspect.add_argument(
        "--show-tail",
        type=int,
        default=12,
        help="Decode this many final prompt tokens for each inspected condition.",
    )
    history_inspect.add_argument("--min-prior-encounters", type=int)
    history_inspect.add_argument(
        "--min-clinical-target-tokens",
        type=int,
        help="Require at least this many clinical-content tokens in the immutable target.",
    )
    history_inspect.add_argument(
        "--show-target-tokens",
        type=int,
        default=24,
        help="Decode up to this many immutable target tokens per inspected case; 0 disables.",
    )
    history_inspect.add_argument("--recent-encounters", type=int)
    history_inspect.add_argument("--donor-pool-size", type=int)
    history_inspect.add_argument("--donor-seed", type=int)
    history_inspect.add_argument("--wrong-history-donors", type=int)
    history_inspect.add_argument("--donor-length-tolerance-fraction", type=float)
    history_inspect.add_argument(
        "--condition",
        action="append",
        choices=HISTORY_CONDITIONS,
        help="Repeat to inspect a subset of context conditions.",
    )
    history_inspect.add_argument(
        "--history-depth", action="append", type=int,
        help="Also inspect the last N prior encounters; repeat for multiple depths.",
    )
    history_inspect.add_argument(
        "--allow-unmatched-wrong-history", action="store_true"
    )
    history_inspect.add_argument("--skip-hash-verification", action="store_true")
    history_inspect.add_argument("--progress-interval-seconds", type=float)

    history_eval = subparsers.add_parser(
        "history-ablation",
        help=(
            "Score identical encounter targets under true, shortened, and "
            "wrong-patient history contexts."
        ),
    )
    history_eval.add_argument("--model-run", required=True)
    history_eval.add_argument("--artifact", default="best")
    history_eval.add_argument("--cohort", type=Path)
    history_eval.add_argument(
        "--sample",
        type=Path,
        help="Frozen history-ablation sample directory or sample_manifest.json.",
    )
    history_eval.add_argument(
        "--split", default="held_out", choices=("tuning", "held_out")
    )
    history_eval.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    history_eval.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    history_eval.add_argument("--tokenized-root", type=Path)
    history_eval.add_argument("--limit", type=int)
    history_eval.add_argument("--min-prior-encounters", type=int)
    history_eval.add_argument(
        "--min-clinical-target-tokens",
        type=int,
        help="Require at least this many clinical-content tokens in the immutable target.",
    )
    history_eval.add_argument("--recent-encounters", type=int)
    history_eval.add_argument("--donor-pool-size", type=int)
    history_eval.add_argument("--donor-seed", type=int)
    history_eval.add_argument("--wrong-history-donors", type=int)
    history_eval.add_argument("--donor-length-tolerance-fraction", type=float)
    history_eval.add_argument(
        "--condition",
        action="append",
        choices=HISTORY_CONDITIONS,
        help=(
            "Repeat to score a subset. true_history is always added as the "
            "reference condition."
        ),
    )
    history_eval.add_argument(
        "--history-depth", action="append", type=int,
        help="For non-frozen exploratory runs, add last-N-prior-encounter conditions.",
    )
    history_eval.add_argument("--allow-unmatched-wrong-history", action="store_true")
    history_eval.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "cuda", "mps")
    )
    history_eval.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
    )
    history_eval.add_argument(
        "--attention-implementation",
        default="auto",
        choices=("auto", "eager", "sdpa", "flash_attention_2"),
    )
    history_eval.add_argument("--bootstrap-samples", type=int)
    history_eval.add_argument("--bootstrap-seed", type=int)
    history_eval.add_argument("--confidence-level", type=float)
    history_eval.add_argument("--output-root", type=Path)
    history_eval.add_argument("--skip-hash-verification", action="store_true")
    history_eval.add_argument("--progress-interval-seconds", type=float)
    history_eval.add_argument("--no-write", action="store_true")

    refresh_history = subparsers.add_parser(
        "refresh-history-ablation",
        help=(
            "Recompute history summaries/audits from persisted scoring rows "
            "without model inference."
        ),
    )
    refresh_history.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Existing history-ablation evaluation directory or summary.json.",
    )
    refresh_history.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    refresh_history.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    refresh_history.add_argument("--output-root", type=Path)
    refresh_history.add_argument("--bootstrap-samples", type=int)
    refresh_history.add_argument("--bootstrap-seed", type=int)
    refresh_history.add_argument("--confidence-level", type=float)

    compare_history = subparsers.add_parser(
        "compare-history-ablation",
        help="Compare matched patient-history ablations across checkpoints.",
    )
    compare_history.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="History-ablation evaluation directory. Repeat at least twice.",
    )
    compare_history.add_argument(
        "--label", action="append", help="Optional positional labels, one per --input."
    )
    compare_history.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    compare_history.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    compare_history.add_argument("--output-root", type=Path)
    compare_history.add_argument("--bootstrap-samples", type=int)
    compare_history.add_argument("--bootstrap-seed", type=int)
    compare_history.add_argument("--confidence-level", type=float)
    compare_history.add_argument("--no-write", action="store_true")

    forecast = subparsers.add_parser(
        "forecast-calibration",
        help="Evaluate Monte Carlo rollout frequencies as calibrated clinical-event probabilities.",
    )
    forecast.add_argument(
        "--input", type=Path, required=True,
        help="Persisted summarize-cohort evaluation directory.",
    )
    forecast.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    forecast.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    forecast.add_argument("--output-root", type=Path)
    forecast.add_argument("--reliability-bins", type=int)
    forecast.add_argument("--bootstrap-samples", type=int)
    forecast.add_argument("--bootstrap-seed", type=int)
    forecast.add_argument("--confidence-level", type=float)
    forecast.add_argument("--progress-interval-seconds", type=float)
    forecast.add_argument("--no-write", action="store_true")

    compare_forecast = subparsers.add_parser(
        "compare-forecast-calibration",
        help="Compare rollout probability calibration across matched checkpoints.",
    )
    compare_forecast.add_argument("--input", type=Path, action="append", required=True)
    compare_forecast.add_argument("--label", action="append")
    compare_forecast.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    compare_forecast.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    compare_forecast.add_argument("--output-root", type=Path)
    compare_forecast.add_argument("--bootstrap-samples", type=int)
    compare_forecast.add_argument("--bootstrap-seed", type=int)
    compare_forecast.add_argument("--confidence-level", type=float)
    compare_forecast.add_argument("--progress-interval-seconds", type=float)
    compare_forecast.add_argument("--no-write", action="store_true")

    suite = subparsers.add_parser(
        "summarize-evaluation-suite",
        help="Validate cross-task evaluation contracts and write one harmonized headline summary.",
    )
    suite.add_argument(
        "--input", type=Path, action="append", required=True,
        help="Evaluation artifact directory containing evaluation_contract.json. Repeat for each task.",
    )
    suite.add_argument("--label", action="append", help="Optional label, one per --input.")
    suite.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    suite.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    suite.add_argument("--output-root", type=Path)
    suite.add_argument("--no-write", action="store_true")

    canonical = subparsers.add_parser(
        "canonicalize-cohort",
        help="Create the named SEEK Evaluation v1 encounter cohort from an existing frozen case list without resampling.",
    )
    canonical.add_argument("--source", type=Path, required=True)
    canonical.add_argument("--name", required=True)
    canonical.add_argument("--model-run", required=True)
    canonical.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    canonical.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    canonical.add_argument("--output-root", type=Path)

    future_cohort = subparsers.add_parser(
        "build-future-cohort",
        help="Build and freeze a task-specific next-encounter, short-horizon, or disease-risk cohort.",
    )
    future_cohort.add_argument("--name", required=True)
    future_cohort.add_argument("--task", required=True, choices=FUTURE_TASKS)
    future_cohort.add_argument("--model-run", required=True)
    future_cohort.add_argument("--split", default="held_out")
    future_cohort.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    future_cohort.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    future_cohort.add_argument("--tokenized-root", type=Path)
    future_cohort.add_argument("--meds-root", type=Path)
    future_cohort.add_argument("--size", type=int, required=True)
    future_cohort.add_argument("--candidate-subjects", type=int, required=True)
    future_cohort.add_argument("--seed", type=int, default=1729)
    future_cohort.add_argument("--min-prior-encounters", type=int, default=0)
    future_cohort.add_argument(
        "--next-encounter-selection-policy",
        choices=NEXT_ENCOUNTER_SELECTION_POLICIES,
        default="legacy_immediate_start_order_v1",
        help="Versioned next-encounter cohort-selection policy; ignored for other future tasks.",
    )
    future_cohort.add_argument("--horizon-days", type=int, action="append")
    future_cohort.add_argument("--outcome-name")
    future_cohort.add_argument("--outcome-code-prefix", action="append")
    future_cohort.add_argument("--outcome-exact-code", action="append")
    future_cohort.add_argument("--balance-encounter-types", action="store_true")
    future_cohort.add_argument("--allow-incomplete-max-horizon", action="store_true")
    future_cohort.add_argument("--output-root", type=Path)
    future_cohort.add_argument("--progress-interval-seconds", type=float)
    future_cohort.add_argument("--force", action="store_true", help="Rebuild an existing future cohort before the benchmark is sealed.")

    future_rollout = subparsers.add_parser(
        "run-future-rollouts",
        help="Generate frozen Monte Carlo future trajectories with sliding context and task-specific stopping.",
    )
    future_rollout.add_argument("--model-run", required=True)
    future_rollout.add_argument("--artifact", default="final")
    future_rollout.add_argument("--cohort", type=Path, required=True)
    future_rollout.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    future_rollout.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    future_rollout.add_argument("--num-rollouts", type=int, default=32)
    future_rollout.add_argument("--max-new-tokens", type=int, required=True, help="Total logical generation budget across sliding-context chunks.")
    future_rollout.add_argument("--chunk-new-tokens", type=int, default=128)
    future_rollout.add_argument("--temperature", type=float, default=1.0)
    future_rollout.add_argument("--top-p", type=float, default=1.0)
    future_rollout.add_argument("--top-k", type=int, default=0)
    future_rollout.add_argument("--base-seed", type=int, default=1729)
    sample_group = future_rollout.add_mutually_exclusive_group()
    sample_group.add_argument("--do-sample", dest="do_sample", action="store_true")
    sample_group.add_argument("--greedy", dest="do_sample", action="store_false")
    future_rollout.set_defaults(do_sample=True)
    future_rollout.add_argument("--repetition-penalty", type=float, default=1.0)
    future_rollout.add_argument("--context-policy", choices=("left", "error"), default="left")
    future_rollout.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    future_rollout.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    future_rollout.add_argument("--attention-implementation", default="auto", choices=("auto", "eager", "sdpa", "flash_attention_2"))
    future_rollout.add_argument("--limit", type=int)
    future_rollout.add_argument("--output-root", type=Path)
    future_rollout.add_argument("--skip-hash-verification", action="store_true")
    future_rollout.add_argument("--progress-interval-seconds", type=float)
    future_rollout.add_argument("--shard-count", type=int, default=1, help="Deterministically split (case, rollout) work across this many workers.")
    future_rollout.add_argument("--shard-index", type=int, default=0, help="Zero-based worker shard index.")
    partial_group = future_rollout.add_mutually_exclusive_group()
    partial_group.add_argument("--resume-partials", dest="resume_partials", action="store_true", help="Reuse compatible rollout records already persisted in this shard journal (default).")
    partial_group.add_argument("--no-resume-partials", dest="resume_partials", action="store_false", help="Refuse to reuse an existing partial shard.")
    future_rollout.set_defaults(resume_partials=True)
    future_rollout.add_argument("--restart-shard", action="store_true", help="Delete this shard's partial/finalized output before starting it again.")
    future_rollout.add_argument("--journal-fsync", action="store_true", help="fsync every completed rollout journal record; safer on abrupt power loss but slower.")

    merge_future = subparsers.add_parser(
        "merge-future-rollouts",
        help="Validate completeness/compatibility and merge independently generated future-rollout shards.",
    )
    merge_future.add_argument("--cohort", type=Path, required=True)
    merge_future.add_argument("--input-root", type=Path, required=True, help="Shared rollout root containing shards/.")
    merge_future.add_argument("--num-rollouts", type=int, required=True)
    merge_future.add_argument("--expected-shards", type=int, required=True)
    merge_future.add_argument("--limit", type=int)

    future_eval = subparsers.add_parser(
        "evaluate-future-forecast",
        help="Score persisted future trajectories for next-encounter, 30/90-day, or long-term disease-risk tasks.",
    )
    future_eval.add_argument("--cohort", type=Path, required=True)
    future_eval.add_argument("--rollouts", type=Path, required=True)
    future_eval.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    future_eval.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    future_eval.add_argument("--minimum-event-cases", type=int, default=5)
    future_eval.add_argument("--reliability-bins", type=int, default=10)
    future_eval.add_argument("--bootstrap-samples", type=int, default=2000)
    future_eval.add_argument("--bootstrap-seed", type=int, default=1729)
    future_eval.add_argument("--confidence-level", type=float, default=0.95)
    future_eval.add_argument("--output-root", type=Path)
    future_eval.add_argument("--progress-interval-seconds", type=float)
    future_eval.add_argument("--no-write", action="store_true")

    compare_future = subparsers.add_parser(
        "compare-future-forecasts",
        help="Compare matched future-forecast evaluations across checkpoints or models.",
    )
    compare_future.add_argument("--input", type=Path, action="append", required=True)
    compare_future.add_argument("--label", action="append")
    compare_future.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    compare_future.add_argument("--output-root", type=Path)
    compare_future.add_argument("--bootstrap-samples", type=int, default=2000)
    compare_future.add_argument("--bootstrap-seed", type=int, default=1729)
    compare_future.add_argument("--confidence-level", type=float, default=0.95)

    rollout_convergence = subparsers.add_parser(
        "rollout-convergence",
        help="Measure nested Monte Carlo convergence of current-encounter event probabilities.",
    )
    rollout_convergence.add_argument("--cohort", type=Path, required=True)
    rollout_convergence.add_argument("--inference-root", type=Path, required=True)
    rollout_convergence.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    rollout_convergence.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    rollout_convergence.add_argument("--vocabulary", type=Path)
    rollout_convergence.add_argument("--rollout-count", type=int, action="append", dest="rollout_counts")
    rollout_convergence.add_argument("--bootstrap-samples", type=int, default=2000)
    rollout_convergence.add_argument("--bootstrap-seed", type=int, default=1729)
    rollout_convergence.add_argument("--confidence-level", type=float, default=0.95)
    rollout_convergence.add_argument("--boundary-policy", default="strict_encounter", choices=("strict_encounter", "matching_end", "any_encounter_end"))
    rollout_convergence.add_argument("--scored-event-type", action="append", dest="scored_event_types")
    rollout_convergence.add_argument("--output-root", type=Path)
    rollout_convergence.add_argument("--limit", type=int)
    rollout_convergence.add_argument("--progress-interval-seconds", type=float)

    future_convergence = subparsers.add_parser(
        "future-rollout-convergence",
        help="Measure nested Monte Carlo convergence for persisted future forecasts without new generation.",
    )
    future_convergence.add_argument("--cohort", type=Path, required=True)
    future_convergence.add_argument("--rollouts", type=Path, required=True)
    future_convergence.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    future_convergence.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    future_convergence.add_argument("--rollout-count", type=int, action="append", dest="rollout_counts")
    future_convergence.add_argument("--minimum-event-cases", type=int, default=5)
    future_convergence.add_argument("--reliability-bins", type=int, default=10)
    future_convergence.add_argument("--bootstrap-samples", type=int, default=2000)
    future_convergence.add_argument("--bootstrap-seed", type=int, default=1729)
    future_convergence.add_argument("--confidence-level", type=float, default=0.95)
    future_convergence.add_argument("--output-root", type=Path)
    future_convergence.add_argument("--progress-interval-seconds", type=float)

    prepare_v1 = subparsers.add_parser(
        "prepare-evaluation-v1",
        help="Plan or execute the no-model-forward cohort preparation steps required before sealing SEEK Evaluation v1.",
    )
    prepare_v1.add_argument("--spec", type=Path, default=DEFAULT_BENCHMARK_SPEC)
    prepare_v1.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    prepare_v1.add_argument("--model-run", default="seek-t-full-8192-v1")
    prepare_v1.add_argument("--execute", action="store_true", help="Execute the preparation plan; otherwise print it only.")

    validate_v1 = subparsers.add_parser(
        "validate-evaluation-v1",
        help="Validate SEEK Evaluation v1 protocol and frozen inputs; optionally validate an existing benchmark lock.",
    )
    validate_v1.add_argument("--spec", type=Path, default=DEFAULT_BENCHMARK_SPEC)
    validate_v1.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    validate_v1.add_argument("--lock-root", type=Path)
    validate_v1.add_argument("--model-run", help="Optionally validate a trained T/S/M/L run against the locked vocabulary/tokenizer/context contract.")
    validate_v1.add_argument("--require-ready-to-lock", action="store_true")

    lock_v1 = subparsers.add_parser(
        "lock-evaluation-suite",
        help="Seal SEEK Evaluation v1 cohort/sample identities and reference token exposures after local validation.",
    )
    lock_v1.add_argument("--spec", type=Path, default=DEFAULT_BENCHMARK_SPEC)
    lock_v1.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    lock_v1.add_argument("--reference-model-run")
    lock_v1.add_argument("--output-root", type=Path)

    run_suite = subparsers.add_parser(
        "run-suite",
        help="Plan or execute the locked SEEK Evaluation v1 tasks for one model artifact.",
    )
    run_suite.add_argument("--spec", type=Path, default=DEFAULT_BENCHMARK_SPEC)
    run_suite.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    run_suite.add_argument("--model-run", required=True)
    run_suite.add_argument("--artifact", default="final")
    run_suite.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    run_suite.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda", "mps"))
    run_suite.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
    )
    run_suite.add_argument(
        "--attention-implementation",
        default="eager",
        choices=("auto", "eager", "sdpa", "flash_attention_2"),
    )
    run_suite.add_argument("--execute", action="store_true", help="Execute the plan; without this flag only print commands.")
    run_suite.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the durable suite run-state file at the first stage not recorded as completed.",
    )
    run_suite.add_argument(
        "--from-stage",
        choices=(
            "token_loss",
            "encounter_rollouts",
            "encounter_summary",
            "current_calibration",
            "current_rollout_convergence",
            "history",
            "next_encounter_rollouts",
            "next_encounter_evaluation",
            "next_encounter_rollout_convergence",
            "short_horizon_rollouts",
            "short_horizon_evaluation",
            "short_horizon_rollout_convergence",
            "disease_risk_rollouts",
            "disease_risk_evaluation",
            "disease_risk_rollout_convergence",
        ),
        help=(
            "Explicitly begin at this stage and preserve all earlier stages. Use once to bootstrap a run "
            "that began before durable stage checkpointing; subsequent failures should use --resume."
        ),
    )
    run_suite.add_argument("--lock-root", type=Path, help="Benchmark lock directory. Full mode validates this lock before planning/execution.")
    run_suite.add_argument("--allow-unlocked", action="store_true", help="Development escape hatch for full-mode planning before the v1 lock is sealed.")

    scaling = subparsers.add_parser(
        "compare-scaling",
        help="Compare the same frozen evaluation across SEEK model runs using tokens seen and parameter count.",
    )
    scaling.add_argument("--input", type=Path, action="append", required=True)
    scaling.add_argument("--label", action="append")
    scaling.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    scaling.add_argument("--output-root", type=Path, required=True)
    return parser


def _default_vocabulary(
    *,
    project_root: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> Path:
    run_name = str(manifest["run_name"])
    model_root = project_root / config["paths"]["model_root"]
    return model_root / run_name / "vocabulary.parquet"


def _default_output(
    *,
    project_root: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> Path:
    case_slug = str(manifest["evaluation_case_id"]).replace(":", "_")
    return (
        project_root
        / config["paths"]["output_root"]
        / str(manifest["run_name"])
        / str(manifest["artifact_name"])
        / case_slug
        / "encounter_completion"
    )




def _path_slug(value: Any) -> str:
    text = str(value).strip()
    return "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in text
    )


def _default_comparison_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    result: dict[str, Any],
) -> Path:
    summary = result["summary"]
    case_slug = _path_slug(summary["evaluation_case_id"])
    labels = [_path_slug(item["label"]) for item in summary["inputs"]]
    comparison_slug = "_vs_".join(labels)
    root = config["paths"].get(
        "comparison_output_root",
        str(Path(config["paths"]["output_root"]) / "comparisons"),
    )
    return project_root / root / case_slug / comparison_slug


def _default_cohort_comparison_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    result: dict[str, Any],
) -> Path:
    summary = result["summary"]
    labels = [_path_slug(item["label"]) for item in summary["inputs"]]
    comparison_slug = "_vs_".join(labels)
    root = config["paths"].get(
        "comparison_output_root",
        str(Path(config["paths"]["output_root"]) / "comparisons"),
    )
    return (
        project_root
        / root
        / "cohorts"
        / _path_slug(summary["cohort_name"])
        / comparison_slug
    )


def _configured_cohort_bins(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> tuple[TargetLengthBin, ...]:
    if getattr(args, "target_bin", None):
        bins = tuple(parse_target_length_bin(value) for value in args.target_bin)
    else:
        bins = tuple(
            TargetLengthBin(
                str(row["name"]),
                int(row["minimum"]),
                None if row.get("maximum") is None else int(row["maximum"]),
            )
            for row in config["cohorts"]["target_length_bins"]
        )
    names = [item.name for item in bins]
    if len(set(names)) != len(names):
        raise ValueError(f"Target-length bin names must be unique: {names}")
    return bins


def _print_cohort_build(manifest: dict[str, Any], *, output_root: Path) -> None:
    print("\n=== FROZEN ENCOUNTER COHORT ===")
    print(f"Name:             {manifest['name']}")
    print(f"Identity:         {manifest['cohort_identity']}")
    print(f"Cases:            {manifest['case_count']}")
    print(f"Subjects:         {manifest['subject_count']}")
    print(
        f"Scoreable cases:  {manifest.get('scoreable_case_count', 'NA')} / "
        f"{manifest['case_count']}"
    )
    print("\n=== STRATA ===")
    for stratum, count in manifest["stratum_counts"].items():
        print(f"{stratum:32s} {count:4d}")
    print(f"\nOutput: {output_root.resolve()}")


def _print_cohort_evaluation(result: dict[str, Any]) -> None:
    summary = result["summary"]
    overall = summary["overall"]
    micro = overall["micro"]
    print("\n=== COHORT EVALUATION ===")
    print(f"Cohort:           {summary['cohort_name']}")
    print(f"Model:            {summary.get('run_name')} / {summary.get('artifact_name')}")
    print(f"Cases:            {summary['evaluated_cases']} / {summary['cohort_cases']}")
    print(
        f"Scoreable cases:  {overall['scoreable_cases']} / {overall['cases']} | "
        f"defined F1: {overall['cases_with_defined_f1']} | "
        f"zero usable: {overall['cases_with_zero_usable_rollouts']}"
    )
    print(
        f"Usable rollouts:  {overall['usable_rollouts']} / "
        f"{overall['requested_rollouts']} "
        f"({_format_probability(overall['usable_fraction'])})"
    )
    print(
        f"Scoreable usable: {overall['scoreable_usable_rollouts']} / "
        f"{overall['scoreable_requested_rollouts']} "
        f"({_format_probability(overall['scoreable_usable_fraction'])})"
    )
    print(
        f"Closure accuracy: {_format_probability(overall['closure_accuracy'])}"
    )
    print(f"Valid events:     {_format_probability(overall['valid_event_fraction'])}")
    print(
        "Conditional P/R/F1: "
        f"{_format_metric(micro['precision'])} / "
        f"{_format_metric(micro['recall'])} / "
        f"{_format_metric(micro['f1'])}"
    )
    print(
        f"E2E macro F1:     "
        f"{_format_metric(overall['end_to_end_macro_case_f1'])}"
    )
    print(
        f"Task score:       "
        f"{_format_metric(overall['macro_task_score'])}"
    )
    print(
        f"Conditional macro: {_format_metric(overall['conditional_macro_case_f1'])}"
    )
    print("\n=== STRATIFIED METRICS ===")
    for row in result["stratum_metrics"]:
        print(
            f"{row['group_type']:20s} {row['group_value']:30s} "
            f"cases={row['cases']:3d} scoreable={row['scoreable_cases']:3d} "
            f"defined={row['cases_with_defined_f1']:3d} "
            f"usable={_format_probability(row['usable_fraction']):>6s} "
            f"closure={_format_probability(row['closure_accuracy']):>6s} "
            f"F1={_format_metric(row['micro_f1'])} "
            f"E2E={_format_metric(row['end_to_end_macro_case_f1'])} "
            f"task={_format_metric(row['macro_task_score'])}"
        )


def _default_cohort_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    name: str,
) -> Path:
    return project_root / config["paths"]["cohort_output_root"] / _path_slug(name)


def _default_cohort_evaluation_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    cohort_name: str,
    rollout_manifest: dict[str, Any],
) -> Path:
    return (
        project_root
        / config["paths"]["output_root"]
        / str(rollout_manifest["run_name"])
        / str(rollout_manifest["artifact_name"])
        / "cohorts"
        / _path_slug(cohort_name)
        / "encounter_completion"
    )


def _print_cohort_comparison_console(result: dict[str, Any]) -> None:
    summary = result["summary"]
    print("\n=== COHORT CHECKPOINT COMPARISON ===")
    print(f"Cohort:           {summary['cohort_name']}")
    print(f"Cases:            {summary['cohort_cases']}")
    print(f"Boundary policy:  {summary.get('boundary_policy')}")
    print(f"Baseline:         {summary['baseline_label']}")
    print("\n=== CHECKPOINT METRICS ===")
    heading = (
        f"{'LABEL':22s} {'STEP':>8s} {'USABLE':>10s} {'CLOSURE':>9s} "
        f"{'COND_MIC':>9s} {'E2E_F1':>8s} {'TASK':>8s} {'COND_F1':>8s} "
        f"{'ZERO':>6s}"
    )
    print(heading)
    print("-" * len(heading))
    for row in result["checkpoint_summary"]:
        usable = f"{row['usable_rollouts']}/{row['requested_rollouts']}"
        print(
            f"{str(row['label']):22.22s} "
            f"{str(row['artifact_step']):>8s} "
            f"{usable:>10s} "
            f"{_format_probability(row['closure_accuracy']):>9s} "
            f"{_format_metric(row['micro_f1']):>9s} "
            f"{_format_metric(row['end_to_end_macro_case_f1']):>8s} "
            f"{_format_metric(row['macro_task_score']):>8s} "
            f"{_format_metric(row['conditional_macro_case_f1']):>8s} "
            f"{row['cases_with_zero_usable_rollouts']:>6d}"
        )
    bootstrap_rows = result.get("checkpoint_bootstrap", [])
    if bootstrap_rows:
        print("\n=== CASE-LEVEL BOOTSTRAP CIs ===")
        for row in bootstrap_rows:
            if row["metric"] not in {
                "usable_fraction",
                "micro_f1",
                "end_to_end_macro_case_f1",
                "macro_task_score",
            }:
                continue
            print(
                f"{row['label']:22s} {row['metric']:30s} "
                f"{_format_metric(row['estimate'])} "
                f"[{_format_metric(row['ci_lower'])}, "
                f"{_format_metric(row['ci_upper'])}]"
            )

    delta_rows = result.get("paired_checkpoint_deltas", [])
    if delta_rows:
        print("\n=== PAIRED CHECKPOINT DELTAS ===")
        for row in delta_rows:
            if row["metric"] not in {
                "usable_fraction",
                "micro_f1",
                "end_to_end_macro_case_f1",
                "macro_task_score",
            }:
                continue
            print(
                f"{row['from_label']} -> {row['to_label']} "
                f"({row['comparison_scope']}) {row['metric']}: "
                f"{_format_metric(row['delta'])} "
                f"[{_format_metric(row['ci_lower'])}, "
                f"{_format_metric(row['ci_upper'])}]"
            )

    print("\n=== BASELINE STOP-REASON TRANSITIONS ===")
    for row in result["stop_reason_transitions"]:
        print(
            f"{row.get('baseline_label', summary['baseline_label'])} -> "
            f"{row['comparison_label']}: "
            f"{row['baseline_stop_reason']} -> "
            f"{row['comparison_stop_reason']} | "
            f"{row['paired_rollouts']} rollouts"
        )

    sequential_rows = result.get("sequential_stop_reason_transitions", [])
    if sequential_rows:
        print("\n=== SEQUENTIAL STOP-REASON TRANSITIONS ===")
        for row in sequential_rows:
            print(
                f"{row['from_label']} -> {row['to_label']}: "
                f"{row['from_stop_reason']} -> {row['to_stop_reason']} | "
                f"{row['paired_rollouts']} rollouts"
            )


def _print_comparison_console(result: dict[str, Any]) -> None:
    summary = result["summary"]
    case = summary["case"]
    print("\n=== CHECKPOINT COMPARISON ===")
    print(f"Case:             {summary['evaluation_case_id']}")
    print(f"Encounter ID:     {case.get('encounter_id')}")
    print(f"Encounter type:   {case.get('encounter_type')}")
    print(f"Boundary policy:  {summary.get('boundary_policy')}")
    print(f"Baseline:         {summary['baseline_label']}")

    print("\n=== CHECKPOINT METRICS ===")
    heading = (
        f"{'LABEL':22s} {'STEP':>8s} {'USABLE':>10s} {'VALID':>8s} "
        f"{'MICRO_F1':>9s} {'MEAN_F1':>8s} {'MED_TOK':>8s}"
    )
    print(heading)
    print("-" * len(heading))
    for row in result["checkpoint_summary"]:
        usable = f"{row['usable_rollouts']}/{row['requested_rollouts']}"
        print(
            f"{str(row['label']):22.22s} "
            f"{str(row['artifact_step']):>8s} "
            f"{usable:>10s} "
            f"{_format_probability(row['valid_event_fraction']):>8s} "
            f"{_format_metric(row['micro_f1']):>9s} "
            f"{_format_metric(row['mean_rollout_f1']):>8s} "
            f"{_format_metric(row['usable_median_tokens'], 1):>8s}"
        )

    print("\n=== PAIRED STOP-REASON TRANSITIONS ===")
    for row in result["stop_reason_transitions"]:
        print(
            f"{row['comparison_label']}: "
            f"{row['baseline_stop_reason']} -> "
            f"{row['comparison_stop_reason']} | "
            f"{row['paired_rollouts']} rollouts"
        )

    print("\n=== OBSERVED EVENT COVERAGE CHANGES ===")
    for row in result["observed_event_coverage_changes"]:
        print(
            f"{row['comparison_label']:22s} "
            f"{row['event_type']:16s} {row['code']:28s} "
            f"{_format_probability(row['baseline_probability'])} -> "
            f"{_format_probability(row['comparison_probability'])} "
            f"(delta {_format_probability(row['probability_change'])})"
        )

    changed = [
        row for row in result["paired_rollouts"]
        if row["usability_transition"] != "usable_to_usable"
        or row["baseline_stop_reason"] != row["comparison_stop_reason"]
    ]
    print("\n=== PAIRED USABILITY/STOP CHANGES ===")
    if not changed:
        print("No paired usability or stop-reason changes.")
    for row in changed:
        print(
            f"{row['comparison_label']}: seed {row['seed']} | "
            f"{row['usability_transition']} | "
            f"{row['baseline_stop_reason']} -> "
            f"{row['comparison_stop_reason']}"
        )


def _format_metric(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def _format_probability(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * float(value):.1f}%"


def _print_console(result: dict[str, Any], *, print_rollouts: int) -> None:
    summary = result["summary"]
    case = summary["case"]
    rollouts = summary["rollouts"]
    validity = summary["structural_validity"]
    metrics = summary["exact_event_metrics"]
    micro = metrics["micro"]

    print("\n=== SELECTED CASE ===")
    print(f"Case:             {summary['evaluation_case_id']}")
    print(f"Model:            {summary['run_name']} / {summary['artifact_name']}")
    print(f"Encounter index:  {case['encounter_index']}")
    print(f"Encounter ID:     {case['encounter_id']}")
    print(f"Encounter type:   {case['encounter_type']}")
    print(f"Cutoff time:      {case['cutoff_time']}")
    print(f"Observed end:     {case['target_end_time']}")
    print(f"Prompt tokens:    {case['logical_prompt_tokens']}")
    print(f"Observed tokens:  {case['observed_target_tokens']}")

    print("\n=== OBSERVED HIDDEN TOKENS ===")
    print(" ".join(result["observed_tokens"]))

    print("\n=== OBSERVED HIDDEN EVENTS ===")
    for row in result["observed_events"]:
        value = "" if row.get("value") is None else f" | {row['value']}"
        validity_text = "valid" if row.get("is_valid", True) else "INVALID"
        print(
            f"{str(row['event_type']):24s} "
            f"{row['code']}{value} [{validity_text}]"
        )

    counts = rollouts["evaluated_token_count"]
    usable_counts = rollouts["usable_token_count"]
    print("\n=== ROLLOUT SUMMARY ===")
    print(
        f"Policy: {summary['boundary_policy']} | "
        f"Usable: {rollouts['usable']} / {rollouts['requested']} | "
        f"task-bounded tokens min/median/mean/max: {counts['minimum']} / "
        f"{counts['median']} / {_format_metric(counts['mean'], 1)} / "
        f"{counts['maximum']} | "
        f"time: {rollouts['total_elapsed_seconds']:.2f}s"
    )
    print(
        f"Usable tokens min/median/mean/max: {usable_counts['minimum']} / "
        f"{usable_counts['median']} / "
        f"{_format_metric(usable_counts['mean'], 1)} / "
        f"{usable_counts['maximum']}"
    )
    print(
        f"Stop reasons: {rollouts['stop_reasons']} | "
        f"discarded after boundaries: "
        f"{rollouts['tokens_discarded_after_boundary']}"
    )

    print("\n=== STRUCTURAL VALIDITY ===")
    print(
        f"Valid events: {validity['valid_events']} / {validity['events']} "
        f"({_format_probability(validity['valid_event_fraction'])})"
    )
    print(
        f"Rollouts with errors: {validity['rollouts_with_errors']} / "
        f"{rollouts['requested']}"
    )
    if result["issue_summary"]:
        for row in result["issue_summary"]:
            print(
                f"  {row['severity']}: {row['code']} | "
                f"count={row['count']} | rollouts={row['affected_rollouts']}"
            )
    else:
        print("  No parse issues")

    print("\n=== EXACT CLINICAL-EVENT METRICS ===")
    print(
        f"Micro precision/recall/F1: "
        f"{_format_metric(micro['precision'])} / "
        f"{_format_metric(micro['recall'])} / "
        f"{_format_metric(micro['f1'])}"
    )
    print(
        f"Mean rollout precision/recall/F1: "
        f"{_format_metric(metrics['mean_rollout_precision'])} / "
        f"{_format_metric(metrics['mean_rollout_recall'])} / "
        f"{_format_metric(metrics['mean_rollout_f1'])}"
    )

    print("\n=== OBSERVED EVENT COVERAGE ===")
    for row in result["observed_event_coverage"]:
        probability = row["rollout_probability"]
        print(
            f"{row['event_type']:16s} {row['code']:28s} "
            f"{row['rollouts']:3d}/{rollouts['usable']:3d} "
            f"({_format_probability(probability)})"
        )

    print("\n=== MOST COMMON GENERATED CLINICAL EVENTS ===")
    for row in result["event_prevalence"][:40]:
        observed = " observed" if row["observed"] else ""
        print(
            f"{row['event_type']:16s} {row['code']:28s} "
            f"{row['rollouts']:3d}/{rollouts['usable']:3d} "
            f"({_format_probability(row['rollout_probability'])}){observed}"
        )

    if print_rollouts <= 0:
        return
    tokens = result["tokens_frame"]
    rollout_ids = (
        tokens.select("rollout_id")
        .unique()
        .sort("rollout_id")
        .get_column("rollout_id")
        .to_list()
    )
    print(f"\n=== FIRST {min(print_rollouts, len(rollout_ids))} ROLLOUTS ===")
    import polars as pl

    for rollout_id in rollout_ids[:print_rollouts]:
        sequence = (
            tokens.filter(pl.col("rollout_id") == rollout_id)
            .sort("generated_token_index")
            .get_column("token")
            .to_list()
        )
        print(f"\nRollout {rollout_id}:")
        print(" ".join(sequence))


def _default_token_loss_sample_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    name: str,
) -> Path:
    root = config["paths"].get(
        "token_loss_sample_output_root",
        str(Path(config["paths"]["output_root"]) / "token_loss_samples"),
    )
    return project_root / root / _path_slug(name)


def _default_token_loss_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    run_name: str,
    artifact_name: str,
    split: str,
    sample_name: str | None = None,
) -> Path:
    root = (
        project_root
        / config["paths"]["output_root"]
        / run_name
        / artifact_name
        / "token_loss"
        / split
    )
    return root if sample_name is None else root / _path_slug(sample_name)


def _default_token_loss_comparison_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    result: dict[str, Any],
) -> Path:
    labels = [_path_slug(item["label"]) for item in result["inputs"]]
    comparison_slug = "_vs_".join(labels)
    root = config["paths"].get(
        "comparison_output_root",
        str(Path(config["paths"]["output_root"]) / "comparisons"),
    )
    base = project_root / root / "token_loss" / _path_slug(result["run_name"])
    sample = result.get("token_loss_sample") or {}
    if sample.get("name"):
        base = base / _path_slug(str(sample["name"]))
    return base / comparison_slug


def _print_token_loss_console(result: dict[str, Any]) -> None:
    overall = result["overall"]
    composites = result["composites"]
    artifact = result["artifact"]
    print("\n=== TOKEN-LOSS DECOMPOSITION ===")
    print(f"Run:              {result['run_name']}")
    print(f"Artifact:         {artifact['name']} (step={artifact.get('step')})")
    print(f"Split:            {result['split']}")
    sample = result.get("token_loss_sample") or {}
    if sample.get("name"):
        print(f"Sample:           {sample['name']}")
        print(f"Sample identity:  {sample.get('identity')}")
    print(f"Target tokens:    {int(overall['target_count']):,}")
    print(f"Overall NLL/PPL:  {float(overall['mean_nll']):.6f} / {float(overall['perplexity']):.4f}")
    print("\n=== HEADLINE GROUPS ===")
    heading = f"{'GROUP':24s} {'TOKENS':>12s} {'FRACTION':>10s} {'NLL':>10s} {'PPL':>10s} {'NLL CONTRIB':>12s}"
    print(heading)
    print("-" * len(heading))
    for name in ("structural_scaffolding", "clinical_content", "non_structural"):
        row = composites[name]
        nll = "NA" if row["mean_nll"] is None else f"{float(row['mean_nll']):.4f}"
        ppl = "NA" if row["perplexity"] is None else f"{float(row['perplexity']):.3f}"
        print(
            f"{name:24s} {int(row['target_count']):12,d} "
            f"{100.0 * float(row['target_fraction']):9.2f}% {nll:>10s} {ppl:>10s} "
            f"{float(row['overall_nll_contribution']):12.4f}"
        )
    print("\n=== EVALUATION ROLES ===")
    for row in result["role_metrics"]:
        nll = "NA" if row["mean_nll"] is None else f"{float(row['mean_nll']):.4f}"
        print(
            f"{row['role']:24s} targets={int(row['target_count']):10,d} "
            f"fraction={100.0 * float(row['target_fraction']):6.2f}% NLL={nll}"
        )


def _print_token_loss_comparison_console(result: dict[str, Any]) -> None:
    headline = result["baseline_to_latest"]
    print("\n=== TOKEN-LOSS CHECKPOINT COMPARISON ===")
    print(f"Run:              {result['run_name']}")
    print(f"Split:            {result['split']}")
    print(f"Target tokens:    {int(result['target_count']):,}")
    sample = result.get("token_loss_sample") or {}
    if sample.get("name"):
        print(f"Sample:           {sample['name']}")
        print(f"Sample identity:  {sample.get('identity')}")
    print(f"Baseline:         {result['baseline_label']}")
    print(f"Latest:           {result['latest_label']}")
    print("\n=== CHECKPOINT METRICS ===")
    heading = f"{'LABEL':22s} {'STEP':>8s} {'OVERALL':>10s} {'PPL':>9s} {'STRUCT':>10s} {'CLINICAL':>10s} {'ENC_CTX':>10s}"
    print(heading)
    print("-" * len(heading))
    for row in result["checkpoint_summary"]:
        values = {
            key: ("NA" if row[key] is None else f"{float(row[key]):.4f}")
            for key in ("overall_nll", "overall_perplexity", "structural_nll", "clinical_nll", "encounter_context_nll")
        }
        print(
            f"{str(row['label']):22.22s} {str(row.get('artifact_step')):>8s} "
            f"{values['overall_nll']:>10s} {values['overall_perplexity']:>9s} "
            f"{values['structural_nll']:>10s} {values['clinical_nll']:>10s} "
            f"{values['encounter_context_nll']:>10s}"
        )

    bootstrap_rows = result.get("checkpoint_bootstrap", [])
    if bootstrap_rows:
        print("\n=== PACKED-WINDOW BOOTSTRAP CIs ===")
        for row in bootstrap_rows:
            print(
                f"{row['label']:22s} {row['metric']:24s} "
                f"{_format_metric(row['estimate'])} "
                f"[{_format_metric(row['ci_lower'])}, {_format_metric(row['ci_upper'])}]"
            )

    delta_rows = result.get("paired_checkpoint_deltas", [])
    if delta_rows:
        print("\n=== PAIRED NLL IMPROVEMENTS ===")
        for row in delta_rows:
            print(
                f"{row['from_label']} -> {row['to_label']} "
                f"({row['comparison_scope']}) {row['metric']}: "
                f"{_format_metric(row['nll_improvement'])} "
                f"[{_format_metric(row['ci_lower'])}, {_format_metric(row['ci_upper'])}]"
            )

    share_rows = result.get("structural_share_bootstrap", [])
    if share_rows:
        print("\n=== STRUCTURAL SHARE OF NLL IMPROVEMENT ===")
        for row in share_rows:
            estimate = row.get("estimate")
            lower = row.get("ci_lower")
            upper = row.get("ci_upper")
            estimate_text = "NA" if estimate is None else f"{100.0 * float(estimate):.2f}%"
            ci_text = (
                "NA"
                if lower is None or upper is None
                else f"[{100.0 * float(lower):.2f}%, {100.0 * float(upper):.2f}%]"
            )
            print(
                f"{row['from_label']} -> {row['to_label']} "
                f"({row['comparison_scope']}): {estimate_text} {ci_text}"
            )

    fraction = headline["fraction_of_total_nll_improvement_from_structural_scaffolding"]
    print("\n=== BASELINE → LATEST ===")
    print(
        "Overall NLL improvement: "
        f"{float(headline['overall_nll_improvement']):.6f}"
    )
    if fraction is None:
        print("Structural share: undefined (overall NLL did not improve)")
    else:
        line = (
            "Structural share of total NLL improvement: "
            f"{100.0 * float(fraction):.2f}%"
        )
        lower = headline.get("structural_share_ci_lower")
        upper = headline.get("structural_share_ci_upper")
        if lower is not None and upper is not None:
            line += f" [{100.0 * float(lower):.2f}%, {100.0 * float(upper):.2f}%]"
        print(line)


def _history_defaults(config: dict[str, Any]) -> dict[str, Any]:
    return dict(config.get("history_ablation", {}))


def _history_tokenized_root(
    *,
    project_root: Path,
    config: dict[str, Any],
    dataset_size: str,
    override: Path | None,
) -> Path:
    if override is not None:
        return override.resolve()
    return (
        project_root / config["paths"]["tokenized_root"] / dataset_size
    ).resolve()


def _default_history_ablation_output(
    *,
    project_root: Path,
    config: dict[str, Any],
    run_name: str,
    artifact_name: str,
    cohort_name: str,
    sample_name: str | None = None,
) -> Path:
    root = (
        project_root
        / config["paths"]["output_root"]
        / run_name
        / artifact_name
        / "cohorts"
        / _path_slug(cohort_name)
        / "history_ablation"
    )
    return root if not sample_name else root / _path_slug(sample_name)


def _default_history_ablation_sample_output(
    *, project_root: Path, config: dict[str, Any], name: str
) -> Path:
    root = config["paths"].get(
        "history_ablation_sample_output_root",
        str(Path(config["paths"]["output_root"]) / "history_ablation_samples"),
    )
    return project_root / root / _path_slug(name)


def _default_history_ablation_comparison_output(
    *, project_root: Path, config: dict[str, Any], result: dict[str, Any]
) -> Path:
    labels = [_path_slug(item["label"]) for item in result["inputs"]]
    comparison_slug = "_vs_".join(labels)
    root = config["paths"].get(
        "comparison_output_root",
        str(Path(config["paths"]["output_root"]) / "comparisons"),
    )
    sample = result.get("history_ablation_sample") or {}
    sample_slug = _path_slug(sample.get("name") or "unfrozen")
    return (
        project_root
        / root
        / "history_ablation"
        / _path_slug(result.get("run_name") or "run")
        / _path_slug((result.get("cohort") or {}).get("name") or "cohort")
        / sample_slug
        / comparison_slug
    )


def _print_history_contexts(
    *,
    contexts: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    limit: int | None = None,
) -> None:
    print("\n=== HISTORY-ABLATION CONTEXTS ===")
    heading = (
        f"{'CASE':34s} {'CONDITION':22s} {'V':>2s} {'PROMPT':>7s} {'CORE':>6s} "
        f"{'BRIDGE':>6s} {'TARGET':>6s} {'DONOR':>18s} {'TOL':>5s}"
    )
    print(heading)
    print("-" * len(heading))
    displayed = contexts if limit is None else contexts[: max(0, int(limit))]
    for row in displayed:
        donor = "" if row.get("donor_subject_id") is None else str(row["donor_subject_id"])
        within = row.get("wrong_history_within_tolerance")
        if within is None:
            within = row.get("wrong_history_length_matched")
        match_text = "" if within is None else ("yes" if within else "no")
        variant = int(row.get("context_variant") or 0) + 1 if row.get("donor_subject_id") is not None else 0
        core = int(row.get("effective_prior_history_core_token_count") or 0)
        bridge = int(row.get("target_bridge_token_count") or 0)
        print(
            f"{str(row['evaluation_case_id']):34.34s} "
            f"{str(row['condition']):22.22s} "
            f"{variant:2d} {int(row['prompt_token_count']):7d} {core:6d} {bridge:6d} "
            f"{int(row['target_token_count']):6d} {donor:>18.18s} {match_text:>5s}"
        )
    if limit is not None and len(contexts) > len(displayed):
        print(
            f"... {len(contexts) - len(displayed):,} additional contexts omitted; "
            "see case_contexts.parquet"
        )


def _print_history_ablation_console(result: dict[str, Any]) -> None:
    artifact = result["artifact"]
    print("\n=== PATIENT-HISTORY ABLATION ===")
    print(f"Run:              {result['run_name']}")
    print(f"Artifact:         {artifact['name']} (step={artifact.get('step')})")
    print(f"Cohort:           {result['cohort']['name']}")
    print(f"Cases:            {result['cohort']['case_count']}")
    print(f"Conditions:       {', '.join(result['conditions'])}")
    _print_history_contexts(contexts=tuple(result["case_contexts"]), limit=18)

    print("\n=== CLINICAL-TARGET NLL ===")
    rows = [
        row
        for row in result["condition_summary"]
        if row["group_type"] == "composite"
        and row["group_value"] == "clinical_content"
    ]
    for row in rows:
        estimate = _format_metric(row.get("mean_nll"), 6)
        lower = _format_metric(row.get("ci_lower"), 6)
        upper = _format_metric(row.get("ci_upper"), 6)
        macro = _format_metric(row.get("macro_mean_nll"), 6)
        macro_lower = _format_metric(row.get("macro_ci_lower"), 6)
        macro_upper = _format_metric(row.get("macro_ci_upper"), 6)
        print(
            f"{row['condition']:24s} token-weighted={estimate} [{lower}, {upper}] "
            f"case-macro={macro} [{macro_lower}, {macro_upper}]"
        )

    print("\n=== CLINICAL NLL PENALTY VS TRUE HISTORY ===")
    deltas = [
        row
        for row in result["paired_condition_deltas"]
        if row["group_type"] == "composite"
        and row["group_value"] == "clinical_content"
    ]
    for row in deltas:
        estimate = _format_metric(row.get("nll_penalty"), 6)
        lower = _format_metric(row.get("ci_lower"), 6)
        upper = _format_metric(row.get("ci_upper"), 6)
        macro = _format_metric(row.get("macro_nll_penalty"), 6)
        macro_lower = _format_metric(row.get("macro_ci_lower"), 6)
        macro_upper = _format_metric(row.get("macro_ci_upper"), 6)
        print(
            f"{row['ablated_condition']:24s} token-weighted={estimate} "
            f"[{lower}, {upper}] case-macro={macro} "
            f"[{macro_lower}, {macro_upper}]"
        )

    family_rows = [
        row
        for row in result["paired_condition_deltas"]
        if row["group_type"] == "family"
        and row["group_value"] in {
            "diagnosis", "medication", "procedure", "numeric_lab", "quantile"
        }
        and row.get("nll_penalty") is not None
    ]
    if family_rows:
        print("\n=== CLINICAL-FAMILY NLL PENALTY VS TRUE HISTORY ===")
        print(
            f"{'FAMILY':16s} {'ABLATION':24s} {'TOKENS':>8s} "
            f"{'TOKEN-WTD':>10s} {'CASE-MACRO':>10s}"
        )
        print("-" * 74)
        summary_lookup = {
            (row["condition"], row["group_type"], row["group_value"]): row
            for row in result["condition_summary"]
        }
        for row in family_rows:
            source = summary_lookup.get(
                (row["ablated_condition"], row["group_type"], row["group_value"]), {}
            )
            estimate = _format_metric(row.get("nll_penalty"), 6)
            macro = _format_metric(row.get("macro_nll_penalty"), 6)
            count = int(source.get("target_count") or 0)
            print(
                f"{str(row['group_value']):16.16s} "
                f"{str(row['ablated_condition']):24.24s} "
                f"{count:8d} {estimate:>10s} {macro:>10s}"
            )

    depth_rows = result.get("history_depth_response", [])
    if depth_rows:
        print("\n=== HISTORY-DEPTH DOSE RESPONSE ===")
        print(f"{'PRIOR ENCS':>10s} {'CONDITION':22s} {'CLIN NLL':>10s} {'PENALTY':>10s} {'MEAN N':>10s}")
        print("-" * 70)
        for row in depth_rows:
            print(
                f"{str(row['depth_label']):>10s} {str(row['condition']):22.22s} "
                f"{_format_metric(row.get('mean_nll'), 6):>10s} "
                f"{_format_metric(row.get('nll_penalty_vs_full'), 6):>10s} "
                f"{_format_metric(row.get('mean_prior_encounters_included'), 2):>10s}"
            )

    if result.get("effect_summary"):
        print("\n=== EXPLICIT HISTORY EFFECTS ===")
        for row in result["effect_summary"]:
            print(
                f"{str(row['effect_name']):28s} "
                f"{_format_metric(row.get('effect'), 6)} "
                f"[{_format_metric(row.get('ci_lower'), 6)}, "
                f"{_format_metric(row.get('ci_upper'), 6)}] "
                f"positive-cases={_format_metric(row.get('positive_case_fraction'), 3)}"
            )
    true_audit = next(
        (row for row in result.get("context_audit", []) if row.get("condition") == "true_history"),
        None,
    )
    if true_audit is not None:
        print("\n=== TRUE-HISTORY CONTEXT AUDIT ===")
        print(
            f"Context-limit cases: {float(true_audit.get('context_limit_hit_case_fraction') or 0.0):.1%}"
        )
        print(
            f"Left-truncated cases:{float(true_audit.get('left_truncated_case_fraction') or 0.0):.1%}"
        )
    if result.get("scoring_elapsed_seconds") is not None:
        print(
            "\nScoring runtime:   "
            f"{float(result['scoring_elapsed_seconds']):.1f}s "
            f"({float(result.get('scoring_contexts_per_second') or 0.0):.3f} contexts/s)"
        )


def _print_history_refresh_console(result: dict[str, Any]) -> None:
    print("\n=== REFRESHED HISTORY-ABLATION DERIVED REPORTS ===")
    print(f"Run:              {result.get('run_name')}")
    print(f"Artifact:         {(result.get('artifact') or {}).get('name')}")
    print(f"Cases:            {(result.get('cohort') or {}).get('case_count')}")
    print("Model forwards:   none")
    print(
        "Bootstrap:        "
        f"{int(result.get('bootstrap_samples') or 0):,} paired-case resamples; "
        f"seed={result.get('bootstrap_seed')}; "
        f"confidence={float(result.get('confidence_level') or 0.0):.1%}"
    )
    print("\n=== EXPLICIT HISTORY EFFECTS ===")
    for row in result.get("effect_summary", []):
        print(
            f"{str(row['effect_name']):28s} "
            f"{_format_metric(row.get('effect'), 6)} "
            f"[{_format_metric(row.get('ci_lower'), 6)}, "
            f"{_format_metric(row.get('ci_upper'), 6)}] "
            f"positive-cases={_format_metric(row.get('positive_case_fraction'), 3)}"
        )
    true_audit = next(
        (row for row in result.get("context_audit", []) if row.get("condition") == "true_history"),
        None,
    )
    if true_audit is not None:
        print("\n=== TRUE-HISTORY CONTEXT AUDIT ===")
        print(
            f"Context-limit cases: {float(true_audit.get('context_limit_hit_case_fraction') or 0.0):.1%}"
        )
        print(
            f"Left-truncated cases:{float(true_audit.get('left_truncated_case_fraction') or 0.0):.1%}"
        )
        print(
            f"Max truncated tokens:{int(true_audit.get('max_left_truncated_history_tokens') or 0):,}"
        )
    donor = next(
        (
            row for row in result.get("wrong_history_donor_robustness", [])
            if row.get("group_type") == "composite"
            and row.get("group_value") == "clinical_content"
        ),
        None,
    )
    if donor is not None:
        print("\n=== WRONG-HISTORY DONOR ROBUSTNESS ===")
        print(
            f"Clinical donor NLL SD: mean={float(donor['mean_donor_nll_sd']):.4f}, "
            f"p90={float(donor['p90_donor_nll_sd']):.4f}, "
            f"max={float(donor['max_donor_nll_sd']):.4f}"
        )


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)

    if args.command == "canonicalize-cohort":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        run_root = resolve_run_root(project_root / config["paths"]["model_root"], args.model_run)
        metadata = load_run_metadata(run_root)
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else (project_root / config["paths"].get("cohort_output_root", "reports/evaluation/cohorts") / args.name).resolve()
        )
        manifest = canonicalize_encounter_cohort(
            source=args.source.resolve(), output_root=output_root, name=args.name,
            vocabulary_path=metadata.vocabulary_path,
            tokenizer_manifest_path=run_root / "tokenizer_manifest.json",
        )
        _print_cohort_build(manifest, output_root=output_root)
        print(f"Canonicalized from: {manifest['parameters'].get('canonicalized_from_name')} ({manifest['parameters'].get('canonicalized_from_identity')})")
        return

    if args.command == "build-future-cohort":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        output_root = args.output_root.resolve() if args.output_root is not None else (project_root / config["paths"].get("future_cohort_output_root", "reports/evaluation/future_cohorts") / args.name).resolve()
        existing_manifest = output_root / "future_cohort_manifest.json"
        if existing_manifest.exists() and not args.force:
            existing = normalize_future_cohort_audit_fields(
                json.loads(existing_manifest.read_text(encoding="utf-8"))
            )
            expected = {
                "task": args.task,
                "split": args.split,
                "target_size": args.size,
                "candidate_subjects": args.candidate_subjects,
                "seed": args.seed,
                "minimum_prior_encounters": args.min_prior_encounters,
                "horizons_days": sorted(args.horizon_days or []),
                "outcome_name": args.outcome_name,
                "outcome_code_prefixes": list(args.outcome_code_prefix or []),
                "outcome_exact_codes": list(args.outcome_exact_code or []),
                "balance_encounter_types": bool(args.balance_encounter_types),
                "require_max_horizon_ascertainment": not args.allow_incomplete_max_horizon,
            }
            if (
                args.task == "next_encounter"
                and args.next_encounter_selection_policy != "legacy_immediate_start_order_v1"
            ):
                expected["next_encounter_selection_policy"] = args.next_encounter_selection_policy
            if existing.get("name") == args.name and all((existing.get("parameters") or {}).get(k) == v for k, v in expected.items()):
                migrated = migrate_future_cohort_audit_metadata(output_root)
                print("\n=== EXISTING FROZEN FUTURE FORECAST COHORT ===")
                print(f"Name:             {existing['name']}")
                print(f"Task:             {existing['task']}")
                print(f"Identity:         {existing['cohort_identity']}")
                print("Requested construction contract matches; no rebuild performed.")
                if migrated:
                    print("Audit metadata:    migrated to candidate-index/subject exclusion labels")
                return
            raise ValueError(
                f"Future cohort already exists with a different construction contract: {output_root}. "
                "Use a new versioned name after the benchmark is locked, or --force only during pre-lock local development."
            )
        run_root = resolve_run_root(project_root / config["paths"]["model_root"], args.model_run)
        metadata = load_run_metadata(run_root)
        vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
        tokenized_root = args.tokenized_root.resolve() if args.tokenized_root is not None else (project_root / config["paths"]["tokenized_root"] / metadata.dataset_size).resolve()
        meds_root = args.meds_root.resolve() if args.meds_root is not None else (project_root / config["paths"]["meds_root"] / metadata.dataset_size).resolve()
        progress = ProgressReporter(f"future-cohort/{args.task}", heartbeat_seconds=_progress_interval(args, config))
        result = build_future_forecast_cohort(
            name=args.name, task=args.task, tokenized_root=tokenized_root, meds_root=meds_root, split=args.split,
            vocabulary=vocabulary, vocabulary_path=metadata.vocabulary_path, tokenizer_manifest_path=run_root / "tokenizer_manifest.json",
            target_size=args.size, candidate_subjects=args.candidate_subjects, seed=args.seed,
            minimum_prior_encounters=args.min_prior_encounters, horizons_days=args.horizon_days or (),
            outcome_name=args.outcome_name, outcome_code_prefixes=args.outcome_code_prefix or (),
            outcome_exact_codes=args.outcome_exact_code or (), balance_encounter_types=args.balance_encounter_types,
            require_max_horizon_ascertainment=not args.allow_incomplete_max_horizon,
            next_encounter_selection_policy=args.next_encounter_selection_policy, progress=progress,
        )
        files = write_future_forecast_cohort(result, output_root)
        print("\n=== FROZEN FUTURE FORECAST COHORT ===")
        print(f"Name:             {result['name']}")
        print(f"Task:             {result['task']}")
        print(f"Identity:         {result['cohort_identity']}")
        print(f"Cases/subjects:   {result['case_count']} / {result['subject_count']}")
        print(f"Eligible subjects:{result['eligible_subject_count']}")
        print(f"Index enc types:  {result.get('index_encounter_type_counts') or {}}")
        if result.get("horizon_status_counts"):
            print(f"Horizon status:   {result['horizon_status_counts']}")
        if result.get("horizon_label_counts"):
            print(f"Horizon labels:   {result['horizon_label_counts']}")
        if result.get("clinical_event_family_case_coverage"):
            print(f"Family coverage:  {result['clinical_event_family_case_coverage']}")
        candidate_exclusions = result.get("candidate_index_exclusion_counts") or {}
        subject_exclusions = result.get("subject_exclusion_counts") or {}
        if candidate_exclusions:
            print(f"Candidate-index exclusions: {candidate_exclusions}")
        if subject_exclusions:
            print(f"Subject exclusions:         {subject_exclusions}")
        print(f"Manifest:         {files['manifest']}")
        return

    if args.command == "run-future-rollouts":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        model_root = project_root / config["paths"]["model_root"]
        bundle = load_model_bundle(
            model_root=model_root, run=args.model_run, artifact=args.artifact, device=args.device,
            dtype=args.dtype, attention_implementation=args.attention_implementation,
            verify_hashes=not args.skip_hash_verification,
        )
        sampling = RolloutSamplingConfig(
            num_rollouts=args.num_rollouts, max_new_tokens=args.max_new_tokens, do_sample=bool(args.do_sample),
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, repetition_penalty=args.repetition_penalty,
            base_seed=args.base_seed, context_policy=args.context_policy, include_token_log_probabilities=False,
        )
        cohort_root = args.cohort.resolve()
        cohort_manifest, _, _ = load_future_forecast_cohort(cohort_root)
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else (
                project_root / "reports" / "inference" / bundle.run_name / bundle.artifact.name
                / "future" / str(cohort_manifest["name"])
            ).resolve()
        )
        progress = ProgressReporter("future-rollout", heartbeat_seconds=_progress_interval(args, config))
        result = run_future_forecast_rollouts(
            bundle=bundle, cohort_root=cohort_root, sampling=sampling,
            chunk_new_tokens=args.chunk_new_tokens, limit=args.limit, progress=progress,
            output_root=output_root, shard_count=args.shard_count, shard_index=args.shard_index,
            resume_partials=bool(args.resume_partials), restart_shard=bool(args.restart_shard),
            journal_fsync=bool(args.journal_fsync),
        )
        shard_root = future_rollout_shard_root(
            output_root, shard_count=args.shard_count, shard_index=args.shard_index
        )
        files = write_future_forecast_rollouts(result, shard_root)
        print("\n=== FUTURE FORECAST ROLLOUT SHARD ===")
        print(f"Task:             {result['task']}")
        print(f"Run/artifact:     {result['run_name']} / {result['artifact_name']}")
        print(f"Shard:            {args.shard_index + 1}/{args.shard_count}")
        print(f"Assigned:         {(result.get('work') or {}).get('assigned_rollouts')}")
        print(f"Persisted:        {len(result['rollouts'])}")
        print(f"Runtime:          {result['runtime_seconds']:.1f}s")
        print(f"Manifest:         {files['manifest']}")
        if args.shard_count == 1:
            merged = merge_future_forecast_rollout_shards(
                cohort_root=cohort_root, input_root=output_root,
                expected_num_rollouts=args.num_rollouts, expected_shards=1, limit=args.limit,
            )
            print(f"Canonical merged: {merged['manifest']}")
        else:
            print("Merge required after every shard completes:")
            print(
                f"  {sys.executable} {Path(__file__).resolve()} merge-future-rollouts "
                f"--cohort {cohort_root} --input-root {output_root} "
                f"--num-rollouts {args.num_rollouts} --expected-shards {args.shard_count}"
            )
        return

    if args.command == "merge-future-rollouts":
        merged = merge_future_forecast_rollout_shards(
            cohort_root=args.cohort.resolve(), input_root=args.input_root.resolve(),
            expected_num_rollouts=args.num_rollouts, expected_shards=args.expected_shards,
            limit=args.limit,
        )
        print("\n=== MERGED FUTURE FORECAST ROLLOUTS ===")
        print(f"Shards:           {merged['shard_count']}")
        print(f"Rollouts:         {merged['rollout_count']}")
        print(f"Events:           {merged['event_count']}")
        print(f"Manifest:         {merged['manifest']}")
        return

    if args.command == "evaluate-future-forecast":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        progress = ProgressReporter("future-evaluation", heartbeat_seconds=_progress_interval(args, config))
        result = evaluate_future_forecast(
            cohort_root=args.cohort.resolve(), rollout_root=args.rollouts.resolve(),
            minimum_event_cases=args.minimum_event_cases, reliability_bins=args.reliability_bins,
            bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed,
            confidence_level=args.confidence_level, progress=progress,
        )
        print("\n=== FUTURE FORECAST EVALUATION ===")
        print(f"Task:             {result['task']}")
        print(f"Run/artifact:     {result.get('run_name')} / {result.get('artifact_name')}")
        print(f"Cohort:           {(result.get('cohort') or {}).get('name')}")
        print(f"Evaluated cases:  {(result.get('cohort') or {}).get('evaluated_case_count')}")
        diagnostics = result.get("rollout_diagnostics") or {}
        print(f"Stop reasons:     {diagnostics.get('stop_reason_counts')}")
        print(f"Max-token cap:    {float(diagnostics.get('max_new_tokens_fraction') or 0.0):.1%} of rollouts")
        for coverage in result.get("rollout_coverage", []):
            label = "next" if coverage.get("horizon_days") is None else f"{coverage.get('horizon_days')}d"
            print(f"Coverage {label:>5s}:   {float(coverage.get('usable_fraction') or 0.0):.1%}")
        for row in result.get("summary_rows", []):
            brier = row.get("brier_score")
            if brier is None:
                continue
            print(
                f"{str(row.get('probability_mode')):20s} {str(row.get('group_type')):28s} "
                f"h={str(row.get('horizon_days') or 'next'):>5s} Brier={float(brier):.5f} "
                f"skill={row.get('brier_skill_score')} AUROC={row.get('auroc')} AUPRC={row.get('auprc')}"
            )
        if args.no_write:
            return
        if args.output_root is not None:
            output_root = args.output_root.resolve()
        else:
            artifact_name = str(result.get("artifact_name"))
            output_root = (project_root / "reports" / "evaluation" / str(result.get("run_name")) / artifact_name / "future" / str((result.get("cohort") or {}).get("name"))).resolve()
        vocabulary_sha = None
        try:
            run_root = resolve_run_root(project_root / config["paths"]["model_root"], str(result.get("run_name")))
            vocabulary_sha = sha256_file(load_run_metadata(run_root).vocabulary_path)
        except Exception:
            pass
        files = write_future_forecast_evaluation(result, output_root, vocabulary_sha256=vocabulary_sha)
        print("\n=== WRITTEN FUTURE FORECAST REPORTS ===")
        for name, path in sorted(files.items()): print(f"{name}: {path}")
        return

    if args.command == "compare-future-forecasts":
        if len(args.input) < 2:
            raise ValueError("compare-future-forecasts requires at least two --input values")
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError("Provide exactly one --label per --input")
        labels = args.label or [None] * len(args.input)
        evaluations = [load_future_forecast_evaluation(path, label=label) for path, label in zip(args.input, labels, strict=True)]
        result = compare_future_forecasts(
            evaluations, bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed,
            confidence_level=args.confidence_level,
        )
        output_root = args.output_root.resolve() if args.output_root is not None else (args.project_root.resolve() / "reports/evaluation/comparisons/future" / str(result['task'])).resolve()
        files = write_future_forecast_comparison(result, output_root)
        print("\n=== FUTURE FORECAST COMPARISON ===")
        print(f"Task:             {result['task']}")
        print(f"Cohort:           {(result.get('cohort') or {}).get('name')}")
        for row in result["paired_brier_deltas"]:
            print(f"{row['from_label']} -> {row['to_label']} {row['probability_mode']} {row['group_type']} h={row.get('horizon_days')}: ΔBrier={row['brier_change']:.6f} [{row['ci_lower']:.6f}, {row['ci_upper']:.6f}]")
        for name, path in sorted(files.items()): print(f"{name}: {path}")
        return

    if args.command == "prepare-evaluation-v1":
        commands = preparation_commands(
            spec_path=args.spec.resolve(),
            project_root=args.project_root.resolve(),
            model_run=args.model_run,
        )
        execute_suite_commands(commands, dry_run=not args.execute)
        return

    if args.command == "rollout-convergence":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        cohort_manifest, cohort_records = load_cohort_records(args.cohort.resolve())
        if not cohort_records:
            raise ValueError("Rollout convergence requires a non-empty cohort")
        first_case_root = args.inference_root.resolve() / str(cohort_records[0]["evaluation_case_id"]).replace(":", "_")
        first_manifest = _read_manifest(first_case_root)
        vocabulary_path = (
            args.vocabulary.resolve() if args.vocabulary is not None
            else _default_vocabulary(project_root=project_root, manifest=first_manifest, config=config).resolve()
        )
        vocabulary = SeekVocabulary.from_parquet(vocabulary_path)
        counts = args.rollout_counts or [1, 2, 4, 8, 16, 32]
        progress = ProgressReporter("rollout-convergence", heartbeat_seconds=_progress_interval(args, config))
        result = evaluate_encounter_rollout_convergence(
            cohort_root=args.cohort.resolve(),
            inference_root=args.inference_root.resolve(),
            vocabulary=vocabulary,
            rollout_counts=counts,
            scored_event_types=frozenset(args.scored_event_types or DEFAULT_SCORED_EVENT_TYPES),
            boundary_policy=args.boundary_policy,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            confidence_level=args.confidence_level,
            progress=progress,
            limit=args.limit,
        )
        if args.output_root is not None:
            output_root = args.output_root.resolve()
        else:
            output_root = (
                project_root / "reports/evaluation" / str(result["run_name"]) / str(result["artifact_name"]) /
                "cohorts" / str((result.get("cohort") or {}).get("name")) / "encounter_completion" / "rollout_convergence"
            ).resolve()
        files = write_rollout_convergence(result, output_root)
        print("\n=== CURRENT-ENCOUNTER ROLLOUT CONVERGENCE ===")
        print(f"Run/artifact:     {result['run_name']} / {result['artifact_name']}")
        print(f"Cohort:           {(result.get('cohort') or {}).get('name')}")
        print(f"Nested counts:    {result['rollout_counts']}")
        for row in result["summary_rows"]:
            if row["probability_mode"] == "end_to_end":
                print(f"n={row['rollouts_per_case']:2d} Brier={row['brier_score']:.6f} skill={row['brier_skill_score']:.4f}")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command == "future-rollout-convergence":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        counts = args.rollout_counts or [1, 2, 4, 8, 16, 32]
        progress = ProgressReporter("future-rollout-convergence", heartbeat_seconds=_progress_interval(args, config))
        result = evaluate_future_rollout_convergence(
            cohort_root=args.cohort.resolve(),
            rollout_root=args.rollouts.resolve(),
            rollout_counts=counts,
            minimum_event_cases=args.minimum_event_cases,
            reliability_bins=args.reliability_bins,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            confidence_level=args.confidence_level,
            progress=progress,
        )
        if args.output_root is not None:
            output_root = args.output_root.resolve()
        else:
            output_root = (
                project_root / "reports/evaluation" / str(result["run_name"]) / str(result["artifact_name"]) /
                "future" / str((result.get("cohort") or {}).get("name")) / "rollout_convergence"
            ).resolve()
        files = write_future_rollout_convergence(result, output_root)
        print("\n=== FUTURE ROLLOUT CONVERGENCE ===")
        print(f"Task:             {result['task']}")
        print(f"Run/artifact:     {result['run_name']} / {result['artifact_name']}")
        print(f"Nested counts:    {result['rollout_counts']}")
        for row in result["summary_rows"]:
            if row.get("probability_mode") == "end_to_end" and row.get("brier_score") is not None:
                print(f"n={row['rollouts_per_case']:2d} {row.get('group_type')} h={row.get('horizon_days')}: Brier={float(row['brier_score']):.6f}")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command == "validate-evaluation-v1":
        project_root = args.project_root.resolve()
        spec = load_benchmark_spec(args.spec.resolve())
        if args.lock_root is not None:
            lock_root = args.lock_root.resolve()
            result = validate_locked_suite(spec_path=args.spec.resolve(), project_root=project_root, lock_root=lock_root)
            if args.model_run is not None:
                result["model_validation"] = validate_model_against_lock(
                    project_root=project_root, model_run=args.model_run, lock_root=lock_root
                )
        else:
            if args.model_run is not None:
                raise ValueError("--model-run requires --lock-root")
            state = validate_benchmark_inputs(spec=spec, project_root=project_root, require_future_cohorts=args.require_ready_to_lock)
            result = {"status": "ready_to_lock" if not state["missing"] else "protocol_valid_inputs_incomplete", **state}
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return

    if args.command == "lock-evaluation-suite":
        project_root = args.project_root.resolve()
        spec = load_benchmark_spec(args.spec.resolve())
        default_root = project_root / "reports/evaluation/benchmarks" / str(spec["benchmark"]["name"])
        output_root = args.output_root.resolve() if args.output_root is not None else default_root.resolve()
        result = lock_evaluation_suite(
            spec_path=args.spec.resolve(), project_root=project_root, output_root=output_root,
            reference_model_run=args.reference_model_run,
        )
        print("\n=== SEEK EVALUATION V1 LOCKED ===")
        print(f"Benchmark:        {result['benchmark_name']} {result['protocol_version']}")
        print(f"Protocol SHA256:  {result['protocol_sha256']}")
        print(f"Reference run:    {(result.get('reference_model') or {}).get('run_name')}")
        print(f"Manifest:         {output_root / 'benchmark_manifest.json'}")
        return

    if args.command == "run-suite":
        project_root = args.project_root.resolve()
        spec = load_benchmark_spec(args.spec.resolve())
        if args.mode == "smoke" and args.execute:
            validate_local_smoke_inputs(spec=spec, project_root=project_root)
        if args.mode == "full" and not args.allow_unlocked:
            lock_root = (
                args.lock_root.resolve()
                if args.lock_root is not None
                else (project_root / "reports/evaluation/benchmarks" / str(spec["benchmark"]["name"])).resolve()
            )
            validation = validate_locked_suite(spec_path=args.spec.resolve(), project_root=project_root, lock_root=lock_root)
            if validation["status"] != "passed":
                raise ValueError("SEEK Evaluation v1 lock validation failed: " + "; ".join(validation["issues"]))
            validate_model_against_lock(project_root=project_root, model_run=args.model_run, lock_root=lock_root)
        commands = suite_commands(
            spec_path=args.spec.resolve(), project_root=project_root,
            model_run=args.model_run, artifact=str(args.artifact), mode=args.mode, device=args.device,
            dtype=args.dtype, attention_implementation=args.attention_implementation,
        )
        state_path = suite_run_state_path(
            spec=spec, project_root=project_root, model_run=args.model_run, artifact=str(args.artifact), mode=args.mode
        )
        state_metadata = {
            "benchmark_name": str(spec["benchmark"]["name"]),
            "protocol_version": str(spec["benchmark"]["protocol_version"]),
            "protocol_sha256": benchmark_protocol_sha256(args.spec.resolve()),
            "model_run": str(args.model_run),
            "artifact": str(args.artifact),
            "mode": str(args.mode),
            "device": str(args.device),
            "dtype": str(args.dtype),
            "attention_implementation": str(args.attention_implementation),
        }
        execute_suite_commands(
            commands,
            dry_run=not args.execute,
            state_path=state_path,
            state_metadata=state_metadata,
            resume=bool(args.resume),
            from_stage=args.from_stage,
        )
        if args.execute and args.mode == "smoke":
            marker = write_smoke_validation(
                spec_path=args.spec.resolve(), project_root=project_root,
                model_run=args.model_run, artifact=str(args.artifact), commands=commands,
            )
            print(f"\nSmoke validation: {marker}")
        return

    if args.command == "compare-scaling":
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError("Provide exactly one --label per --input")
        result = summarize_scaling_evaluations(
            inputs=[path.resolve() for path in args.input], project_root=args.project_root.resolve(),
            labels=args.label or [None] * len(args.input),
        )
        files = write_scaling_summary(result, args.output_root.resolve())
        print("\n=== SEEK SCALING COMPARISON ===")
        print(f"Evaluation:       {result['evaluation_type']}")
        print(f"Primary axis:     {result['primary_exposure_axis']}")
        for row in result["rows"]:
            print(f"{row['label']}: params={row.get('parameter_count')} tokens={row.get('tokens_seen')} artifact={row.get('artifact_name')}")
        for name, path in sorted(files.items()): print(f"{name}: {path}")
        return

    if args.command == "build-history-ablation-sample":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        defaults = _history_defaults(config)
        model_root = (project_root / config["paths"]["model_root"]).resolve()
        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(
            run_root,
            verify_hashes=not args.skip_hash_verification,
        )
        vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
        tokenized_root = _history_tokenized_root(
            project_root=project_root,
            config=config,
            dataset_size=metadata.dataset_size,
            override=args.tokenized_root,
        )
        minimum_prior_encounters = int(
            args.min_prior_encounters
            if args.min_prior_encounters is not None
            else defaults.get("minimum_prior_encounters", 1)
        )
        minimum_clinical_target_tokens = int(
            args.min_clinical_target_tokens
            if args.min_clinical_target_tokens is not None
            else defaults.get("minimum_clinical_target_tokens", 0)
        )
        recent_encounters = int(
            args.recent_encounters
            if args.recent_encounters is not None
            else defaults.get("recent_encounters", 3)
        )
        donor_pool_size = int(
            args.donor_pool_size
            if args.donor_pool_size is not None
            else defaults.get("donor_pool_size", 128)
        )
        donor_seed = int(
            args.donor_seed
            if args.donor_seed is not None
            else defaults.get("donor_seed", 1729)
        )
        wrong_history_donors = int(
            args.wrong_history_donors
            if args.wrong_history_donors is not None
            else defaults.get("wrong_history_donors", 3)
        )
        donor_length_tolerance_fraction = float(
            args.donor_length_tolerance_fraction
            if args.donor_length_tolerance_fraction is not None
            else defaults.get("donor_length_tolerance_fraction", 0.15)
        )
        context_length = int(
            metadata.resolved_training_config["runtime"]["context_length"]
        )
        conditions = _history_conditions(args, defaults)
        progress = ProgressReporter("history-sample", heartbeat_seconds=_progress_interval(args, config))
        sample = build_history_ablation_sample(
            name=args.name,
            cohort_path=args.cohort.resolve(),
            tokenized_root=tokenized_root,
            vocabulary=vocabulary,
            vocabulary_path=metadata.vocabulary_path,
            context_length=context_length,
            split=args.split,
            run_name=metadata.run_name,
            run_identity=metadata.run_identity,
            dataset_size=metadata.dataset_size,
            minimum_prior_encounters=minimum_prior_encounters,
            minimum_clinical_target_tokens=minimum_clinical_target_tokens,
            recent_encounters=recent_encounters,
            donor_pool_size=donor_pool_size,
            donor_seed=donor_seed,
            donor_replicates=wrong_history_donors,
            donor_length_tolerance_fraction=donor_length_tolerance_fraction,
            conditions=conditions,
            require_matched_wrong_history=not args.allow_unmatched_wrong_history,
            limit=args.limit,
            progress=progress,
        )
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_history_ablation_sample_output(
                project_root=project_root, config=config, name=args.name
            ).resolve()
        )
        files = write_history_ablation_sample(sample=sample, output_root=output_root)
        print("\n=== FROZEN HISTORY-ABLATION SAMPLE ===")
        print(f"Name:             {sample['name']}")
        print(f"Identity:         {sample['identity']}")
        print(f"Context identity: {sample['context_identity']}")
        print(f"Source cohort:    {sample['source_cohort']['name']}")
        print(f"Cases:            {sample['case_count']}")
        print(f"Contexts:         {sample['context_count']}")
        print(f"Conditions:       {', '.join(sample['conditions'])}")
        print(f"Min prior encs:   {minimum_prior_encounters}")
        print(f"Min clinical tgt: {minimum_clinical_target_tokens}")
        print(f"Wrong donors/case:{wrong_history_donors:>4d}")
        print(f"Donor length tol: {donor_length_tolerance_fraction:.1%}")
        print(f"Contract:         controlled_scaffold_v2")
        audit = sample.get("eligibility_audit") or {}
        if audit:
            print(f"Source cases:     {audit.get('source_cases')}")
            print(f"Eligible cases:   {audit.get('eligible_before_limit')}")
            print(f"History depths:   {audit.get('history_depth_counts')}")
            print(f"Encounter types:  {audit.get('encounter_type_counts')}")
            print(f"Family coverage:  {audit.get('target_family_case_counts')}")
        donor_audit = sample.get("donor_match_audit") or {}
        if donor_audit:
            print(f"Donor match:      {100.0 * float(donor_audit.get('within_tolerance_fraction') or 0.0):.1f}% within tolerance")
            print(f"Mean donor |Δlen|:{float(donor_audit.get('mean_absolute_length_difference') or 0.0):8.2f} tokens")
        print(f"Manifest:         {files['sample_manifest']}")
        return

    if args.command == "inspect-history-ablation":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        defaults = _history_defaults(config)
        model_root = (project_root / config["paths"]["model_root"]).resolve()
        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(
            run_root,
            verify_hashes=not args.skip_hash_verification,
        )
        vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
        tokenized_root = _history_tokenized_root(
            project_root=project_root,
            config=config,
            dataset_size=metadata.dataset_size,
            override=args.tokenized_root,
        )
        conditions = _history_conditions(args, defaults)
        minimum_prior_encounters = int(
            args.min_prior_encounters
            if args.min_prior_encounters is not None
            else defaults.get("minimum_prior_encounters", 1)
        )
        minimum_clinical_target_tokens = int(
            args.min_clinical_target_tokens
            if args.min_clinical_target_tokens is not None
            else defaults.get("minimum_clinical_target_tokens", 0)
        )
        recent_encounters = int(
            args.recent_encounters
            if args.recent_encounters is not None
            else defaults.get("recent_encounters", 3)
        )
        donor_pool_size = int(
            args.donor_pool_size
            if args.donor_pool_size is not None
            else defaults.get("donor_pool_size", 128)
        )
        donor_seed = int(
            args.donor_seed
            if args.donor_seed is not None
            else defaults.get("donor_seed", 1729)
        )
        wrong_history_donors = int(
            args.wrong_history_donors
            if args.wrong_history_donors is not None
            else defaults.get("wrong_history_donors", 3)
        )
        donor_length_tolerance_fraction = float(
            args.donor_length_tolerance_fraction
            if args.donor_length_tolerance_fraction is not None
            else defaults.get("donor_length_tolerance_fraction", 0.15)
        )
        context_length = int(
            metadata.resolved_training_config["runtime"]["context_length"]
        )
        progress = ProgressReporter("history-inspect", heartbeat_seconds=_progress_interval(args, config))
        cohort_manifest, cases, contexts = prepare_history_ablation_contexts(
            cohort_path=args.cohort.resolve(),
            tokenized_root=tokenized_root,
            vocabulary=vocabulary,
            context_length=context_length,
            split=args.split,
            limit=args.limit,
            minimum_prior_encounters=minimum_prior_encounters,
            minimum_clinical_target_tokens=minimum_clinical_target_tokens,
            recent_encounters=recent_encounters,
            donor_pool_size=donor_pool_size,
            donor_seed=donor_seed,
            donor_replicates=wrong_history_donors,
            donor_length_tolerance_fraction=donor_length_tolerance_fraction,
            conditions=conditions,
            require_matched_wrong_history=not args.allow_unmatched_wrong_history,
            progress=progress,
        )
        expected_vocab = (cohort_manifest.get("vocabulary") or {}).get("sha256")
        observed_vocab = sha256_file(metadata.vocabulary_path)
        if expected_vocab is not None and str(expected_vocab) != observed_vocab:
            raise ValueError(
                "Frozen cohort vocabulary does not match selected model run"
            )
        records = [context.to_record() for context in contexts]
        _print_history_contexts(contexts=tuple(records))
        if args.show_target_tokens < 0:
            raise ValueError("show-target-tokens cannot be negative")
        print("\n=== IMMUTABLE TARGET PROFILES ===")
        for case in cases:
            profile = history_case_target_profile(case, vocabulary=vocabulary)
            family_bits = []
            for family in ("diagnosis", "medication", "procedure", "numeric_lab", "quantile"):
                count = int(profile.get(f"{family}_target_token_count", 0))
                if count:
                    family_bits.append(f"{family}={count}")
            family_text = ", ".join(family_bits) if family_bits else "none"
            print(
                f"{case.evaluation_case_id}: target={profile['target_token_count']}, "
                f"clinical={profile['clinical_target_token_count']} "
                f"({100.0 * float(profile['clinical_target_fraction'] or 0.0):.1f}%), "
                f"structural={profile['structural_target_token_count']}, "
                f"families: {family_text}"
            )
            if args.show_target_tokens:
                target = case.observed_target_token_ids[: int(args.show_target_tokens)]
                decoded = " | ".join(vocabulary.token(int(token_id)) for token_id in target)
                suffix = " | ..." if len(case.observed_target_token_ids) > int(args.show_target_tokens) else ""
                print(f"  {decoded}{suffix}")
        if args.show_tail < 0:
            raise ValueError("show-tail cannot be negative")
        if args.show_tail:
            print("\n=== DECODED PROMPT TAILS ===")
            for context in contexts:
                tail = context.prompt_token_ids[-int(args.show_tail) :]
                decoded = " | ".join(vocabulary.token(token_id) for token_id in tail)
                print(
                    f"{context.evaluation_case_id} / {context.condition}:\n"
                    f"  {decoded}"
                )
        print("\n=== HISTORY-ABLATION INVARIANTS ===")
        print(f"Cohort:           {cohort_manifest.get('name')}")
        print(f"Cases inspected:  {len(cases)}")
        print(f"Context length:   {context_length}")
        print(f"Min prior encs:   {minimum_prior_encounters}")
        print(f"Min clinical tgt: {minimum_clinical_target_tokens}")
        print(f"Recent encounters:{recent_encounters:>4d}")
        print(f"Donor pool:       {donor_pool_size}")
        print(f"Wrong donors/case:{wrong_history_donors:>4d}")
        print(f"Donor length tol: {donor_length_tolerance_fraction:.1%}")
        print("Target header fixed: yes (controlled conditions)")
        print("Target bridge fixed: yes (controlled conditions)")
        for case in cases:
            case_rows = [
                row for row in records if row["evaluation_case_id"] == case.evaluation_case_id
            ]
            target_hashes = {row["target_sha256"] for row in case_rows}
            if len(target_hashes) != 1:
                raise AssertionError(
                    f"Target changed across conditions for {case.evaluation_case_id}"
                )
        print("Identical targets: yes")
        print("No model forward pass was run.")
        return

    if args.command == "history-ablation":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        defaults = _history_defaults(config)
        model_root = (project_root / config["paths"]["model_root"]).resolve()
        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(
            run_root,
            verify_hashes=not args.skip_hash_verification,
        )
        tokenized_root = _history_tokenized_root(
            project_root=project_root,
            config=config,
            dataset_size=metadata.dataset_size,
            override=args.tokenized_root,
        )
        conditions = (
            None
            if args.sample is not None and not args.condition and not args.history_depth
            else _history_conditions(args, defaults)
        )
        minimum_prior_encounters = int(
            args.min_prior_encounters
            if args.min_prior_encounters is not None
            else defaults.get("minimum_prior_encounters", 1)
        )
        minimum_clinical_target_tokens = int(
            args.min_clinical_target_tokens
            if args.min_clinical_target_tokens is not None
            else defaults.get("minimum_clinical_target_tokens", 0)
        )
        recent_encounters = int(
            args.recent_encounters
            if args.recent_encounters is not None
            else defaults.get("recent_encounters", 3)
        )
        donor_pool_size = int(
            args.donor_pool_size
            if args.donor_pool_size is not None
            else defaults.get("donor_pool_size", 128)
        )
        donor_seed = int(
            args.donor_seed
            if args.donor_seed is not None
            else defaults.get("donor_seed", 1729)
        )
        wrong_history_donors = int(
            args.wrong_history_donors
            if args.wrong_history_donors is not None
            else defaults.get("wrong_history_donors", 3)
        )
        donor_length_tolerance_fraction = float(
            args.donor_length_tolerance_fraction
            if args.donor_length_tolerance_fraction is not None
            else defaults.get("donor_length_tolerance_fraction", 0.15)
        )
        if args.cohort is None and args.sample is None:
            raise ValueError("history-ablation requires --cohort or --sample")
        if args.cohort is not None and args.sample is not None:
            raise ValueError("history-ablation accepts only one of --cohort or --sample")
        progress = ProgressReporter(
            "history-ablation",
            heartbeat_seconds=_progress_interval(args, config),
        )
        result = evaluate_history_ablation(
            model_root=model_root,
            run=run_root,
            artifact=args.artifact,
            cohort_path=None if args.cohort is None else args.cohort.resolve(),
            tokenized_root=tokenized_root,
            sample_path=None if args.sample is None else args.sample.resolve(),
            split=args.split,
            conditions=conditions,
            recent_encounters=recent_encounters,
            donor_pool_size=donor_pool_size,
            donor_seed=donor_seed,
            donor_replicates=wrong_history_donors,
            donor_length_tolerance_fraction=donor_length_tolerance_fraction,
            require_matched_wrong_history=not args.allow_unmatched_wrong_history,
            limit=args.limit,
            minimum_prior_encounters=minimum_prior_encounters,
            minimum_clinical_target_tokens=minimum_clinical_target_tokens,
            device=args.device,
            dtype=args.dtype,
            attention_implementation=args.attention_implementation,
            bootstrap_samples=int(
                args.bootstrap_samples
                if args.bootstrap_samples is not None
                else defaults.get("bootstrap_samples", 2000)
            ),
            bootstrap_seed=int(
                args.bootstrap_seed
                if args.bootstrap_seed is not None
                else defaults.get("bootstrap_seed", 1729)
            ),
            confidence_level=float(
                args.confidence_level
                if args.confidence_level is not None
                else defaults.get("confidence_level", 0.95)
            ),
            verify_hashes=not args.skip_hash_verification,
            progress=progress,
        )
        _print_history_ablation_console(result)
        if args.no_write:
            return
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_history_ablation_output(
                project_root=project_root,
                config=config,
                run_name=str(result["run_name"]),
                artifact_name=str(result["artifact"]["name"]),
                cohort_name=str(result["cohort"]["name"]),
                sample_name=(result.get("history_ablation_sample") or {}).get("name"),
            ).resolve()
        )
        files = write_history_ablation(result=result, output_root=output_root)
        print("\n=== WRITTEN HISTORY-ABLATION REPORTS ===")
        for name, output_path in sorted(files.items()):
            print(f"{name}: {output_path}")
        return

    if args.command == "refresh-history-ablation":
        config = _load_yaml(args.config.resolve())
        defaults = _history_defaults(config)
        bootstrap_samples = int(
            args.bootstrap_samples
            if args.bootstrap_samples is not None
            else defaults.get("bootstrap_samples", 2000)
        )
        bootstrap_seed = int(
            args.bootstrap_seed
            if args.bootstrap_seed is not None
            else defaults.get("bootstrap_seed", 1729)
        )
        confidence_level = float(
            args.confidence_level
            if args.confidence_level is not None
            else defaults.get("confidence_level", 0.95)
        )
        input_path = args.input.resolve()
        result = refresh_history_ablation_result(
            input_root=input_path,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level,
        )
        _print_history_refresh_console(result)
        default_root = input_path if input_path.is_dir() else input_path.parent
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else default_root
        )
        files = write_history_ablation(result=result, output_root=output_root)
        print("\n=== WRITTEN REFRESHED HISTORY REPORTS ===")
        for name, output_path in sorted(files.items()):
            print(f"{name}: {output_path}")
        return

    if args.command == "compare-history-ablation":
        if len(args.input) < 2:
            raise ValueError("compare-history-ablation requires at least two --input values")
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError("Provide either no --label values or exactly one per --input")
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        defaults = _history_defaults(config)
        labels = args.label or [None] * len(args.input)
        evaluations = [
            load_history_ablation_evaluation(path.resolve(), label=label)
            for path, label in zip(args.input, labels, strict=True)
        ]
        result = compare_history_ablation_evaluations(
            evaluations,
            bootstrap_samples=int(
                args.bootstrap_samples
                if args.bootstrap_samples is not None
                else defaults.get("bootstrap_samples", 2000)
            ),
            bootstrap_seed=int(
                args.bootstrap_seed
                if args.bootstrap_seed is not None
                else defaults.get("bootstrap_seed", 1729)
            ),
            confidence_level=float(
                args.confidence_level
                if args.confidence_level is not None
                else defaults.get("confidence_level", 0.95)
            ),
        )
        print("\n=== HISTORY-UTILIZATION CHECKPOINT COMPARISON ===")
        print(f"Run:              {result['run_name']}")
        print(f"Cohort:           {(result.get('cohort') or {}).get('name')}")
        sample = result.get("history_ablation_sample") or {}
        if sample.get("name"):
            print(f"Sample:           {sample['name']}")
            print(f"Sample identity:  {sample.get('identity')}")
        print("\n=== CLINICAL HISTORY BENEFIT ===")
        print(
            f"{'LABEL':20s} {'ABLATION':24s} {'PENALTY':>10s} "
            f"{'CASE-MACRO':>11s} {'POSITIVE':>10s}"
        )
        print("-" * 81)
        for row in result["checkpoint_summary"]:
            positive = row.get("fraction_cases_positive")
            positive_text = "NA" if positive is None else f"{100.0 * float(positive):.1f}%"
            print(
                f"{str(row['label']):20.20s} {str(row['ablated_condition']):24.24s} "
                f"{float(row['nll_penalty']):10.6f} "
                f"{float(row['macro_nll_penalty']):11.6f} {positive_text:>10s}"
            )
        print("\n=== EXPLICIT HISTORY EFFECTS ===")
        print(
            f"{'LABEL':20s} {'EFFECT':28s} {'VALUE':>10s} "
            f"{'CASE-MACRO':>11s} {'POSITIVE':>10s}"
        )
        print("-" * 85)
        for row in result.get("effect_summary", []):
            positive = row.get("fraction_cases_positive")
            positive_text = "NA" if positive is None else f"{100.0 * float(positive):.1f}%"
            print(
                f"{str(row['label']):20.20s} {str(row['effect_name']):28.28s} "
                f"{float(row['effect']):10.6f} "
                f"{float(row['macro_effect']):11.6f} {positive_text:>10s}"
            )

        print("\n=== CHANGE IN EXPLICIT HISTORY EFFECTS ===")
        for row in result.get("effect_checkpoint_deltas", []):
            lower = row.get("ci_lower")
            upper = row.get("ci_upper")
            ci = (
                "NA"
                if lower is None or upper is None
                else f"[{float(lower):.6f}, {float(upper):.6f}]"
            )
            print(
                f"{row['from_label']} -> {row['to_label']} "
                f"{row['effect_name']}: "
                f"{float(row['effect_change']):.6f} {ci} "
                f"({row['comparison_scope']})"
            )

        depth_rows = result.get("history_depth_checkpoint_summary", [])
        if depth_rows:
            print("\n=== HISTORY-DEPTH DOSE RESPONSE ===")
            print(f"{'LABEL':20s} {'PRIOR ENCS':>10s} {'CLIN NLL':>10s} {'PENALTY':>10s}")
            print("-" * 58)
            for row in depth_rows:
                print(
                    f"{str(row['label']):20.20s} {str(row['depth_label']):>10s} "
                    f"{_format_metric(row.get('mean_nll'), 6):>10s} "
                    f"{_format_metric(row.get('nll_penalty_vs_full'), 6):>10s}"
                )

        print("\n=== LEGACY CHANGE IN HISTORY BENEFIT ===")
        for row in result["paired_checkpoint_deltas"]:
            lower = row.get("ci_lower")
            upper = row.get("ci_upper")
            ci = (
                "NA"
                if lower is None or upper is None
                else f"[{float(lower):.6f}, {float(upper):.6f}]"
            )
            print(
                f"{row['from_label']} -> {row['to_label']} "
                f"{row['ablated_condition']}: "
                f"{float(row['history_benefit_change']):.6f} {ci} "
                f"({row['comparison_scope']})"
            )
        if args.no_write:
            return
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_history_ablation_comparison_output(
                project_root=project_root,
                config=config,
                result=result,
            ).resolve()
        )
        files = write_history_ablation_comparison(result=result, output_root=output_root)
        print("\n=== WRITTEN HISTORY-UTILIZATION COMPARISON ===")
        for name, output_path in sorted(files.items()):
            print(f"{name}: {output_path}")
        return

    if args.command == "build-token-loss-sample":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        model_root = (project_root / config["paths"]["model_root"]).resolve()
        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(
            run_root,
            verify_hashes=not args.skip_hash_verification,
        )
        stream_root = (
            args.stream_root.resolve()
            if args.stream_root is not None
            else (
                project_root
                / config["paths"]["stream_root"]
                / metadata.dataset_size
            ).resolve()
        )
        defaults = config.get("token_loss", {})
        sample_size = int(
            args.size if args.size is not None else defaults.get("sample_size", 64)
        )
        sample_seed = int(
            args.seed if args.seed is not None else defaults.get("sample_seed", 1729)
        )
        context_length = int(
            metadata.resolved_training_config["runtime"]["context_length"]
        )
        manifest = build_token_loss_sample(
            name=args.name,
            stream_root=stream_root,
            split=args.split,
            context_length=context_length,
            vocabulary_sha256=sha256_file(metadata.vocabulary_path),
            sample_size=sample_size,
            seed=sample_seed,
            created_for_run=metadata.run_name,
        )
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_token_loss_sample_output(
                project_root=project_root,
                config=config,
                name=str(manifest["name"]),
            ).resolve()
        )
        path = write_token_loss_sample(manifest=manifest, output_root=output_root)
        print("\n=== TOKEN-LOSS SAMPLE ===")
        print(f"Name:             {manifest['name']}")
        print(f"Identity:         {manifest['identity']}")
        print(f"Split:            {manifest['split']}")
        print(f"Windows:          {manifest['selection']['sample_size']}")
        print(
            "Target tokens:    "
            f"{manifest['selection']['sample_size'] * manifest['context_length']:,}"
        )
        print(f"Seed:             {manifest['selection']['seed']}")
        print(f"Manifest:         {path}")
        return

    if args.command == "token-loss":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        model_root = (project_root / config["paths"]["model_root"]).resolve()
        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(
            run_root,
            verify_hashes=not args.skip_hash_verification,
        )
        stream_root = (
            args.stream_root.resolve()
            if args.stream_root is not None
            else (
                project_root
                / config["paths"]["stream_root"]
                / metadata.dataset_size
            ).resolve()
        )
        sample = None if args.sample is None else load_token_loss_sample(args.sample.resolve())
        result = evaluate_token_loss(
            model_root=model_root,
            run=run_root,
            artifact=args.artifact,
            stream_root=stream_root,
            split=args.split,
            device=args.device,
            dtype=args.dtype,
            attention_implementation=args.attention_implementation,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
            progress_every_batches=args.progress_every_batches,
            sample=sample,
            verify_hashes=not args.skip_hash_verification,
        )
        _print_token_loss_console(result)
        if args.no_write:
            return
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_token_loss_output(
                project_root=project_root,
                config=config,
                run_name=str(result["run_name"]),
                artifact_name=str(result["artifact"]["name"]),
                split=str(result["split"]),
                sample_name=(
                    None
                    if not (result.get("token_loss_sample") or {}).get("name")
                    else str(result["token_loss_sample"]["name"])
                ),
            ).resolve()
        )
        files = write_token_loss_evaluation(result=result, output_root=output_root)
        print("\n=== WRITTEN TOKEN-LOSS REPORTS ===")
        for name, output_path in sorted(files.items()):
            print(f"{name}: {output_path}")
        return

    if args.command == "compare-token-loss":
        if len(args.input) < 2:
            raise ValueError("compare-token-loss requires at least two --input values")
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError(
                "When --label is used, provide exactly one label per --input"
            )
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        defaults = config.get("token_loss", {})
        labels = args.label or [None] * len(args.input)
        evaluations = [
            load_token_loss_evaluation(path, label=label)
            for path, label in zip(args.input, labels, strict=True)
        ]
        result = compare_token_loss_evaluations(
            evaluations,
            bootstrap_samples=int(
                args.bootstrap_samples
                if args.bootstrap_samples is not None
                else defaults.get("bootstrap_samples", 2000)
            ),
            bootstrap_seed=int(
                args.bootstrap_seed
                if args.bootstrap_seed is not None
                else defaults.get("bootstrap_seed", 1729)
            ),
            confidence_level=float(
                args.confidence_level
                if args.confidence_level is not None
                else defaults.get("confidence_level", 0.95)
            ),
        )
        _print_token_loss_comparison_console(result)
        if args.no_write:
            return
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_token_loss_comparison_output(
                project_root=project_root,
                config=config,
                result=result,
            ).resolve()
        )
        files = write_token_loss_comparison(result=result, output_root=output_root)
        print("\n=== WRITTEN TOKEN-LOSS COMPARISON REPORTS ===")
        for name, output_path in sorted(files.items()):
            print(f"{name}: {output_path}")
        return

    if args.command == "summarize-evaluation-suite":
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError("When --label is used, provide exactly one label per --input")
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        labels = args.label or [None] * len(args.input)
        result = summarize_evaluation_suite(
            [path.resolve() for path in args.input], labels=labels
        )
        print("\n=== SEEK EVALUATION SUITE ===")
        print(f"Run:              {result.get('run_name')}")
        print(f"Taxonomy:         {result.get('taxonomy_version')}")
        print(f"Contract:         {result.get('contract_version')}")
        print(f"Compatibility:    {(result.get('compatibility') or {}).get('status')}")
        for entry in result.get("entries", []):
            model = entry.get("model") or {}
            print(
                f"{entry['label']}: {entry['evaluation_type']} "
                f"artifact={model.get('artifact_name')}"
            )
        if args.no_write:
            return
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else project_root
            / config["paths"].get("comparison_output_root", "reports/evaluation/comparisons")
            / "suite"
            / _path_slug(result.get("run_name"))
        )
        files = write_evaluation_suite_summary(result=result, output_root=output_root)
        print("\n=== WRITTEN EVALUATION-SUITE SUMMARY ===")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command == "compare-forecast-calibration":
        if len(args.input) < 2:
            raise ValueError("compare-forecast-calibration requires at least two --input values")
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError("When --label is used, provide exactly one label per --input")
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        defaults = config.get("forecast_calibration") or {}
        labels = args.label or [None] * len(args.input)
        evaluations = [
            load_forecast_calibration(path, label=label)
            for path, label in zip(args.input, labels, strict=True)
        ]
        progress = ProgressReporter(
            "compare-forecast-calibration",
            heartbeat_seconds=_progress_interval(args, config),
        )
        result = compare_forecast_calibrations(
            evaluations,
            bootstrap_samples=int(args.bootstrap_samples if args.bootstrap_samples is not None else defaults.get("bootstrap_samples", 2000)),
            bootstrap_seed=int(args.bootstrap_seed if args.bootstrap_seed is not None else defaults.get("bootstrap_seed", 1729)),
            confidence_level=float(args.confidence_level if args.confidence_level is not None else defaults.get("confidence_level", 0.95)),
            progress=progress,
        )
        print("\n=== FORECAST-CALIBRATION CHECKPOINT COMPARISON ===")
        print(f"Run:              {result.get('run_name')}")
        print(f"Cohort:           {(result.get('cohort') or {}).get('name')}")
        print(f"Event universe:   {result.get('event_universe_size')} ({result.get('event_universe_identity')})")
        for row in result["paired_checkpoint_deltas"]:
            if row["group_type"] != "overall":
                continue
            print(
                f"{row['from_label']} -> {row['to_label']} {row['probability_mode']}: "
                f"ΔBrier={row['brier_change']:.6f} [{row['ci_lower']:.6f}, {row['ci_upper']:.6f}] "
                f"({row['comparison_scope']})"
            )
        if args.no_write:
            return
        labels_slug = "_vs_".join(_path_slug(row["label"]) for row in result["inputs"])
        output_root = (
            args.output_root.resolve() if args.output_root is not None
            else project_root / config["paths"].get("comparison_output_root", "reports/evaluation/comparisons")
            / "forecast_calibration" / _path_slug(result.get("run_name"))
            / _path_slug((result.get("cohort") or {}).get("name")) / labels_slug
        )
        files = write_forecast_calibration_comparison(result=result, output_root=output_root)
        print("\n=== WRITTEN FORECAST-CALIBRATION COMPARISON ===")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command == "forecast-calibration":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        defaults = config.get("forecast_calibration") or {}
        summary, case_metrics, prevalence, coverage = load_cohort_calibration_inputs(args.input)
        progress = ProgressReporter(
            "forecast-calibration",
            heartbeat_seconds=_progress_interval(args, config),
        )
        result = evaluate_forecast_calibration(
            cohort_summary=summary,
            case_metrics=case_metrics,
            event_prevalence=prevalence,
            observed_event_coverage=coverage,
            reliability_bins=int(args.reliability_bins if args.reliability_bins is not None else defaults.get("reliability_bins", 8)),
            bootstrap_samples=int(args.bootstrap_samples if args.bootstrap_samples is not None else defaults.get("bootstrap_samples", 2000)),
            bootstrap_seed=int(args.bootstrap_seed if args.bootstrap_seed is not None else defaults.get("bootstrap_seed", 1729)),
            confidence_level=float(args.confidence_level if args.confidence_level is not None else defaults.get("confidence_level", 0.95)),
            progress=progress,
        )
        print("\n=== ROLLOUT PROBABILITY CALIBRATION ===")
        print(f"Run:              {result.get('run_name')}")
        print(f"Artifact:         {result.get('artifact_name')} (step={result.get('artifact_step')})")
        print(f"Cohort:           {result['cohort'].get('name')}")
        print(f"Cases:            {result['cohort'].get('evaluated_cases')}")
        print(f"Event universe:   {result.get('event_universe_size')}")
        print("\nMODE                 GROUP                         BRIER      BASELINE      SKILL      ECE")
        print("-" * 92)
        for row in result["summary_rows"]:
            skill = "NA" if row["brier_skill_score"] is None else f"{float(row['brier_skill_score']):.4f}"
            ece = "NA" if row["expected_calibration_error"] is None else f"{float(row['expected_calibration_error']):.4f}"
            print(
                f"{row['probability_mode']:<20} {row['group_type']}:{row['group_value']:<24} "
                f"{float(row['brier_score']):>8.4f} {float(row['prevalence_baseline_brier']):>12.4f} {skill:>10} {ece:>8}"
            )
        if args.no_write:
            return
        output_root = args.output_root.resolve() if args.output_root is not None else (args.input.resolve() / "forecast_calibration")
        files = write_forecast_calibration(result=result, output_root=output_root)
        print("\n=== WRITTEN FORECAST-CALIBRATION REPORTS ===")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command == "build-cohort":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        cohort_defaults = config["cohorts"]
        model_root = project_root / config["paths"]["model_root"]
        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(
            run_root,
            verify_hashes=not args.skip_hash_verification,
        )
        tokenized_root = (
            args.tokenized_root.resolve()
            if args.tokenized_root is not None
            else (
                project_root
                / config["paths"]["tokenized_root"]
                / metadata.dataset_size
            ).resolve()
        )
        meds_root = (
            args.meds_root.resolve()
            if args.meds_root is not None
            else (
                project_root
                / config["paths"]["meds_root"]
                / metadata.dataset_size
            ).resolve()
        )
        target_size = int(args.size or cohort_defaults["size"])
        candidate_subjects = int(
            args.candidate_subjects or cohort_defaults["candidate_subjects"]
        )
        seed = int(args.seed if args.seed is not None else cohort_defaults["seed"])
        max_cases_per_subject = int(
            args.max_cases_per_subject
            or cohort_defaults["max_cases_per_subject"]
        )
        encounter_types = tuple(
            str(value).upper()
            for value in (args.encounter_type or cohort_defaults["encounter_types"])
        )
        bins = _configured_cohort_bins(args, config)
        configured_types = config.get("encounter_completion", {}).get(
            "scored_event_types", sorted(DEFAULT_SCORED_EVENT_TYPES)
        )
        scored_types = frozenset(configured_types)
        minimum_target_clinical_events = int(
            args.min_target_clinical_events
            if args.min_target_clinical_events is not None
            else cohort_defaults.get("minimum_target_clinical_events", 0)
        )
        minimum_target_unique_clinical_events = int(
            args.min_target_unique_clinical_events
            if args.min_target_unique_clinical_events is not None
            else cohort_defaults.get(
                "minimum_target_unique_clinical_events", 0
            )
        )
        minimum_target_event_types = int(
            args.min_target_event_types
            if args.min_target_event_types is not None
            else cohort_defaults.get("minimum_target_event_types", 0)
        )
        require_clinical_target = bool(
            args.require_clinical_target
            if args.require_clinical_target is not None
            else cohort_defaults.get("require_clinical_target", False)
        )
        vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
        progress = ProgressReporter("build-cohort", heartbeat_seconds=_progress_interval(args, config))
        cases = build_encounter_cohort(
            tokenized_root_or_path=tokenized_root,
            vocabulary=vocabulary,
            split=args.split,
            target_size=target_size,
            candidate_subjects=candidate_subjects,
            seed=seed,
            bins=bins,
            encounter_types=encounter_types,
            max_cases_per_subject=max_cases_per_subject,
            minimum_prompt_tokens=args.min_prompt_tokens,
            maximum_prompt_tokens=args.max_prompt_tokens,
            meds_root_or_path=None if args.without_meds else meds_root,
            scored_event_types=scored_types,
            require_clinical_target=require_clinical_target,
            minimum_target_clinical_events=minimum_target_clinical_events,
            minimum_target_unique_clinical_events=(
                minimum_target_unique_clinical_events
            ),
            minimum_target_event_types=minimum_target_event_types,
            progress=progress,
        )
        if len(cases) < target_size and not args.allow_shortfall:
            raise ValueError(
                f"Only {len(cases)} eligible cases were found for requested size "
                f"{target_size}. Increase --candidate-subjects, relax filters, or "
                "use --allow-shortfall."
            )
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_cohort_output(
                project_root=project_root,
                config=config,
                name=args.name,
            ).resolve()
        )
        parameters = {
            "dataset_size": metadata.dataset_size,
            "split": args.split,
            "target_size": target_size,
            "selected_size": len(cases),
            "candidate_subjects": candidate_subjects,
            "seed": seed,
            "max_cases_per_subject": max_cases_per_subject,
            "encounter_types": list(encounter_types),
            "minimum_prompt_tokens": args.min_prompt_tokens,
            "maximum_prompt_tokens": args.max_prompt_tokens,
            "require_clinical_target": require_clinical_target,
            "minimum_target_clinical_events": minimum_target_clinical_events,
            "minimum_target_unique_clinical_events": (
                minimum_target_unique_clinical_events
            ),
            "minimum_target_event_types": minimum_target_event_types,
            "scored_event_types": sorted(scored_types),
            "meds_provenance": not args.without_meds,
            "source_model_run": args.model_run,
        }
        manifest = write_encounter_cohort(
            output_root=output_root,
            name=args.name,
            cases=cases,
            bins=bins,
            parameters=parameters,
            vocabulary_path=metadata.vocabulary_path,
            tokenizer_manifest_path=run_root / "tokenizer_manifest.json",
            vocabulary=vocabulary,
            scored_event_types=scored_types,
        )
        _print_cohort_build(manifest, output_root=output_root)
        return

    if args.command == "summarize-cohort":
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        cohort_manifest, cohort_records = load_cohort_records(args.cohort)
        inference_root = args.inference_root.resolve()
        available: list[tuple[dict[str, Any], Path, dict[str, Any]]] = []
        missing_case_ids: list[str] = []
        for record in cohort_records:
            case_id = str(record["evaluation_case_id"])
            case_root = inference_root / case_id.replace(":", "_")
            manifest_path = case_root / "rollout_manifest.json"
            if not manifest_path.exists():
                missing_case_ids.append(case_id)
                continue
            available.append((record, case_root, _read_manifest(case_root)))
        if missing_case_ids and not args.allow_missing:
            preview = missing_case_ids[:10]
            raise FileNotFoundError(
                f"Missing rollout artifacts for {len(missing_case_ids)} cohort cases; "
                f"first values: {preview}. Use --allow-missing for partial evaluation."
            )
        if not available:
            raise ValueError("No cohort rollout directories were available to evaluate")
        run_artifacts = {
            (str(manifest["run_name"]), str(manifest["artifact_name"]))
            for _, _, manifest in available
        }
        if len(run_artifacts) != 1:
            raise ValueError(
                f"Cohort inference root mixes model artifacts: {sorted(run_artifacts)}"
            )
        first_manifest = available[0][2]
        vocabulary_path = (
            args.vocabulary.resolve()
            if args.vocabulary is not None
            else _default_vocabulary(
                project_root=project_root,
                manifest=first_manifest,
                config=config,
            ).resolve()
        )
        vocabulary = SeekVocabulary.from_parquet(vocabulary_path)
        configured_types = config.get("encounter_completion", {}).get(
            "scored_event_types", sorted(DEFAULT_SCORED_EVENT_TYPES)
        )
        scored_types = frozenset(args.scored_event_types or configured_types)
        boundary_policy = args.boundary_policy or config.get(
            "encounter_completion", {}
        ).get("boundary_policy", "strict_encounter")
        results: list[dict[str, Any]] = []
        progress = ProgressReporter("summarize-cohort", heartbeat_seconds=_progress_interval(args, config))
        progress.reset(label="summarize-cohort/cases")
        for case_index, (_, case_root, manifest) in enumerate(available, start=1):
            result = evaluate_encounter_rollouts(
                input_root=case_root,
                vocabulary=vocabulary,
                scored_event_types=scored_types,
                boundary_policy=boundary_policy,
            )
            results.append(result)
            progress.progress(
                case_index, len(available),
                message=f"case={result['summary']['evaluation_case_id']}",
            )
            if not args.no_write and not args.no_write_cases:
                write_encounter_evaluation(
                    result=result,
                    output_root=_default_output(
                        project_root=project_root,
                        manifest=manifest,
                        config=config,
                    ).resolve(),
                )
        aggregate = aggregate_cohort_results(
            cohort_manifest=cohort_manifest,
            cohort_records=cohort_records,
            encounter_results=results,
            missing_case_ids=missing_case_ids,
        )
        _print_cohort_evaluation(aggregate)
        if args.no_write:
            return
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_cohort_evaluation_output(
                project_root=project_root,
                config=config,
                cohort_name=str(cohort_manifest["name"]),
                rollout_manifest=first_manifest,
            ).resolve()
        )
        files = write_cohort_evaluation(result=aggregate, output_root=output_root)
        print("\n=== WRITTEN COHORT REPORTS ===")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command == "compare-cohorts":
        if len(args.input) < 2:
            raise ValueError("compare-cohorts requires at least two --input values")
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError(
                "When --label is used, provide exactly one label per --input"
            )
        labels = args.label or [None] * len(args.input)
        bundles = [
            load_cohort_evaluation(path, label=label)
            for path, label in zip(args.input, labels, strict=True)
        ]
        result = compare_cohort_evaluations(
            bundles,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            confidence_level=args.confidence_level,
        )
        _print_cohort_comparison_console(result)
        if args.no_write:
            return
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_cohort_comparison_output(
                project_root=project_root,
                config=config,
                result=result,
            ).resolve()
        )
        token_loss_comparison = (
            None
            if args.token_loss_comparison is None
            else load_token_loss_comparison(args.token_loss_comparison.resolve())
        )
        history_ablation_comparison = (
            None
            if args.history_ablation_comparison is None
            else load_history_ablation_comparison(
                args.history_ablation_comparison.resolve()
            )
        )
        forecast_calibration_comparison = (
            None
            if args.forecast_calibration_comparison is None
            else load_forecast_calibration_comparison(args.forecast_calibration_comparison.resolve())
        )
        files = write_cohort_comparison(
            result=result,
            output_root=output_root,
            token_loss_comparison=token_loss_comparison,
            history_ablation_comparison=history_ablation_comparison,
            forecast_calibration_comparison=forecast_calibration_comparison,
        )
        print("\n=== WRITTEN COHORT COMPARISON REPORTS ===")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command == "compare-encounters":
        if len(args.input) < 2:
            raise ValueError("compare-encounters requires at least two --input values")
        if args.label is not None and len(args.label) != len(args.input):
            raise ValueError(
                "When --label is used, provide exactly one label per --input"
            )
        labels = args.label or [None] * len(args.input)
        bundles = [
            load_encounter_evaluation(path, label=label)
            for path, label in zip(args.input, labels, strict=True)
        ]
        result = compare_encounter_evaluations(bundles)
        _print_comparison_console(result)
        if args.no_write:
            return
        project_root = args.project_root.resolve()
        config = _load_yaml(args.config.resolve())
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else _default_comparison_output(
                project_root=project_root,
                config=config,
                result=result,
            ).resolve()
        )
        files = write_checkpoint_comparison(
            result=result, output_root=output_root
        )
        print("\n=== WRITTEN COMPARISON REPORTS ===")
        for name, path in sorted(files.items()):
            print(f"{name}: {path}")
        return

    if args.command != "summarize-encounter":
        raise ValueError(f"Unsupported command: {args.command}")

    input_root = args.input.resolve()
    project_root = args.project_root.resolve()
    config = _load_yaml(args.config.resolve())
    manifest = _read_manifest(input_root)
    vocabulary_path = (
        args.vocabulary.resolve()
        if args.vocabulary is not None
        else _default_vocabulary(
            project_root=project_root,
            manifest=manifest,
            config=config,
        ).resolve()
    )
    vocabulary = SeekVocabulary.from_parquet(vocabulary_path)
    configured_types = config.get("encounter_completion", {}).get(
        "scored_event_types",
        sorted(DEFAULT_SCORED_EVENT_TYPES),
    )
    scored_types = frozenset(args.scored_event_types or configured_types)

    configured_boundary_policy = config.get("encounter_completion", {}).get(
        "boundary_policy",
        "strict_encounter",
    )
    result = evaluate_encounter_rollouts(
        input_root=input_root,
        vocabulary=vocabulary,
        scored_event_types=scored_types,
        boundary_policy=(args.boundary_policy or configured_boundary_policy),
    )
    _print_console(result, print_rollouts=args.print_rollouts)

    if args.no_write:
        return
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else _default_output(
            project_root=project_root,
            manifest=manifest,
            config=config,
        ).resolve()
    )
    files = write_encounter_evaluation(result=result, output_root=output_root)
    print("\n=== WRITTEN REPORTS ===")
    for name, path in sorted(files.items()):
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
