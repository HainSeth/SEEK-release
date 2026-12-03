#!/usr/bin/env python3
"""Inspect models, select encounter cases, and generate SEEK rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

import yaml

from seek.evaluation.cohort import load_encounter_cohort
from seek.inference.artifacts import inspect_artifact, load_run_metadata, resolve_run_root
from seek.inference.cases import (
    filter_encounter_cases,
    list_subjects,
    load_encounter_cases,
    select_encounter_case,
)
from seek.inference.loading import load_model_bundle
from seek.inference.parsing import generated_events, parse_timeline
from seek.inference.reuse import rollout_manifest_compatibility_errors
from seek.inference.sampling import encounter_end_stopping_rule, generate_rollouts
from seek.inference.schemas import EncounterCase, RolloutSamplingConfig
from seek.inference.storage import write_rollout_artifacts
from seek.inference.vocabulary import SeekVocabulary

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "inference" / "seek.yaml"
LOGGER = logging.getLogger(__name__)


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: Any) -> str:
    return "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in str(value)
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-run", required=True)
    parser.add_argument("--artifact", default="best")


def _case_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", default="held_out")
    parser.add_argument("--subject-id", type=int, required=True)
    parser.add_argument("--tokenized-root", type=Path)
    parser.add_argument("--meds-root", type=Path)
    parser.add_argument("--without-meds", action="store_true")


def _encounter_selector(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--encounter-index",
        type=int,
        help=(
            "Zero-based position of the encounter within this subject's "
            "chronological trajectory."
        ),
    )
    group.add_argument(
        "--encounter-id",
        type=int,
        help="Exact source/MEDS encounter ID.",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    _common(inspect_parser)
    inspect_parser.add_argument("--skip-hash-verification", action="store_true")

    subjects_parser = subparsers.add_parser("subjects")
    _common(subjects_parser)
    subjects_parser.add_argument("--split", default="held_out")
    subjects_parser.add_argument("--tokenized-root", type=Path)
    subjects_parser.add_argument("--limit", type=int, default=20)

    cases_parser = subparsers.add_parser("cases")
    _common(cases_parser)
    _case_source_arguments(cases_parser)
    cases_parser.add_argument(
        "--encounter-type",
        action="append",
        help="Filter by encounter type. Repeat to include multiple types.",
    )
    cases_parser.add_argument("--min-target-tokens", type=int)
    cases_parser.add_argument("--max-target-tokens", type=int)
    cases_parser.add_argument("--limit", type=int)
    cases_parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
    )

    show_parser = subparsers.add_parser(
        "show-case",
        help="Decode one encounter prompt and its hidden observed completion.",
    )
    _common(show_parser)
    _case_source_arguments(show_parser)
    _encounter_selector(show_parser)
    show_parser.add_argument(
        "--prompt-tail",
        type=int,
        default=30,
        help="Number of final prompt tokens to display.",
    )
    show_parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
    )

    cohort_run = subparsers.add_parser(
        "run-cohort",
        help="Generate rollouts for every case in a frozen encounter cohort.",
    )
    _common(cohort_run)
    cohort_run.add_argument("--cohort", type=Path, required=True)
    cohort_run.add_argument(
        "--output-root",
        type=Path,
        help="Artifact-level inference root; case directories are created below it.",
    )
    cohort_run.add_argument("--limit", type=int)
    cohort_run.add_argument("--force", action="store_true")
    cohort_run.add_argument("--continue-on-error", action="store_true")
    cohort_run.add_argument("--num-rollouts", type=int)
    cohort_run.add_argument("--max-new-tokens", type=int)
    cohort_run.add_argument("--temperature", type=float)
    cohort_run.add_argument("--top-p", type=float)
    cohort_run.add_argument("--top-k", type=int)
    cohort_run.add_argument("--base-seed", type=int)
    sample_group = cohort_run.add_mutually_exclusive_group()
    sample_group.add_argument("--do-sample", dest="do_sample", action="store_true")
    sample_group.add_argument("--greedy", dest="do_sample", action="store_false")
    cohort_run.set_defaults(do_sample=None)
    cohort_run.add_argument("--repetition-penalty", type=float)
    cohort_run.add_argument("--context-policy", choices=("left", "error"))
    cohort_run.add_argument("--include-token-log-probabilities", action="store_true")
    cohort_run.add_argument("--device")
    cohort_run.add_argument("--dtype")
    cohort_run.add_argument("--attention-implementation")
    cohort_run.add_argument("--skip-hash-verification", action="store_true")
    cohort_run.add_argument(
        "--boundary-policy",
        choices=("strict_encounter", "matching_end", "any_encounter_end"),
    )

    run_parser = subparsers.add_parser("run")
    _common(run_parser)
    _case_source_arguments(run_parser)
    _encounter_selector(run_parser)
    run_parser.add_argument("--output-root", type=Path)
    run_parser.add_argument("--num-rollouts", type=int)
    run_parser.add_argument("--max-new-tokens", type=int)
    run_parser.add_argument("--temperature", type=float)
    run_parser.add_argument("--top-p", type=float)
    run_parser.add_argument("--top-k", type=int)
    run_parser.add_argument("--base-seed", type=int)
    sample_group = run_parser.add_mutually_exclusive_group()
    sample_group.add_argument("--do-sample", dest="do_sample", action="store_true")
    sample_group.add_argument("--greedy", dest="do_sample", action="store_false")
    run_parser.set_defaults(do_sample=None)
    run_parser.add_argument("--repetition-penalty", type=float)
    run_parser.add_argument("--context-policy", choices=("left", "error"))
    run_parser.add_argument("--include-token-log-probabilities", action="store_true")
    run_parser.add_argument("--device")
    run_parser.add_argument("--dtype")
    run_parser.add_argument("--attention-implementation")
    run_parser.add_argument("--skip-hash-verification", action="store_true")
    run_parser.add_argument(
        "--boundary-policy",
        choices=("strict_encounter", "matching_end", "any_encounter_end"),
        help=(
            "Encounter-completion boundary policy. strict_encounter stops at "
            "the first matching end or structural failure boundary."
        ),
    )
    run_parser.add_argument(
        "--stop-at-any-encounter-end",
        action="store_true",
        help=(
            "Deprecated alias for --boundary-policy any_encounter_end."
        ),
    )
    return parser


def _resolved_paths(
    *,
    project_root: Path,
    config: dict[str, Any],
    dataset_size: str,
    tokenized_override: Path | None,
    meds_override: Path | None,
) -> tuple[Path, Path]:
    paths = config["paths"]
    tokenized = (
        tokenized_override
        if tokenized_override is not None
        else project_root / paths["tokenized_root"] / dataset_size
    )
    meds = (
        meds_override
        if meds_override is not None
        else project_root / paths["meds_root"] / dataset_size
    )
    return tokenized.resolve(), meds.resolve()


def _sampling(args: argparse.Namespace, config: dict[str, Any]) -> RolloutSamplingConfig:
    defaults = dict(config["generation"])
    for name in (
        "num_rollouts",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "base_seed",
        "context_policy",
    ):
        value = getattr(args, name, None)
        if value is not None:
            defaults[name] = value
    do_sample = getattr(args, "do_sample", None)
    if do_sample is not None:
        defaults["do_sample"] = bool(do_sample)
    if args.include_token_log_probabilities:
        defaults["include_token_log_probabilities"] = True
    return RolloutSamplingConfig(**defaults)


def _case_rows(cases: Sequence[EncounterCase]) -> list[dict[str, Any]]:
    return [
        {
            "encounter_index": case.encounter_index,
            "encounter_id": case.encounter_id,
            "date": None if case.cutoff_time is None else case.cutoff_time.date(),
            "encounter_type": case.encounter_type,
            "prompt_tokens": len(case.prompt_token_ids),
            "target_tokens": len(case.observed_target_token_ids),
            "cutoff_time": case.cutoff_time,
            "target_end_time": case.target_end_time,
        }
        for case in cases
    ]


def _string(value: Any) -> str:
    return "" if value is None else str(value)


def _print_table(
    rows: Sequence[dict[str, Any]],
    *,
    columns: Sequence[tuple[str, str]],
) -> None:
    if not rows:
        print("No matching rows.")
        return
    widths: dict[str, int] = {}
    for key, heading in columns:
        widths[key] = max(
            len(heading),
            max(len(_string(row.get(key))) for row in rows),
        )
    header = "  ".join(heading.ljust(widths[key]) for key, heading in columns)
    rule = "  ".join("-" * widths[key] for key, _ in columns)
    print(header)
    print(rule)
    for row in rows:
        print(
            "  ".join(
                _string(row.get(key)).ljust(widths[key])
                for key, _ in columns
            )
        )


def _show_case_payload(
    case: EncounterCase,
    *,
    vocabulary: SeekVocabulary,
    prompt_tail: int,
) -> dict[str, Any]:
    if prompt_tail < 0:
        raise ValueError("prompt_tail cannot be negative")
    prompt_tokens = [vocabulary.token(token_id) for token_id in case.prompt_token_ids]
    observed_tokens = [
        vocabulary.token(token_id) for token_id in case.observed_target_token_ids
    ]
    parsed = parse_timeline(
        (*case.prompt_token_ids, *case.observed_target_token_ids),
        vocabulary=vocabulary,
        mode="continuation",
        continuation_token_start=len(case.prompt_token_ids),
    )
    observed_events = generated_events(
        parsed,
        prompt_token_count=len(case.prompt_token_ids),
    )
    header_tokens = [
        vocabulary.token(token_id)
        for token_id in case.prompt_token_ids[
            case.encounter_start_token_index : case.cutoff_token_index_exclusive
        ]
    ]
    return {
        "evaluation_case_id": case.evaluation_case_id,
        "subject_id": case.subject_id,
        "split": case.split,
        "encounter_index": case.encounter_index,
        "encounter_id": case.encounter_id,
        "encounter_type": case.encounter_type,
        "cutoff_time": case.cutoff_time,
        "target_end_time": case.target_end_time,
        "prompt_token_count": len(case.prompt_token_ids),
        "observed_target_token_count": len(case.observed_target_token_ids),
        "encounter_header_tokens": header_tokens,
        "prompt_tail_tokens": prompt_tokens[-prompt_tail:] if prompt_tail else [],
        "observed_target_tokens": observed_tokens,
        "observed_events": [event.to_record() for event in observed_events],
    }


def _print_case_text(payload: dict[str, Any]) -> None:
    print("\n=== CASE ===")
    print(f"Case:             {payload['evaluation_case_id']}")
    print(f"Subject:          {payload['subject_id']}")
    print(f"Encounter index:  {payload['encounter_index']} (zero-based)")
    print(f"Encounter ID:     {payload['encounter_id']}")
    print(f"Encounter type:   {payload['encounter_type']}")
    print(f"Cutoff time:      {payload['cutoff_time']}")
    print(f"Observed end:     {payload['target_end_time']}")
    print(f"Prompt tokens:    {payload['prompt_token_count']}")
    print(f"Observed tokens:  {payload['observed_target_token_count']}")

    print("\n=== ENCOUNTER HEADER IN PROMPT ===")
    print(" ".join(payload["encounter_header_tokens"]))

    print("\n=== FINAL PROMPT TOKENS ===")
    print(" ".join(payload["prompt_tail_tokens"]))

    print("\n=== HIDDEN OBSERVED TOKENS ===")
    print(" ".join(payload["observed_target_tokens"]))

    print("\n=== HIDDEN OBSERVED EVENTS ===")
    for event in payload["observed_events"]:
        value = "" if event["value"] is None else f" | {event['value']}"
        validity = "valid" if event["is_valid"] else "INVALID"
        print(
            f"{event['event_type']:24s} "
            f"{event['code']}{value} [{validity}]"
        )


def _loaded_cases(
    *,
    args: argparse.Namespace,
    project_root: Path,
    config: dict[str, Any],
    model_root: Path,
) -> tuple[tuple[EncounterCase, ...], SeekVocabulary, Any]:
    run_root = resolve_run_root(model_root, args.model_run)
    metadata = load_run_metadata(
        run_root,
        verify_hashes=not getattr(args, "skip_hash_verification", False),
    )
    vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
    tokenized_root, meds_root = _resolved_paths(
        project_root=project_root,
        config=config,
        dataset_size=metadata.dataset_size,
        tokenized_override=getattr(args, "tokenized_root", None),
        meds_override=getattr(args, "meds_root", None),
    )
    cases = load_encounter_cases(
        tokenized_root_or_path=tokenized_root,
        vocabulary=vocabulary,
        subject_id=args.subject_id,
        split=args.split,
        meds_root_or_path=None if args.without_meds else meds_root,
    )
    return cases, vocabulary, metadata


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    project_root = args.project_root.resolve()
    config = _load_config(args.config.resolve())
    model_root = project_root / config["paths"]["model_root"]

    if args.command == "inspect":
        report = inspect_artifact(
            model_root=model_root,
            run=args.model_run,
            selector=args.artifact,
            verify_hashes=not args.skip_hash_verification,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    if args.command == "subjects":
        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(run_root)
        tokenized_root, _ = _resolved_paths(
            project_root=project_root,
            config=config,
            dataset_size=metadata.dataset_size,
            tokenized_override=args.tokenized_root,
            meds_override=None,
        )
        rows = list_subjects(
            tokenized_root,
            split=args.split,
            limit=args.limit,
        )
        print(json.dumps(rows, indent=2, default=str))
        return

    if args.command == "run-cohort":
        cohort_manifest, cohort_cases = load_encounter_cohort(args.cohort)
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("limit must be at least one")
            cohort_cases = cohort_cases[: args.limit]
        if not cohort_cases:
            raise ValueError("The selected cohort contains no cases")

        run_root = resolve_run_root(model_root, args.model_run)
        metadata = load_run_metadata(
            run_root,
            verify_hashes=not args.skip_hash_verification,
        )
        cohort_vocabulary_hash = cohort_manifest.get("vocabulary", {}).get("sha256")
        model_vocabulary_hash = _sha256(metadata.vocabulary_path)
        if (
            cohort_vocabulary_hash is not None
            and str(cohort_vocabulary_hash) != model_vocabulary_hash
        ):
            raise ValueError(
                "Cohort and model vocabularies differ: "
                f"{cohort_vocabulary_hash} != {model_vocabulary_hash}"
            )

        loading = config["model_loading"]
        bundle = load_model_bundle(
            model_root=model_root,
            run=args.model_run,
            artifact=args.artifact,
            device=args.device or loading["device"],
            dtype=args.dtype or loading["dtype"],
            attention_implementation=(
                args.attention_implementation
                or loading["attention_implementation"]
            ),
            verify_hashes=not args.skip_hash_verification,
        )
        sampling = _sampling(args, config)
        boundary_policy = args.boundary_policy or config.get(
            "encounter_completion", {}
        ).get("boundary_policy", "strict_encounter")
        output_base = (
            args.output_root.resolve()
            if args.output_root is not None
            else (
                project_root
                / config["paths"]["output_root"]
                / bundle.run_name
                / bundle.artifact.name
            ).resolve()
        )
        records: list[dict[str, Any]] = []
        pending_error: Exception | None = None
        for position, case in enumerate(cohort_cases, start=1):
            case_root = output_base / case.evaluation_case_id.replace(":", "_")
            existing = case_root / "rollout_manifest.json"
            if existing.exists() and not args.force:
                existing_manifest = json.loads(existing.read_text(encoding="utf-8"))
                compatibility_errors = rollout_manifest_compatibility_errors(
                    existing_manifest,
                    run_name=bundle.run_name,
                    artifact_name=bundle.artifact.name,
                    evaluation_case_id=case.evaluation_case_id,
                    sampling=sampling,
                    boundary_policy=boundary_policy,
                    execution_config=bundle.execution_metadata,
                )
                if compatibility_errors:
                    details = "\n  - ".join(compatibility_errors)
                    raise ValueError(
                        "Existing rollout directory is incompatible with the requested "
                        f"generation configuration: {case_root}\n  - {details}\n"
                        "Use --force to replace it, or choose a different output root."
                    )
                LOGGER.info(
                    "[%s/%s] Reusing compatible existing %s",
                    position,
                    len(cohort_cases),
                    case.evaluation_case_id,
                )
                records.append(
                    {
                        "evaluation_case_id": case.evaluation_case_id,
                        "status": "skipped_compatible_existing",
                        "usable_rollouts": existing_manifest.get(
                            "usable_rollouts"
                        ),
                        "requested_rollouts": existing_manifest.get(
                            "requested_rollouts"
                        ),
                        "output_root": str(case_root),
                    }
                )
                continue
            if case_root.exists() and args.force:
                shutil.rmtree(case_root)
            LOGGER.info(
                "[%s/%s] Generating %s",
                position,
                len(cohort_cases),
                case.evaluation_case_id,
            )
            try:
                stopping = encounter_end_stopping_rule(
                    case,
                    bundle=bundle,
                    policy=boundary_policy,
                )
                rollouts = generate_rollouts(
                    bundle=bundle,
                    case=case,
                    stopping_rule=stopping,
                    config=sampling,
                )
                manifest = write_rollout_artifacts(
                    output_root=case_root,
                    case=case,
                    rollouts=rollouts,
                    vocabulary=bundle.vocabulary,
                    run_name=bundle.run_name,
                    artifact_name=bundle.artifact.name,
                    artifact_step=bundle.artifact.step,
                    run_identity=bundle.metadata.run_identity,
                    sampling_config={
                        **asdict(sampling),
                        "encounter_boundary_policy": boundary_policy,
                    },
                    execution_config=bundle.execution_metadata,
                )
                records.append(
                    {
                        "evaluation_case_id": case.evaluation_case_id,
                        "status": "completed",
                        "usable_rollouts": manifest["usable_rollouts"],
                        "requested_rollouts": manifest["requested_rollouts"],
                        "output_root": str(case_root),
                    }
                )
            except Exception as error:
                records.append(
                    {
                        "evaluation_case_id": case.evaluation_case_id,
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "output_root": str(case_root),
                    }
                )
                LOGGER.exception("Cohort case failed: %s", case.evaluation_case_id)
                if not args.continue_on_error:
                    pending_error = error
                    break

        batch_manifest = {
            "format_version": "0.2",
            "cohort_name": cohort_manifest["name"],
            "cohort_identity": cohort_manifest["cohort_identity"],
            "run_name": bundle.run_name,
            "artifact_name": bundle.artifact.name,
            "artifact_step": bundle.artifact.step,
            "boundary_policy": boundary_policy,
            "sampling": asdict(sampling),
            "execution": bundle.execution_metadata,
            "requested_cases": len(cohort_cases),
            "attempted_cases": len(records),
            "completed_cases": sum(row["status"] == "completed" for row in records),
            "reused_cases": sum(
                row["status"] == "skipped_compatible_existing" for row in records
            ),
            # Backward-compatible alias for earlier batch manifests.
            "skipped_cases": sum(
                row["status"] == "skipped_compatible_existing" for row in records
            ),
            "failed_cases": sum(row["status"] == "failed" for row in records),
            "cases": records,
        }
        batch_root = (
            output_base
            / "cohorts"
            / _slug(cohort_manifest["name"])
        )
        batch_path = batch_root / "cohort_rollout_manifest.json"
        _write_json(batch_path, batch_manifest)
        print(json.dumps(batch_manifest, indent=2, sort_keys=True, default=str))
        print(f"Batch manifest: {batch_path.resolve()}")
        if pending_error is not None:
            raise pending_error
        return

    cases, vocabulary, metadata = _loaded_cases(
        args=args,
        project_root=project_root,
        config=config,
        model_root=model_root,
    )

    if args.command == "cases":
        cases = filter_encounter_cases(
            cases,
            encounter_types=args.encounter_type,
            minimum_target_tokens=args.min_target_tokens,
            maximum_target_tokens=args.max_target_tokens,
        )
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("limit must be at least one")
            cases = cases[: args.limit]
        rows = _case_rows(cases)
        if args.format == "json":
            print(json.dumps(rows, indent=2, default=str))
        else:
            _print_table(
                rows,
                columns=(
                    ("encounter_index", "INDEX"),
                    ("date", "DATE"),
                    ("encounter_type", "TYPE"),
                    ("target_tokens", "TARGET"),
                    ("prompt_tokens", "PROMPT"),
                    ("encounter_id", "ENCOUNTER_ID"),
                ),
            )
        return

    case = select_encounter_case(
        cases,
        encounter_index=args.encounter_index,
        encounter_id=args.encounter_id,
    )

    if args.command == "show-case":
        payload = _show_case_payload(
            case,
            vocabulary=vocabulary,
            prompt_tail=args.prompt_tail,
        )
        if args.format == "json":
            print(json.dumps(payload, indent=2, default=str))
        else:
            _print_case_text(payload)
        return

    loading = config["model_loading"]
    bundle = load_model_bundle(
        model_root=model_root,
        run=args.model_run,
        artifact=args.artifact,
        device=args.device or loading["device"],
        dtype=args.dtype or loading["dtype"],
        attention_implementation=(
            args.attention_implementation or loading["attention_implementation"]
        ),
        verify_hashes=not args.skip_hash_verification,
    )
    sampling = _sampling(args, config)
    configured_policy = config.get("encounter_completion", {}).get(
        "boundary_policy",
        "strict_encounter",
    )
    boundary_policy = (
        "any_encounter_end"
        if args.stop_at_any_encounter_end
        else (args.boundary_policy or configured_policy)
    )
    stopping = encounter_end_stopping_rule(
        case,
        bundle=bundle,
        policy=boundary_policy,
    )
    rollouts = generate_rollouts(
        bundle=bundle,
        case=case,
        stopping_rule=stopping,
        config=sampling,
    )

    if args.output_root is None:
        output_root = (
            project_root
            / config["paths"]["output_root"]
            / bundle.run_name
            / bundle.artifact.name
            / case.evaluation_case_id.replace(":", "_")
        )
    else:
        output_root = args.output_root
    manifest = write_rollout_artifacts(
        output_root=output_root,
        case=case,
        rollouts=rollouts,
        vocabulary=bundle.vocabulary,
        run_name=bundle.run_name,
        artifact_name=bundle.artifact.name,
        artifact_step=bundle.artifact.step,
        run_identity=bundle.metadata.run_identity,
        sampling_config={
            **asdict(sampling),
            "encounter_boundary_policy": boundary_policy,
        },
        execution_config=bundle.execution_metadata,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    print(f"Output: {output_root.resolve()}")


if __name__ == "__main__":
    main()
