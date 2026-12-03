#!/usr/bin/env python3
"""Prepare, inspect, benchmark, train, and evaluate SEEK foundation models."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.training.core import (
    PROJECT_ROOT,
    load_yaml,
    resolve_training_configuration,
    write_json,
)
from seek.training.packing import prepare_streams
from seek.training.trainer import (
    benchmark_model,
    evaluate_artifact,
    inspect_profiles,
    train_model,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "training" / "seek.yaml"


def _paths(
    *,
    project_root: Path,
    config: dict[str, Any],
    size: str,
) -> dict[str, Path]:
    paths = config["paths"]
    return {
        "tokenized": project_root / paths["tokenized_root"] / size,
        "stream": project_root / paths["stream_root"] / size,
        "models": project_root / paths["model_root"],
        "reports": project_root / paths["report_root"],
    }


def _runtime_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    names = (
        "context_length",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "epochs",
        "planned_total_steps",
        "stop_after_step",
        "peak_learning_rate",
        "mixed_precision",
        "log_every_steps",
        "evaluate_every_steps",
        "checkpoint_every_steps",
        "periodic_tuning_batches",
        "full_tuning_at_end",
    )
    for name in names:
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    return overrides


def _ensure_streams(
    *,
    paths: dict[str, Path],
    config: dict[str, Any],
    force: bool,
) -> dict[str, Any]:
    return prepare_streams(
        tokenized_root=paths["tokenized"],
        output_root=paths["stream"],
        separator_token=config["special_tokens"]["patient_separator"],
        force=force,
    )


def _use_or_prepare_streams(
    *,
    paths: dict[str, Path],
    config: dict[str, Any],
    prepare_if_missing: bool,
) -> dict[str, Any]:
    """Use an existing prepared stream cache without requiring source Parquets.

    Packed streams are portable training inputs.  Once a passing stream manifest
    exists, training/benchmarking should not call ``prepare_streams`` merely to
    re-derive its source fingerprint because that unnecessarily requires the
    original patient-level tokenized Parquet shards to be staged on the compute
    host.  The trainer still validates the staged vocabulary/tokenizer hashes
    against the prepared stream manifest before optimization begins.
    """

    manifest_path = paths["stream"] / "stream_manifest.json"
    if manifest_path.exists():
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object: {manifest_path}")
        if value.get("status") != "passed":
            raise ValueError(f"Prepared stream manifest is not valid: {manifest_path}")
        return value
    if not prepare_if_missing:
        raise FileNotFoundError(
            f"Prepared streams are missing: {manifest_path}. "
            "Automatic stream preparation was disabled."
        )
    return _ensure_streams(paths=paths, config=config, force=False)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SEEK medical event foundation-model training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Build explicit-separator dense-packing token streams.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    prepare_parser.add_argument(
        "--sizes", nargs="+", required=True, choices=("small", "full")
    )
    prepare_parser.add_argument("--force", action="store_true")

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect vocabulary compatibility and model parameter counts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    inspect_parser.add_argument("--size", required=True, choices=("small", "full"))
    inspect_parser.add_argument("--output", type=Path)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Measure local forward/backward throughput.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    benchmark_parser.add_argument("--size", required=True, choices=("small", "full"))
    benchmark_parser.add_argument("--model", required=True)
    benchmark_parser.add_argument("--profile", default="local-cpu")
    benchmark_parser.add_argument(
        "--context-lengths", nargs="+", type=int, default=[128, 256, 512]
    )
    benchmark_parser.add_argument("--steps", type=int, default=10)
    benchmark_parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    benchmark_parser.add_argument("--prepare-if-missing", action="store_true")

    run_parser = subparsers.add_parser(
        "run",
        help="Train or resume a randomly initialized SEEK Qwen2 causal model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_parser.add_argument("--size", required=True, choices=("small", "full"))
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--profile", required=True)
    run_parser.add_argument("--run-name", required=True)
    run_parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    run_parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        help="Resume from the latest checkpoint or a named checkpoint path.",
    )
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument(
        "--no-prepare-if-missing",
        action="store_true",
        help="Fail instead of preparing missing packed streams automatically.",
    )
    run_parser.add_argument("--context-length", type=int)
    run_parser.add_argument("--micro-batch-size", type=int)
    run_parser.add_argument("--gradient-accumulation-steps", type=int)
    run_parser.add_argument("--epochs", type=int)
    run_parser.add_argument(
        "--planned-total-steps",
        type=int,
        help=(
            "Immutable optimizer-step horizon used by the learning-rate schedule. "
            "When omitted, epochs and stream size determine the plan."
        ),
    )
    run_parser.add_argument(
        "--stop-after-step",
        type=int,
        help=(
            "Absolute global step at which this invocation pauses. It may be "
            "increased on a later --resume invocation without changing run identity."
        ),
    )
    run_parser.add_argument("--peak-learning-rate", type=float)
    run_parser.add_argument("--mixed-precision", choices=("auto", "no", "fp16", "bf16"))
    run_parser.add_argument(
        "--log-every-steps",
        type=int,
        help="Write training loss, elapsed time, and ETA every N optimizer steps.",
    )
    run_parser.add_argument(
        "--evaluate-every-steps",
        type=int,
        help="Run the fixed periodic tuning sample every N optimizer steps.",
    )
    run_parser.add_argument("--checkpoint-every-steps", type=int)
    run_parser.add_argument("--periodic-tuning-batches", type=int)
    run_parser.add_argument(
        "--full-tuning-at-end",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Run a complete tuning evaluation only when the planned training "
            "horizon is reached. It is skipped when an invocation pauses early."
        ),
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a frozen best or final artifact on tuning or held_out.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    evaluate_parser.add_argument("--run-name", required=True)
    evaluate_parser.add_argument(
        "--split", required=True, choices=("tuning", "held_out")
    )
    evaluate_parser.add_argument("--artifact", default="best", choices=("best", "final"))
    evaluate_parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    evaluate_parser.add_argument("--batch-size", type=int)
    evaluate_parser.add_argument(
        "--max-evaluation-batches",
        type=int,
        help=(
            "Evaluate only the first N batches per process. Omit for the full split."
        ),
    )
    evaluate_parser.add_argument(
        "--progress-every-batches",
        type=int,
        help=(
            "Print elapsed time and ETA every N evaluation batches. By default, "
            "approximately ten progress updates are printed."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    project_root = args.project_root.resolve()
    config = load_yaml(args.config.resolve())

    if args.command == "prepare":
        for size in args.sizes:
            paths = _paths(project_root=project_root, config=config, size=size)
            manifest = _ensure_streams(
                paths=paths,
                config=config,
                force=args.force,
            )
            print(
                f"Prepared {size}: "
                f"{manifest['splits']['train']['stream_token_count']:,} train tokens, "
                f"separator id {manifest['patient_separator_token_id']}"
            )
        return

    if args.command == "inspect":
        paths = _paths(project_root=project_root, config=config, size=args.size)
        report = inspect_profiles(config=config, tokenized_root=paths["tokenized"])
        rendered = json.dumps(report, indent=2, sort_keys=True)
        print(rendered)
        if args.output:
            write_json(args.output, report)
        return

    if args.command == "benchmark":
        paths = _paths(project_root=project_root, config=config, size=args.size)
        _use_or_prepare_streams(
            paths=paths,
            config=config,
            prepare_if_missing=bool(args.prepare_if_missing),
        )
        resolved = resolve_training_configuration(
            config,
            model_name=args.model,
            runtime_profile=args.profile,
        )
        results = benchmark_model(
            model_profile=resolved["model"],
            runtime=resolved["runtime"],
            stream_root=paths["stream"],
            tokenized_root=paths["tokenized"],
            context_lengths=args.context_lengths,
            steps=args.steps,
            device_request=args.device,
        )
        print(json.dumps(results, indent=2, sort_keys=True))
        return

    if args.command == "run":
        paths = _paths(project_root=project_root, config=config, size=args.size)
        _use_or_prepare_streams(
            paths=paths,
            config=config,
            prepare_if_missing=not bool(args.no_prepare_if_missing),
        )
        resolved = resolve_training_configuration(
            config,
            model_name=args.model,
            runtime_profile=args.profile,
            overrides=_runtime_overrides(args),
        )
        summary = train_model(
            project_root=project_root,
            size=args.size,
            resolved=resolved,
            tokenized_root=paths["tokenized"],
            stream_root=paths["stream"],
            run_root=paths["models"] / args.run_name,
            report_root=paths["reports"] / args.run_name,
            device_request=args.device,
            resume=args.resume,
            force=args.force,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    if args.command == "evaluate":
        model_root = project_root / config["paths"]["model_root"]
        report_root = project_root / config["paths"]["report_root"]
        run_root = model_root / args.run_name
        run_manifest_path = run_root / "run_manifest.json"
        if not run_manifest_path.exists():
            raise FileNotFoundError(f"Missing run manifest: {run_manifest_path}")
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        size = run_manifest["size"]
        paths = _paths(project_root=project_root, config=config, size=size)
        report = evaluate_artifact(
            run_root=run_root,
            report_root=report_root / args.run_name,
            stream_root=paths["stream"],
            split=args.split,
            artifact=args.artifact,
            device_request=args.device,
            batch_size=args.batch_size,
            max_batches=args.max_evaluation_batches,
            progress_every_batches=args.progress_every_batches,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
