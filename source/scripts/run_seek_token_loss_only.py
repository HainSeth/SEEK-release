#!/usr/bin/env python3
"""Run only the frozen packed-window held-out token-loss evaluation for one SEEK checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seek.evaluation.benchmark import load_benchmark_spec
from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.evaluation.token_loss import (
    evaluate_token_loss,
    load_token_loss_sample,
    write_token_loss_evaluation,
)
from seek.inference.artifacts import load_run_metadata, resolve_run_root

DEFAULT_SPEC = ROOT / "config/evaluation/seek_foundation_v1_0_2.yaml"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-run", required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attention-implementation", default="sdpa")
    p.add_argument("--skip-hash-verification", action="store_true")
    return p


def _resolve(project_root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (project_root / value).resolve()


def main() -> None:
    args = _parser().parse_args()
    project_root = args.project_root.resolve()
    model_root = _resolve(project_root, args.model_root)
    spec_path = _resolve(project_root, args.spec)
    spec = load_benchmark_spec(spec_path)
    run_root = resolve_run_root(model_root, str(args.model_run))
    metadata = load_run_metadata(run_root, verify_hashes=not args.skip_hash_verification)
    dataset_size = str(metadata.dataset_size)
    stream_root = project_root / "data/cache/training/streams" / dataset_size
    sample_cfg = spec["frozen_inputs"]["token_loss_sample"]
    sample_path = _resolve(project_root, Path(sample_cfg["path"]))
    sample = load_token_loss_sample(sample_path)
    label = f"step_{int(args.artifact):08d}" if str(args.artifact).isdigit() else str(args.artifact)
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else project_root
        / "reports/experiments/seek-m-repeated-exposure-v1"
        / str(args.model_run)
        / label
        / "token_loss"
    )

    print("=== SEEK TOKEN-LOSS-ONLY EVALUATION ===")
    print(f"run/artifact:     {args.model_run} / {args.artifact}")
    print(f"frozen sample:    {sample_path}")
    print(f"held-out split:   {spec['benchmark']['held_out_split']}")
    print(f"output:           {output_root}")
    print("rollout inference: none")

    measurement = PhaseMeasurement(
        name="token_loss_only",
        scope="experiment_stage",
        category="model_forward",
        backend="huggingface-token-loss-only",
    )
    with measure_phase(measurement):
        result = evaluate_token_loss(
            model_root=model_root,
            run=str(args.model_run),
            artifact=str(args.artifact),
            stream_root=stream_root,
            split=str(spec["benchmark"]["held_out_split"]),
            device=str(args.device),
            dtype=str(args.dtype),
            attention_implementation=str(args.attention_implementation),
            sample=sample,
            verify_hashes=not args.skip_hash_verification,
        )
        files = write_token_loss_evaluation(result=result, output_root=output_root)

    overall = result.get("overall") or {}
    record = measurement.record or {}
    print(f"overall NLL:       {overall.get('mean_nll')}")
    print(f"perplexity:        {overall.get('perplexity')}")
    print(f"target tokens:     {overall.get('target_count')}")
    print(f"wall seconds:      {record.get('wall_seconds')}")
    print(f"summary:           {files['summary_json']}")


if __name__ == "__main__":
    main()
