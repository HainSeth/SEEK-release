#!/usr/bin/env python3
"""Run resumable high-throughput SEEK future rollouts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.adaptive_batched_future_rollout import (
    run_adaptive_batched_future_forecast_rollouts,
)
from seek.evaluation.progress import ProgressReporter
from seek.inference.loading import load_model_bundle
from seek.inference.schemas import RolloutSamplingConfig

PRODUCTION_GENERATION_BATCH_SIZE = 4096
PRODUCTION_GENERATION_WINDOW_SIZE = 4096


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    parser.add_argument("--model-run", required=True)
    parser.add_argument("--artifact", default="final")
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-rollouts", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--chunk-new-tokens", type=int, default=128)
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=PRODUCTION_GENERATION_BATCH_SIZE,
        help=(
            "Maximum draining generation batch size. Production default is 4096. "
            "Completed trajectories are not replaced until the draining group "
            "finishes. CUDA OOM backoff may split a group into smaller draining "
            "groups."
        ),
    )
    parser.add_argument(
        "--generation-window-size",
        type=int,
        default=PRODUCTION_GENERATION_WINDOW_SIZE,
        help=(
            "Durable generation window size. Production default is 4096, matching "
            "the measured high-throughput operating point on SEEK-T/A100. Larger "
            "values may be supplied explicitly for other models or accelerators."
        ),
    )
    oom_group = parser.add_mutually_exclusive_group()
    oom_group.add_argument(
        "--oom-backoff",
        dest="oom_backoff",
        action="store_true",
        help=(
            "Split an OOMing draining group and periodically probe upward again "
            "within the configured batch ceiling (default)."
        ),
    )
    oom_group.add_argument(
        "--no-oom-backoff",
        dest="oom_backoff",
        action="store_false",
        help="Use fixed draining groups and propagate CUDA OOM.",
    )
    parser.set_defaults(oom_backoff=True)
    parser.add_argument("--base-seed", type=int, default=1729)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attention-implementation", default="sdpa")
    parser.add_argument("--skip-hash-verification", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--progress-interval-seconds", type=float, default=20.0)
    return parser


def main() -> None:
    args = _parser().parse_args()
    bundle = load_model_bundle(
        model_root=args.model_root,
        run=args.model_run,
        artifact=args.artifact,
        device=args.device,
        dtype=args.dtype,
        attention_implementation=args.attention_implementation,
        verify_hashes=not args.skip_hash_verification,
    )
    sampling = RolloutSamplingConfig(
        num_rollouts=args.num_rollouts,
        max_new_tokens=args.max_new_tokens,
        do_sample=not args.no_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        base_seed=args.base_seed,
        context_policy="left",
    )
    progress = ProgressReporter(
        "batched-future-rollout",
        heartbeat_seconds=args.progress_interval_seconds,
    )
    result = run_adaptive_batched_future_forecast_rollouts(
        bundle=bundle,
        cohort_root=args.cohort.resolve(),
        sampling=sampling,
        chunk_new_tokens=args.chunk_new_tokens,
        generation_batch_size=args.generation_batch_size,
        generation_window_size=args.generation_window_size,
        limit=args.limit,
        progress=progress,
        output_root=args.output_root.resolve(),
        restart=args.restart,
        oom_backoff=bool(args.oom_backoff),
    )
    print("\n=== BATCHED FUTURE ROLLOUTS COMPLETE ===")
    print(f"Run/artifact:      {bundle.run_name} / {bundle.artifact.name}")
    print(f"Requested batch:   {result['requested_generation_batch_size']}")
    print(f"Stable batch:      {result['resolved_generation_batch_size']}")
    print(f"OOM retries:       {result['oom_retry_count']}")
    print(f"Probe attempts:    {result['probe_attempt_count']}")
    print(f"Probe OOMs:        {result['probe_oom_count']}")
    print(f"Window batches:    {result['window_generation_batch_sizes']}")
    print(f"Window groups:     {result['window_generation_group_sizes']}")
    print(f"Window size:       {args.generation_window_size}")
    print(f"Rollouts:          {result['rollout_count']:,}")
    print(f"Events:            {result['event_count']:,}")
    print(f"Generation time:   {result['runtime_seconds']:.1f}s")
    print(f"Current invocation:{result['invocation_runtime_seconds']:.1f}s")
    print(f"Reused windows:    {result['reused_windows']}")
    print(f"Manifest:          {result['manifest']}")
    print(f"Rollouts:          {result['rollouts']}")
    print(f"Events:            {result['events']}")


if __name__ == "__main__":
    main()
