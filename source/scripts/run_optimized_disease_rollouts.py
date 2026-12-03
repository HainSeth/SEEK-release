#!/usr/bin/env python3
"""Run optimized resumable SEEK disease-risk rollouts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.optimized_disease import run_optimized_disease_rollouts
from seek.evaluation.progress import ProgressReporter
from seek.inference.loading import load_model_bundle
from seek.inference.schemas import RolloutSamplingConfig


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    p.add_argument("--model-run", required=True)
    p.add_argument("--artifact", default="final")
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--num-rollouts", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=32768)
    p.add_argument("--chunk-new-tokens", type=int, default=128)
    p.add_argument("--generation-batch-size", type=int, default=4096)
    p.add_argument("--generation-window-size", type=int, default=4096)
    p.add_argument("--base-seed", type=int, default=1729)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attention-implementation", default="sdpa")
    p.add_argument("--skip-hash-verification", action="store_true")
    p.add_argument("--restart", action="store_true")
    p.add_argument("--no-oom-backoff", action="store_true")
    p.add_argument("--progress-interval-seconds", type=float, default=20.0)
    return p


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
        num_rollouts=int(args.num_rollouts),
        max_new_tokens=int(args.max_new_tokens),
        do_sample=True,
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        top_k=int(args.top_k),
        repetition_penalty=float(args.repetition_penalty),
        base_seed=int(args.base_seed),
        context_policy="left",
    )
    progress = ProgressReporter(
        "optimized-disease-rollout",
        heartbeat_seconds=float(args.progress_interval_seconds),
    )
    result = run_optimized_disease_rollouts(
        bundle=bundle,
        cohort_root=args.cohort.resolve(),
        sampling=sampling,
        chunk_new_tokens=int(args.chunk_new_tokens),
        generation_batch_size=int(args.generation_batch_size),
        generation_window_size=int(args.generation_window_size),
        output_root=args.output_root.resolve(),
        limit=args.limit,
        restart=bool(args.restart),
        oom_backoff=not bool(args.no_oom_backoff),
        progress=progress,
    )
    print("\n=== OPTIMIZED DISEASE ROLLOUTS COMPLETE ===")
    print(f"Run/artifact:      {bundle.run_name} / {bundle.artifact.name}")
    print(f"Requested batch:   {result['requested_generation_batch_size']}")
    print(f"Stable batch:      {result['resolved_generation_batch_size']}")
    print(f"OOM retries:       {result['oom_retry_count']}")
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
