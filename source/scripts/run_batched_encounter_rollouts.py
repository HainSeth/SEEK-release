#!/usr/bin/env python3
"""Run SEEK current-encounter rollouts with batched GPU generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.batched_encounter_rollout import (
    DEFAULT_CASE_WINDOW_SIZE,
    DEFAULT_GENERATION_BATCH_SIZE,
    run_batched_encounter_cohort,
)
from seek.inference.loading import load_model_bundle
from seek.inference.schemas import RolloutSamplingConfig


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    parser.add_argument("--model-run", required=True)
    parser.add_argument("--artifact", default="final")
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-rollouts", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=DEFAULT_GENERATION_BATCH_SIZE,
        help=(
            "Batch-size ceiling. CUDA OOM backoff learns a safe smaller size and "
            "reuses it for later case windows."
        ),
    )
    parser.add_argument(
        "--case-window-size",
        type=int,
        default=DEFAULT_CASE_WINDOW_SIZE,
    )
    parser.add_argument("--base-seed", type=int, default=1729)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument(
        "--boundary-policy",
        choices=("strict_encounter", "matching_end", "any_encounter_end"),
        default="strict_encounter",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attention-implementation", default="sdpa")
    parser.add_argument("--skip-hash-verification", action="store_true")
    parser.add_argument("--restart", action="store_true")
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
        include_token_log_probabilities=False,
    )
    result = run_batched_encounter_cohort(
        bundle=bundle,
        cohort_root=args.cohort.resolve(),
        sampling=sampling,
        boundary_policy=args.boundary_policy,
        output_root=args.output_root.resolve(),
        generation_batch_size=args.generation_batch_size,
        case_window_size=args.case_window_size,
        limit=args.limit,
        restart=args.restart,
    )
    print("\n=== BATCHED CURRENT-ENCOUNTER ROLLOUTS COMPLETE ===")
    print(f"Run/artifact:      {bundle.run_name} / {bundle.artifact.name}")
    print(f"Cases requested:   {result['requested_cases']}")
    print(f"Cases completed:   {result['completed_cases']}")
    print(f"Cases reused:      {result['reused_cases']}")
    print(f"Batch ceiling:     {args.generation_batch_size}")
    print(f"Window requested:  {result['window_requested_generation_batch_sizes']}")
    print(f"Resolved batches:  {result['resolved_generation_batch_sizes']}")
    print(f"Final stable batch:{result['final_stable_generation_batch_size']}")
    print(f"OOM retries:       {result['oom_retry_count']}")
    print(f"Manifest:          {result['manifest']}")
    print(json.dumps({
        "requested_cases": result["requested_cases"],
        "completed_cases": result["completed_cases"],
        "reused_cases": result["reused_cases"],
        "oom_retry_count": result["oom_retry_count"],
        "window_requested_generation_batch_sizes": result[
            "window_requested_generation_batch_sizes"
        ],
        "resolved_generation_batch_sizes": result["resolved_generation_batch_sizes"],
        "final_stable_generation_batch_size": result[
            "final_stable_generation_batch_size"
        ],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
