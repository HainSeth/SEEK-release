#!/usr/bin/env python3
"""Build one Curiosity-aligned supervised train cohort as resumable Parquet shards.

Logical cohort shards are deterministic and independent of physical workers.
Workers may still target an explicit ``--shard-index`` for compatibility, or
use ``--next-ready`` / ``--watch`` to claim unfinished logical shards from a
shared filesystem queue. This allows additional EFabric workers to join an
active panel build without changing the scientific partition.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    SRC = Path(__file__).resolve().parents[1] / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

from seek.evaluation.supervised_risk_baseline_v2 import DEFAULT_SEED, PANEL_ORDER
from seek.evaluation.supervised_risk_streaming import (
    build_streamed_panel_worker,
    finalize_streamed_panel,
    worker_name,
)
from seek.experiments.file_work_queue import try_claim_work
from seek.inference.vocabulary import SeekVocabulary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZED = PROJECT_ROOT / "data/processed/tokenized/full"
DEFAULT_MEDS = PROJECT_ROOT / "data/interim/meds/full"
DEFAULT_VOCAB = DEFAULT_TOKENIZED / "metadata/vocabulary.parquet"
DEFAULT_EXPERIMENT_ROOT = (
    PROJECT_ROOT / "reports/experiments/seek-supervised-risk-baselines-curiosity-v2"
)
REFERENCE_MAX_FIT_CASES = 5_000_000
REFERENCE_MAX_VALIDATION_CASES = 625_000
REFERENCE_POOL_MAX_CASES = REFERENCE_MAX_FIT_CASES + REFERENCE_MAX_VALIDATION_CASES


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, choices=PANEL_ORDER)
    p.add_argument("--tokenized-root", type=Path, default=DEFAULT_TOKENIZED)
    p.add_argument("--meds-root", type=Path, default=DEFAULT_MEDS)
    p.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCAB)
    p.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    p.add_argument("--candidate-subjects", type=int, default=REFERENCE_POOL_MAX_CASES)
    p.add_argument("--pool-max-cases", type=int, default=REFERENCE_POOL_MAX_CASES)
    p.add_argument("--subject-batch-size", type=int, default=1000)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--minimum-prior-encounters", type=int, default=3)
    p.add_argument("--transition-grace-hours", type=float, default=24.0)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--next-ready",
        action="store_true",
        help="Claim one unfinished logical shard, build it, then exit.",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="Keep claiming unfinished logical shards until the panel is complete.",
    )
    p.add_argument("--poll-seconds", type=float, default=10.0)
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute claimed worker batches instead of reusing complete batches.",
    )
    p.add_argument(
        "--no-finalize",
        action="store_true",
        help="Do not write the panel manifest after building all logical shards.",
    )
    p.add_argument(
        "--finalize-only",
        action="store_true",
        help="Do not build a worker; finalize the panel from existing worker manifests.",
    )
    return p


def _worker_complete(output_root: Path, shard_index: int, shard_count: int) -> bool:
    path = output_root / "shards" / worker_name(shard_index, shard_count) / "manifest.json"
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return str(payload.get("status")) == "complete"


def _all_workers_complete(output_root: Path, shard_count: int) -> bool:
    return all(
        _worker_complete(output_root, index, int(shard_count))
        for index in range(int(shard_count))
    )


def _complete_panel(output_root: Path) -> dict | None:
    path = Path(output_root).resolve() / "manifest.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if str(payload.get("status")) == "complete" else None


def main() -> None:
    args = _parser().parse_args()
    if int(args.shard_count) < 1:
        raise SystemExit("--shard-count must be >= 1")
    if not 0 <= int(args.shard_index) < int(args.shard_count):
        raise SystemExit("--shard-index must satisfy 0 <= index < shard-count")
    if args.next_ready and args.watch:
        raise SystemExit("Choose at most one of --next-ready and --watch")
    if args.finalize_only and (args.next_ready or args.watch):
        raise SystemExit("--finalize-only cannot be combined with --next-ready/--watch")

    experiment_root = args.experiment_root.resolve()
    output_root = experiment_root / "cohorts" / args.panel / "train_pool_streamed"

    def finalize_if_claimed() -> dict | None:
        existing = _complete_panel(output_root)
        if existing is not None:
            return existing
        with try_claim_work(
            claim_root=output_root / ".claims",
            work_id="__finalize_cohort__",
            metadata={"stage": "cohort_finalize", "panel": args.panel},
        ) as claim:
            if claim is None:
                return None
            existing = _complete_panel(output_root)
            if existing is not None:
                return existing
            return finalize_streamed_panel(
                output_root=output_root,
                panel=args.panel,
                shard_count=int(args.shard_count),
                max_cases=int(args.pool_max_cases),
            )

    if args.finalize_only:
        final = finalize_if_claimed()
        if final is None:
            raise SystemExit(
                f"Cannot finalize {args.panel}: logical shards are incomplete or another worker is finalizing."
            )
        print(f"[streaming-cohort] manifest: {output_root / 'manifest.json'}")
        return

    vocabulary = SeekVocabulary.from_parquet(args.vocabulary.resolve())
    print("=== SEEK STREAMING SUPERVISED COHORT BUILD ===")
    print(f"Panel:        {args.panel}")
    print(f"Shards:       {int(args.shard_count):,} logical shards")
    if not args.next_ready and not args.watch:
        print(f"Worker:       explicit {int(args.shard_index) + 1}/{int(args.shard_count)}")
    else:
        print(f"Worker mode:  {'watch' if args.watch else 'next-ready'}")
    print(f"Batch size:   {int(args.subject_batch_size):,} subjects")
    print(f"Output:       {output_root}")
    print(f"Resume:       {not args.no_resume}")
    print()

    def build_index(shard_index: int) -> None:
        build_streamed_panel_worker(
            panel=args.panel,
            tokenized_root=args.tokenized_root.resolve(),
            meds_root=args.meds_root.resolve(),
            vocabulary=vocabulary,
            output_root=output_root,
            candidate_subjects=int(args.candidate_subjects),
            max_cases=int(args.pool_max_cases),
            seed=int(args.seed),
            shard_index=int(shard_index),
            shard_count=int(args.shard_count),
            subject_batch_size=int(args.subject_batch_size),
            minimum_prior_encounters=int(args.minimum_prior_encounters),
            transition_grace_hours=float(args.transition_grace_hours),
            resume=not args.no_resume,
        )

    def claim_and_build_one() -> bool:
        for shard_index in range(int(args.shard_count)):
            if _worker_complete(output_root, shard_index, int(args.shard_count)):
                continue
            name = worker_name(shard_index, int(args.shard_count))
            with try_claim_work(
                claim_root=output_root / ".claims",
                work_id=name,
                metadata={"stage": "cohort", "panel": args.panel},
            ) as claim:
                if claim is None:
                    continue
                if _worker_complete(output_root, shard_index, int(args.shard_count)):
                    continue
                print(f"[streaming-cohort] claimed {name}", flush=True)
                build_index(shard_index)
                return True
        return False

    if not args.next_ready and not args.watch:
        build_index(int(args.shard_index))
    elif args.next_ready:
        if not claim_and_build_one():
            print("[streaming-cohort] no currently claimable unfinished shard")
    else:
        while True:
            existing = _complete_panel(output_root)
            if existing is not None:
                print(f"[streaming-cohort] COMPLETE: {output_root / 'manifest.json'}")
                return
            if claim_and_build_one():
                continue
            if _all_workers_complete(output_root, int(args.shard_count)):
                if args.no_finalize:
                    print("[streaming-cohort] all logical shards complete; finalization skipped")
                    return
                final = finalize_if_claimed()
                if final is not None:
                    print(f"[streaming-cohort] manifest: {output_root / 'manifest.json'}")
                    return
            time.sleep(max(0.1, float(args.poll_seconds)))

    if args.no_finalize:
        return

    final = finalize_if_claimed()
    if final is None:
        print(
            f"[streaming-cohort] {args.panel}: worker complete; other logical shard(s) remain "
            "or another worker is finalizing."
        )
    else:
        print(f"[streaming-cohort] manifest: {output_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
