#!/usr/bin/env python3
"""Build sparse feature shards from a streamed Curiosity supervised cohort.

Workers can be added or removed while this command is running. With
``--next-ready`` each process claims one currently unfinished case batch using a
shared filesystem lock, converts it to CSR, and exits. With ``--watch`` it keeps
claiming unfinished batches until the feature store can be finalized.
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

from seek.evaluation.supervised_risk_baseline_v2 import PANEL_ORDER
from seek.evaluation.supervised_risk_feature_store import (
    build_feature_shard,
    discover_case_shards,
    feature_shard_id,
    finalize_feature_store,
    pending_feature_shards,
)
from seek.experiments.file_work_queue import try_claim_work

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = (
    PROJECT_ROOT / "reports/experiments/seek-supervised-risk-baselines-curiosity-v2"
)
DEFAULT_VOCAB = PROJECT_ROOT / "data/processed/tokenized/full/metadata/vocabulary.parquet"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, choices=PANEL_ORDER)
    p.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    p.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCAB)
    p.add_argument(
        "--next-ready",
        action="store_true",
        help="Claim and build one unfinished feature shard, then exit.",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="Keep claiming feature shards until the store is complete.",
    )
    p.add_argument("--poll-seconds", type=float, default=10.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--finalize-only",
        action="store_true",
        help="Only finalize from already completed feature shards.",
    )
    return p


def _vocabulary_size(path: Path) -> int:
    import polars as pl

    frame = pl.read_parquet(path.resolve(), columns=["token_id"])
    return int(frame.get_column("token_id").max()) + 1


def _complete_store(feature_root: Path) -> dict | None:
    path = Path(feature_root).resolve() / "manifest.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if str(payload.get("status")) == "complete" else None


def main() -> None:
    args = _parser().parse_args()
    if args.next_ready and args.watch:
        raise SystemExit("Choose at most one of --next-ready and --watch")

    panel_root = args.experiment_root.resolve() / "cohorts" / args.panel
    cohort_root = panel_root / "train_pool_streamed"
    feature_root = panel_root / "feature_store"
    vocabulary_size = _vocabulary_size(args.vocabulary)
    case_shards = discover_case_shards(cohort_root)
    if not case_shards:
        raise SystemExit(f"No streamed case shards found under {cohort_root}")

    print("=== SEEK STREAMED SUPERVISED FEATURE STORE ===")
    print(f"panel:          {args.panel}")
    print(f"case shards:    {len(case_shards):,}")
    print(f"vocabulary:     {vocabulary_size:,}")
    print(f"feature root:   {feature_root}")
    print()

    def finalize_if_claimed() -> dict | None:
        existing = _complete_store(feature_root)
        if existing is not None:
            return existing
        with try_claim_work(
            claim_root=feature_root / ".claims",
            work_id="__finalize_feature_store__",
            metadata={"stage": "feature_store_finalize", "panel": args.panel},
        ) as claim:
            if claim is None:
                return None
            existing = _complete_store(feature_root)
            if existing is not None:
                return existing
            return finalize_feature_store(
                cohort_root=cohort_root,
                feature_root=feature_root,
                vocabulary_size=vocabulary_size,
            )

    if args.finalize_only:
        result = finalize_if_claimed()
        if result is None:
            raise SystemExit(
                "Cannot finalize now: unfinished feature shards remain or another worker is finalizing"
            )
        print(
            f"[feature-store] FINALIZED {result['row_count']:,} rows across "
            f"{result['feature_shard_count']:,} sparse shards"
        )
        return

    def claim_and_build_one() -> bool:
        for case_path in pending_feature_shards(
            cohort_root=cohort_root, feature_root=feature_root
        ):
            work_id = feature_shard_id(case_path, cohort_root=cohort_root)
            with try_claim_work(
                claim_root=feature_root / ".claims",
                work_id=work_id,
                metadata={"stage": "feature_store", "panel": args.panel},
            ) as claim:
                if claim is None:
                    continue
                # Recheck after the claim because another worker may have
                # completed this shard between discovery and lock acquisition.
                if case_path not in pending_feature_shards(
                    cohort_root=cohort_root, feature_root=feature_root
                ):
                    continue
                result = build_feature_shard(
                    case_path=case_path,
                    cohort_root=cohort_root,
                    feature_root=feature_root,
                    vocabulary_size=vocabulary_size,
                    resume=not args.no_resume,
                )
                print(
                    f"[feature-store] {work_id}: {result['row_count']:,} rows, "
                    f"{result['nnz']:,} nonzeros",
                    flush=True,
                )
                return True
        return False

    if not args.next_ready and not args.watch:
        while claim_and_build_one():
            pass
    elif args.next_ready:
        if not claim_and_build_one():
            print("[feature-store] no currently claimable unfinished shard")
    else:
        while True:
            existing = _complete_store(feature_root)
            if existing is not None:
                print(
                    f"[feature-store] COMPLETE {existing['row_count']:,} rows across "
                    f"{existing['feature_shard_count']:,} sparse shards"
                )
                return
            if claim_and_build_one():
                continue
            result = finalize_if_claimed()
            if result is not None:
                print(
                    f"[feature-store] FINALIZED {result['row_count']:,} rows across "
                    f"{result['feature_shard_count']:,} sparse shards"
                )
                return
            time.sleep(max(0.1, float(args.poll_seconds)))

    result = finalize_if_claimed()
    if result is None:
        print(
            "[feature-store] unfinished shards remain, are held by other workers, "
            "or another worker is finalizing"
        )
    else:
        print(
            f"[feature-store] FINALIZED {result['row_count']:,} rows across "
            f"{result['feature_shard_count']:,} sparse shards"
        )


if __name__ == "__main__":
    main()
