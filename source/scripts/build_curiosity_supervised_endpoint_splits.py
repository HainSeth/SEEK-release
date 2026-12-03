#!/usr/bin/env python3
"""Freeze patient-grouped endpoint splits for streamed supervised fitting.

Each (panel, outcome, horizon) split is an independent logical work item. With
``--watch`` any number of shared-filesystem workers may join and drain unfinished
endpoints. The resulting fit/validation Parquets are reused unchanged by both
logistic regression and XGBoost.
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
from seek.evaluation.supervised_risk_splits import (
    DEFAULT_FIT_MAX_CASES,
    DEFAULT_VALIDATION_FRACTION,
    DEFAULT_VALIDATION_MAX_CASES,
    discover_endpoints,
    endpoint_slug,
    finalize_endpoint_splits,
    materialize_endpoint_split,
    pending_endpoints,
)
from seek.experiments.file_work_queue import try_claim_work

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = (
    PROJECT_ROOT / "reports/experiments/seek-supervised-risk-baselines-curiosity-v2"
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, choices=PANEL_ORDER)
    p.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    p.add_argument("--fit-max-cases", type=int, default=DEFAULT_FIT_MAX_CASES)
    p.add_argument(
        "--validation-max-cases", type=int, default=DEFAULT_VALIDATION_MAX_CASES
    )
    p.add_argument(
        "--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--next-ready",
        action="store_true",
        help="Claim and materialize one unfinished endpoint, then exit.",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="Keep claiming endpoints until all splits are finalized.",
    )
    p.add_argument("--poll-seconds", type=float, default=10.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--finalize-only",
        action="store_true",
        help="Only finalize from already materialized endpoint splits.",
    )
    return p


def _complete_splits(split_root: Path) -> dict | None:
    path = Path(split_root).resolve() / "manifest.json"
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
    split_root = panel_root / "endpoint_splits"

    endpoints = discover_endpoints(cohort_root)
    if not endpoints:
        raise SystemExit(f"No streamed endpoints found under {cohort_root}")
    if not (feature_root / "manifest.json").exists():
        raise SystemExit(
            f"Feature store is not finalized: {feature_root / 'manifest.json'}"
        )

    print("=== SEEK SUPERVISED ENDPOINT SPLITS ===")
    print(f"panel:          {args.panel}")
    print(f"endpoints:      {len(endpoints):,}")
    print(f"fit max:        {int(args.fit_max_cases):,}")
    print(f"validation max: {int(args.validation_max_cases):,}")
    print(f"validation frac:{float(args.validation_fraction):.3f}")
    print(f"split root:     {split_root}")
    print()

    def finalize_if_claimed() -> dict | None:
        existing = _complete_splits(split_root)
        if existing is not None:
            return existing
        with try_claim_work(
            claim_root=split_root / ".claims",
            work_id="__finalize_endpoint_splits__",
            metadata={"stage": "endpoint_split_finalize", "panel": args.panel},
        ) as claim:
            if claim is None:
                return None
            existing = _complete_splits(split_root)
            if existing is not None:
                return existing
            return finalize_endpoint_splits(
                panel=args.panel,
                cohort_root=cohort_root,
                split_root=split_root,
            )

    if args.finalize_only:
        result = finalize_if_claimed()
        if result is None:
            raise SystemExit(
                "Cannot finalize now: unfinished endpoint splits remain or another worker is finalizing"
            )
        print(
            f"[endpoint-splits] FINALIZED {result['endpoint_count']} endpoints for {args.panel}"
        )
        return

    def claim_and_build_one() -> bool:
        for outcome_name, horizon_days in pending_endpoints(
            cohort_root=cohort_root,
            split_root=split_root,
        ):
            work_id = endpoint_slug(outcome_name, int(horizon_days))
            with try_claim_work(
                claim_root=split_root / ".claims",
                work_id=work_id,
                metadata={
                    "stage": "endpoint_split",
                    "panel": args.panel,
                    "outcome_name": outcome_name,
                    "horizon_days": int(horizon_days),
                },
            ) as claim:
                if claim is None:
                    continue
                if (outcome_name, int(horizon_days)) not in pending_endpoints(
                    cohort_root=cohort_root,
                    split_root=split_root,
                ):
                    continue
                result = materialize_endpoint_split(
                    panel=args.panel,
                    cohort_root=cohort_root,
                    feature_root=feature_root,
                    split_root=split_root,
                    outcome_name=outcome_name,
                    horizon_days=int(horizon_days),
                    base_seed=int(args.seed),
                    fit_max_cases=int(args.fit_max_cases),
                    validation_max_cases=int(args.validation_max_cases),
                    validation_fraction=float(args.validation_fraction),
                    resume=not args.no_resume,
                )
                print(
                    f"[endpoint-splits] {outcome_name}@{int(horizon_days)}d: "
                    f"fit={result['fit_case_count']:,} "
                    f"validation={result['validation_case_count']:,} "
                    f"positives={result['fit_positive_count']:,}/"
                    f"{result['validation_positive_count']:,}",
                    flush=True,
                )
                return True
        return False

    if not args.next_ready and not args.watch:
        while claim_and_build_one():
            pass
    elif args.next_ready:
        if not claim_and_build_one():
            print("[endpoint-splits] no currently claimable unfinished endpoint")
    else:
        while True:
            existing = _complete_splits(split_root)
            if existing is not None:
                print(
                    f"[endpoint-splits] COMPLETE {existing['endpoint_count']} endpoints "
                    f"for {args.panel}"
                )
                return
            if claim_and_build_one():
                continue
            result = finalize_if_claimed()
            if result is not None:
                print(
                    f"[endpoint-splits] FINALIZED {result['endpoint_count']} endpoints "
                    f"for {args.panel}"
                )
                return
            time.sleep(max(0.1, float(args.poll_seconds)))

    result = finalize_if_claimed()
    if result is None:
        print(
            "[endpoint-splits] unfinished endpoints remain, are held by other workers, "
            "or another worker is finalizing"
        )
    else:
        print(
            f"[endpoint-splits] FINALIZED {result['endpoint_count']} endpoints for {args.panel}"
        )


if __name__ == "__main__":
    main()
