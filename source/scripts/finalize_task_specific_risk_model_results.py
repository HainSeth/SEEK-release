#!/usr/bin/env python3
"""Aggregate completed task-specific risk-model jobs into manuscript artifacts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    SRC = Path(__file__).resolve().parents[1] / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

from seek.evaluation.supervised_risk_baseline_v2 import DEFAULT_SEED, PANEL_ORDER
from seek.evaluation.supervised_risk_streamed_results import aggregate_streamed_results, missing_jobs
from seek.evaluation.task_specific_risk_contract import EXPERIMENT_CLASS, EXPERIMENT_ROOT_NAME

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = PROJECT_ROOT / "reports/experiments" / EXPERIMENT_ROOT_NAME
DEFAULT_VOCAB = PROJECT_ROOT / "data/processed/tokenized/full/metadata/vocabulary.parquet"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    p.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCAB)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--status-only", action="store_true")
    args = p.parse_args()

    root = args.experiment_root.resolve()
    missing = missing_jobs(
        experiment_root=root,
        panels=PANEL_ORDER,
        models=("logistic", "xgboost"),
    )
    if missing:
        print(f"Incomplete task-specific risk-model work items: {len(missing)}")
        for row in missing[:40]:
            if row.get("missing_stage"):
                print(f"  {row['panel']}: missing {row['missing_stage']} ({row['path']})")
            else:
                print(
                    f"  {row['panel']}/{row['outcome_name']}@{row['horizon_days']}d/"
                    f"{row['model_name']}"
                )
        if len(missing) > 40:
            print(f"  ... and {len(missing) - 40} more")
        if args.status_only:
            return
        raise SystemExit("Final task-specific risk-model manuscript artifacts are not ready")
    if args.status_only:
        print("All task-specific risk-model endpoint/model jobs are complete.")
        return

    manifest = aggregate_streamed_results(
        experiment_root=root,
        vocabulary_path=args.vocabulary.resolve(),
        panels=PANEL_ORDER,
        models=("logistic", "xgboost"),
        seed=int(args.seed),
    )
    print(f"=== {EXPERIMENT_CLASS.upper()} FINALIZED ===")
    print(f"panels:          {len(manifest['panels'])}")
    print(f"models:          {', '.join(manifest['models'])}")
    print(f"metric rows:     {manifest['metric_rows']:,}")
    print(f"prediction rows: {manifest['prediction_rows']:,}")
    print(f"manifest:        {root / 'manifest.json'}")
    print(f"metrics:         {root / 'metrics.parquet'}")
    print(f"predictions:     {root / 'predictions.parquet'}")


if __name__ == "__main__":
    main()
