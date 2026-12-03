#!/usr/bin/env python3
"""Deep-audit a finalized streamed Curiosity supervised cohort.

Unlike finalization, this command rereads the persisted Parquet shards and
checks row counts, uniqueness, and case/outcome referential integrity. It is
intended as a manuscript-input verification step before feature construction or
model fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    SRC = Path(__file__).resolve().parents[1] / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

from seek.evaluation.supervised_risk_baseline_v2 import PANEL_ORDER

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = (
    PROJECT_ROOT / "reports/experiments/seek-supervised-risk-baselines-curiosity-v2"
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, choices=PANEL_ORDER)
    p.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    return p


def _glob_paths(root: Path, kind: str) -> list[Path]:
    return sorted(root.glob(f"shards/worker-*/{kind}/*.parquet"))


def main() -> None:
    import polars as pl

    args = _parser().parse_args()
    root = (
        args.experiment_root.resolve()
        / "cohorts"
        / args.panel
        / "train_pool_streamed"
    )
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing finalized manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if str(manifest.get("status")) != "complete":
        raise SystemExit(f"Panel is not finalized complete: status={manifest.get('status')!r}")

    case_paths = _glob_paths(root, "cases")
    outcome_paths = _glob_paths(root, "outcomes")
    if not case_paths or not outcome_paths:
        raise SystemExit("Missing streamed case/outcome Parquet shards")

    cases = pl.scan_parquet(case_paths)
    outcomes = pl.scan_parquet(outcome_paths)

    case_schema = cases.collect_schema()
    outcome_schema = outcomes.collect_schema()
    required_case = {"evaluation_case_id", "subject_id"}
    required_outcome = {"evaluation_case_id", "outcome_name", "horizon_days"}
    missing_case = sorted(required_case - set(case_schema.names()))
    missing_outcome = sorted(required_outcome - set(outcome_schema.names()))
    if missing_case or missing_outcome:
        raise SystemExit(
            f"Schema mismatch: missing case={missing_case or 'none'}; "
            f"missing outcome={missing_outcome or 'none'}"
        )

    case_stats = cases.select(
        pl.len().alias("rows"),
        pl.col("evaluation_case_id").n_unique().alias("unique_case_ids"),
        pl.col("subject_id").n_unique().alias("unique_subject_ids"),
    ).collect().row(0, named=True)
    outcome_stats = outcomes.select(
        pl.len().alias("rows"),
        pl.struct(["evaluation_case_id", "outcome_name", "horizon_days"])
        .n_unique()
        .alias("unique_endpoint_rows"),
        pl.col("evaluation_case_id").n_unique().alias("unique_case_ids"),
    ).collect().row(0, named=True)

    duplicate_cases = int(case_stats["rows"]) - int(case_stats["unique_case_ids"])
    duplicate_outcomes = int(outcome_stats["rows"]) - int(outcome_stats["unique_endpoint_rows"])

    case_ids = cases.select("evaluation_case_id").unique()
    orphan_outcomes = (
        outcomes.select("evaluation_case_id")
        .unique()
        .join(case_ids, on="evaluation_case_id", how="anti")
        .select(pl.len().alias("rows"))
        .collect()
        .item()
    )
    cases_without_outcomes = (
        case_ids.join(
            outcomes.select("evaluation_case_id").unique(),
            on="evaluation_case_id",
            how="anti",
        )
        .select(pl.len().alias("rows"))
        .collect()
        .item()
    )

    expected_cases = int(manifest.get("case_count") or -1)
    expected_outcomes = int(manifest.get("outcome_count") or -1)
    expected_subjects = int(manifest.get("eligible_subject_count") or -1)

    checks = {
        "case_rows_match_manifest": int(case_stats["rows"]) == expected_cases,
        "outcome_rows_match_manifest": int(outcome_stats["rows"]) == expected_outcomes,
        "subject_count_matches_manifest": int(case_stats["unique_subject_ids"]) == expected_subjects,
        "case_ids_unique": duplicate_cases == 0,
        "endpoint_rows_unique": duplicate_outcomes == 0,
        "no_orphan_outcomes": int(orphan_outcomes) == 0,
        "every_case_has_outcome": int(cases_without_outcomes) == 0,
    }
    ok = all(checks.values())

    print(f"=== STREAMED SUPERVISED COHORT AUDIT: {args.panel} ===")
    print(f"case shards:                  {len(case_paths):,}")
    print(f"outcome shards:               {len(outcome_paths):,}")
    print(f"case rows:                    {int(case_stats['rows']):,}")
    print(f"unique case IDs:              {int(case_stats['unique_case_ids']):,}")
    print(f"unique subjects:              {int(case_stats['unique_subject_ids']):,}")
    print(f"outcome rows:                 {int(outcome_stats['rows']):,}")
    print(f"unique case/outcome/horizon:  {int(outcome_stats['unique_endpoint_rows']):,}")
    print(f"orphan outcome case IDs:      {int(orphan_outcomes):,}")
    print(f"cases without outcomes:       {int(cases_without_outcomes):,}")
    print()
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL':4s}  {name}")
    print()
    print("AUDIT PASSED" if ok else "AUDIT FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
