#!/usr/bin/env python3
"""Generate the comprehensive SEEK manuscript figure/table battery and review bundle."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from seek.reporting.scaling_figures_v12_entry import build_scaling_figure_battery
from seek.reporting.scaling_repeated_exposure_alternates_v12 import repeated_exposure_catalog

CANONICAL_RESULTS = PROJECT_ROOT / "reports/experiments/seek-scaling-v1/results.parquet"
TASK_SPECIFIC_ROOT = PROJECT_ROOT / "reports/experiments/seek-task-specific-risk-model-benchmark-v1"


def _default_jobs() -> int:
    return max(1, min(8, int(os.cpu_count() or 1)))


def _preflight_terminal(
    frame: object,
    *,
    exposure: int,
    run_name: str,
    artifact_step: int,
    model_label: str,
    problems: list[str],
) -> None:
    import polars as pl

    assert isinstance(frame, pl.DataFrame)
    run_frame = frame.filter(
        (pl.col("run_name") == str(run_name))
        & (pl.col("artifact_step") == int(artifact_step))
    )
    prefix = f"{model_label} {int(exposure)}x"
    if run_frame.height == 0:
        problems.append(
            f"{prefix} terminal checkpoint absent from refreshed cube: "
            f"{run_name}/step_{artifact_step:08d}"
        )
        return

    training_log = PROJECT_ROOT / "reports/training" / run_name / "metrics.jsonl"
    if not training_log.exists():
        problems.append(f"{prefix} training log missing: {training_log}")

    token = run_frame.filter(pl.col("evaluation_type") == "token_loss")
    if token.height == 0:
        problems.append(f"{prefix} token-loss evaluation missing for {run_name}")
    else:
        roots = [Path(str(value)) for value in token.get_column("source_path").drop_nulls().unique().to_list()]
        for filename in ("summary.json", "role_metrics.parquet", "family_metrics.parquet"):
            if not any((root / filename).exists() for root in roots):
                problems.append(f"{prefix} retained token artifact missing ({filename})")

    encounter = run_frame.filter(pl.col("evaluation_type") == "encounter_completion")
    if encounter.height == 0:
        problems.append(f"{prefix} current-encounter FULL evaluation missing")

    future = run_frame.filter(
        (pl.col("evaluation_type") == "shared_future_forecast")
        & (pl.col("probability_mode") == "end_to_end")
    )
    if future.height == 0:
        problems.append(f"{prefix} shared-future FULL evaluation missing")
    else:
        sources = [Path(str(value)) for value in future.get_column("source_path").drop_nulls().unique().to_list()]
        if not any((source / "case_probabilities.parquet").exists() for source in sources):
            problems.append(f"{prefix} retained case_probabilities.parquet missing")


def _refresh_canonical_results(input_path: Path) -> dict[str, bool]:
    """Refresh the result cube and preflight all completed M/L repeated budgets."""
    import polars as pl

    requirements = {"seek_m": False, "seek_l": False}
    input_path = input_path.resolve()
    if input_path != CANONICAL_RESULTS.resolve():
        return requirements

    print(
        "[plot-scaling] refreshing canonical scaling result cube before rendering "
        "so repeated runs cannot leak into one-pass primaries or disappear from alternates",
        flush=True,
    )
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts/collect_scaling_results.py")],
        cwd=PROJECT_ROOT,
        check=True,
    )
    if not input_path.exists():
        raise RuntimeError(f"Scaling result refresh did not produce {input_path}")
    frame = pl.read_parquet(input_path)
    catalog = repeated_exposure_catalog(frame, PROJECT_ROOT)
    problems: list[str] = []

    for model, requirement_key in (("SEEK-M", "seek_m"), ("SEEK-L", "seek_l")):
        repeated = {
            int(exposure): identity
            for exposure, identity in catalog.get(model, {}).items()
            if int(exposure) > 1
        }
        if repeated:
            requirements[requirement_key] = True
        for exposure, identity in sorted(repeated.items()):
            _preflight_terminal(
                frame,
                exposure=exposure,
                run_name=str(identity["run_name"]),
                artifact_step=int(identity["artifact_step"]),
                model_label=model,
                problems=problems,
            )

    if any(requirements.values()):
        predictions = TASK_SPECIFIC_ROOT / "predictions.parquet"
        if not predictions.exists():
            problems.append(
                "task-specific predictions required by Figures 34/35 repeated-exposure "
                f"alternates are missing: {predictions}"
            )

    if problems:
        raise RuntimeError(
            "Repeated-exposure manuscript alternates are required but their source artifacts "
            "are incomplete. Refusing to render a partial packet:\n- " + "\n- ".join(problems)
        )
    return requirements


def _validate_repeated_alternates(
    result: dict[str, object], *, requirements: dict[str, bool]
) -> None:
    """Require the combined alternate set whenever completed M/L repeats exist."""
    if not any(requirements.values()):
        return
    manifest_path = Path(str(result["manifest_path"])).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_key = {str(row.get("key")): row for row in manifest.get("figures") or []}

    expected: dict[str, tuple[str, ...]] = {
        "core/01_heldout_nll_learning": ("combined SEEK-M/L repeated-exposure extension",),
        "core/01b_training_nll_learning": ("combined SEEK-M/L optimization plans",),
        "core/02_current_encounter_learning": (
            "combined SEEK-M/L current-encounter extension",
            "combined SEEK-M/L clinical-content F1",
        ),
        "token/03_decomposition_by_model": ("combined SEEK-M/L token-role extension",),
        "token/04_family_nll_by_model": ("combined SEEK-M/L token-family extension",),
        "future/08_long_horizon_metric_matrix": ("combined repeated-exposure endpoint matrix",),
        "future/09_short_horizon_metric_matrix": ("combined repeated-exposure endpoint matrix",),
        "diagnostic/29_short_roc_curves": ("combined repeated-exposure diagnostic curves",),
        "diagnostic/30_long_roc_curves": ("combined repeated-exposure diagnostic curves",),
        "diagnostic/31_short_calibration_curves": ("combined repeated-exposure diagnostic curves",),
        "diagnostic/32_long_calibration_curves": ("combined repeated-exposure diagnostic curves",),
        "supervised/33_task_specific_baseline_summary": ("combined repeated-exposure task-specific summary",),
        "supervised/34_seek_l_endpoint_forest": ("SEEK-M/L repeated exposures versus XGBoost",),
    }
    missing: list[str] = []
    for key, required_labels in expected.items():
        row = by_key.get(key)
        labels = [str(alt.get("label") or "") for alt in ((row or {}).get("alternates") or [])]
        for label in required_labels:
            if label not in labels:
                missing.append(f"{key}: missing alternate '{label}'")
    if missing:
        raise RuntimeError(
            "Manuscript reporting is incomplete despite completed repeated-exposure evaluations:\n- "
            + "\n- ".join(missing)
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=CANONICAL_RESULTS,
        help="Scaling result cube produced by collect_scaling_results.py",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=PROJECT_ROOT / "reports/experiments/seek-scaling-v1/figures",
        help="Parent directory for versioned manuscript reporting batteries",
    )
    parser.add_argument("--version", default="current", help="Version subdirectory and ZIP basename")
    parser.add_argument(
        "--matched-exposure", type=float, default=1.0,
        help="Nominal matched training exposure for one-pass cross-model panels",
    )
    parser.add_argument(
        "--jobs", type=int, default=_default_jobs(),
        help="Figure-rendering processes for both primary and alternate batteries (default: min(8, CPU count))",
    )
    parser.add_argument("--no-review-packet", action="store_true", help="Skip combined review PDFs")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if int(args.jobs) < 1:
        raise SystemExit("--jobs must be at least one")

    input_path = args.input.resolve()
    requirements = _refresh_canonical_results(input_path)
    result = build_scaling_figure_battery(
        results_path=input_path,
        output_root=args.output_root.resolve(),
        version=str(args.version),
        matched_exposure=float(args.matched_exposure),
        build_review_packet=not bool(args.no_review_packet),
        jobs=int(args.jobs),
    )
    _validate_repeated_alternates(result, requirements=requirements)

    print("=== SEEK MANUSCRIPT REPORTING BATTERY ===")
    print(f"input:                 {result['results_path']}")
    print(f"output:                {result['output_root']}")
    print(f"figures:               {result['figure_count']}")
    print(f"tables:                {result.get('table_count', 0)}")
    print(f"primary render jobs:   {result.get('render_jobs', 1)}")
    print(f"alternate render jobs: {result.get('alternate_render_jobs', 1)}")
    print(f"recovered CI rows:     {result.get('recovered_v11_ci_rows', 0)}")
    print(f"alternate CI rows:     {result.get('integrated_alternate_recovered_ci_rows', 0)}")
    print(f"manifest:              {result['manifest_path']}")
    for key, path in (result.get("review_outputs") or {}).items():
        print(f"{key + ':':<22} {path}")
    print(f"zip:                   {result['zip_path']}")
    if result.get("ci_gaps"):
        print("CI/data gaps:")
        for gap in result["ci_gaps"]:
            print(f"  - {gap}")


if __name__ == "__main__":
    main()
