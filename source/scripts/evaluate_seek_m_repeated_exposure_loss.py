#!/usr/bin/env python3
"""Evaluate and summarize the SEEK-M 1x/2x/4x repeated-exposure loss diagnostic.

The 1x terminal SEEK-M checkpoint is discovered from the frozen scaling result cube.
The 2x/4x terminal milestones are resolved from their immutable scaling plans. Only
the frozen packed-window held-out token-loss evaluation is run; no rollout-heavy
clinical evaluation is performed. Per-window sufficient statistics are used for
paired bootstrap uncertainty across exposures.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_RESULTS = ROOT / "reports/experiments/seek-scaling-v1/results.parquet"
DEFAULT_OUTPUT = ROOT / "reports/experiments/seek-m-repeated-exposure-v1"
DEFAULT_RUNS = {
    2: "seek-m-repeat-2x-8192-v1",
    4: "seek-m-repeat-4x-8192-v1",
}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--run-2x", default=DEFAULT_RUNS[2])
    p.add_argument("--run-4x", default=DEFAULT_RUNS[4])
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    p.add_argument("--confidence-level", type=float, default=0.95)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attention-implementation", default="sdpa")
    p.add_argument("--restart", action="store_true", help="Recompute token-loss outputs even when complete summaries exist.")
    return p


def _discover_one_x(results_path: Path) -> tuple[str, int]:
    import polars as pl

    frame = pl.read_parquet(results_path)
    q = frame.filter(
        (pl.col("model_label") == "SEEK-M")
        & (pl.col("evaluation_type") == "token_loss")
        & (pl.col("metric") == "overall_nll")
    )
    if q.height == 0:
        raise ValueError("Could not discover SEEK-M token-loss checkpoints from the scaling result cube")
    q = q.with_columns((pl.col("exposure_fraction") - 1.0).abs().alias("_distance"))
    distance = float(q.get_column("_distance").min())
    q = q.filter(pl.col("_distance") == distance).sort("artifact_step", descending=True)
    row = q.row(0, named=True)
    if abs(float(row["exposure_fraction"]) - 1.0) > 1e-6:
        raise ValueError(f"Nearest SEEK-M checkpoint is not 1x exposure: {row['exposure_fraction']}")
    return str(row["run_name"]), int(row["artifact_step"])


def _terminal_step(project_root: Path, run_name: str) -> int:
    run_root = project_root / "models/foundation" / run_name
    plan_path = run_root / "scaling_plan.json"
    manifest_path = run_root / "run_manifest.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        step = int(plan["planned_total_steps"])
    elif manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        step = int(manifest["planned_total_steps"])
    else:
        raise FileNotFoundError(f"Missing scaling plan/run manifest for {run_name}: {run_root}")
    milestone = run_root / "milestones" / f"step_{step:08d}"
    ready = milestone / "scaling_checkpoint.json"
    if not ready.exists():
        raise FileNotFoundError(f"Terminal scientific milestone is not READY for {run_name}: {ready}")
    if not any((milestone / name).exists() for name in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")):
        raise FileNotFoundError(f"Terminal milestone has no model weights: {milestone}")
    return step


def _summary_matches(path: Path, run_name: str, step: int) -> bool:
    if not path.exists():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    artifact = value.get("artifact") or {}
    return str(value.get("run_name")) == str(run_name) and int(artifact.get("step") or -1) == int(step)


def _evaluate_one(
    *,
    project_root: Path,
    output_root: Path,
    exposure: int,
    run_name: str,
    step: int,
    device: str,
    dtype: str,
    attention_implementation: str,
    restart: bool,
) -> Path:
    token_root = output_root / f"{exposure}x" / "token_loss"
    summary = token_root / "summary.json"
    if not restart and _summary_matches(summary, run_name, step):
        print(f"[repeat-loss] preserved {exposure}x: {run_name}/step_{step:08d}", flush=True)
        return summary
    token_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(project_root / "scripts/run_seek_token_loss_only.py"),
        "--model-run", run_name,
        "--artifact", str(step),
        "--project-root", str(project_root),
        "--output-root", str(token_root),
        "--device", str(device),
        "--dtype", str(dtype),
        "--attention-implementation", str(attention_implementation),
    ]
    print(f"\n[repeat-loss] evaluating {exposure}x: {run_name}/step_{step:08d}", flush=True)
    subprocess.run(command, check=True)
    if not _summary_matches(summary, run_name, step):
        raise RuntimeError(f"Token-loss evaluation did not produce the expected summary: {summary}")
    return summary


def _load_metric(summary_path: Path, group_type: str, group_value: str) -> dict[str, Any]:
    import polars as pl

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    window_path = summary_path.parent / "window_metrics.parquet"
    if not window_path.exists():
        raise FileNotFoundError(f"Paired bootstrap requires retained window metrics: {window_path}")
    windows = (
        pl.read_parquet(window_path)
        .filter((pl.col("group_type") == group_type) & (pl.col("group_value") == group_value))
        .select("window_index", "target_count", "loss_sum")
        .sort("window_index")
    )
    if windows.height == 0:
        raise ValueError(f"No {group_type}/{group_value} window metrics under {window_path}")
    if group_type == "overall":
        headline = summary["overall"]
    else:
        headline = summary["composites"][group_value]
    return {
        "mean_nll": float(headline["mean_nll"]),
        "perplexity": float(headline["perplexity"]),
        "window_index": windows.get_column("window_index").to_numpy(),
        "target_count": windows.get_column("target_count").to_numpy().astype(np.int64, copy=False),
        "loss_sum": windows.get_column("loss_sum").to_numpy().astype(np.float64, copy=False),
    }


def _paired_bootstrap(
    metrics: dict[int, dict[str, Any]],
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> dict[int, dict[str, float]]:
    exposures = sorted(metrics)
    reference = metrics[exposures[0]]
    indices = np.asarray(reference["window_index"])
    counts = np.asarray(reference["target_count"])
    for exposure in exposures[1:]:
        current = metrics[exposure]
        if not np.array_equal(indices, np.asarray(current["window_index"])):
            raise ValueError("Repeated-exposure token-loss windows are not exactly paired")
        if not np.array_equal(counts, np.asarray(current["target_count"], dtype=np.int64)):
            raise ValueError("Repeated-exposure token target counts differ across paired windows")
    if int(samples) < 1:
        raise ValueError("bootstrap samples must be positive")
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, len(indices), size=(int(samples), len(indices)), dtype=np.int32)
    denominator = counts[draws].sum(axis=1, dtype=np.int64).astype(np.float64)
    boot: dict[int, np.ndarray] = {}
    for exposure in exposures:
        loss = np.asarray(metrics[exposure]["loss_sum"], dtype=np.float64)
        boot[exposure] = loss[draws].sum(axis=1, dtype=np.float64) / denominator
    alpha = (1.0 - float(confidence_level)) / 2.0
    output: dict[int, dict[str, float]] = {}
    baseline = boot[exposures[0]]
    for exposure in exposures:
        values = boot[exposure]
        delta = values - baseline
        output[exposure] = {
            "ci_lower": float(np.quantile(values, alpha)),
            "ci_upper": float(np.quantile(values, 1.0 - alpha)),
            "delta_ci_lower": float(np.quantile(delta, alpha)),
            "delta_ci_upper": float(np.quantile(delta, 1.0 - alpha)),
        }
    return output


def _pairwise_rows(
    overall: dict[int, dict[str, Any]],
    clinical: dict[int, dict[str, Any]],
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    """Persist all prespecified pairwise exposure contrasts from paired windows."""
    exposures = sorted(overall)
    rows: list[dict[str, Any]] = []
    for baseline_index, baseline in enumerate(exposures[:-1]):
        for comparison in exposures[baseline_index + 1 :]:
            overall_ci = _paired_bootstrap(
                {baseline: overall[baseline], comparison: overall[comparison]},
                samples=samples,
                seed=seed,
                confidence_level=confidence_level,
            )[comparison]
            clinical_ci = _paired_bootstrap(
                {baseline: clinical[baseline], comparison: clinical[comparison]},
                samples=samples,
                seed=seed,
                confidence_level=confidence_level,
            )[comparison]
            rows.append(
                {
                    "baseline_exposure_passes": int(baseline),
                    "comparison_exposure_passes": int(comparison),
                    "overall_delta_nll": float(overall[comparison]["mean_nll"] - overall[baseline]["mean_nll"]),
                    "overall_delta_ci_lower": float(overall_ci["delta_ci_lower"]),
                    "overall_delta_ci_upper": float(overall_ci["delta_ci_upper"]),
                    "clinical_delta_nll": float(clinical[comparison]["mean_nll"] - clinical[baseline]["mean_nll"]),
                    "clinical_delta_ci_lower": float(clinical_ci["delta_ci_lower"]),
                    "clinical_delta_ci_upper": float(clinical_ci["delta_ci_upper"]),
                }
            )
    return rows


def _write_figure(rows: list[dict[str, Any]], output_root: Path) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    for ax, prefix, title in (
        (axes[0], "overall", "Held-out overall NLL"),
        (axes[1], "clinical", "Held-out clinical-content NLL"),
    ):
        x = [int(row["exposure_passes"]) for row in rows]
        y = [float(row[f"{prefix}_nll"]) for row in rows]
        lo = [float(row[f"{prefix}_ci_lower"]) for row in rows]
        hi = [float(row[f"{prefix}_ci_upper"]) for row in rows]
        lower = [yy - ll for yy, ll in zip(y, lo, strict=True)]
        upper = [hh - yy for yy, hh in zip(y, hi, strict=True)]
        ax.errorbar(x, y, yerr=[lower, upper], marker="o", capsize=3, linewidth=1.5)
        ax.set_xticks(x, [f"{value}×" for value in x])
        ax.set_xlabel("Training-stream exposure")
        ax.set_ylabel("Negative log-likelihood")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.22)
    fig.suptitle("SEEK-M repeated exposure: frozen held-out token loss", y=.99)
    fig.tight_layout(rect=[0, 0, 1, .95])
    png = output_root / "seek_m_repeated_exposure_loss.png"
    pdf = output_root / "seek_m_repeated_exposure_loss.pdf"
    fig.savefig(png, dpi=240, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    import polars as pl

    args = _parser().parse_args()
    if not 0.0 < float(args.confidence_level) < 1.0:
        raise SystemExit("--confidence-level must be in (0, 1)")
    if int(args.bootstrap_samples) < 1:
        raise SystemExit("--bootstrap-samples must be positive")
    project_root = args.project_root.resolve()
    results_path = args.results.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    one_run, one_step = _discover_one_x(results_path)
    plan = {
        1: (one_run, one_step),
        2: (str(args.run_2x), _terminal_step(project_root, str(args.run_2x))),
        4: (str(args.run_4x), _terminal_step(project_root, str(args.run_4x))),
    }
    print("=== SEEK-M REPEATED-EXPOSURE LOSS DIAGNOSTIC ===")
    for exposure, (run_name, step) in plan.items():
        print(f"{exposure}x: {run_name} / step_{step:08d}")
    print(f"bootstrap: {int(args.bootstrap_samples):,} paired packed-window draws")
    print("clinical rollout evaluation: none")

    summaries: dict[int, Path] = {}
    for exposure in (1, 2, 4):
        run_name, step = plan[exposure]
        summaries[exposure] = _evaluate_one(
            project_root=project_root,
            output_root=output_root,
            exposure=exposure,
            run_name=run_name,
            step=step,
            device=str(args.device),
            dtype=str(args.dtype),
            attention_implementation=str(args.attention_implementation),
            restart=bool(args.restart),
        )

    overall = {exposure: _load_metric(path, "overall", "overall") for exposure, path in summaries.items()}
    clinical = {exposure: _load_metric(path, "composite", "clinical_content") for exposure, path in summaries.items()}
    overall_ci = _paired_bootstrap(
        overall,
        samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
        confidence_level=float(args.confidence_level),
    )
    clinical_ci = _paired_bootstrap(
        clinical,
        samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
        confidence_level=float(args.confidence_level),
    )

    rows: list[dict[str, Any]] = []
    for exposure in (1, 2, 4):
        run_name, step = plan[exposure]
        rows.append({
            "exposure_passes": exposure,
            "run_name": run_name,
            "artifact_step": step,
            "overall_nll": overall[exposure]["mean_nll"],
            "overall_perplexity": overall[exposure]["perplexity"],
            "overall_ci_lower": overall_ci[exposure]["ci_lower"],
            "overall_ci_upper": overall_ci[exposure]["ci_upper"],
            "overall_delta_vs_1x": overall[exposure]["mean_nll"] - overall[1]["mean_nll"],
            "overall_delta_ci_lower": overall_ci[exposure]["delta_ci_lower"],
            "overall_delta_ci_upper": overall_ci[exposure]["delta_ci_upper"],
            "clinical_nll": clinical[exposure]["mean_nll"],
            "clinical_perplexity": clinical[exposure]["perplexity"],
            "clinical_ci_lower": clinical_ci[exposure]["ci_lower"],
            "clinical_ci_upper": clinical_ci[exposure]["ci_upper"],
            "clinical_delta_vs_1x": clinical[exposure]["mean_nll"] - clinical[1]["mean_nll"],
            "clinical_delta_ci_lower": clinical_ci[exposure]["delta_ci_lower"],
            "clinical_delta_ci_upper": clinical_ci[exposure]["delta_ci_upper"],
            "token_loss_summary": str(summaries[exposure]),
        })
    frame = pl.DataFrame(rows).sort("exposure_passes")
    pairwise_rows = _pairwise_rows(
        overall,
        clinical,
        samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
        confidence_level=float(args.confidence_level),
    )
    pairwise = pl.DataFrame(pairwise_rows).sort(["baseline_exposure_passes", "comparison_exposure_passes"])

    parquet = output_root / "summary.parquet"
    csv = output_root / "summary.csv"
    pairwise_parquet = output_root / "pairwise_comparisons.parquet"
    pairwise_csv = output_root / "pairwise_comparisons.csv"
    manifest = output_root / "manifest.json"
    frame.write_parquet(parquet)
    frame.write_csv(csv)
    pairwise.write_parquet(pairwise_parquet)
    pairwise.write_csv(pairwise_csv)
    manifest.write_text(json.dumps({
        "format_version": "seek-m-repeated-exposure-loss-v1",
        "primary_endpoint": "frozen held-out overall token NLL",
        "secondary_endpoint": "frozen held-out clinical-content token NLL",
        "paired_bootstrap_samples": int(args.bootstrap_samples),
        "bootstrap_seed": int(args.bootstrap_seed),
        "confidence_level": float(args.confidence_level),
        "rollout_evaluation_performed": False,
        "pairwise_comparisons": str(pairwise_parquet),
        "runs": {str(exposure): {"run_name": plan[exposure][0], "artifact_step": plan[exposure][1]} for exposure in (1, 2, 4)},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    png, pdf = _write_figure(rows, output_root)

    print("\n=== REPEATED-EXPOSURE RESULTS ===")
    print(f"{'exposure':>8} {'overall NLL':>12} {'95% CI':>21} {'Δ vs 1x':>11} {'clinical NLL':>13} {'clinical Δ':>11}")
    for row in rows:
        print(
            f"{row['exposure_passes']:>7}x "
            f"{row['overall_nll']:12.6f} "
            f"[{row['overall_ci_lower']:.6f}, {row['overall_ci_upper']:.6f}] "
            f"{row['overall_delta_vs_1x']:+11.6f} "
            f"{row['clinical_nll']:13.6f} "
            f"{row['clinical_delta_vs_1x']:+11.6f}"
        )
    print("\n=== PAIRED EXPOSURE CONTRASTS ===")
    for row in pairwise_rows:
        print(
            f"{row['baseline_exposure_passes']}x->{row['comparison_exposure_passes']}x "
            f"overall Δ={row['overall_delta_nll']:+.6f} "
            f"[{row['overall_delta_ci_lower']:+.6f}, {row['overall_delta_ci_upper']:+.6f}]  "
            f"clinical Δ={row['clinical_delta_nll']:+.6f} "
            f"[{row['clinical_delta_ci_lower']:+.6f}, {row['clinical_delta_ci_upper']:+.6f}]"
        )
    print(f"summary:  {parquet}")
    print(f"pairwise: {pairwise_parquet}")
    print(f"figure:   {png}")
    print("Interpretation target: improvement beyond 1x supports continued optimization/data reuse benefit; flattening or reversal supports data limitation/overfitting under repeated exposure.")


if __name__ == "__main__":
    main()
