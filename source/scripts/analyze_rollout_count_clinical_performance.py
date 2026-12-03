#!/usr/bin/env python3
"""Fast, resumable clinical performance analysis versus SEEK rollout count."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

# A work unit should consume roughly one CPU core. Also avoid inheriting large
# BLAS/OpenMP pools into spawned workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seek.evaluation.rollout_count_clinical_performance import (
    ROLLOUT_COUNTS,
    build_panel_cube_from_paths,
    locate_matched_sources,
    panel_replicates,
)
from seek.inference.vllm_shared_panel_pipeline import PANEL_ORDER

DEFAULT_RESULTS = ROOT / "reports/experiments/seek-scaling-v1/results.parquet"
DEFAULT_OUTPUT = ROOT / "reports/experiments/seek-near-term-science-v1/rollout_count_clinical_performance"
WORK_UNIT_FORMAT = "seek-rollout-count-clinical-performance-work-unit-v2"
ANALYSIS_FORMAT = "seek-rollout-count-clinical-performance-v2"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--matched-exposure", type=float, default=1.0)
    p.add_argument("--subset-replicates", type=int, default=100)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--jobs", type=int, default=max(1, min(8, int(os.cpu_count() or 1))))
    p.add_argument("--replicate-batch-size", type=int, default=10)
    p.add_argument("--heartbeat-seconds", type=float, default=15.0)
    p.add_argument("--restart", action="store_true")
    p.add_argument("--no-figure", action="store_true")
    return p


def _slug(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value)).strip("_")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _unit_paths(output_root: Path, model: str, panel: str) -> tuple[Path, Path]:
    root = output_root / "work_units" / _slug(model) / str(panel)
    return root / "replicate_metrics.parquet", root / "manifest.json"


def _compatible(manifest_path: Path, data_path: Path, expected: dict[str, Any]) -> bool:
    manifest = _read_json(manifest_path)
    return bool(
        manifest
        and data_path.exists()
        and manifest.get("status") == "complete"
        and all(manifest.get(key) == value for key, value in expected.items())
    )


def _analyze_unit(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute or recover one durable (model, panel) Monte Carlo work unit."""
    import polars as pl

    started = time.perf_counter()
    source = dict(payload["source"])
    model = str(source["model_label"])
    panel = str(payload["panel"])
    scoring = Path(source["source_path"]).resolve()
    compact_path = scoring / "compact_rollouts.parquet"
    probability_path = scoring / "case_probabilities.parquet"
    if not compact_path.exists() or not probability_path.exists():
        raise FileNotFoundError(f"Missing retained rollout artifacts under {scoring}")

    output_root = Path(payload["output_root"]).resolve()
    data_path, manifest_path = _unit_paths(output_root, model, panel)
    expected = {
        "format_version": WORK_UNIT_FORMAT,
        "model_label": model,
        "panel": panel,
        "subset_replicates": int(payload["subset_replicates"]),
        "base_seed": int(payload["seed"]),
        "rollout_counts": list(ROLLOUT_COUNTS),
        "compact_source": _source_signature(compact_path),
        "probability_source": _source_signature(probability_path),
    }
    if not bool(payload["restart"]) and _compatible(manifest_path, data_path, expected):
        manifest = _read_json(manifest_path) or {}
        return {
            "model_label": model,
            "panel": panel,
            "status": "preserved",
            "data_path": str(data_path),
            "cases": int(manifest.get("cases") or 0),
            "endpoints": int(manifest.get("endpoints") or 0),
            "replicate_rows": int(manifest.get("replicate_rows") or 0),
            "elapsed_seconds": time.perf_counter() - started,
        }

    cube = build_panel_cube_from_paths(
        compact_path=compact_path,
        probability_path=probability_path,
        panel=panel,
        retained_rollouts=max(ROLLOUT_COUNTS),
    )
    rows = panel_replicates(
        model_label=model,
        panel=panel,
        labels=cube["labels"],
        events=cube["events"],
        endpoints=cube["endpoints"],
        rollout_counts=ROLLOUT_COUNTS,
        subset_replicates=int(payload["subset_replicates"]),
        base_seed=int(payload["seed"]),
        replicate_batch_size=int(payload["replicate_batch_size"]),
    )
    frame = pl.DataFrame(rows).sort(
        ["panel", "outcome_name", "horizon_days", "rollout_count", "subset_replicate"]
    )
    data_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = data_path.with_suffix(data_path.suffix + ".tmp")
    frame.write_parquet(tmp, compression="zstd")
    tmp.replace(data_path)
    elapsed = time.perf_counter() - started
    _atomic_json(
        manifest_path,
        {
            **expected,
            "status": "complete",
            "cases": int(cube["case_ids"].size),
            "endpoints": int(len(cube["endpoints"])),
            "replicate_rows": int(frame.height),
            "elapsed_seconds": float(elapsed),
            "replicate_batch_size": int(payload["replicate_batch_size"]),
            "selection_design": "nested uniform without-replacement subsets shared across endpoints within model/panel",
            "metric_engine": "exact discrete-score AUROC/AUPRC histograms plus vectorized Brier",
        },
    )
    return {
        "model_label": model,
        "panel": panel,
        "status": "computed",
        "data_path": str(data_path),
        "cases": int(cube["case_ids"].size),
        "endpoints": int(len(cube["endpoints"])),
        "replicate_rows": int(frame.height),
        "elapsed_seconds": float(elapsed),
    }


def _summary_frame(replicates: Any) -> Any:
    import polars as pl

    keys = ["model_label", "panel", "outcome_name", "horizon_days", "cases", "positives", "rollout_count"]
    metrics = ("auroc", "auprc", "brier_score", "brier_skill_score")
    expressions: list[Any] = [pl.len().alias("subset_replicates")]
    for metric in metrics:
        expressions.extend(
            [
                pl.col(metric).mean().alias(f"{metric}_mean"),
                pl.col(metric).std(ddof=0).alias(f"{metric}_sd"),
                pl.col(metric).quantile(.025, interpolation="linear").alias(f"{metric}_mc_lower"),
                pl.col(metric).quantile(.975, interpolation="linear").alias(f"{metric}_mc_upper"),
            ]
        )
    return replicates.group_by(keys).agg(expressions).sort(keys)


def _write_figure(replicates: Any, output_root: Path) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    metrics = (("auroc", "AUROC"), ("auprc", "AUPRC"), ("brier_score", "Brier score"))
    macro = replicates.group_by(["model_label", "rollout_count", "subset_replicate"]).agg(
        [pl.col(metric).mean().alias(metric) for metric, _label in metrics]
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        for model in sorted(macro.get_column("model_label").unique().to_list()):
            current = macro.filter(pl.col("model_label") == model)
            xs, means, lows, highs = [], [], [], []
            for count in ROLLOUT_COUNTS:
                values = current.filter(pl.col("rollout_count") == count).get_column(metric).drop_nulls().to_numpy()
                if not len(values):
                    continue
                xs.append(count)
                means.append(float(np.mean(values)))
                lows.append(float(np.quantile(values, .025)))
                highs.append(float(np.quantile(values, .975)))
            if xs:
                ax.plot(xs, means, marker="o", linewidth=1.3, label=str(model))
                ax.fill_between(xs, lows, highs, alpha=.12)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ROLLOUT_COUNTS, [str(value) for value in ROLLOUT_COUNTS])
        ax.set_xlabel("Simulated trajectories per case")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(frameon=False)
    fig.suptitle("Clinical performance versus Monte Carlo rollout count", y=.99)
    fig.tight_layout(rect=[0, 0, 1, .95])
    output_root.mkdir(parents=True, exist_ok=True)
    png = output_root / "clinical_performance_vs_rollout_count.png"
    pdf = output_root / "clinical_performance_vs_rollout_count.pdf"
    fig.savefig(png, dpi=240, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def _duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "NA"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def main() -> None:
    # Spawn is intentional: Polars initializes a Rayon thread pool in the parent;
    # Linux fork workers can inherit that state and hang. Spawn gives each worker
    # a clean interpreter and predictable one-core thread settings.
    ctx = mp.get_context("spawn")
    import polars as pl

    args = _parser().parse_args()
    if min(int(args.subset_replicates), int(args.jobs), int(args.replicate_batch_size)) < 1:
        raise SystemExit("--subset-replicates, --jobs, and --replicate-batch-size must be positive")
    if float(args.heartbeat_seconds) <= 0:
        raise SystemExit("--heartbeat-seconds must be positive")

    results_path = args.results.resolve()
    output_root = args.output_root.resolve()
    if bool(args.restart) and (output_root / "work_units").exists():
        shutil.rmtree(output_root / "work_units")

    sources = locate_matched_sources(pl.read_parquet(results_path), float(args.matched_exposure))
    if not sources:
        raise SystemExit("No retained matched-exposure v1.1 scoring sources found")
    panels = tuple(str(panel) for panel in PANEL_ORDER)
    # Panel-major ordering means concurrent workers usually read different model
    # artifacts instead of four processes hammering one parquet file at once.
    payloads = [
        {
            "source": source,
            "panel": panel,
            "output_root": str(output_root),
            "subset_replicates": int(args.subset_replicates),
            "seed": int(args.seed),
            "replicate_batch_size": int(args.replicate_batch_size),
            "restart": bool(args.restart),
        }
        for panel in panels
        for source in sources
    ]
    workers = min(int(args.jobs), len(payloads))

    print("=== SEEK CLINICAL PERFORMANCE VS ROLLOUT COUNT ===")
    print(f"matched exposure:  {float(args.matched_exposure):.3f}")
    print(f"models:            {[row['model_label'] for row in sources]}")
    print(f"panels:            {list(panels)}")
    print(f"rollout counts:    {ROLLOUT_COUNTS}")
    print(f"subset replicates: {int(args.subset_replicates)}")
    print(f"workers:           {workers} (spawn)")
    print(f"work units:        {len(payloads)} model/panel units")
    print(f"heartbeat:         {float(args.heartbeat_seconds):g}s")
    print(f"resume:            {not bool(args.restart)}")
    print("metric engine:     vectorized nested subsets + exact discrete-score histograms", flush=True)

    started = time.perf_counter()
    completed: list[dict[str, Any]] = []
    last_heartbeat = started
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
        future_payload = {executor.submit(_analyze_unit, payload): payload for payload in payloads}
        pending = set(future_payload)
        while pending:
            done, pending = wait(pending, timeout=float(args.heartbeat_seconds), return_when=FIRST_COMPLETED)
            for future in done:
                payload = future_payload[future]
                try:
                    result = future.result()
                except Exception as exc:
                    print(
                        f"[rollout-count] FAILED {payload['source']['model_label']}/{payload['panel']}: {exc}",
                        flush=True,
                    )
                    raise
                completed.append(result)
                print(
                    f"[rollout-count] {result['status']:9s} {result['model_label']}/{result['panel']}: "
                    f"cases={result['cases']:,} endpoints={result['endpoints']:,} "
                    f"rows={result['replicate_rows']:,} unit={_duration(float(result['elapsed_seconds']))}",
                    flush=True,
                )
            now = time.perf_counter()
            if pending and (not done or now - last_heartbeat >= float(args.heartbeat_seconds)):
                elapsed = now - started
                finished = len(completed)
                rate = finished / elapsed if finished and elapsed > 0 else 0.0
                eta = (len(payloads) - finished) / rate if rate > 0 else None
                print(
                    f"[rollout-count] heartbeat: {finished}/{len(payloads)} complete; "
                    f"running={min(workers, len(pending))}; elapsed={_duration(elapsed)}; ETA={_duration(eta)}",
                    flush=True,
                )
                last_heartbeat = now

    paths = [Path(row["data_path"]) for row in completed]
    if len(paths) != len(payloads):
        raise RuntimeError("Not all rollout-count work units produced durable outputs")
    replicates = pl.concat([pl.read_parquet(path) for path in paths], how="vertical", rechunk=True).sort(
        ["model_label", "panel", "outcome_name", "horizon_days", "rollout_count", "subset_replicate"]
    )
    summary = _summary_frame(replicates)
    output_root.mkdir(parents=True, exist_ok=True)
    replicate_path = output_root / "replicate_metrics.parquet"
    summary_path = output_root / "endpoint_summary.parquet"
    csv_path = output_root / "endpoint_summary.csv"
    replicates.write_parquet(replicate_path, compression="zstd")
    summary.write_parquet(summary_path, compression="zstd")
    summary.write_csv(csv_path)
    png = pdf = None
    if not bool(args.no_figure):
        png, pdf = _write_figure(replicates, output_root)

    elapsed = time.perf_counter() - started
    manifest = {
        "format_version": ANALYSIS_FORMAT,
        "status": "complete",
        "results_path": str(results_path),
        "matched_exposure": float(args.matched_exposure),
        "models": [str(row["model_label"]) for row in sources],
        "panels": list(panels),
        "rollout_counts": list(ROLLOUT_COUNTS),
        "subset_replicates": int(args.subset_replicates),
        "base_seed": int(args.seed),
        "selection_design": "nested uniform without-replacement subsets shared across endpoints within model/panel",
        "interval_interpretation": "Monte Carlo sampling variability; not population confidence intervals",
        "work_units": len(completed),
        "computed_units": sum(row["status"] == "computed" for row in completed),
        "preserved_units": sum(row["status"] == "preserved" for row in completed),
        "replicate_rows": int(replicates.height),
        "endpoint_summary_rows": int(summary.height),
        "elapsed_seconds": float(elapsed),
        "outputs": {
            "replicate_metrics": str(replicate_path),
            "endpoint_summary": str(summary_path),
            "endpoint_summary_csv": str(csv_path),
            "figure_png": None if png is None else str(png),
            "figure_pdf": None if pdf is None else str(pdf),
        },
    }
    _atomic_json(output_root / "manifest.json", manifest)

    print("\n=== ROLLOUT-COUNT ANALYSIS COMPLETE ===")
    print(f"elapsed:           {_duration(elapsed)}")
    print(f"endpoint rows:     {summary.height:,}")
    print(f"replicate rows:    {replicates.height:,}")
    print(f"computed units:    {manifest['computed_units']:,}")
    print(f"preserved units:   {manifest['preserved_units']:,}")
    print(f"summary:           {summary_path}")
    print(f"replicates:        {replicate_path}")
    if png is not None:
        print(f"figure PNG:        {png}")
        print(f"figure PDF:        {pdf}")
    print("Intervals across subset replicates describe Monte Carlo sampling variability, not population confidence intervals.")


if __name__ == "__main__":
    main()
