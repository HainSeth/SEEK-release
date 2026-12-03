"""Reuse persisted SEEK evaluation statistics for scaling-report uncertainty."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def token_bootstrap(frame: Any) -> tuple[dict[tuple[str,int,str],dict[str,Any]], dict[tuple[str,int,str],dict[str,Any]], list[str]]:
    import polars as pl
    from seek.evaluation.token_loss import compare_token_loss_evaluations, load_token_loss_evaluation

    headline: dict[tuple[str,int,str],dict[str,Any]] = {}
    family: dict[tuple[str,int,str],dict[str,Any]] = {}
    gaps: list[str] = []
    token = frame.filter(pl.col("evaluation_type") == "token_loss")
    if token.height == 0:
        return headline, family, gaps
    for run in sorted(token.get_column("run_name").drop_nulls().unique().to_list()):
        sources = token.filter(pl.col("run_name") == run).select(["artifact_step","source_path"]).drop_nulls().unique().sort("artifact_step").to_dicts()
        evaluations = []
        for item in sources:
            try:
                evaluations.append(load_token_loss_evaluation(Path(str(item["source_path"])), label=f"step_{int(item['artifact_step']):08d}"))
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                gaps.append(f"token-loss CI unavailable for {run} step {item['artifact_step']}: {exc}")
        if len(evaluations) < 2:
            continue
        try:
            result = compare_token_loss_evaluations(evaluations, bootstrap_samples=2000, bootstrap_seed=1729, confidence_level=0.95)
        except ValueError as exc:
            gaps.append(f"token-loss bootstrap unavailable for {run}: {exc}")
            continue
        for row in result.get("checkpoint_bootstrap", []):
            headline[(str(run), int(row["artifact_step"]), str(row["metric"]))] = dict(row)
        for row in result.get("family_bootstrap", []):
            family[(str(run), int(row["artifact_step"]), str(row["family"]))] = dict(row)
    return headline, family, gaps


def encounter_bootstrap(frame: Any) -> tuple[dict[tuple[str,int,str],dict[str,Any]], list[str]]:
    import polars as pl
    from seek.evaluation.cohort_comparison import compare_cohort_evaluations, load_cohort_evaluation

    output: dict[tuple[str,int,str],dict[str,Any]] = {}
    gaps: list[str] = []
    current = frame.filter(pl.col("evaluation_type") == "encounter_completion")
    if current.height == 0:
        return output, gaps
    for run in sorted(current.get_column("run_name").drop_nulls().unique().to_list()):
        sources = current.filter(pl.col("run_name") == run).select(["artifact_step","source_path"]).drop_nulls().unique().sort("artifact_step").to_dicts()
        bundles = []
        for item in sources:
            try:
                bundles.append(load_cohort_evaluation(Path(str(item["source_path"])), label=f"step_{int(item['artifact_step']):08d}"))
            except (FileNotFoundError, ValueError) as exc:
                gaps.append(f"encounter CI unavailable for {run} step {item['artifact_step']}: {exc}")
        if len(bundles) < 2:
            continue
        try:
            result = compare_cohort_evaluations(bundles, bootstrap_samples=2000, bootstrap_seed=1729, confidence_level=0.95)
        except ValueError as exc:
            gaps.append(f"encounter bootstrap unavailable for {run}: {exc}")
            continue
        for row in result.get("checkpoint_bootstrap", []):
            output[(str(run), int(row["artifact_step"]), str(row["metric"]))] = dict(row)
    return output, gaps


def history_tables(frame: Any) -> tuple[list[dict[str,Any]], list[dict[str,Any]], list[dict[str,Any]]]:
    import polars as pl
    history = frame.filter(pl.col("evaluation_type") == "history_utilization")
    sources = history.select(["model_label","run_name","artifact_step","exposure_fraction","source_path"]).drop_nulls().unique().to_dicts()
    effects: list[dict[str,Any]] = []
    depth: list[dict[str,Any]] = []
    incremental: list[dict[str,Any]] = []
    for source in sources:
        root = Path(str(source["source_path"]))
        for name, target in (("effect_summary.parquet", effects), ("history_depth_response.parquet", depth), ("history_depth_incremental.parquet", incremental)):
            path = root / name
            if not path.exists():
                continue
            for row in pl.read_parquet(path).to_dicts():
                target.append({**source, **row})
    return effects, depth, incremental


def completed_eval_keys(frame: Any) -> set[tuple[str,int]]:
    import polars as pl
    telemetry = frame.filter(pl.col("evaluation_type") == "evaluation_telemetry")
    keys: set[tuple[str,int]] = set()
    for row in telemetry.select(["run_name","artifact_step","source_path"]).drop_nulls().unique().to_dicts():
        path = Path(str(row["source_path"]))
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(state, dict) and state.get("status") == "COMPLETE":
            keys.add((str(row["run_name"]), int(row["artifact_step"])))
    return keys


def training_rows(project_root: Path, frame: Any) -> list[dict[str,Any]]:
    import polars as pl

    rows: list[dict[str,Any]] = []
    for run in sorted(frame.get_column("run_name").drop_nulls().unique().to_list()):
        run_frame = frame.filter(pl.col("run_name") == run)
        labels = run_frame.get_column("model_label").drop_nulls().unique().to_list()
        if not labels:
            continue
        manifest_path = project_root / "models/foundation" / str(run) / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        tokens = int(manifest.get("tokens_seen") or 0)
        gpu_kwh = 0.0
        measured_tokens = 0
        measured = False
        telemetry_root = project_root / "reports/training" / str(run) / "runtime_telemetry" / "records"
        if telemetry_root.exists():
            for path in telemetry_root.glob("suite_stage__training_job__*.json"):
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("category") != "training":
                    continue
                measured_tokens += int((record.get("work") or {}).get("tokens_processed") or 0)
                gpu = ((record.get("energy") or {}).get("gpu") or {})
                value = gpu.get("energy_kwh")
                if value is None and gpu.get("energy_joules") is not None:
                    value = float(gpu["energy_joules"]) / 3_600_000.0
                if value is not None:
                    gpu_kwh += float(value)
                    measured = True
        rows.append({
            "run_name": str(run),
            "model_label": str(labels[0]),
            "tokens_seen": tokens,
            "wall_seconds": finite(manifest.get("cumulative_elapsed_seconds")),
            "tokens_per_second": finite(manifest.get("cumulative_tokens_per_second")),
            "gpu_energy_kwh": gpu_kwh if measured else None,
            "telemetry_tokens": measured_tokens,
            "telemetry_coverage": None if tokens <= 0 else measured_tokens / tokens,
            "gpu_kwh_per_100m_tokens": None if not measured or measured_tokens <= 0 else gpu_kwh * 100_000_000.0 / measured_tokens,
        })
    return rows
