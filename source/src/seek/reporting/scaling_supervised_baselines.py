"""Reporting for Curiosity-style task-specific supervised risk comparisons.

Consumes persisted baseline held-out probabilities plus retained SEEK v1.1
case_probabilities.  No model inference or baseline fitting occurs here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_paired_inference import (
    _auc_from_draws,
    _auc_point,
    _find_table,
    _nearest_source,
    _quantile_interval,
)
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    save_figure,
    style_axes,
)

BASELINE_ROOT_NAME = "seek-supervised-risk-baselines-v1"


def _average_precision_point(probabilities: np.ndarray, labels: np.ndarray) -> float | None:
    p = np.asarray(probabilities, dtype=float); y = np.asarray(labels, dtype=int)
    positives = int(np.sum(y == 1))
    if positives <= 0:
        return None
    scores = np.unique(p)[::-1]
    cumulative_tp = 0.0; cumulative_fp = 0.0; ap = 0.0
    for score in scores:
        mask = p == score
        tp = float(np.sum(mask & (y == 1))); fp = float(np.sum(mask & (y == 0)))
        cumulative_tp += tp; cumulative_fp += fp
        precision = cumulative_tp / max(cumulative_tp + cumulative_fp, 1.0)
        ap += (tp / positives) * precision
    return float(ap)


def _average_precision_from_draws(draws: np.ndarray, probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    scores = np.unique(probabilities)[::-1]
    pos = np.zeros((draws.shape[0], len(scores)), dtype=float)
    neg = np.zeros_like(pos)
    for index, score in enumerate(scores):
        mask = probabilities == score
        positive = mask & (labels == 1); negative = mask & (labels == 0)
        if np.any(positive): pos[:, index] = draws[:, positive].sum(axis=1)
        if np.any(negative): neg[:, index] = draws[:, negative].sum(axis=1)
    positives = pos.sum(axis=1)
    cumulative_pos = np.cumsum(pos, axis=1); cumulative_neg = np.cumsum(neg, axis=1)
    precision = np.divide(cumulative_pos, cumulative_pos + cumulative_neg, out=np.zeros_like(cumulative_pos), where=(cumulative_pos + cumulative_neg) > 0)
    recall_increment = np.divide(pos, positives[:, None], out=np.zeros_like(pos), where=positives[:, None] > 0)
    result = np.sum(recall_increment * precision, axis=1)
    result[positives <= 0] = np.nan
    return result


def _paired_stats(
    baseline_probability: Sequence[float],
    seek_probability: Sequence[float],
    labels: Sequence[int],
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    base = np.asarray(baseline_probability, dtype=float)
    seek = np.asarray(seek_probability, dtype=float)
    y = np.asarray(labels, dtype=int)
    if not (base.size == seek.size == y.size) or base.size == 0:
        return {}
    categories, counts = np.unique(np.column_stack([base, seek, y.astype(float)]), axis=0, return_counts=True)
    rng = np.random.default_rng(int(seed)); n = int(base.size)
    draws = rng.multinomial(n, counts / counts.sum(), size=int(samples)).astype(float)
    b = categories[:, 0]; s = categories[:, 1]; cy = categories[:, 2].astype(int)

    auc_base_boot = _auc_from_draws(draws, b, cy); auc_seek_boot = _auc_from_draws(draws, s, cy)
    ap_base_boot = _average_precision_from_draws(draws, b, cy); ap_seek_boot = _average_precision_from_draws(draws, s, cy)
    brier_base_boot = draws @ ((b - cy) ** 2) / n; brier_seek_boot = draws @ ((s - cy) ** 2) / n
    auc_delta_boot = auc_seek_boot - auc_base_boot
    ap_delta_boot = ap_seek_boot - ap_base_boot
    brier_improvement_boot = brier_base_boot - brier_seek_boot

    base_auc = _auc_point(base, y); seek_auc = _auc_point(seek, y)
    base_ap = _average_precision_point(base, y); seek_ap = _average_precision_point(seek, y)
    base_brier = float(np.mean((base - y) ** 2)); seek_brier = float(np.mean((seek - y) ** 2))
    auc_lo, auc_hi = _quantile_interval(auc_delta_boot, confidence_level)
    ap_lo, ap_hi = _quantile_interval(ap_delta_boot, confidence_level)
    brier_lo, brier_hi = _quantile_interval(brier_improvement_boot, confidence_level)
    return {
        "cases": n,
        "baseline_auroc": base_auc, "seek_auroc": seek_auc,
        "auroc_delta": None if base_auc is None or seek_auc is None else float(seek_auc - base_auc),
        "auroc_ci_lower": auc_lo, "auroc_ci_upper": auc_hi,
        "baseline_auprc": base_ap, "seek_auprc": seek_ap,
        "auprc_delta": None if base_ap is None or seek_ap is None else float(seek_ap - base_ap),
        "auprc_ci_lower": ap_lo, "auprc_ci_upper": ap_hi,
        "baseline_brier": base_brier, "seek_brier": seek_brier,
        "brier_improvement": float(base_brier - seek_brier),
        "brier_improvement_ci_lower": brier_lo, "brier_improvement_ci_upper": brier_hi,
        "bootstrap_samples": int(samples),
    }


def _baseline_paths(project_root: Path) -> tuple[Path, Path] | None:
    root = Path(project_root).resolve() / "reports/experiments" / BASELINE_ROOT_NAME
    predictions = root / "predictions.parquet"; metrics = root / "metrics.parquet"
    return (predictions, metrics) if predictions.exists() and metrics.exists() else None


def recover_supervised_comparison(
    frame: Any,
    *,
    project_root: Path,
    output_root: Path,
    seek_exposure: float = 1.0,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    import polars as pl

    paths = _baseline_paths(project_root)
    if paths is None:
        return [], ["Supervised risk baseline artifacts not found; run scripts/run_supervised_risk_baselines.py."], {}
    predictions_path, metrics_path = paths
    predictions = pl.read_parquet(predictions_path)
    metrics = pl.read_parquet(metrics_path)
    if predictions.height == 0 or metrics.height == 0:
        return [], ["Supervised risk baseline artifacts are empty."], {}

    selected = metrics.filter(pl.col("selected_primary") == True) if "selected_primary" in metrics.columns else metrics
    winner = {
        (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"])): str(row["model_name"])
        for row in selected.to_dicts()
    }
    primary_predictions = predictions.filter(
        pl.struct(["panel", "outcome_name", "horizon_days", "model_name"]).map_elements(
            lambda row: winner.get((str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"]))) == str(row["model_name"]),
            return_dtype=pl.Boolean,
        )
    )

    seek_tables: dict[str, Any] = {}
    seek_sources: dict[str, Mapping[str, Any]] = {}
    gaps: list[str] = []
    for model in MODEL_ORDER:
        source = _nearest_source(frame, evaluation_type="shared_future_forecast", model=model, matched_exposure=float(seek_exposure))
        if source is None:
            gaps.append(f"Supervised comparison: no SEEK source within 3 percentage points of {seek_exposure:.0%} exposure for {model}.")
            continue
        path = _find_table(str(source["source_path"]), "case_probabilities.parquet")
        if path is None:
            gaps.append(f"Supervised comparison: missing case_probabilities.parquet for {model}.")
            continue
        q = pl.read_parquet(path).filter((pl.col("probability_mode") == "end_to_end") & pl.col("probability").is_not_null())
        seek_tables[model] = q; seek_sources[model] = {**source, "path": str(path)}

    results: list[dict[str, Any]] = []
    endpoint_keys = sorted(winner)
    for model_index, model in enumerate(MODEL_ORDER):
        if model not in seek_tables:
            continue
        seek_table = seek_tables[model]
        for endpoint_index, (panel, outcome, horizon) in enumerate(endpoint_keys):
            baseline_model = winner[(panel, outcome, horizon)]
            base = primary_predictions.filter(
                (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome)
                & (pl.col("horizon_days") == int(horizon)) & (pl.col("model_name") == baseline_model)
            ).select(["evaluation_case_id", "label", "probability"]).rename({"probability": "baseline_probability"})
            seek = seek_table.filter(
                (pl.col("panel") == panel) & (pl.col("outcome_name") == outcome)
                & (pl.col("horizon_days") == int(horizon))
            ).select(["evaluation_case_id", "label", "probability"]).rename({"label": "seek_label", "probability": "seek_probability"})
            paired = base.join(seek, on="evaluation_case_id", how="inner").filter(pl.col("label") == pl.col("seek_label"))
            if paired.height == 0:
                gaps.append(f"Supervised comparison: no paired cases for {model} {panel}/{outcome}@{horizon}d.")
                continue
            stats = _paired_stats(
                paired.get_column("baseline_probability").to_list(),
                paired.get_column("seek_probability").to_list(),
                paired.get_column("label").to_list(),
                samples=int(bootstrap_samples),
                seed=int(bootstrap_seed) + 100_000 * model_index + endpoint_index,
                confidence_level=float(confidence_level),
            )
            results.append({
                "model_label": model,
                "seek_exposure": float(seek_sources[model]["exposure_fraction"]),
                "baseline_model": baseline_model,
                "panel": panel, "outcome_name": outcome, "horizon_days": int(horizon),
                **stats,
                "baseline_predictions": str(predictions_path),
                "seek_predictions": str(seek_sources[model]["path"]),
            })

    audit_root = Path(output_root).resolve(); audit_root.mkdir(parents=True, exist_ok=True)
    comparison_path = audit_root / "supervised_risk_comparison.parquet"
    if results:
        pl.DataFrame(results, infer_schema_length=None).write_parquet(comparison_path, compression="zstd", statistics=True)
    else:
        pl.DataFrame().write_parquet(comparison_path)
    metadata = {
        "baseline_predictions": str(predictions_path), "baseline_metrics": str(metrics_path),
        "seek_exposure_requested": float(seek_exposure), "comparison_path": str(comparison_path),
        "winner_policy": "task-specific baseline with highest tuning-set AUPRC; held-out labels are not used for baseline selection",
    }
    (audit_root / "supervised_risk_comparison.json").write_text(
        json.dumps({**metadata, "gaps": gaps, "row_count": len(results)}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results, gaps, metadata


def _summary_figure(rows: Sequence[Mapping[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not rows:
        return None
    specs = (("auroc_delta", "AUROC difference"), ("auprc_delta", "AUPRC difference"), ("brier_improvement", "Brier improvement"))
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4), sharey=False)
    positions = np.arange(len(MODEL_ORDER), dtype=float)
    for ax, (metric, title) in zip(axes, specs, strict=True):
        data = []
        for index, model in enumerate(MODEL_ORDER):
            values = np.asarray([float(row[metric]) for row in rows if row["model_label"] == model and row.get(metric) is not None], dtype=float)
            values = values[np.isfinite(values)]; data.append(values)
            if values.size:
                jitter = np.linspace(-.08, .08, values.size) if values.size > 1 else np.asarray([0.0])
                ax.scatter(np.full(values.size, positions[index]) + jitter, values, s=12, color=MODEL_COLORS[model], alpha=.32)
                ax.plot([positions[index]-.16, positions[index]+.16], [float(np.median(values))]*2, color=MODEL_COLORS[model], lw=2.0)
        ax.axhline(0, color="black", lw=.7)
        ax.set_xticks(positions, [model.removeprefix("SEEK-") for model in MODEL_ORDER])
        ax.set_xlabel("SEEK model"); ax.set_ylabel(title); ax.set_title(title)
        style_axes(ax)
    fig.suptitle("SEEK Monte Carlo forecasts vs task-specific supervised risk models", y=.99)
    fig.tight_layout(rect=[0,0,1,.94])
    png, pdf = save_figure(fig, root, "supervised/33_task_specific_baseline_summary")
    return {
        "key": "supervised/33_task_specific_baseline_summary",
        "title": "SEEK versus task-specific supervised risk models",
        "png": png, "pdf": pdf,
        "ci_note": "Each faint point is one frozen v1.1 endpoint's paired held-out difference between SEEK end-to-end Monte Carlo probability and the task-specific supervised comparator selected solely by tuning-set AUPRC. Horizontal colored segments are medians across endpoints and are descriptive, not confidence intervals. Positive values favor SEEK for AUROC/AUPRC and for Brier improvement (supervised Brier minus SEEK Brier).",
    }


def _endpoint_label(row: Mapping[str, Any]) -> str:
    horizon = int(row["horizon_days"])
    h = f"{horizon//365}y" if horizon >= 365 and horizon % 365 == 0 else f"{horizon}d"
    return f"{str(row['outcome_name']).replace('_',' ')} ({h})"


def _seek_l_forest(rows: Sequence[Mapping[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    current = [row for row in rows if row["model_label"] == "SEEK-L"]
    if not current:
        return None
    current.sort(key=lambda row: (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"])))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, max(7.0, .30*len(current)+2.0)), sharey=True)
    y = np.arange(len(current), dtype=float)
    specs = (
        ("auroc_delta", "auroc_ci_lower", "auroc_ci_upper", "Paired AUROC difference"),
        ("auprc_delta", "auprc_ci_lower", "auprc_ci_upper", "Paired AUPRC difference"),
    )
    for ax, (estimate, lower, upper, title) in zip(axes, specs, strict=True):
        values = np.asarray([np.nan if row.get(estimate) is None else float(row[estimate]) for row in current])
        lo = np.asarray([np.nan if row.get(lower) is None else float(row[lower]) for row in current])
        hi = np.asarray([np.nan if row.get(upper) is None else float(row[upper]) for row in current])
        valid = np.isfinite(values) & np.isfinite(lo) & np.isfinite(hi)
        ax.errorbar(values[valid], y[valid], xerr=np.vstack([values[valid]-lo[valid], hi[valid]-values[valid]]), fmt="o", color=MODEL_COLORS["SEEK-L"], markersize=3.5, capsize=0, elinewidth=.9)
        ax.axvline(0, color="black", lw=.7); ax.set_xlabel(title); style_axes(ax)
    axes[0].set_yticks(y, [_endpoint_label(row) for row in current], fontsize=7.3)
    axes[0].invert_yaxis()
    fig.suptitle("SEEK-L vs task-specific supervised models on identical held-out cases", y=.995)
    fig.tight_layout(rect=[0,0,1,.97])
    png, pdf = save_figure(fig, root, "supervised/34_seek_l_endpoint_forest")
    return {
        "key": "supervised/34_seek_l_endpoint_forest",
        "title": "SEEK-L versus supervised baselines by forecasting endpoint",
        "png": png, "pdf": pdf,
        "ci_note": "Points are paired SEEK-L minus task-specific-supervised differences on the exact same frozen evaluation_case_ids. Error bars are 95% paired case-bootstrap intervals with 2,000 resamples. The supervised comparator for each endpoint is selected using tuning-set AUPRC before held-out evaluation; positive values favor SEEK-L.",
    }


def _roc(probabilities: Sequence[float], labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray] | None:
    from sklearn.metrics import roc_curve
    y=np.asarray(labels,dtype=int); p=np.asarray(probabilities,dtype=float)
    if np.unique(y).size < 2: return None
    fpr,tpr,_=roc_curve(y,p); return fpr,tpr


def _readmission_roc(frame: Any, project_root: Path, root: Path, seek_exposure: float) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    paths = _baseline_paths(project_root)
    if paths is None: return None
    predictions_path, metrics_path = paths
    preds=pl.read_parquet(predictions_path); metrics=pl.read_parquet(metrics_path)
    endpoint=("inpatient_discharge","inpatient_readmission",30)
    base=preds.filter((pl.col("panel")==endpoint[0])&(pl.col("outcome_name")==endpoint[1])&(pl.col("horizon_days")==endpoint[2]))
    if base.height==0: return None
    source=_nearest_source(frame,evaluation_type="shared_future_forecast",model="SEEK-L",matched_exposure=float(seek_exposure))
    if source is None: return None
    table_path=_find_table(str(source["source_path"]),"case_probabilities.parquet")
    if table_path is None: return None
    seek=pl.read_parquet(table_path).filter((pl.col("probability_mode")=="end_to_end")&(pl.col("panel")==endpoint[0])&(pl.col("outcome_name")==endpoint[1])&(pl.col("horizon_days")==endpoint[2])).select(["evaluation_case_id","label","probability"])
    fig,ax=plt.subplots(figsize=(6.2,5.6)); plotted=False
    styles={"logistic":("--","s"),"xgboost":("-.","^")}
    for model_name in sorted(base.get_column("model_name").unique().to_list()):
        q=base.filter(pl.col("model_name")==model_name).select(["evaluation_case_id","label","probability"])
        joined=q.join(seek.select(["evaluation_case_id"]),on="evaluation_case_id",how="inner")
        curve=_roc(joined.get_column("probability").to_list(),joined.get_column("label").to_list())
        if curve is None: continue
        fpr,tpr=curve; ax.plot(fpr,tpr,color="black",linestyle=styles.get(str(model_name),(":","o"))[0],lw=1.2,label=str(model_name)); plotted=True
    joined_seek=seek.join(base.select(["evaluation_case_id"]).unique(),on="evaluation_case_id",how="inner")
    curve=_roc(joined_seek.get_column("probability").to_list(),joined_seek.get_column("label").to_list())
    if curve is not None:
        fpr,tpr=curve; ax.plot(fpr,tpr,color=MODEL_COLORS["SEEK-L"],lw=1.5,label="SEEK-L Monte Carlo"); plotted=True
    if not plotted: plt.close(fig); return None
    ax.plot([0,1],[0,1],color="0.65",lw=.7,linestyle=":")
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.set_title("30-day inpatient readmission")
    style_axes(ax); ax.legend(frameon=False); fig.tight_layout()
    png,pdf=save_figure(fig,root,"supervised/35_readmission_roc")
    return {
        "key":"supervised/35_readmission_roc","title":"Thirty-day readmission: SEEK-L versus task-specific risk models","png":png,"pdf":pdf,
        "ci_note":"ROC curves use the exact frozen inpatient-discharge 30-day readmission cases shared by the supervised baseline predictions and SEEK-L retained end-to-end Monte Carlo probabilities. Logistic regression and XGBoost are trained independently on train-split analogues of this task; no held-out data are used for fitting or baseline selection.",
    }


def supervised_baseline_figures(
    frame: Any,
    *,
    project_root: Path,
    root: Path,
    seek_exposure: float = 1.0,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    rows,gaps,metadata=recover_supervised_comparison(
        frame,project_root=project_root,output_root=Path(root)/"uncertainty",
        seek_exposure=float(seek_exposure),bootstrap_samples=2000,bootstrap_seed=1729,confidence_level=.95,
    )
    figures=[]
    for value in (_summary_figure(rows,root),_seek_l_forest(rows,root),_readmission_roc(frame,project_root,root,seek_exposure)):
        if value is not None: figures.append(value)
    return figures,gaps,metadata
