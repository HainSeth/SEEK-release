"""Recover uncertainty for SEEK metrics from retained per-case evaluation artifacts.

The locked v1.1 scorer persists per-case probabilities even though its original
``metrics.parquet`` only stores a native confidence interval for Brier score.
This reporting module performs no model inference and does not mutate benchmark
semantics.  It reuses the locked 2,000-sample case bootstrap contract to recover
intervals for AUROC, AUPRC, Brier skill, ECE, prevalence, and mean usable rollout
count directly from ``case_probabilities.parquet``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

V11_EVALUATION_TYPE = "shared_future_forecast"
RECOVERABLE_METRICS = (
    "prevalence",
    "brier_score",
    "brier_skill_score",
    "expected_calibration_error",
    "auroc",
    "auprc",
    "mean_usable_rollouts",
)


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _quantile_interval(values: np.ndarray, confidence_level: float) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    alpha = (1.0 - float(confidence_level)) / 2.0
    return float(np.quantile(finite, alpha)), float(np.quantile(finite, 1.0 - alpha))


def _point_metrics(probabilities: np.ndarray, labels: np.ndarray, usable: np.ndarray, *, reliability_bins: int) -> dict[str, float | None]:
    p = probabilities.astype(np.float64, copy=False)
    y = labels.astype(np.int64, copy=False)
    n = int(p.size)
    if n == 0:
        return {metric: None for metric in RECOVERABLE_METRICS}

    prevalence = float(np.mean(y))
    brier = float(np.mean((p - y) ** 2))
    baseline = float(prevalence * (1.0 - prevalence))
    skill = None if baseline <= 0 else float(1.0 - brier / baseline)

    # Fixed-score weighted AUROC/AUPRC formulas match sklearn semantics and are
    # especially efficient for N=32 Monte Carlo probabilities (<=33 scores).
    scores = np.unique(p)
    pos = np.asarray([np.sum((p == score) & (y == 1)) for score in scores], dtype=np.float64)
    neg = np.asarray([np.sum((p == score) & (y == 0)) for score in scores], dtype=np.float64)
    positives = float(pos.sum())
    negatives = float(neg.sum())
    auroc = None
    if positives > 0 and negatives > 0:
        prior_neg = np.cumsum(neg) - neg
        auroc = float(np.sum(pos * (prior_neg + 0.5 * neg)) / (positives * negatives))
    auprc = None
    if positives > 0:
        pos_desc = pos[::-1]
        neg_desc = neg[::-1]
        cum_pos = np.cumsum(pos_desc)
        cum_neg = np.cumsum(neg_desc)
        precision = np.divide(
            cum_pos,
            cum_pos + cum_neg,
            out=np.zeros_like(cum_pos),
            where=(cum_pos + cum_neg) > 0,
        )
        auprc = float(np.sum((pos_desc / positives) * precision))

    edges = np.linspace(0.0, 1.0, int(reliability_bins) + 1)
    assignments = np.minimum(
        np.searchsorted(edges, p, side="right") - 1,
        int(reliability_bins) - 1,
    )
    assignments = np.maximum(assignments, 0)
    ece = 0.0
    for bin_index in range(int(reliability_bins)):
        mask = assignments == bin_index
        if not np.any(mask):
            continue
        ece += float(mask.sum()) / n * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))

    return {
        "prevalence": prevalence,
        "brier_score": brier,
        "brier_skill_score": skill,
        "expected_calibration_error": float(ece),
        "auroc": auroc,
        "auprc": auprc,
        "mean_usable_rollouts": float(np.mean(usable)) if usable.size else None,
    }


def _bootstrap_binary_metrics(
    probabilities: Sequence[float],
    labels: Sequence[int],
    usable_rollouts: Sequence[int],
    *,
    samples: int,
    seed: int,
    confidence_level: float,
    reliability_bins: int,
) -> tuple[dict[str, float | None], dict[str, tuple[float | None, float | None]], dict[str, int]]:
    """Case bootstrap via multinomial sufficient statistics.

    Each endpoint contributes one probability/label pair per case. Resampling
    cases with replacement is exactly equivalent to a multinomial draw over the
    observed (probability, label, usable-rollout-count) categories, avoiding a
    large ``samples x cases`` index matrix while preserving the case bootstrap.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    usable = np.asarray(usable_rollouts, dtype=np.int64)
    if not (p.size == y.size == usable.size):
        raise ValueError("probability, label, and usable-rollout arrays must have equal length")
    if p.size == 0:
        empty = {metric: None for metric in RECOVERABLE_METRICS}
        return empty, {metric: (None, None) for metric in RECOVERABLE_METRICS}, {"bootstrap_samples": 0, "finite_auroc": 0, "finite_auprc": 0}

    point = _point_metrics(p, y, usable, reliability_bins=reliability_bins)

    # Categories retain usable-rollout count because that systems-quality metric
    # is also recoverable from the same per-case table.
    category_values, inverse, counts = np.unique(
        np.column_stack([p, y.astype(np.float64), usable.astype(np.float64)]),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    del inverse
    n = int(p.size)
    rng = np.random.default_rng(int(seed))
    draws = rng.multinomial(n, counts / counts.sum(), size=int(samples)).astype(np.float64)

    cat_p = category_values[:, 0]
    cat_y = category_values[:, 1]
    cat_usable = category_values[:, 2]
    brier_values = (cat_p - cat_y) ** 2

    prevalence = (draws @ cat_y) / n
    brier = (draws @ brier_values) / n
    baseline = prevalence * (1.0 - prevalence)
    skill = np.full(int(samples), np.nan, dtype=np.float64)
    valid_baseline = baseline > 0
    skill[valid_baseline] = 1.0 - brier[valid_baseline] / baseline[valid_baseline]
    mean_usable = (draws @ cat_usable) / n

    scores = np.unique(cat_p)
    pos = np.zeros((int(samples), len(scores)), dtype=np.float64)
    neg = np.zeros_like(pos)
    for score_index, score in enumerate(scores):
        score_mask = cat_p == score
        pos_mask = score_mask & (cat_y == 1)
        neg_mask = score_mask & (cat_y == 0)
        if np.any(pos_mask):
            pos[:, score_index] = draws[:, pos_mask].sum(axis=1)
        if np.any(neg_mask):
            neg[:, score_index] = draws[:, neg_mask].sum(axis=1)

    positives = pos.sum(axis=1)
    negatives = neg.sum(axis=1)
    prior_neg = np.cumsum(neg, axis=1) - neg
    auc_numerator = np.sum(pos * (prior_neg + 0.5 * neg), axis=1)
    auroc = np.full(int(samples), np.nan, dtype=np.float64)
    valid_auc = (positives > 0) & (negatives > 0)
    auroc[valid_auc] = auc_numerator[valid_auc] / (positives[valid_auc] * negatives[valid_auc])

    pos_desc = pos[:, ::-1]
    neg_desc = neg[:, ::-1]
    cum_pos = np.cumsum(pos_desc, axis=1)
    cum_neg = np.cumsum(neg_desc, axis=1)
    precision = np.divide(
        cum_pos,
        cum_pos + cum_neg,
        out=np.zeros_like(cum_pos),
        where=(cum_pos + cum_neg) > 0,
    )
    auprc = np.full(int(samples), np.nan, dtype=np.float64)
    valid_ap = positives > 0
    if np.any(valid_ap):
        recall_increment = np.divide(
            pos_desc[valid_ap],
            positives[valid_ap, None],
            out=np.zeros_like(pos_desc[valid_ap]),
            where=positives[valid_ap, None] > 0,
        )
        auprc[valid_ap] = np.sum(recall_increment * precision[valid_ap], axis=1)

    edges = np.linspace(0.0, 1.0, int(reliability_bins) + 1)
    cat_bins = np.minimum(
        np.searchsorted(edges, cat_p, side="right") - 1,
        int(reliability_bins) - 1,
    )
    cat_bins = np.maximum(cat_bins, 0)
    ece = np.zeros(int(samples), dtype=np.float64)
    for bin_index in range(int(reliability_bins)):
        mask = cat_bins == bin_index
        if not np.any(mask):
            continue
        bin_n = draws[:, mask].sum(axis=1)
        prob_sum = draws[:, mask] @ cat_p[mask]
        pos_sum = draws[:, mask] @ cat_y[mask]
        mean_p = np.divide(prob_sum, bin_n, out=np.zeros_like(prob_sum), where=bin_n > 0)
        mean_y = np.divide(pos_sum, bin_n, out=np.zeros_like(pos_sum), where=bin_n > 0)
        ece += (bin_n / n) * np.abs(mean_p - mean_y)

    distributions = {
        "prevalence": prevalence,
        "brier_score": brier,
        "brier_skill_score": skill,
        "expected_calibration_error": ece,
        "auroc": auroc,
        "auprc": auprc,
        "mean_usable_rollouts": mean_usable,
    }
    intervals = {
        metric: _quantile_interval(values, confidence_level)
        for metric, values in distributions.items()
    }
    diagnostics = {
        "bootstrap_samples": int(samples),
        "finite_auroc": int(np.isfinite(auroc).sum()),
        "finite_auprc": int(np.isfinite(auprc).sum()),
    }
    return point, intervals, diagnostics


def _source_tables(frame: Any) -> list[dict[str, Any]]:
    import polars as pl

    q = frame.filter(
        (pl.col("evaluation_type") == V11_EVALUATION_TYPE)
        & (pl.col("probability_mode") == "end_to_end")
    )
    if q.height == 0:
        return []
    return (
        q.select(["model_label", "run_name", "artifact_step", "exposure_fraction", "source_path"])
        .drop_nulls(["model_label", "run_name", "artifact_step", "source_path"])
        .unique()
        .sort(["model_label", "artifact_step"])
        .to_dicts()
    )


def recover_v11_intervals(
    frame: Any,
    *,
    output_root: Path,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    reliability_bins: int = 10,
) -> tuple[Any, list[dict[str, Any]], list[str]]:
    """Fill missing v1.1 confidence intervals from retained case probabilities."""
    import polars as pl

    recovered: list[dict[str, Any]] = []
    gaps: list[str] = []
    source_rows = _source_tables(frame)
    for source_index, source in enumerate(source_rows):
        scoring_root = Path(str(source["source_path"]))
        table_path = scoring_root / "case_probabilities.parquet"
        if not table_path.exists():
            gaps.append(
                f"v1.1 CI recovery skipped for {source['run_name']} step {source['artifact_step']}: missing {table_path}"
            )
            continue
        try:
            cases = pl.read_parquet(table_path)
        except Exception as exc:
            gaps.append(
                f"v1.1 CI recovery could not read {table_path}: {exc}"
            )
            continue
        required = {
            "panel", "outcome_name", "horizon_days", "probability_mode",
            "evaluation_case_id", "label", "probability", "rollouts_usable",
        }
        missing = required - set(cases.columns)
        if missing:
            gaps.append(f"v1.1 CI recovery skipped for {table_path}: missing columns {sorted(missing)}")
            continue
        cases = cases.filter(
            (pl.col("probability_mode") == "end_to_end")
            & pl.col("probability").is_not_null()
        )
        groups = cases.partition_by(["panel", "outcome_name", "horizon_days"], as_dict=True)
        for group_index, (group_key, group) in enumerate(sorted(groups.items(), key=lambda item: str(item[0]))):
            panel, outcome_name, horizon_days = group_key
            point, intervals, diagnostics = _bootstrap_binary_metrics(
                group.get_column("probability").to_list(),
                group.get_column("label").to_list(),
                group.get_column("rollouts_usable").to_list(),
                samples=int(bootstrap_samples),
                seed=int(bootstrap_seed) + 100_000 * source_index + group_index,
                confidence_level=float(confidence_level),
                reliability_bins=int(reliability_bins),
            )
            for metric in RECOVERABLE_METRICS:
                lower, upper = intervals[metric]
                recovered.append(
                    {
                        "model_label": str(source["model_label"]),
                        "run_name": str(source["run_name"]),
                        "artifact_step": int(source["artifact_step"]),
                        "panel": str(panel),
                        "outcome_name": str(outcome_name),
                        "horizon_days": int(horizon_days),
                        "probability_mode": "end_to_end",
                        "metric": metric,
                        "estimate_recomputed": point.get(metric),
                        "ci_lower_recovered": lower,
                        "ci_upper_recovered": upper,
                        "cases": int(group.height),
                        **diagnostics,
                        "source_path": str(table_path),
                    }
                )

    audit_root = Path(output_root).resolve()
    audit_root.mkdir(parents=True, exist_ok=True)
    csv_path = audit_root / "recovered_v11_intervals.csv"
    json_path = audit_root / "recovered_v11_intervals.json"
    parquet_path = audit_root / "recovered_v11_intervals.parquet"
    if recovered:
        pl.DataFrame(recovered, infer_schema_length=None).write_parquet(
            parquet_path, compression="zstd", statistics=True
        )
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(recovered[0]))
            writer.writeheader(); writer.writerows(recovered)
    else:
        pl.DataFrame().write_parquet(parquet_path)
        csv_path.write_text("", encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "format_version": "seek-reporting-v11-recovered-ci-v1",
                "bootstrap_samples": int(bootstrap_samples),
                "bootstrap_seed": int(bootstrap_seed),
                "confidence_level": float(confidence_level),
                "reliability_bins": int(reliability_bins),
                "row_count": len(recovered),
                "gaps": gaps,
                "rows": recovered,
            },
            indent=2,
            sort_keys=True,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )

    if not recovered:
        return frame, recovered, gaps

    recovered_frame = pl.DataFrame(recovered, infer_schema_length=None).select(
        [
            "model_label", "run_name", "artifact_step", "panel", "outcome_name",
            "horizon_days", "probability_mode", "metric",
            "ci_lower_recovered", "ci_upper_recovered", "estimate_recomputed",
        ]
    )
    keys = [
        "model_label", "run_name", "artifact_step", "panel", "outcome_name",
        "horizon_days", "probability_mode", "metric",
    ]
    enriched = frame.join(recovered_frame, on=keys, how="left")
    enriched = enriched.with_columns(
        [
            pl.coalesce([pl.col("ci_lower"), pl.col("ci_lower_recovered")]).alias("ci_lower"),
            pl.coalesce([pl.col("ci_upper"), pl.col("ci_upper_recovered")]).alias("ci_upper"),
        ]
    ).drop(["ci_lower_recovered", "ci_upper_recovered", "estimate_recomputed"])
    return enriched, recovered, gaps
