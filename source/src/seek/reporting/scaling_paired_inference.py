"""Paired cross-model inference from retained SEEK evaluation artifacts.

No model inference is rerun. Frozen case ids are resampled jointly across models
so matched-exposure differences receive paired case-bootstrap confidence intervals.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    save_figure,
    style_axes,
)

REFERENCE_MODEL = "SEEK-T"
COMPARATORS = ("SEEK-S", "SEEK-M", "SEEK-L")


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _quantile_interval(values: np.ndarray, confidence_level: float) -> tuple[float | None, float | None]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None, None
    alpha = (1.0 - float(confidence_level)) / 2.0
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))


def _auc_point(probabilities: np.ndarray, labels: np.ndarray) -> float | None:
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int)
    scores = np.unique(p)
    pos = np.asarray([np.sum((p == score) & (y == 1)) for score in scores], dtype=float)
    neg = np.asarray([np.sum((p == score) & (y == 0)) for score in scores], dtype=float)
    positives = float(pos.sum())
    negatives = float(neg.sum())
    if positives <= 0 or negatives <= 0:
        return None
    prior_neg = np.cumsum(neg) - neg
    return float(np.sum(pos * (prior_neg + 0.5 * neg)) / (positives * negatives))


def _auc_from_draws(draws: np.ndarray, probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    scores = np.unique(probabilities)
    pos = np.zeros((draws.shape[0], len(scores)), dtype=float)
    neg = np.zeros_like(pos)
    for score_index, score in enumerate(scores):
        same = probabilities == score
        positive = same & (labels == 1)
        negative = same & (labels == 0)
        if np.any(positive):
            pos[:, score_index] = draws[:, positive].sum(axis=1)
        if np.any(negative):
            neg[:, score_index] = draws[:, negative].sum(axis=1)
    positives = pos.sum(axis=1)
    negatives = neg.sum(axis=1)
    prior_neg = np.cumsum(neg, axis=1) - neg
    numerator = np.sum(pos * (prior_neg + 0.5 * neg), axis=1)
    result = np.full(draws.shape[0], np.nan, dtype=float)
    valid = (positives > 0) & (negatives > 0)
    result[valid] = numerator[valid] / (positives[valid] * negatives[valid])
    return result


def _paired_future_bootstrap(
    reference_probability: Sequence[float],
    comparison_probability: Sequence[float],
    labels: Sequence[int],
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    ref = np.asarray(reference_probability, dtype=float)
    cmp = np.asarray(comparison_probability, dtype=float)
    y = np.asarray(labels, dtype=int)
    if not (ref.size == cmp.size == y.size):
        raise ValueError("paired future arrays must have equal length")
    if ref.size == 0:
        return {}

    categories, counts = np.unique(
        np.column_stack([ref, cmp, y.astype(float)]), axis=0, return_counts=True
    )
    n = int(ref.size)
    rng = np.random.default_rng(int(seed))
    draws = rng.multinomial(n, counts / counts.sum(), size=int(samples)).astype(float)
    cat_ref = categories[:, 0]
    cat_cmp = categories[:, 1]
    cat_y = categories[:, 2].astype(int)

    ref_brier_boot = (draws @ ((cat_ref - cat_y) ** 2)) / n
    cmp_brier_boot = (draws @ ((cat_cmp - cat_y) ** 2)) / n
    brier_raw_boot = cmp_brier_boot - ref_brier_boot
    brier_favorable_boot = -brier_raw_boot

    ref_auc_boot = _auc_from_draws(draws, cat_ref, cat_y)
    cmp_auc_boot = _auc_from_draws(draws, cat_cmp, cat_y)
    auc_delta_boot = cmp_auc_boot - ref_auc_boot

    ref_auc = _auc_point(ref, y)
    cmp_auc = _auc_point(cmp, y)
    ref_brier = float(np.mean((ref - y) ** 2))
    cmp_brier = float(np.mean((cmp - y) ** 2))
    auc_lo, auc_hi = _quantile_interval(auc_delta_boot, confidence_level)
    brier_lo, brier_hi = _quantile_interval(brier_raw_boot, confidence_level)
    fav_lo, fav_hi = _quantile_interval(brier_favorable_boot, confidence_level)
    return {
        "cases": n,
        "reference_auroc": ref_auc,
        "comparison_auroc": cmp_auc,
        "auroc_delta": None if ref_auc is None or cmp_auc is None else float(cmp_auc - ref_auc),
        "auroc_ci_lower": auc_lo,
        "auroc_ci_upper": auc_hi,
        "reference_brier": ref_brier,
        "comparison_brier": cmp_brier,
        "brier_delta": float(cmp_brier - ref_brier),
        "brier_ci_lower": brier_lo,
        "brier_ci_upper": brier_hi,
        "brier_favorable_delta": float(ref_brier - cmp_brier),
        "brier_favorable_ci_lower": fav_lo,
        "brier_favorable_ci_upper": fav_hi,
        "bootstrap_samples": int(samples),
        "finite_auroc_bootstraps": int(np.isfinite(auc_delta_boot).sum()),
    }


def _nearest_source(frame: Any, *, evaluation_type: str, model: str, matched_exposure: float) -> dict[str, Any] | None:
    import polars as pl

    q = frame.filter((pl.col("evaluation_type") == evaluation_type) & (pl.col("model_label") == model))
    if evaluation_type == "shared_future_forecast" and "probability_mode" in q.columns:
        q = q.filter(pl.col("probability_mode") == "end_to_end")
    if q.height == 0:
        return None
    rows = (
        q.select(["model_label", "run_name", "artifact_step", "exposure_fraction", "source_path"])
        .drop_nulls(["artifact_step", "exposure_fraction", "source_path"])
        .unique()
        .to_dicts()
    )
    if not rows:
        return None
    rows.sort(key=lambda row: (abs(float(row["exposure_fraction"]) - float(matched_exposure)), int(row["artifact_step"])))
    chosen = rows[0]
    return chosen if abs(float(chosen["exposure_fraction"]) - float(matched_exposure)) <= 0.03 else None


def _find_table(source_path: str, filename: str) -> Path | None:
    root = Path(str(source_path))
    candidates = (root / filename, root / "scoring" / filename, root.parent / "scoring" / filename, root.parent / filename)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if root.exists():
        matches = sorted(root.rglob(filename))
        if matches:
            return matches[0]
    return None


def _write_rows(rows: Sequence[Mapping[str, Any]], stem: Path, *, metadata: Mapping[str, Any]) -> None:
    import polars as pl

    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    parquet_path = stem.with_suffix(".parquet")
    json_path = stem.with_suffix(".json")
    if rows:
        frame = pl.DataFrame(list(rows), infer_schema_length=None)
        frame.write_parquet(parquet_path, compression="zstd", statistics=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        pl.DataFrame().write_parquet(parquet_path)
        csv_path.write_text("", encoding="utf-8")
    json_path.write_text(
        json.dumps({**dict(metadata), "row_count": len(rows), "rows": list(rows)}, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def recover_paired_future_differences(
    frame: Any,
    *,
    output_root: Path,
    matched_exposure: float = 0.25,
    reference_model: str = REFERENCE_MODEL,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> tuple[list[dict[str, Any]], list[str]]:
    import polars as pl

    gaps: list[str] = []
    source_by_model: dict[str, dict[str, Any]] = {}
    table_by_model: dict[str, Any] = {}
    for model in MODEL_ORDER:
        source = _nearest_source(frame, evaluation_type="shared_future_forecast", model=model, matched_exposure=matched_exposure)
        if source is None:
            gaps.append(f"paired future inference: no matched source for {model}")
            continue
        path = _find_table(str(source["source_path"]), "case_probabilities.parquet")
        if path is None:
            gaps.append(f"paired future inference: no retained case_probabilities.parquet for {model}")
            continue
        try:
            table = pl.read_parquet(path).filter((pl.col("probability_mode") == "end_to_end") & pl.col("probability").is_not_null())
        except Exception as exc:
            gaps.append(f"paired future inference: could not read {path}: {exc}")
            continue
        source_by_model[model] = {**source, "case_probability_path": str(path)}
        table_by_model[model] = table

    if reference_model not in table_by_model:
        gaps.append(f"paired future inference: reference {reference_model} unavailable")
        return [], gaps

    reference = table_by_model[reference_model]
    results: list[dict[str, Any]] = []
    endpoint_keys = ["panel", "outcome_name", "horizon_days"]
    for comparator_index, comparator in enumerate(COMPARATORS):
        if comparator not in table_by_model:
            continue
        comparison = table_by_model[comparator]
        ref_groups = reference.partition_by(endpoint_keys, as_dict=True)
        cmp_groups = comparison.partition_by(endpoint_keys, as_dict=True)
        for endpoint_index, key in enumerate(sorted(set(ref_groups) & set(cmp_groups), key=str)):
            ref = ref_groups[key].select(["evaluation_case_id", "label", "probability"]).rename({"probability": "reference_probability"})
            cmp = cmp_groups[key].select(["evaluation_case_id", "label", "probability"]).rename({"label": "comparison_label", "probability": "comparison_probability"})
            paired = ref.join(cmp, on="evaluation_case_id", how="inner").filter(pl.col("label") == pl.col("comparison_label"))
            if paired.height == 0:
                continue
            stats = _paired_future_bootstrap(
                paired.get_column("reference_probability").to_list(),
                paired.get_column("comparison_probability").to_list(),
                paired.get_column("label").to_list(),
                samples=int(bootstrap_samples),
                seed=int(bootstrap_seed) + 100_000 * comparator_index + endpoint_index,
                confidence_level=float(confidence_level),
            )
            panel, outcome_name, horizon_days = key
            results.append({
                "comparison_type": "paired_future",
                "reference_model": reference_model,
                "comparison_model": comparator,
                "matched_exposure": float(matched_exposure),
                "reference_exposure": float(source_by_model[reference_model]["exposure_fraction"]),
                "comparison_exposure": float(source_by_model[comparator]["exposure_fraction"]),
                "panel": str(panel),
                "outcome_name": str(outcome_name),
                "horizon_days": int(horizon_days),
                **stats,
                "reference_source": str(source_by_model[reference_model]["case_probability_path"]),
                "comparison_source": str(source_by_model[comparator]["case_probability_path"]),
            })

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    _write_rows(results, root / "paired_future_model_differences", metadata={
        "format_version": "seek-paired-future-model-differences-v1",
        "reference_model": reference_model,
        "matched_exposure": float(matched_exposure),
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "gaps": gaps,
    })
    return results, gaps


def recover_paired_current_f1_differences(
    frame: Any,
    *,
    output_root: Path,
    matched_exposure: float = 0.25,
    reference_model: str = REFERENCE_MODEL,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
) -> tuple[list[dict[str, Any]], list[str]]:
    import polars as pl

    gaps: list[str] = []
    source_by_model: dict[str, dict[str, Any]] = {}
    table_by_model: dict[str, Any] = {}
    for model in MODEL_ORDER:
        source = _nearest_source(frame, evaluation_type="encounter_completion", model=model, matched_exposure=matched_exposure)
        if source is None:
            gaps.append(f"paired current F1 inference: no matched source for {model}")
            continue
        path = _find_table(str(source["source_path"]), "case_metrics.parquet")
        if path is None:
            gaps.append(f"paired current F1 inference: no retained case_metrics.parquet for {model}")
            continue
        try:
            table = pl.read_parquet(path).select(["evaluation_case_id", "clinical_scoreable", "end_to_end_case_f1"])
        except Exception as exc:
            gaps.append(f"paired current F1 inference: could not read {path}: {exc}")
            continue
        source_by_model[model] = {**source, "case_metrics_path": str(path)}
        table_by_model[model] = table

    if reference_model not in table_by_model:
        gaps.append(f"paired current F1 inference: reference {reference_model} unavailable")
        return [], gaps

    results: list[dict[str, Any]] = []
    reference = table_by_model[reference_model]
    for comparator_index, comparator in enumerate(COMPARATORS):
        if comparator not in table_by_model:
            continue
        ref = reference.rename({"clinical_scoreable": "reference_scoreable", "end_to_end_case_f1": "reference_f1"})
        cmp = table_by_model[comparator].rename({"clinical_scoreable": "comparison_scoreable", "end_to_end_case_f1": "comparison_f1"})
        paired = ref.join(cmp, on="evaluation_case_id", how="inner").filter(
            pl.col("reference_scoreable") & pl.col("comparison_scoreable") & pl.col("reference_f1").is_not_null() & pl.col("comparison_f1").is_not_null()
        )
        if paired.height == 0:
            continue
        ref_values = np.asarray(paired.get_column("reference_f1"), dtype=float)
        cmp_values = np.asarray(paired.get_column("comparison_f1"), dtype=float)
        delta = cmp_values - ref_values
        rng = np.random.default_rng(int(bootstrap_seed) + comparator_index)
        n = int(delta.size)
        boot = np.empty(int(bootstrap_samples), dtype=float)
        chunk = 250
        for start in range(0, int(bootstrap_samples), chunk):
            stop = min(int(bootstrap_samples), start + chunk)
            indices = rng.integers(0, n, size=(stop - start, n))
            boot[start:stop] = delta[indices].mean(axis=1)
        lower, upper = _quantile_interval(boot, confidence_level)
        results.append({
            "comparison_type": "paired_current_encounter_f1",
            "reference_model": reference_model,
            "comparison_model": comparator,
            "matched_exposure": float(matched_exposure),
            "reference_exposure": float(source_by_model[reference_model]["exposure_fraction"]),
            "comparison_exposure": float(source_by_model[comparator]["exposure_fraction"]),
            "cases": n,
            "reference_f1": float(np.mean(ref_values)),
            "comparison_f1": float(np.mean(cmp_values)),
            "f1_delta": float(np.mean(delta)),
            "ci_lower": lower,
            "ci_upper": upper,
            "bootstrap_samples": int(bootstrap_samples),
            "reference_source": str(source_by_model[reference_model]["case_metrics_path"]),
            "comparison_source": str(source_by_model[comparator]["case_metrics_path"]),
        })

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    _write_rows(results, root / "paired_current_f1_differences", metadata={
        "format_version": "seek-paired-current-f1-differences-v1",
        "reference_model": reference_model,
        "matched_exposure": float(matched_exposure),
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "gaps": gaps,
    })
    return results, gaps


def paired_current_f1_figure(rows: Sequence[Mapping[str, Any]], root: Path) -> dict[str, str] | None:
    import matplotlib.pyplot as plt

    rows = [dict(row) for row in rows]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for index, row in enumerate(rows):
        model = str(row["comparison_model"])
        estimate = float(row["f1_delta"])
        lower = _finite(row.get("ci_lower")); upper = _finite(row.get("ci_upper"))
        xerr = None if lower is None or upper is None else [[estimate - lower], [upper - estimate]]
        ax.errorbar([estimate], [index], xerr=xerr, fmt=MODEL_MARKERS[model], color=MODEL_COLORS[model], markersize=7, capsize=0, linewidth=1.6)
    ax.axvline(0, color="0.35", linewidth=1.0)
    ax.set_yticks(np.arange(len(rows), dtype=float), [f"{row['comparison_model']} − {row['reference_model']}" for row in rows])
    ax.set_xlabel("Paired Δ end-to-end macro case F1")
    ax.set_title("Current-encounter scaling at matched exposure")
    style_axes(ax)
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "paired/22_current_f1")
    return {"key": "paired/22_current_f1", "title": "Paired current-encounter model differences", "png": png, "pdf": pdf, "ci_note": "Points are paired mean case-level F1 differences at matched training exposure; 95% CIs use a case-clustered paired bootstrap. Positive values favor the larger comparison model."}


def _endpoint_label(panel: str, outcome: str, horizon_days: int) -> str:
    labels = {
        "ckd_stage3_plus": "CKD stage 3+", "heart_failure": "Heart failure",
        "major_ascvd_event": "Major ASCVD", "type_2_diabetes": "Type 2 diabetes",
        "acute_care_utilization": "Ambulatory → acute care", "ed_revisit": "ED → ED revisit",
        "post_ed_hospitalization": "ED → hospitalization", "inpatient_readmission": "Inpatient → readmission",
        "post_inpatient_acute_care_reutilization": "Inpatient → acute care",
    }
    horizon = f"{int(round(horizon_days / 365))}y" if int(horizon_days) >= 365 else f"{int(horizon_days)}d"
    return f"{labels.get(str(outcome), str(outcome).replace('_', ' '))} · {horizon}"


def paired_future_forest_figure(rows: Sequence[Mapping[str, Any]], root: Path) -> dict[str, str] | None:
    import matplotlib.pyplot as plt

    rows = [dict(row) for row in rows]
    if not rows:
        return None
    endpoint_order: list[tuple[str, str, int]] = []
    for row in rows:
        key = (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"]))
        if key not in endpoint_order:
            endpoint_order.append(key)
    endpoint_order.sort(key=lambda key: (0 if key[0] != "long_term_shared" else 1, key[1], key[2]))
    ybase = {key: index for index, key in enumerate(endpoint_order)}
    offsets = {"SEEK-S": -0.22, "SEEK-M": 0.0, "SEEK-L": 0.22}
    fig, axes = plt.subplots(1, 2, figsize=(13.8, max(8.5, 0.34 * len(endpoint_order) + 2.2)), sharey=True)
    specs = (
        ("auroc_delta", "auroc_ci_lower", "auroc_ci_upper", "Paired Δ AUROC"),
        ("brier_favorable_delta", "brier_favorable_ci_lower", "brier_favorable_ci_upper", "Paired Brier improvement"),
    )
    for ax, (metric, lower_key, upper_key, title) in zip(axes, specs, strict=True):
        for row in rows:
            model = str(row["comparison_model"])
            estimate = _finite(row.get(metric)); lower = _finite(row.get(lower_key)); upper = _finite(row.get(upper_key))
            if estimate is None:
                continue
            key = (str(row["panel"]), str(row["outcome_name"]), int(row["horizon_days"]))
            ypos = ybase[key] + offsets.get(model, 0.0)
            xerr = None if lower is None or upper is None else [[estimate - lower], [upper - estimate]]
            ax.errorbar([estimate], [ypos], xerr=xerr, fmt=MODEL_MARKERS[model], color=MODEL_COLORS[model], markersize=5.5, capsize=0, linewidth=1.2, alpha=.88)
        ax.axvline(0, color="0.35", linewidth=1.0)
        ax.set_xlabel(title)
        style_axes(ax)
    axes[0].set_yticks(np.arange(len(endpoint_order), dtype=float), [_endpoint_label(*key) for key in endpoint_order], fontsize=7.5)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([0], [0], marker=MODEL_MARKERS[m], color=MODEL_COLORS[m], linestyle="None") for m in COMPARATORS]
    fig.legend(handles, [f"{m} − {REFERENCE_MODEL}" for m in COMPARATORS], loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Paired future-forecast model differences at matched exposure", y=.995, fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, .045, 1, .975])
    png, pdf = save_figure(fig, root, "paired/23_future_forest")
    return {"key": "paired/23_future_forest", "title": "Paired future-forecast model differences", "png": png, "pdf": pdf, "ci_note": "The same frozen cases are resampled jointly in each model pair. Positive values favor the larger comparison model: AUROC is comparison-reference; Brier improvement is reference-minus-comparison. Error bars are paired 95% case-bootstrap CIs."}
