"""Clinical predictive performance as a function of retained rollout count.

This module performs no model inference. It reconstructs compact case x rollout x
endpoint sufficient statistics from retained shared-future artifacts, samples
nested subsets of the 32 retained trajectories, and computes AUROC/AUPRC/Brier
from discrete score histograms. Intervals across subset replicates quantify Monte
Carlo sampling variability, not population uncertainty.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROLLOUT_COUNTS = (1, 2, 4, 8, 16, 32)


def stable_seed(base_seed: int, *parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int(base_seed) + int.from_bytes(digest[:4], "little") % 1_000_000_000


def _metric_row(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | None]:
    """Compatibility scorer used by the small reference implementation/tests."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or y.size != p.size:
        raise ValueError("labels/probabilities must be aligned one-dimensional arrays")
    if y.size == 0:
        raise ValueError("cannot score an empty endpoint")
    brier = float(np.mean((p - y) ** 2))
    prevalence = float(np.mean(y))
    baseline = float(np.mean((prevalence - y) ** 2))
    both = np.unique(y).size == 2
    return {
        "auroc": float(roc_auc_score(y, p)) if both else None,
        "auprc": float(average_precision_score(y, p)) if both else None,
        "brier_score": brier,
        "brier_skill_score": None if baseline <= 0 else float(1.0 - brier / baseline),
    }


def sampled_probabilities(
    event_matrix: np.ndarray,
    *,
    rollout_count: int,
    seed: int,
) -> np.ndarray:
    """Sample one uniform without-replacement rollout subset independently/case.

    This function is retained as a compact reference implementation. The
    manuscript-scale analysis uses :func:`panel_replicates`, which amortizes one
    nested permutation across all rollout counts and endpoints in a panel.
    """
    events = np.asarray(event_matrix, dtype=np.float64)
    if events.ndim != 2:
        raise ValueError("event_matrix must be cases x retained_rollouts")
    cases, available = events.shape
    count = int(rollout_count)
    if count < 1 or count > available:
        raise ValueError("rollout_count must be within retained rollout support")
    if count == available:
        return np.mean(events, axis=1)
    rng = np.random.default_rng(int(seed))
    ranks = rng.random((cases, available))
    selected = np.argpartition(ranks, count - 1, axis=1)[:, :count]
    return np.take_along_axis(events, selected, axis=1).mean(axis=1)


def endpoint_replicates(
    *,
    labels: np.ndarray,
    event_matrix: np.ndarray,
    rollout_counts: Iterable[int] = ROLLOUT_COUNTS,
    subset_replicates: int = 100,
    base_seed: int = 1729,
    identity: tuple[object, ...] = (),
) -> list[dict[str, Any]]:
    """Small reference implementation retained for backwards compatibility."""
    labels = np.asarray(labels, dtype=np.int8)
    events = np.asarray(event_matrix, dtype=np.float64)
    if events.shape[0] != labels.size:
        raise ValueError("event_matrix rows must align with labels")
    if int(subset_replicates) < 1:
        raise ValueError("subset_replicates must be positive")
    rows: list[dict[str, Any]] = []
    available = int(events.shape[1])
    for raw_count in rollout_counts:
        count = int(raw_count)
        reps = 1 if count == available else int(subset_replicates)
        for replicate in range(reps):
            seed = stable_seed(base_seed, *identity, count, replicate)
            probabilities = sampled_probabilities(events, rollout_count=count, seed=seed)
            rows.append(
                {
                    "rollout_count": count,
                    "subset_replicate": int(replicate),
                    "subset_seed": int(seed),
                    **_metric_row(labels, probabilities),
                }
            )
    return rows


def summarize_replicates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    metrics = ("auroc", "auprc", "brier_score", "brier_skill_score")
    output: list[dict[str, Any]] = []
    counts = sorted({int(row["rollout_count"]) for row in rows})
    for count in counts:
        current = [row for row in rows if int(row["rollout_count"]) == count]
        record: dict[str, Any] = {
            "rollout_count": count,
            "subset_replicates": len(current),
        }
        for metric in metrics:
            values = np.asarray(
                [float(row[metric]) for row in current if row.get(metric) is not None],
                dtype=np.float64,
            )
            record[f"{metric}_mean"] = None if not values.size else float(np.mean(values))
            record[f"{metric}_sd"] = None if not values.size else float(np.std(values, ddof=0))
            record[f"{metric}_mc_lower"] = None if not values.size else float(np.quantile(values, .025))
            record[f"{metric}_mc_upper"] = None if not values.size else float(np.quantile(values, .975))
        output.append(record)
    return output


def _score_histogram_metrics(
    *,
    labels: np.ndarray,
    success_counts: np.ndarray,
    rollout_count: int,
) -> dict[str, np.ndarray]:
    """Score discrete rollout probabilities exactly without per-replicate sorting.

    ``labels`` is cases x endpoints with -1 for ineligible/missing cases and 0/1
    otherwise. ``success_counts`` is replicates x cases x endpoints with integer
    event counts in [0, rollout_count]. AUROC is computed from positive/negative
    score-bin pair counts (half credit for ties). Average precision is computed
    from the exact descending score-bin precision-recall staircase, matching
    sklearn's non-interpolated ``average_precision_score`` definition.
    """
    y = np.asarray(labels, dtype=np.int8)
    counts = np.asarray(success_counts)
    n = int(rollout_count)
    if y.ndim != 2 or counts.ndim != 3:
        raise ValueError("labels must be cases x endpoints and counts replicates x cases x endpoints")
    if counts.shape[1:] != y.shape:
        raise ValueError("success_counts case/endpoint axes must align with labels")
    if n < 1 or np.any(counts < 0) or np.any(counts > n):
        raise ValueError("success_counts must lie within [0, rollout_count]")

    eligible = y >= 0
    positive = y == 1
    negative = y == 0
    endpoint_cases = eligible.sum(axis=0).astype(np.int64)
    endpoint_pos = positive.sum(axis=0).astype(np.int64)
    endpoint_neg = negative.sum(axis=0).astype(np.int64)
    reps, _cases, endpoints = counts.shape

    pos_hist = np.zeros((reps, endpoints, n + 1), dtype=np.int32)
    neg_hist = np.zeros_like(pos_hist)
    pos_mask = positive[None, :, :]
    neg_mask = negative[None, :, :]
    for score in range(n + 1):
        at_score = counts == score
        pos_hist[:, :, score] = np.sum(at_score & pos_mask, axis=1, dtype=np.int32)
        neg_hist[:, :, score] = np.sum(at_score & neg_mask, axis=1, dtype=np.int32)

    # Exact AUROC from discrete score bins.
    neg_below = np.cumsum(neg_hist, axis=2, dtype=np.int64) - neg_hist
    auc_num = np.sum(
        pos_hist * (neg_below + 0.5 * neg_hist),
        axis=2,
        dtype=np.float64,
    )
    auc_den = endpoint_pos.astype(np.float64) * endpoint_neg.astype(np.float64)
    auroc = np.divide(
        auc_num,
        auc_den[None, :],
        out=np.full((reps, endpoints), np.nan, dtype=np.float64),
        where=auc_den[None, :] > 0,
    )

    # Exact non-interpolated average precision from descending score thresholds.
    pos_desc = pos_hist[:, :, ::-1].astype(np.int64, copy=False)
    neg_desc = neg_hist[:, :, ::-1].astype(np.int64, copy=False)
    tp = np.cumsum(pos_desc, axis=2, dtype=np.int64)
    fp = np.cumsum(neg_desc, axis=2, dtype=np.int64)
    precision = np.divide(
        tp,
        tp + fp,
        out=np.ones_like(tp, dtype=np.float64),
        where=(tp + fp) > 0,
    )
    ap_num = np.sum(precision * pos_desc, axis=2, dtype=np.float64)
    auprc = np.divide(
        ap_num,
        endpoint_pos.astype(np.float64)[None, :],
        out=np.full((reps, endpoints), np.nan, dtype=np.float64),
        where=endpoint_pos[None, :] > 0,
    )

    # Probability error can be computed directly without constructing one sklearn
    # object per endpoint/replicate.
    probabilities = counts.astype(np.float32) / float(n)
    truth = positive.astype(np.float32)[None, :, :]
    squared = (probabilities - truth) ** 2
    squared *= eligible.astype(np.float32)[None, :, :]
    brier = np.divide(
        squared.sum(axis=1, dtype=np.float64),
        endpoint_cases.astype(np.float64)[None, :],
        out=np.full((reps, endpoints), np.nan, dtype=np.float64),
        where=endpoint_cases[None, :] > 0,
    )
    prevalence = np.divide(
        endpoint_pos.astype(np.float64),
        endpoint_cases.astype(np.float64),
        out=np.full(endpoints, np.nan, dtype=np.float64),
        where=endpoint_cases > 0,
    )
    baseline = prevalence * (1.0 - prevalence)
    skill = np.divide(
        brier,
        baseline[None, :],
        out=np.full_like(brier, np.nan),
        where=baseline[None, :] > 0,
    )
    skill = 1.0 - skill
    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": brier,
        "brier_skill_score": skill,
    }


def _endpoint_records(probabilities: Any) -> list[dict[str, Any]]:
    import polars as pl

    return (
        probabilities.filter(pl.col("probability_mode") == "end_to_end")
        .select("panel", "outcome_name", "horizon_days")
        .unique()
        .sort(["panel", "outcome_name", "horizon_days"])
        .to_dicts()
    )


def build_panel_cube_from_paths(
    *,
    compact_path: Path,
    probability_path: Path,
    panel: str,
    retained_rollouts: int = 32,
) -> dict[str, Any]:
    """Load one panel once and construct vectorized rollout sufficient statistics."""
    import polars as pl

    compact_path = Path(compact_path).resolve()
    probability_path = Path(probability_path).resolve()
    compact_scan = pl.scan_parquet(compact_path).filter(pl.col("panel") == str(panel))
    compact_columns = compact_scan.collect_schema().names()
    day_columns = sorted(
        column
        for column in compact_columns
        if column.startswith("first_") and column.endswith("_days")
    )
    if not day_columns:
        raise ValueError(f"{panel}: compact rollout artifact has no first_*_days columns")
    compact = (
        compact_scan.select(["evaluation_case_id", "rollout_id", *day_columns])
        .sort(["evaluation_case_id", "rollout_id"])
        .collect()
    )
    if compact.height == 0:
        raise ValueError(f"{panel}: no compact rollout rows")

    raw_case_ids = np.asarray(compact.get_column("evaluation_case_id").to_list(), dtype=str)
    case_ids, starts, counts = np.unique(raw_case_ids, return_index=True, return_counts=True)
    retained = int(retained_rollouts)
    if retained < 1 or np.any(counts < retained):
        minimum = int(np.min(counts)) if counts.size else 0
        raise ValueError(
            f"{panel}: expected at least {retained} retained rollouts/case; minimum={minimum}"
        )
    if np.all(counts == retained):
        selected_index = np.arange(compact.height, dtype=np.int64)
    else:
        selected_index = np.concatenate(
            [np.arange(int(start), int(start) + retained, dtype=np.int64) for start in starts]
        )
    if selected_index.size != case_ids.size * retained:
        raise RuntimeError(f"{panel}: retained rollout indexing failed")

    outcome_days: dict[str, np.ndarray] = {}
    for column in day_columns:
        outcome = column[len("first_") : -len("_days")]
        values = (
            compact.get_column(column)
            .cast(pl.Float64)
            .fill_null(float("inf"))
            .to_numpy()
        )
        outcome_days[outcome] = values[selected_index].reshape(case_ids.size, retained)

    probabilities = (
        pl.scan_parquet(probability_path)
        .filter(
            (pl.col("panel") == str(panel))
            & (pl.col("probability_mode") == "end_to_end")
        )
        .select("evaluation_case_id", "panel", "outcome_name", "horizon_days", "label", "probability_mode")
        .collect()
    )
    endpoints = _endpoint_records(probabilities)
    if not endpoints:
        raise ValueError(f"{panel}: no frozen end-to-end endpoint labels")

    labels = np.full((case_ids.size, len(endpoints)), -1, dtype=np.int8)
    events = np.zeros((case_ids.size, retained, len(endpoints)), dtype=np.bool_)
    for endpoint_index, endpoint in enumerate(endpoints):
        outcome = str(endpoint["outcome_name"])
        horizon = int(endpoint["horizon_days"])
        if outcome not in outcome_days:
            raise ValueError(f"{panel}: compact artifact is missing first_{outcome}_days")
        events[:, :, endpoint_index] = outcome_days[outcome] <= float(horizon)
        truth = (
            probabilities.filter(
                (pl.col("outcome_name") == outcome)
                & (pl.col("horizon_days") == horizon)
            )
            .select("evaluation_case_id", "label")
            .unique()
            .sort("evaluation_case_id")
        )
        ids = np.asarray(truth.get_column("evaluation_case_id").to_list(), dtype=str)
        positions = np.searchsorted(case_ids, ids)
        if np.any(positions >= case_ids.size) or np.any(case_ids[positions] != ids):
            raise ValueError(f"{panel}/{outcome}@{horizon}d: frozen labels include unknown cases")
        labels[positions, endpoint_index] = truth.get_column("label").cast(pl.Int8).to_numpy()

    return {
        "panel": str(panel),
        "case_ids": case_ids,
        "endpoints": endpoints,
        "labels": labels,
        "events": events,
        "retained_rollouts": retained,
    }


def panel_replicates(
    *,
    model_label: str,
    panel: str,
    labels: np.ndarray,
    events: np.ndarray,
    endpoints: Sequence[Mapping[str, Any]],
    rollout_counts: Sequence[int] = ROLLOUT_COUNTS,
    subset_replicates: int = 100,
    base_seed: int = 1729,
    replicate_batch_size: int = 10,
) -> list[dict[str, Any]]:
    """Vectorized nested Monte Carlo subsets for every endpoint in one panel.

    One independently randomized 32-rollout permutation is generated per case and
    subset replicate. Its first N entries define the N=1/2/4/8/16 subsets, so each
    N is marginally a uniform without-replacement subset and the sequence is nested.
    The same case-level subset is shared across endpoints within a panel, enabling
    paired Monte Carlo comparisons while avoiding redundant randomization work.
    """
    y = np.asarray(labels, dtype=np.int8)
    cube = np.asarray(events, dtype=np.bool_)
    if y.ndim != 2 or cube.ndim != 3:
        raise ValueError("labels/events must be cases x endpoints and cases x rollouts x endpoints")
    if cube.shape[0] != y.shape[0] or cube.shape[2] != y.shape[1]:
        raise ValueError("events must align with labels on case and endpoint axes")
    if len(endpoints) != y.shape[1]:
        raise ValueError("endpoint metadata must align with endpoint axis")
    available = int(cube.shape[1])
    counts = tuple(int(value) for value in rollout_counts)
    if not counts or min(counts) < 1 or max(counts) > available:
        raise ValueError("rollout counts must lie within retained rollout support")
    if int(subset_replicates) < 1 or int(replicate_batch_size) < 1:
        raise ValueError("subset_replicates and replicate_batch_size must be positive")

    rows: list[dict[str, Any]] = []
    endpoint_cases = (y >= 0).sum(axis=0)
    endpoint_pos = (y == 1).sum(axis=0)

    def append_metrics(
        metric_arrays: Mapping[str, np.ndarray],
        *,
        rollout_count: int,
        replicate_indices: Sequence[int],
        seeds: Sequence[int],
    ) -> None:
        for local_rep, replicate in enumerate(replicate_indices):
            for endpoint_index, endpoint in enumerate(endpoints):
                record: dict[str, Any] = {
                    "model_label": str(model_label),
                    "panel": str(panel),
                    "outcome_name": str(endpoint["outcome_name"]),
                    "horizon_days": int(endpoint["horizon_days"]),
                    "cases": int(endpoint_cases[endpoint_index]),
                    "positives": int(endpoint_pos[endpoint_index]),
                    "rollout_count": int(rollout_count),
                    "subset_replicate": int(replicate),
                    "subset_seed": int(seeds[local_rep]),
                }
                for metric, values in metric_arrays.items():
                    value = float(values[local_rep, endpoint_index])
                    record[metric] = None if not np.isfinite(value) else value
                rows.append(record)

    # N=all is deterministic and does not need 100 duplicate rows.
    if available in counts:
        full_success = cube.sum(axis=1, dtype=np.uint8)[None, :, :]
        full_metrics = _score_histogram_metrics(
            labels=y,
            success_counts=full_success,
            rollout_count=available,
        )
        full_seed = stable_seed(base_seed, model_label, panel, "full")
        append_metrics(
            full_metrics,
            rollout_count=available,
            replicate_indices=(0,),
            seeds=(full_seed,),
        )

    sampled_counts = tuple(value for value in counts if value < available)
    if not sampled_counts:
        return rows
    case_axis = np.arange(cube.shape[0], dtype=np.int64)[None, :, None]
    batch_size = int(replicate_batch_size)
    for start in range(0, int(subset_replicates), batch_size):
        stop = min(int(subset_replicates), start + batch_size)
        replicate_indices = list(range(start, stop))
        seeds = [stable_seed(base_seed, model_label, panel, replicate) for replicate in replicate_indices]
        permutations = np.empty((len(replicate_indices), cube.shape[0], available), dtype=np.int16)
        for local_rep, seed in enumerate(seeds):
            rng = np.random.default_rng(int(seed))
            random_keys = rng.random((cube.shape[0], available), dtype=np.float32)
            permutations[local_rep] = np.argsort(random_keys, axis=1).astype(np.int16, copy=False)

        selected = cube[case_axis, permutations.astype(np.int64, copy=False), :]
        for rollout_count in sampled_counts:
            success = selected[:, :, : int(rollout_count), :].sum(axis=2, dtype=np.uint8)
            metric_arrays = _score_histogram_metrics(
                labels=y,
                success_counts=success,
                rollout_count=int(rollout_count),
            )
            append_metrics(
                metric_arrays,
                rollout_count=int(rollout_count),
                replicate_indices=replicate_indices,
                seeds=seeds,
            )
    return rows


def build_endpoint_matrix(
    *,
    compact: Any,
    probabilities: Any,
    panel: str,
    outcome_name: str,
    horizon_days: int,
    retained_rollouts: int = 32,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Legacy endpoint-at-a-time builder retained for tests/compatibility."""
    import polars as pl

    truth = (
        probabilities.filter(
            (pl.col("panel") == str(panel))
            & (pl.col("outcome_name") == str(outcome_name))
            & (pl.col("horizon_days") == int(horizon_days))
            & (pl.col("probability_mode") == "end_to_end")
        )
        .select("evaluation_case_id", "label")
        .unique()
        .sort("evaluation_case_id")
    )
    if truth.height == 0:
        raise ValueError(f"No frozen labels for {panel}/{outcome_name}@{horizon_days}d")
    case_ids = [str(v) for v in truth.get_column("evaluation_case_id").to_list()]
    labels = truth.get_column("label").cast(pl.Int8).to_numpy()
    column = f"first_{outcome_name}_days"
    if column not in compact.columns:
        raise ValueError(f"Compact rollout artifact is missing {column}")
    panel_compact = compact.filter(pl.col("panel") == str(panel))
    by_case = {
        str(key[0] if isinstance(key, tuple) else key): value.sort("rollout_id")
        for key, value in panel_compact.partition_by("evaluation_case_id", as_dict=True).items()
    }
    matrix = np.empty((len(case_ids), int(retained_rollouts)), dtype=np.float64)
    for index, case_id in enumerate(case_ids):
        case = by_case.get(case_id)
        if case is None or case.height < int(retained_rollouts):
            raise ValueError(
                f"{panel}/{case_id}: expected at least {retained_rollouts} retained rollouts"
            )
        values = case.head(int(retained_rollouts)).get_column(column).to_list()
        matrix[index, :] = [
            1.0 if value is not None and float(value) <= float(horizon_days) else 0.0
            for value in values
        ]
    return labels, matrix, case_ids


def locate_matched_sources(frame: Any, matched_exposure: float) -> list[dict[str, str]]:
    """Locate one retained v1.1 scoring directory per SEEK model."""
    import polars as pl
    import seek.reporting.scaling_plots_future as future

    matched = future._matched(
        frame.filter(
            (pl.col("evaluation_type") == "shared_future_forecast")
            & (pl.col("probability_mode") == "end_to_end")
        ),
        float(matched_exposure),
    )
    rows = (
        matched.select("model_label", "source_path")
        .drop_nulls()
        .unique()
        .sort("model_label")
        .to_dicts()
    )
    return [
        {"model_label": str(row["model_label"]), "source_path": str(Path(row["source_path"]).resolve())}
        for row in rows
    ]
