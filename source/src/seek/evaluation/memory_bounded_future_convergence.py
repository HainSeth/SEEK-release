"""Memory-bounded nested-prefix convergence for persisted future rollouts.

The canonical future evaluator materializes persisted rollout/event Parquet files
as Python objects. That is acceptable for one full evaluation, but the original
convergence wrapper retained one full event table and then reloaded it for every
nested rollout prefix. Long-horizon disease runs can therefore exceed host RAM.

This module preserves the Evaluation v1.0.1 scientific calculations while
changing only how prefix inputs are materialized:

* inspect rollout keys without loading the event table;
* load only the selected prefix rows from Parquet;
* project away event columns unused by the evaluator;
* release each prefix before loading the next;
* reuse the immediately preceding full evaluation as the maximum-n reference.

The last point means a 1/2/4/8/16/32 convergence run never rematerializes the
32-rollout event table: stage N-1 already computed and persisted that result.
"""

from __future__ import annotations

import gc
import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.future_cohort import load_future_forecast_cohort
from seek.evaluation.future_evaluation import (
    _bootstrap_mean,
    _evaluate_disease_risk,
    _evaluate_next_encounter,
    _evaluate_short_horizon,
    _future_case_brier_rows,
    write_future_rollout_convergence,
)


_KEY_COLUMNS = ("evaluation_case_id", "rollout_id")
_COMMON_EVENT_COLUMNS = (
    "evaluation_case_id",
    "rollout_id",
    "event_type",
    "code",
    "value",
    "relative_elapsed_seconds",
    "is_valid",
)
_DISEASE_EVENT_COLUMNS = (
    "evaluation_case_id",
    "rollout_id",
    "code",
    "relative_elapsed_seconds",
    "is_valid",
)


@contextmanager
def _heartbeat(label: str, *, every_seconds: float = 30.0):
    """Print a periodic heartbeat around a CPU-only prefix evaluation."""

    started = time.perf_counter()
    stop = threading.Event()

    def worker() -> None:
        while not stop.wait(max(1.0, float(every_seconds))):
            elapsed = time.perf_counter() - started
            print(
                f"future-rollout-convergence: {label}; elapsed={elapsed / 60.0:.1f}m",
                flush=True,
            )

    print(f"future-rollout-convergence: {label}; started", flush=True)
    thread = threading.Thread(target=worker, name="seek-convergence-heartbeat", daemon=True)
    thread.start()
    ok = False
    try:
        yield
        ok = True
    finally:
        stop.set()
        thread.join(timeout=2.0)
        elapsed = time.perf_counter() - started
        status = "completed" if ok else "interrupted"
        print(
            f"future-rollout-convergence: {label}; {status}; elapsed={elapsed / 60.0:.1f}m",
            flush=True,
        )


def _rollout_files(rollout_root: Path) -> tuple[dict[str, Any], Path, Path]:
    root = Path(rollout_root).resolve()
    if root.is_file():
        root = root.parent
    manifest_path = root / "future_rollout_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    return manifest, root / str(files["rollouts"]), root / str(files["events"])


def _rollout_key_frame(rollout_path: Path):
    import polars as pl

    frame = pl.read_parquet(rollout_path, columns=list(_KEY_COLUMNS))
    duplicate_count = frame.height - frame.unique(list(_KEY_COLUMNS)).height
    if duplicate_count:
        raise ValueError(f"Persisted future rollouts contain {duplicate_count} duplicate case/rollout keys")
    return frame.sort(list(_KEY_COLUMNS))


def _available_rollouts_per_case(key_frame: Any) -> int:
    import polars as pl

    counts = key_frame.group_by("evaluation_case_id").agg(
        pl.col("rollout_id").n_unique().alias("n")
    )
    if counts.is_empty():
        raise ValueError("No persisted future rollouts available for convergence")
    return int(counts.get_column("n").min())


def _selected_prefix_keys(key_frame: Any, n: int):
    """Return the same sorted first-n rollout IDs used by the reference evaluator."""

    if int(n) < 1:
        raise ValueError("rollout prefix must be positive")
    return (
        key_frame.sort(list(_KEY_COLUMNS))
        .group_by("evaluation_case_id", maintain_order=True)
        .head(int(n))
        .select(list(_KEY_COLUMNS))
    )


def _group_rollouts(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["evaluation_case_id"])].append(row)
    return dict(grouped)


def _group_events(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int], list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["evaluation_case_id"]), int(row["rollout_id"]))].append(row)
    return dict(grouped)


def _load_prefix_inputs(
    *,
    rollout_path: Path,
    event_path: Path,
    key_frame: Any,
    n: int,
    task: str,
) -> tuple[dict[str, list[Mapping[str, Any]]], dict[tuple[str, int], list[Mapping[str, Any]]]]:
    """Materialize only one nested prefix, with no duplicate dict copy during grouping."""

    import polars as pl
    import pyarrow.parquet as pq

    selected = _selected_prefix_keys(key_frame, int(n))
    selected_lazy = selected.lazy()

    rollout_frame = (
        pl.scan_parquet(rollout_path)
        .join(selected_lazy, on=list(_KEY_COLUMNS), how="semi")
        .collect()
    )
    rollout_rows = rollout_frame.to_dicts()
    del rollout_frame
    rollouts_by_case = _group_rollouts(rollout_rows)
    del rollout_rows

    # Read only Parquet metadata here. ``polars.read_schema`` is unavailable in
    # some supported Polars releases used by the canonical EFabric environment.
    schema_names = set(pq.ParquetFile(event_path).schema_arrow.names)
    requested_columns = _DISEASE_EVENT_COLUMNS if task == "disease_risk" else _COMMON_EVENT_COLUMNS
    event_columns = [column for column in requested_columns if column in schema_names]
    missing = [column for column in ("evaluation_case_id", "rollout_id", "code") if column not in event_columns]
    if missing:
        raise ValueError(f"Future event parquet is missing required columns: {missing}")

    event_frame = (
        pl.scan_parquet(event_path)
        .select(event_columns)
        .join(selected_lazy, on=list(_KEY_COLUMNS), how="semi")
        .collect()
    )
    event_rows = event_frame.to_dicts()
    del event_frame
    events_by_rollout = _group_events(event_rows)
    del event_rows
    gc.collect()
    return rollouts_by_case, events_by_rollout


def _evaluate_prefix(
    *,
    task: str,
    cases: Sequence[Mapping[str, Any]],
    outcomes: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any],
    rollouts_by_case: Mapping[str, Sequence[Mapping[str, Any]]],
    events_by_rollout: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]],
    minimum_event_cases: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
    reliability_bins: int,
) -> dict[str, Any]:
    case_ids = set(rollouts_by_case)
    selected_cases = [row for row in cases if str(row["evaluation_case_id"]) in case_ids]
    selected_outcomes = [row for row in outcomes if str(row["evaluation_case_id"]) in case_ids]
    horizons = [int(value) for value in parameters.get("horizons_days", [])]

    common = {
        "cases": selected_cases,
        "outcomes": selected_outcomes,
        "rollouts_by_case": rollouts_by_case,
        "events_by_rollout": events_by_rollout,
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "reliability_bins": int(reliability_bins),
    }
    if task == "next_encounter":
        return _evaluate_next_encounter(
            **common,
            minimum_event_cases=int(minimum_event_cases),
        )
    if task == "short_horizon":
        return _evaluate_short_horizon(
            **common,
            horizons=horizons,
            minimum_event_cases=int(minimum_event_cases),
        )
    if task == "disease_risk":
        return _evaluate_disease_risk(
            **common,
            horizons=horizons,
            outcome_prefixes=parameters.get("outcome_code_prefixes") or (),
            outcome_exact_codes=parameters.get("outcome_exact_codes") or (),
        )
    raise ValueError(f"Unsupported future task: {task}")


def _case_map(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str, int | None], float]:
    result: dict[tuple[str, str, str, int | None], float] = {}
    for row in rows:
        result[(
            str(row["evaluation_case_id"]),
            str(row.get("probability_mode")),
            str(row.get("group_type")),
            None if row.get("horizon_days") is None else int(row["horizon_days"]),
        )] = float(row["brier_score"])
    return result


def _load_reference_evaluation(
    *,
    reference_root: Path,
    expected_task: str,
    expected_cohort_identity: str,
    expected_rollouts_per_case: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import polars as pl

    root = Path(reference_root).resolve()
    summary_path = root / "summary.json"
    summary_rows_path = root / "summary_rows.parquet"
    case_scores_path = root / "comparison_case_scores.parquet"
    for path in (summary_path, summary_rows_path, case_scores_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Full future evaluation required for convergence reference is missing: {path}"
            )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if str(summary.get("task")) != str(expected_task):
        raise ValueError(
            f"Reference future evaluation task mismatch: {summary.get('task')!r} != {expected_task!r}"
        )
    observed_identity = str((summary.get("cohort") or {}).get("identity"))
    if observed_identity != str(expected_cohort_identity):
        raise ValueError(
            "Reference future evaluation cohort identity mismatch: "
            f"{observed_identity!r} != {expected_cohort_identity!r}"
        )
    sampling_n = int((summary.get("sampling") or {}).get("num_rollouts", 0))
    if sampling_n != int(expected_rollouts_per_case):
        raise ValueError(
            "Reference future evaluation does not represent the requested maximum rollout count: "
            f"sampling.num_rollouts={sampling_n}, expected={expected_rollouts_per_case}"
        )
    if summary.get("max_rollouts_per_case") is not None:
        raise ValueError("Reference future evaluation must be the full, untruncated evaluation")

    summary_rows = pl.read_parquet(summary_rows_path).to_dicts()
    case_scores = pl.read_parquet(case_scores_path).to_dicts()
    return summary, summary_rows, case_scores


def evaluate_future_rollout_convergence_memory_bounded(
    *,
    cohort_root: Path,
    rollout_root: Path,
    output_root: Path,
    rollout_counts: Sequence[int] = (1, 2, 4, 8, 16, 32),
    minimum_event_cases: int = 5,
    reliability_bins: int = 10,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 1729,
    confidence_level: float = 0.95,
    reference_evaluation_root: Path | None = None,
    heartbeat_seconds: float = 30.0,
) -> dict[str, Any]:
    """Evaluate convergence while bounding host memory to one non-reference prefix."""

    counts = tuple(sorted({int(value) for value in rollout_counts}))
    if not counts or counts[0] < 1:
        raise ValueError("rollout_counts must contain positive integers")
    reference_n = max(counts)

    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    task = str(cohort_manifest["task"])
    parameters = cohort_manifest.get("parameters") or {}
    rollout_manifest, rollout_path, event_path = _rollout_files(rollout_root)
    if str((rollout_manifest.get("cohort") or {}).get("identity")) != str(cohort_manifest["cohort_identity"]):
        raise ValueError("Future cohort and rollout cohort identities differ")
    if str(rollout_manifest.get("task")) != task:
        raise ValueError("Future cohort and rollout task differ")

    key_frame = _rollout_key_frame(rollout_path)
    maximum_available = _available_rollouts_per_case(key_frame)
    invalid = [value for value in counts if value > maximum_available]
    if invalid:
        raise ValueError(
            f"Requested rollout counts {invalid} exceed minimum persisted count {maximum_available}"
        )

    reference_root = (
        Path(reference_evaluation_root).resolve()
        if reference_evaluation_root is not None
        else Path(output_root).resolve().parent
    )
    reference_summary, reference_summary_rows, reference_case_rows = _load_reference_evaluation(
        reference_root=reference_root,
        expected_task=task,
        expected_cohort_identity=str(cohort_manifest["cohort_identity"]),
        expected_rollouts_per_case=reference_n,
    )

    summary_rows: list[dict[str, Any]] = []
    case_maps: dict[int, dict[tuple[str, str, str, int | None], float]] = {}

    # Ascending order is deliberate. Each prefix is filtered before Python
    # materialization, so reverse order would start with the largest avoidable
    # memory footprint. The maximum-n result is reused from the preceding full
    # evaluation and is never loaded from the event table here.
    for n in counts:
        if n == reference_n:
            summary_rows.extend({"rollouts_per_case": n, **dict(row)} for row in reference_summary_rows)
            case_maps[n] = _case_map(reference_case_rows)
            print(
                f"future-rollout-convergence: n={n} reused preceding full evaluation; "
                f"case_scores={len(reference_case_rows):,}",
                flush=True,
            )
            continue

        with _heartbeat(f"n={n}/{reference_n}", every_seconds=heartbeat_seconds):
            rollouts_by_case, events_by_rollout = _load_prefix_inputs(
                rollout_path=rollout_path,
                event_path=event_path,
                key_frame=key_frame,
                n=n,
                task=task,
            )
            event_count = sum(len(rows) for rows in events_by_rollout.values())
            print(
                f"future-rollout-convergence: n={n}; loaded "
                f"rollouts={sum(len(rows) for rows in rollouts_by_case.values()):,}; "
                f"events={event_count:,}",
                flush=True,
            )
            analysis = _evaluate_prefix(
                task=task,
                cases=cases,
                outcomes=outcomes,
                parameters=parameters,
                rollouts_by_case=rollouts_by_case,
                events_by_rollout=events_by_rollout,
                minimum_event_cases=minimum_event_cases,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
                confidence_level=confidence_level,
                reliability_bins=reliability_bins,
            )
            summary_rows.extend(
                {"rollouts_per_case": n, **dict(row)}
                for row in analysis.get("summary_rows", []) or []
                if row.get("brier_score") is not None
            )
            case_rows = _future_case_brier_rows({"task": task, **analysis})
            case_maps[n] = _case_map(case_rows)

            del case_rows, analysis, events_by_rollout, rollouts_by_case
            gc.collect()

    reference = case_maps[reference_n]
    paired: list[dict[str, Any]] = []
    for n in counts:
        if n == reference_n:
            continue
        common = sorted(set(case_maps[n]) & set(reference))
        grouped: dict[tuple[str, str, int | None], list[float]] = defaultdict(list)
        for key in common:
            _, mode, group_type, horizon = key
            grouped[(mode, group_type, horizon)].append(case_maps[n][key] - reference[key])
        for (mode, group_type, horizon), values in sorted(
            grouped.items(),
            key=lambda item: (item[0][0], item[0][1], -1 if item[0][2] is None else item[0][2]),
        ):
            arr = np.asarray(values, dtype=np.float64)
            lower, upper = _bootstrap_mean(
                arr,
                samples=bootstrap_samples,
                seed=bootstrap_seed + n,
                confidence_level=confidence_level,
            )
            paired.append({
                "rollouts_per_case": n,
                "reference_rollouts_per_case": reference_n,
                "probability_mode": mode,
                "group_type": group_type,
                "horizon_days": horizon,
                "paired_cases": int(arr.size),
                "brier_delta_vs_reference": float(arr.mean()),
                "ci_lower": lower,
                "ci_upper": upper,
            })

    result = {
        "format_version": "seek-future-rollout-convergence-v1",
        "task": task,
        "run_name": reference_summary.get("run_name"),
        "artifact_name": reference_summary.get("artifact_name"),
        "cohort": reference_summary.get("cohort"),
        "rollout_counts": list(counts),
        "reference_rollouts_per_case": reference_n,
        "summary_rows": summary_rows,
        "paired_brier_deltas": paired,
        "bootstrap": {
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "confidence_level": float(confidence_level),
        },
    }
    write_future_rollout_convergence(result, Path(output_root))
    return result
