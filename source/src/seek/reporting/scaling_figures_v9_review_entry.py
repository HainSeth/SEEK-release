"""Final reviewed v9 reporting entrypoint.

Keeps the v9 scientific/reporting integration intact while applying the final
Figure 1 presentation and selecting each SEEK model's terminal evaluated
checkpoint for Curiosity-style supervised comparisons.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v9_entry as _v9
import seek.reporting.scaling_supervised_baselines as _supervised
from seek.reporting.scaling_overview_v9_review import overview_figure


def _maximum_evaluated_source(
    frame: Any,
    *,
    evaluation_type: str,
    model: str,
    matched_exposure: float,
) -> dict[str, Any] | None:
    """Select the highest-exposure retained evaluation source for one model.

    ``matched_exposure`` is accepted for compatibility with the common source
    selector but intentionally ignored here: the Curiosity-style supervised
    comparison asks how each final trained/evaluated model compares with bespoke
    task models, not how models compare at one common token exposure.
    """
    import polars as pl

    q = frame.filter(
        (pl.col("evaluation_type") == str(evaluation_type))
        & (pl.col("model_label") == str(model))
        & pl.col("source_path").is_not_null()
        & pl.col("exposure_fraction").is_not_null()
    )
    if q.height == 0:
        return None
    columns = [
        name
        for name in (
            "model_label", "run_name", "artifact_step", "exposure_fraction", "source_path"
        )
        if name in q.columns
    ]
    rows = (
        q.select(columns)
        .drop_nulls(["source_path", "exposure_fraction"])
        .unique()
        .sort(["exposure_fraction", "artifact_step"], descending=[True, True])
        .to_dicts()
    )
    for row in rows:
        if _supervised._find_table(str(row["source_path"]), "case_probabilities.parquet") is not None:
            return row
    return None


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 0.25,
    build_review_packet: bool = True,
) -> dict[str, Any]:
    _v9.overview_figure = overview_figure
    _supervised._nearest_source = _maximum_evaluated_source

    # Keep every visible caption field aligned with the terminal-checkpoint policy.
    replacements = {
        "full-exposure SEEK-L": "terminal evaluated SEEK-L",
        "full-exposure SEEK": "terminal evaluated SEEK",
        "each full-exposure SEEK model": "each SEEK model's terminal evaluated checkpoint",
        "full-exposure": "terminal evaluated",
    }
    for key in (
        "supervised/33_task_specific_baseline_summary",
        "supervised/34_seek_l_endpoint_forest",
        "supervised/35_readmission_roc",
    ):
        metadata = _v9._V9_CAPTION_OVERRIDES.get(key)
        if metadata is None:
            continue
        for field in ("subfigures", "shows", "generation"):
            value = str(metadata.get(field) or "")
            for old, new in replacements.items():
                value = value.replace(old, new)
            metadata[field] = value

    return _v9.build_scaling_figure_battery(
        results_path=results_path,
        output_root=output_root,
        version=version,
        matched_exposure=matched_exposure,
        build_review_packet=build_review_packet,
    )
