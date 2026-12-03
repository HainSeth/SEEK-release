"""Controlled downstream summary for SEEK-M repeated training-stream exposure."""
from __future__ import annotations

from typing import Any


def repeated_exposure_clinical_rows(frame: Any, repeated_loss_summary: Any) -> list[dict[str, Any]]:
    """Join exact 1x/2x/4x SEEK-M checkpoints to the standard downstream summaries.

    The repeated-loss summary is the source of truth for exposure -> run/checkpoint
    identity. Downstream definitions are deliberately identical to the existing
    held-out-NLL relationship analysis.
    """
    from seek.reporting.scaling_plots_v8 import _downstream_rows

    expected = {
        int(row["exposure_passes"]): (str(row["run_name"]), int(row["artifact_step"]))
        for row in repeated_loss_summary.select(
            "exposure_passes", "run_name", "artifact_step"
        ).to_dicts()
    }
    if not expected:
        raise ValueError("Repeated-exposure loss summary contains no checkpoints")

    panels = _downstream_rows(frame)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for exposure in sorted(expected):
        run_name, artifact_step = expected[exposure]
        for analysis_name, ylabel, candidates in panels:
            matched = [
                row
                for row in candidates
                if str(row.get("run_name")) == run_name
                and int(row.get("artifact_step") or -1) == artifact_step
            ]
            if len(matched) != 1:
                missing.append(
                    f"{exposure}x {analysis_name}: expected one row for "
                    f"{run_name}/step_{artifact_step:08d}, found {len(matched)}"
                )
                continue
            estimate = matched[0].get("estimate")
            if estimate is None:
                missing.append(f"{exposure}x {analysis_name}: estimate is missing")
                continue
            rows.append(
                {
                    "exposure_passes": int(exposure),
                    "run_name": run_name,
                    "artifact_step": int(artifact_step),
                    "analysis_name": str(analysis_name),
                    "metric_label": str(ylabel),
                    "performance": float(estimate),
                }
            )
    if missing:
        raise ValueError(
            "Repeated-exposure FULL clinical evaluation is incomplete or not yet "
            "present in the collected scaling result cube:\n- " + "\n- ".join(missing)
        )
    return rows
