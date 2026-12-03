"""Active SEEK manuscript reporting with combined repeated-exposure alternates."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v6 as _base
import seek.reporting.scaling_figures_v11_entry as _v11
import seek.reporting.scaling_repeated_exposure_alternates as _legacy_alternates
from seek.reporting.scaling_repeated_exposure_alternates_v12 import (
    attach_integrated_alternates,
    primary_reporting_frame,
)

_CURRENT_JOBS = 1
_INSTALLED = False
_ORIGINAL_REWRITE = _v11._rewrite_readme

_COMBINED_CAPTIONS: dict[str, dict[str, str]] = {
    "core/01_heldout_nll_learning": {
        "subfigures": "Figure 2a is the original one-pass SEEK-T/S/M/L held-out NLL scaling curve. One combined lettered alternate keeps the same architecture hues and extends SEEK-M through 2×/4× and SEEK-L through 2× using dashed fixed-architecture continuations.",
        "shows": "Generic held-out sequence-modeling loss across model scale and one-pass training exposure, plus fixed-architecture training-budget extensions on the same unique corpus.",
        "generation": "Repeated-exposure points are never folded into the numbered one-pass scaling experiment. Architecture is encoded by hue; repeated optimization is encoded by line style. No unique-data scaling claim is made.",
    },
    "core/01b_training_nll_learning": {
        "subfigures": "Figure 3a shows the one-pass T/S/M/L optimization traces. One combined alternate overlays independently planned SEEK-M 2×/4× and SEEK-L 2× runs using architecture hue and budget-specific line style against absolute training-stream exposure.",
        "shows": "Optimization behavior for the original scaling experiment and separately planned fixed-architecture repeated-exposure runs.",
        "generation": "Repeated runs retain their own initialization and learning-rate schedule; they are plotted against absolute stream exposure but are not concatenated into the one-pass optimizer trace.",
    },
    "core/02_current_encounter_learning": {
        "subfigures": "The numbered one-pass figure is accompanied by two combined repeated-exposure alternates: one for rollout usability/task score and one for the two clinical-content F1 estimands. SEEK-M and SEEK-L retain their architecture colors while extending to completed repeated budgets.",
        "shows": "Current-encounter performance across one-pass model scaling and fixed-architecture repeated optimization without compressing heterogeneous estimands into a single macro trajectory.",
        "generation": "Repeated terminal FULL estimates are read from exact frozen run/checkpoint identities. Missing repeated-run uncertainty is left missing rather than fabricated.",
    },
    "token/03_decomposition_by_model": {
        "subfigures": "One combined lettered alternate extends the SEEK-M and SEEK-L panels through their completed repeated-exposure budgets while T/S remain the one-pass reference panels.",
        "shows": "Overall, clinical-content, structural-scaffolding, and encounter-context NLL across model scale and repeated optimization.",
        "generation": "Architecture hue is unchanged. Repeated values are read from frozen token-loss artifacts and only retained/recoverable uncertainty is shown.",
    },
    "token/04_family_nll_by_model": {
        "subfigures": "One combined lettered alternate extends the SEEK-M and SEEK-L clinical token-family trajectories through completed repeated-exposure budgets.",
        "shows": "Diagnosis, medication, procedure, numeric-lab, and quantile token-family loss under one-pass model scaling and fixed-architecture repeated optimization.",
        "generation": "Repeated family point estimates come directly from frozen family_metrics artifacts; no family-level interval is invented when one was not retained.",
    },
    "future/08_long_horizon_metric_matrix": {
        "subfigures": "Figure 12a is the one-pass T/S/M/L endpoint matrix. One combined alternate reports T1×, S1×, M1×/2×/4×, and L1×/2× together at every outcome/horizon/metric cell, with architecture hue and exposure-specific hatch/opacity.",
        "shows": "Endpoint-level long-horizon discrimination, probability error, calibration, and coverage while preserving both model-scale and fixed-architecture training-budget information.",
        "generation": "Exact terminal repeated-exposure identities are used. Repeated runs remain scientifically distinct from the one-pass scaling experiment even though they share the same panel for comparison.",
    },
    "future/09_short_horizon_metric_matrix": {
        "subfigures": "Figure 13a is the one-pass T/S/M/L endpoint matrix. One combined alternate reports T1×, S1×, M1×/2×/4×, and L1×/2× together at every task/horizon/metric cell.",
        "shows": "Endpoint-level short-horizon discrimination, probability error, calibration, and coverage, including repeated-exposure improvements and regressions without macro averaging.",
        "generation": "Architecture hue is fixed across exposure budgets; repeated budgets use hatch/opacity differences. Exact frozen terminal run/checkpoint identities are used.",
    },
    "diagnostic/29_short_roc_curves": {
        "subfigures": "A combined lettered alternate extends the short-horizon ROC matrix to T1×, S1×, M1×/2×/4×, and L1×/2×. Architecture is color; exposure budget is line style.",
        "shows": "How repeated optimization changes endpoint-level ROC geometry rather than only scalar AUROC.",
        "generation": "Curves are reconstructed from retained frozen end-to-end case probabilities; no new inference is performed.",
    },
    "diagnostic/30_long_roc_curves": {
        "subfigures": "A combined lettered alternate extends the long-horizon ROC matrix to T1×, S1×, M1×/2×/4×, and L1×/2× using architecture hue and exposure-specific line style.",
        "shows": "Endpoint-level long-horizon discrimination geometry under repeated optimization.",
        "generation": "Curves are reconstructed from retained frozen end-to-end case probabilities; scalar uncertainty remains in the metric matrices.",
    },
    "diagnostic/31_short_calibration_curves": {
        "subfigures": "A combined lettered alternate extends short-horizon reliability curves to completed M/L repeated-exposure budgets while retaining T/S one-pass references.",
        "shows": "How repeated optimization changes assigned probability calibration at the endpoint level.",
        "generation": "Ten fixed-width bins are reconstructed from retained probabilities. Architecture is color and exposure is line style; no interval is assigned to individual bins.",
    },
    "diagnostic/32_long_calibration_curves": {
        "subfigures": "A combined lettered alternate extends long-horizon reliability curves to completed M/L repeated-exposure budgets while retaining T/S one-pass references.",
        "shows": "How repeated optimization changes long-horizon probability calibration at the endpoint level.",
        "generation": "Ten fixed-width bins are reconstructed from retained probabilities; no new model generation is performed.",
    },
    "supervised/33_task_specific_baseline_summary": {
        "subfigures": "Figure 34a summarizes one-pass T/S/M/L endpoint-level differences versus prespecified XGBoost. One combined alternate adds M2×/4× and L2× as properly labeled model/exposure series while retaining every frozen endpoint as an individual point.",
        "shows": "How the task-specific XGBoost gap changes with both model architecture and additional fixed-architecture optimization.",
        "generation": "One-pass paired comparisons reuse the locked audit table. Repeated-budget comparisons are computed from exact case-aligned retained probabilities against the same prespecified XGBoost predictions.",
    },
    "supervised/34_seek_l_endpoint_forest": {
        "subfigures": "Figure 35a retains one-pass SEEK-L versus prespecified XGBoost. One combined alternate reports SEEK-M (1×), SEEK-M (2×), SEEK-M (4×), SEEK-L (1×), and SEEK-L (2×) for every endpoint with architecture color and exposure-specific marker.",
        "shows": "Endpoint-specific paired AUROC/AUPRC differences versus XGBoost under repeated optimization of fixed M and L architectures.",
        "generation": "Series are named by architecture and training exposure. All probabilities are aligned on exact frozen evaluation_case_id and repeated comparisons use the locked 2,000-sample paired case bootstrap.",
    },
}


def _complete_caption_metadata(key: str, updates: dict[str, str]) -> dict[str, Any]:
    """Merge v12 prose onto the complete existing metadata for one parent figure.

    Different parent figures receive their numbering/section from different v11
    registries.  Never install a partial override into the base registry because
    `_enrich_figure` requires at least figure_number and section.
    """
    merged: dict[str, Any] = {}
    for source in (
        _v11._PRESENTATION_CAPTION_OVERRIDES,
        _v11.TASK_SPECIFIC_CAPTION_METADATA,
        _v11._INTEGRATED_CAPTION_OVERRIDES,
        _base._EXTRA_FIGURE_METADATA,
    ):
        value = source.get(str(key))
        if value:
            merged.update(dict(value))
    merged.update(dict(updates))
    required = {"figure_number", "section", "subfigures", "shows", "generation"}
    missing = sorted(required - set(merged))
    if missing:
        raise RuntimeError(
            f"Incomplete manuscript figure metadata for {key}: missing {missing}"
        )
    return merged


def _install_combined_caption_metadata() -> None:
    """Install complete v12 metadata before any expensive rendering begins."""
    completed = {
        key: _complete_caption_metadata(key, updates)
        for key, updates in _COMBINED_CAPTIONS.items()
    }
    _v11._INTEGRATED_CAPTION_OVERRIDES.update(completed)

    # Validate every effective integrated record now, rather than discovering a
    # bad registry entry after minutes of rendering in `_enrich_figure`.
    for key, metadata in _v11._INTEGRATED_CAPTION_OVERRIDES.items():
        required = {"figure_number", "section", "subfigures", "shows", "generation"}
        missing = sorted(required - set(metadata))
        if missing:
            raise RuntimeError(
                f"Incomplete integrated caption metadata for {key}: missing {missing}"
            )


def _rewrite_readme_v12(root: Path, manifest: dict[str, Any]) -> None:
    _ORIGINAL_REWRITE(root, manifest)
    path = Path(root) / "README.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "SEEK-M 2×/4× repeated-exposure results appear only as lettered alternates of the figures they update.",
        "Repeated-exposure results appear only as combined lettered fixed-architecture alternates; architecture is encoded by SEEK hue and exposure budget by line style, hatch, opacity, or marker.",
    )
    path.write_text(text, encoding="utf-8")


def _integrate_alternates_v12(
    result: dict[str, Any],
    *,
    results_path: Path,
    matched_exposure: float,
    primary_policy: dict[str, Any],
    build_review_packet: bool,
) -> dict[str, Any]:
    """Recover only repeated-run intervals, then render alternate families in parallel."""
    import polars as pl

    started = __import__("time").perf_counter()
    results_path = Path(results_path).resolve()
    root = Path(result["output_root"]).resolve()
    project_root = results_path.parents[3]
    full_frame = pl.read_parquet(results_path)
    primary_frame, _ = primary_reporting_frame(full_frame, project_root)

    excluded = list(primary_policy.get("excluded_run_names") or [])
    repeated_frame = (
        full_frame.filter(pl.col("run_name").is_in(excluded))
        if excluded and "run_name" in full_frame.columns
        else full_frame.head(0)
    )
    recovered: list[dict[str, Any]] = []
    recovery_gaps: list[str] = []
    if repeated_frame.height:
        repeated_frame, recovered, recovery_gaps = _v11.recover_v11_intervals(
            repeated_frame,
            output_root=root / "uncertainty" / "integrated_alternates",
            bootstrap_samples=2000,
            bootstrap_seed=1729,
            confidence_level=.95,
            reliability_bins=10,
        )
        full_for_alternates = pl.concat([primary_frame, repeated_frame], how="vertical_relaxed")
    else:
        full_for_alternates = full_frame

    token_ci, family_ci, token_gaps = _v11.token_bootstrap(primary_frame)
    encounter_ci, encounter_gaps = _v11.encounter_bootstrap(primary_frame)
    training = _v11.training_loss_rows(project_root, full_for_alternates)

    frame_path = root / "uncertainty" / "integrated_alternates" / "combined_reporting_frame.parquet"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    full_for_alternates.write_parquet(frame_path, compression="zstd", statistics=True)

    manifest_path = Path(result["manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    figures, alternate_gaps = attach_integrated_alternates(
        list(manifest.get("figures") or []),
        frame=full_for_alternates,
        training=training,
        token_ci=token_ci,
        family_ci=family_ci,
        encounter_ci=encounter_ci,
        project_root=project_root,
        root=root,
        matched_exposure=float(matched_exposure),
        jobs=int(_CURRENT_JOBS),
        frame_path=frame_path,
    )
    manifest["figures"] = figures
    manifest["figure_count"] = len(figures)
    manifest["results_path"] = str(results_path)
    manifest["repeated_exposure_policy"] = primary_policy
    manifest["integrated_alternate_recovered_ci_rows"] = len(recovered)
    manifest["alternate_render_jobs"] = max(1, min(int(_CURRENT_JOBS), 5))
    manifest["ci_gaps"] = list(dict.fromkeys(
        str(value)
        for value in (
            list(manifest.get("ci_gaps") or [])
            + recovery_gaps + token_gaps + encounter_gaps + alternate_gaps
        )
    ))
    result["results_path"] = str(results_path)
    result["figure_count"] = len(figures)
    result["integrated_alternate_recovered_ci_rows"] = len(recovered)
    result["alternate_render_jobs"] = manifest["alternate_render_jobs"]
    result["ci_gaps"] = manifest["ci_gaps"]
    _v11._rebuild_review_and_bundle(result, manifest, build_review_packet=build_review_packet)
    elapsed = __import__("time").perf_counter() - started
    print(f"[scaling-alternates] integration complete in {elapsed:.1f}s", flush=True)
    return result


def _install_v12_components() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _install_combined_caption_metadata()
    _legacy_alternates.primary_reporting_frame = primary_reporting_frame
    _v11.primary_reporting_frame = primary_reporting_frame
    _v11._integrate_alternates = _integrate_alternates_v12
    _v11._rewrite_readme = _rewrite_readme_v12
    _INSTALLED = True


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 1.0,
    build_review_packet: bool = True,
    jobs: int = 1,
) -> dict[str, Any]:
    global _CURRENT_JOBS
    _CURRENT_JOBS = max(1, int(jobs))
    _install_v12_components()
    return _v11.build_scaling_figure_battery(
        results_path=results_path,
        output_root=output_root,
        version=version,
        matched_exposure=float(matched_exposure),
        build_review_packet=bool(build_review_packet),
        jobs=int(jobs),
    )
