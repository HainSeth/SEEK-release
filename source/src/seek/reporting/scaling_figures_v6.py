"""Assemble the SEEK manuscript reporting battery.

The module name is retained for compatibility with prior review versions; the
active entrypoint may install later presentation layers before calling this
artifact/statistics orchestration.
"""
from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from seek.reporting.scaling_core_experiment_plots_v6 import (
    current_calibration_figure,
    current_rollout_convergence_figure,
    next_encounter_figure,
    next_rollout_convergence_figure,
)
from seek.reporting.scaling_figure_registry import enrich_figure_record
from seek.reporting.scaling_manuscript_assets import overview_figure
from seek.reporting.scaling_paired_inference import (
    paired_current_f1_figure,
    paired_future_forest_figure,
    recover_paired_current_f1_differences,
    recover_paired_future_differences,
)
from seek.reporting.scaling_plots_future import training_systems
from seek.reporting.scaling_plots_revision import (
    compute_scaling_figure,
    performance_vs_training_loss,
    token_decomposition,
    token_families,
    training_loss_rows,
)
from seek.reporting.scaling_plots_v6 import (
    evaluation_systems,
    future_matrix,
    history_figures,
    nll_learning,
    rollout_convergence_figure,
    training_loss_figure,
)
from seek.reporting.scaling_review_packet_v6 import build_review_packets
from seek.reporting.scaling_stats import (
    completed_eval_keys,
    encounter_bootstrap,
    history_tables,
    token_bootstrap,
    training_rows,
)
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    configure_manuscript_style,
)
from seek.reporting.scaling_tables_v6 import (
    experiment_coverage_table,
    model_architecture_table,
    population_outcome_table,
    tokenization_table,
)
from seek.reporting.scaling_task_curves_v8 import task_curve_figures
from seek.reporting.scaling_uncertainty import recover_v11_intervals


_EXTRA_FIGURE_METADATA: dict[str, dict[str, Any]] = {
    "core/19_current_probability_calibration": {
        "figure_number": 24, "section": "Current encounter",
        "subfigures": "Panels show end-to-end Brier score, Brier skill, and expected calibration error across scientific training-exposure checkpoints.",
        "shows": "Probability calibration of current-encounter clinical-event rollout frequencies.",
        "generation": "Metrics come from the locked v1.0.2 current-calibration evaluation and retained case-level artifacts.",
    },
    "core/20_current_rollout_convergence": {
        "figure_number": 25, "section": "Current encounter",
        "subfigures": "Single panel; each model is evaluated at nested N=1,2,4,8,16 simulated trajectories per case against N=32.",
        "shows": "Sensitivity of current-encounter probability scoring to Monte Carlo rollout count.",
        "generation": "Values and 95% confidence intervals come from the locked evaluator's persisted paired case-bootstrap convergence table.",
    },
    "future/20_next_encounter_forecast": {
        "figure_number": 26, "section": "Next encounter",
        "subfigures": "Panels separately show next-encounter type, time-to-next-encounter bin, and clinical-event content.",
        "shows": "The full locked next-encounter forecasting experiment rather than a single derived summary metric.",
        "generation": "Brier scores and native case-bootstrap intervals are read from persisted v1.0.2 next-encounter evaluation artifacts.",
    },
    "future/21_next_encounter_rollout_convergence": {
        "figure_number": 27, "section": "Next encounter",
        "subfigures": "Panels separately show rollout-count convergence for encounter type, timing, and clinical-event content.",
        "shows": "Sensitivity of next-encounter forecasts to N=1,2,4,8,16 trajectories relative to N=32.",
        "generation": "Values and 95% confidence intervals are read from persisted paired case-bootstrap convergence artifacts; no new model generation is performed.",
    },
    "paired/22_current_f1": {
        "figure_number": 28, "section": "Matched-exposure scaling inference",
        "subfigures": "Single forest panel compares SEEK-S, SEEK-M, and SEEK-L with SEEK-T at matched approximately 25% training exposure.",
        "shows": "Paired differences in current-encounter end-to-end macro case F1.",
        "generation": "The same frozen case IDs are aligned across models and resampled jointly with the locked 2,000-sample case bootstrap; no model inference is rerun.",
    },
    "paired/23_future_forest": {
        "figure_number": 29, "section": "Matched-exposure scaling inference",
        "subfigures": "Forest panels show paired AUROC differences and paired Brier improvement for each frozen short- and long-horizon endpoint.",
        "shows": "Whether larger SEEK models improve discrimination and probability error relative to SEEK-T at matched training exposure.",
        "generation": "Per-case labels and probabilities are aligned by frozen evaluation_case_id and jointly resampled for each model pair using the locked 2,000-sample case bootstrap; no model inference is rerun.",
    },
    "diagnostic/29_short_roc_curves": {
        "figure_number": 30, "section": "Task-level diagnostic curves",
        "subfigures": "Rows are the five frozen short-horizon utilization/readmission tasks and columns are the 30-, 60-, and 90-day horizons.",
        "shows": "Receiver-operating-characteristic curves for the end-to-end probability assigned by each SEEK model to each short-horizon endpoint.",
        "generation": "Curves are reconstructed directly from retained v1.1 case_probabilities.parquet at the checkpoint nearest matched 25% exposure; no model inference is rerun.",
    },
    "diagnostic/30_long_roc_curves": {
        "figure_number": 31, "section": "Task-level diagnostic curves",
        "subfigures": "Rows are CKD stage 3+, heart failure, major ASCVD event, and type 2 diabetes; columns are 2-, 5-, and 10-year horizons.",
        "shows": "Receiver-operating-characteristic curves for end-to-end shared-future probabilities for each frozen long-horizon endpoint.",
        "generation": "Curves are reconstructed directly from retained v1.1 case_probabilities.parquet at the checkpoint nearest matched 25% exposure; no model inference is rerun.",
    },
    "diagnostic/31_short_calibration_curves": {
        "figure_number": 32, "section": "Task-level diagnostic curves",
        "subfigures": "Rows are the five frozen short-horizon tasks and columns are the 30-, 60-, and 90-day horizons; each panel contains one reliability curve per model.",
        "shows": "Observed event frequency as a function of model-assigned end-to-end event probability.",
        "generation": "Retained v1.1 case probabilities are assigned to ten fixed-width probability bins; nonempty-bin mean prediction is plotted against observed frequency. No model inference is rerun.",
    },
    "diagnostic/32_long_calibration_curves": {
        "figure_number": 33, "section": "Task-level diagnostic curves",
        "subfigures": "Rows are the four frozen long-horizon outcomes and columns are 2-, 5-, and 10-year horizons; each panel contains one reliability curve per model.",
        "shows": "Observed event frequency as a function of model-assigned end-to-end event probability for long-horizon forecasting.",
        "generation": "Retained v1.1 case probabilities are assigned to ten fixed-width probability bins; nonempty-bin mean prediction is plotted against observed frequency. No model inference is rerun.",
    },
}

_RENDER_CONTEXT: dict[str, Any] | None = None
_RENDER_TASKS = (
    "overview",
    "nll_learning",
    "training_loss",
    "encounter_learning",
    "performance_vs_training_loss",
    "token_decomposition",
    "token_families",
    "history",
    "current_calibration",
    "current_rollout_convergence",
    "next_encounter",
    "next_rollout_convergence",
    "future_long",
    "future_short",
    "rollout_convergence",
    "task_diagnostics",
    "training_systems",
    "evaluation_systems",
    "compute_scaling",
    "paired_current",
    "paired_future",
)


def _progress(message: str) -> None:
    print(f"[scaling-figures] {message}", flush=True)


def _source_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    value = result.stdout.strip()
    return value or None


def _enrich_figure(record: dict[str, Any]) -> dict[str, Any]:
    key = str(record["key"])
    extra = _EXTRA_FIGURE_METADATA.get(key)
    if extra is None:
        return dict(enrich_figure_record(record))
    title = str(record["title"])
    caption = " ".join(
        part.strip() for part in (
            f"Figure {int(extra['figure_number'])}. {title}.",
            str(extra["subfigures"]), str(extra["shows"]), str(extra["generation"]), str(record.get("ci_note") or ""),
        ) if part and str(part).strip()
    )
    return {**record, **extra, "caption": caption}


def _install_parallel_worker(setup: str | None) -> None:
    if not setup:
        return
    module_name, separator, function_name = str(setup).partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError(f"Invalid parallel worker setup {setup!r}; expected module:function")
    function = getattr(importlib.import_module(module_name), function_name)
    function()


def _init_render_worker(context: dict[str, Any], setup: str | None) -> None:
    global _RENDER_CONTEXT
    import matplotlib

    matplotlib.use("Agg")
    _install_parallel_worker(setup)
    configure_manuscript_style()
    _RENDER_CONTEXT = context


def _append_result(figures: list[dict[str, Any]], result: Any) -> None:
    if result is None:
        return
    if isinstance(result, list):
        figures.extend(result)
    else:
        figures.append(result)


def _render_task_impl(task: str, context: dict[str, Any]) -> dict[str, Any]:
    root = Path(context["root"])
    project_root = Path(context["project_root"])
    frame = context["frame"]
    matched_exposure = float(context["matched_exposure"])
    figures: list[dict[str, Any]] = []
    gaps: list[str] = []

    if task == "overview":
        _append_result(figures, overview_figure(root))
    elif task == "nll_learning":
        _append_result(figures, nll_learning(frame, context["token_ci"], root))
    elif task == "training_loss":
        _append_result(figures, training_loss_figure(context["train_loss"], root))
    elif task == "encounter_learning":
        module = __import__("seek.reporting.scaling_plots_revision", fromlist=["encounter_learning"])
        _append_result(figures, module.encounter_learning(frame, context["encounter_ci"], root))
    elif task == "performance_vs_training_loss":
        _append_result(figures, performance_vs_training_loss(frame, context["train_loss"], root))
    elif task == "token_decomposition":
        _append_result(figures, token_decomposition(frame, context["token_ci"], root))
    elif task == "token_families":
        _append_result(figures, token_families(frame, context["family_ci"], root))
    elif task == "history":
        _append_result(figures, history_figures(context["effects"], context["depth"], context["incremental"], root))
    elif task == "current_calibration":
        result = current_calibration_figure(frame, root)
        _append_result(figures, result)
        if result is None:
            gaps.append("Current probability calibration artifacts unavailable.")
    elif task == "current_rollout_convergence":
        result = current_rollout_convergence_figure(project_root, frame, root, matched_exposure)
        _append_result(figures, result)
        if result is None:
            gaps.append("Current rollout-convergence artifacts unavailable.")
    elif task == "next_encounter":
        result = next_encounter_figure(frame, root)
        _append_result(figures, result)
        if result is None:
            gaps.append("Next-encounter forecast artifacts unavailable.")
    elif task == "next_rollout_convergence":
        result = next_rollout_convergence_figure(project_root, frame, root, matched_exposure)
        _append_result(figures, result)
        if result is None:
            gaps.append("Next-encounter rollout-convergence artifacts unavailable.")
    elif task == "future_long":
        _append_result(figures, future_matrix(frame, root, matched_exposure, True))
    elif task == "future_short":
        _append_result(figures, future_matrix(frame, root, matched_exposure, False))
    elif task == "rollout_convergence":
        result = rollout_convergence_figure(frame, root, matched_exposure)
        _append_result(figures, result)
        if result is None:
            gaps.append("v1.1 rollout-convergence violins unavailable because retained compact_rollouts.parquet could not be located.")
    elif task == "task_diagnostics":
        result = task_curve_figures(frame, root, matched_exposure)
        _append_result(figures, result)
        if not result:
            gaps.append("Task-level ROC/calibration curves unavailable because retained v1.1 case_probabilities.parquet artifacts could not be located.")
    elif task == "training_systems":
        _append_result(figures, training_systems(context["training"], root))
    elif task == "evaluation_systems":
        _append_result(figures, evaluation_systems(frame, context["complete_eval"], root))
    elif task == "compute_scaling":
        _append_result(figures, compute_scaling_figure(frame, root))
    elif task == "paired_current":
        _append_result(figures, paired_current_f1_figure(context["paired_current"], root))
    elif task == "paired_future":
        _append_result(figures, paired_future_forest_figure(context["paired_future"], root))
    else:
        raise ValueError(f"Unknown reporting render task: {task}")

    try:
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception:
        pass
    return {"task": task, "figures": figures, "gaps": gaps}


def _render_worker(task: str) -> dict[str, Any]:
    if _RENDER_CONTEXT is None:
        raise RuntimeError("Parallel reporting worker was not initialized")
    return _render_task_impl(task, _RENDER_CONTEXT)


def _render_figures(
    *,
    context: dict[str, Any],
    jobs: int,
    parallel_worker_setup: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    jobs = max(1, min(int(jobs), len(_RENDER_TASKS)))
    started = perf_counter()
    if jobs == 1:
        results = [_render_task_impl(task, context) for task in _RENDER_TASKS]
    else:
        _progress(f"rendering {len(_RENDER_TASKS)} independent figure families with {jobs} processes")
        spawn = mp.get_context("spawn")
        with spawn.Pool(
            processes=jobs,
            initializer=_init_render_worker,
            initargs=(context, parallel_worker_setup),
        ) as pool:
            results = pool.map(_render_worker, _RENDER_TASKS)
    figures: list[dict[str, Any]] = []
    gaps: list[str] = []
    for result in results:
        figures.extend(result["figures"])
        gaps.extend(result["gaps"])
    _progress(f"figure rendering complete in {perf_counter() - started:.1f}s using {jobs} process(es)")
    return figures, gaps


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 0.25,
    build_review_packet: bool = True,
    jobs: int = 1,
    parallel_worker_setup: str | None = None,
) -> dict[str, Any]:
    """Render the manuscript figures/tables entirely from persisted artifacts.

    Statistical recovery is intentionally completed once in the parent process.
    Independent figure families may then be rendered concurrently in isolated
    processes. ``jobs=1`` preserves the prior serial execution path.
    """
    import matplotlib
    import polars as pl

    started = perf_counter()
    matplotlib.use("Agg")
    configure_manuscript_style()
    if int(jobs) < 1:
        raise ValueError("jobs must be at least one")
    results_path = Path(results_path).resolve()
    if not results_path.exists():
        raise FileNotFoundError(f"Missing scaling result cube: {results_path}")
    _progress(f"loading result cube: {results_path}")
    frame = pl.read_parquet(results_path)
    _progress(f"loaded {frame.height:,} metric rows")

    project_root = results_path.parents[3]
    root = Path(output_root).resolve() / str(version)
    if root.exists():
        _progress(f"removing previous output directory: {root}")
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()
    source_commit = _source_commit(project_root)
    ci_gaps = [
        "Systems wall time and energy are single-run measurements; inferential run-to-run confidence intervals require replicate runs and are intentionally not fabricated.",
        "Training-loss traces are stochastic optimization logs; raw/smoothed traces are shown without pseudo-confidence intervals.",
    ]

    _progress("recovering v1.1 uncertainty from retained case probabilities")
    frame, recovered_v11_ci, gaps = recover_v11_intervals(
        frame, output_root=root / "uncertainty", bootstrap_samples=2000,
        bootstrap_seed=1729, confidence_level=0.95, reliability_bins=10,
    )
    ci_gaps.extend(gaps)
    _progress(f"recovered {len(recovered_v11_ci):,} v1.1 endpoint/metric confidence intervals")

    _progress("computing paired cross-model inference from frozen case artifacts")
    paired_future, gaps = recover_paired_future_differences(
        frame, output_root=root / "uncertainty", matched_exposure=matched_exposure,
        bootstrap_samples=2000, bootstrap_seed=1729, confidence_level=0.95,
    )
    ci_gaps.extend(gaps)
    paired_current, gaps = recover_paired_current_f1_differences(
        frame, output_root=root / "uncertainty", matched_exposure=matched_exposure,
        bootstrap_samples=2000, bootstrap_seed=1729, confidence_level=0.95,
    )
    ci_gaps.extend(gaps)
    _progress(f"paired inference ready: {len(paired_current):,} current-F1 comparisons; {len(paired_future):,} future endpoint comparisons")

    _progress("computing/recovering token-loss bootstrap intervals")
    token_ci, family_ci, gaps = token_bootstrap(frame)
    ci_gaps.extend(gaps)
    _progress(f"token bootstrap ready: {len(token_ci):,} decomposition intervals, {len(family_ci):,} family intervals")
    _progress("computing/recovering current-encounter bootstrap intervals")
    encounter_ci, gaps = encounter_bootstrap(frame)
    ci_gaps.extend(gaps)

    _progress("loading persisted training-loss logs and systems summaries")
    train_loss = training_loss_rows(project_root, frame)
    effects, depth, incremental = history_tables(frame)
    training = training_rows(project_root, frame)
    complete_eval = completed_eval_keys(frame)
    missing_energy = [row["model_label"] for row in training if row.get("gpu_energy_kwh") is None]
    if missing_energy:
        ci_gaps.append("Training GPU energy unavailable for: " + ", ".join(map(str, missing_energy)))

    render_context = {
        "frame": frame,
        "root": root,
        "project_root": project_root,
        "matched_exposure": float(matched_exposure),
        "token_ci": token_ci,
        "family_ci": family_ci,
        "encounter_ci": encounter_ci,
        "train_loss": train_loss,
        "effects": effects,
        "depth": depth,
        "incremental": incremental,
        "training": training,
        "complete_eval": complete_eval,
        "paired_current": paired_current,
        "paired_future": paired_future,
    }
    raw_figures, render_gaps = _render_figures(
        context=render_context,
        jobs=int(jobs),
        parallel_worker_setup=parallel_worker_setup,
    )
    ci_gaps.extend(render_gaps)

    _progress("building text manuscript tables")
    tables: list[dict[str, Any]] = []
    for table in (
        population_outcome_table(project_root, root),
        tokenization_table(project_root, root),
        model_architecture_table(project_root, frame, root),
        experiment_coverage_table(project_root, frame, root),
    ):
        if table is not None:
            tables.append(table)

    figures = sorted((_enrich_figure(record) for record in raw_figures), key=lambda row: int(row["figure_number"]))
    ci_gaps = list(dict.fromkeys(str(value) for value in ci_gaps))
    provenance = {
        "created_at_utc": created_at, "results_path": str(results_path),
        "matched_exposure": float(matched_exposure), "source_commit": source_commit,
        "render_jobs": int(max(1, min(int(jobs), len(_RENDER_TASKS)))),
    }
    packet_outputs: dict[str, Path] = {}
    if build_review_packet:
        _progress("assembling review packet after all figure workers completed")
        packet_outputs = build_review_packets(figures=figures, tables=tables, output_root=root, provenance=provenance)

    manifest = {
        "format_version": "seek-manuscript-reporting-battery-v8",
        **provenance,
        "model_order": list(MODEL_ORDER), "model_colors": MODEL_COLORS, "model_markers": MODEL_MARKERS,
        "figure_count": len(figures), "figures": figures,
        "table_count": len(tables), "tables": tables,
        "recovered_v11_ci_rows": len(recovered_v11_ci),
        "paired_current_f1_rows": len(paired_current), "paired_future_rows": len(paired_future),
        "review_outputs": {key: str(path.relative_to(root)) for key, path in packet_outputs.items()},
        "ci_gaps": ci_gaps,
    }
    manifest_path = root / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    readme = root / "README.md"
    lines = [
        "# SEEK manuscript reporting battery v8", "",
        "Generated reproducibly by `scripts/plot_scaling_results.py`.",
        "All inferential recovery is performed from retained frozen case-level artifacts; no model inference is rerun.",
        "Requested alternate figures are first-class review-PDF pages and receive lettered display numbers (for example 3a/3b).",
        f"Figure rendering processes: {provenance['render_jobs']}.",
        f"Recovered v1.1 CI rows: {len(recovered_v11_ci):,}.",
        f"Paired current-F1 comparisons: {len(paired_current):,}; paired future endpoint comparisons: {len(paired_future):,}.",
        "", "## Figures", "",
    ]
    for figure in figures:
        lines.append(f"- Figure {int(figure['figure_number'])}: `{figure['key']}` — {figure['title']}")
        if figure.get("html"):
            lines.append(f"  - Interactive HTML: `{figure['html']}`")
        for alt in figure.get("alternates") or []:
            lines.append(f"  - Alternate: {alt.get('label')} — `{alt.get('png')}`")
    lines.extend(["", "## Tables", ""])
    for table in tables:
        lines.append(f"- Table {int(table['table_number'])}: `{table['key']}` — {table['title']} (text/vector review rendering)")
    lines.extend(["", "## CI/data gaps", ""])
    lines.extend(f"- {gap}" for gap in ci_gaps)
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")

    zip_path = Path(output_root).resolve() / f"{version}.zip"
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=str(path.relative_to(root)))
    _progress(f"complete: {len(figures)} figures + {len(tables)} text tables in {perf_counter()-started:.1f}s; bundle={zip_path}")
    return {
        "results_path": str(results_path), "output_root": str(root),
        "figure_count": len(figures), "table_count": len(tables),
        "render_jobs": provenance["render_jobs"],
        "recovered_v11_ci_rows": len(recovered_v11_ci),
        "paired_current_f1_rows": len(paired_current), "paired_future_rows": len(paired_future),
        "manifest_path": str(manifest_path), "readme_path": str(readme), "zip_path": str(zip_path),
        "review_outputs": {key: str(path) for key, path in packet_outputs.items()}, "ci_gaps": ci_gaps,
    }
