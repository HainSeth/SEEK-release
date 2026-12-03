"""Active SEEK manuscript reporting entrypoint.

The numbered manuscript battery is the original one-pass SEEK scaling experiment.
SEEK-M repeated-exposure experiments are integrated only as explicitly labeled
alternates of the figures they update. Retained-artifact analyses that elaborate
an existing scientific question are likewise attached to that parent figure
instead of being assigned late standalone figure numbers.
"""
from __future__ import annotations

import json
import uuid
import zipfile
from pathlib import Path
from typing import Any

import seek.reporting.scaling_figures_v6 as _base
import seek.reporting.scaling_figures_v10_entry as _v10
import seek.reporting.scaling_figures_v9_entry as _v9
import seek.reporting.scaling_plots_revision as _revision
from seek.reporting.scaling_cleanup_v11 import evaluation_systems, history_figures
from seek.reporting.scaling_future_v11 import future_matrix, rollout_convergence_figure
from seek.reporting.scaling_plots_revision import training_loss_rows
from seek.reporting.scaling_plots_v11 import (
    encounter_learning,
    performance_vs_training_loss,
    token_decomposition,
    token_families,
    training_loss_figure,
)
from seek.reporting.scaling_repeated_exposure import repeated_exposure_table
from seek.reporting.scaling_repeated_exposure_alternates import (
    attach_integrated_alternates,
    primary_reporting_frame,
)
from seek.reporting.scaling_review_packet_v11 import build_review_packets
from seek.reporting.scaling_stats import encounter_bootstrap, token_bootstrap
from seek.reporting.scaling_task_curves_v11 import task_curve_figures as diagnostic_task_curves
from seek.reporting.scaling_supervised_baselines_v10 import (
    _CAPTION_METADATA as TASK_SPECIFIC_CAPTION_METADATA,
    supervised_baseline_figures,
)
from seek.reporting.scaling_uncertainty import recover_v11_intervals


# Presentation refinements that remain relevant independent of repeated exposure.
_PRESENTATION_CAPTION_OVERRIDES: dict[str, dict[str, Any]] = {
    "overview/00_seek_overview": {
        "figure_number": 1,
        "section": "Overview",
        "subfigures": "A vertical five-stage flow shows longitudinal synthetic EHR history and exact SEEK tokens, the complete serialized prompt, the decoder-only medical-event foundation model, retained simulated future trajectories, and multiple clinical probability questions answered from the same futures.",
        "shows": "SEEK as an independently developed, fully inspectable medical-event foundation-model research test bed: longitudinal events are serialized, modeled autoregressively, sampled into possible futures, and reused to answer diverse clinical forecasting questions.",
        "generation": "The example is artifact-backed and selected deterministically from frozen SEEK evaluation data. SEEK is trained and evaluated on shareable synthetic longitudinal EHR data, and the complete modeling and evaluation stack is independently implemented and inspectable.",
    },
    "history/05_history_effects": {
        "figure_number": 8,
        "section": "Longitudinal history",
        "subfigures": "Primary and original-order/sign alternate retain centered effect names and equations above each panel. Complete thin panel outlines remain visible even where y=0 is used as the scientific x-axis.",
        "shows": "Paired clinical-token NLL effects of removing, truncating, or replacing prior longitudinal history.",
        "generation": "Controlled ablations and native paired-case 95% bootstrap intervals are unchanged; this pass changes title alignment and frame presentation only.",
    },
    "history/06_history_depth_response": {
        "figure_number": 9,
        "section": "Longitudinal history",
        "subfigures": "Figure 9a shows absolute NLL penalty relative to full history at matched 100% exposure. Figure 9b reports 100 × [NLL(condition)-NLL(full)]/NLL(full) for the same depth conditions.",
        "shows": "Absolute and relative sensitivity of clinical-token loss to truncating longitudinal history.",
        "generation": "The normalized alternate is a deterministic point-estimate transformation. A ratio confidence interval is intentionally not fabricated because the full-history denominator is jointly estimated from the same cases.",
    },
    "history/07b_history_depth_incremental_normalized": {
        "figure_number": 11,
        "section": "Longitudinal history",
        "subfigures": "SEEK-T/S/M/L model labels keep their bottom-right vertical location and are horizontally centered at 90% of axes width.",
        "shows": "Relative share of total longitudinal-history benefit attributable to successive history-depth increments.",
        "generation": "Deterministic normalization of the retained paired incremental NLL table; no additional inference.",
    },
    "diagnostic/29_short_roc_curves": {
        "figure_number": 30,
        "section": "Task-level diagnostic curves",
        "subfigures": "Every task/horizon ROC panel is square, uses common limits slightly beyond [0,1], and has no inter-panel gutter.",
        "shows": "Short-horizon ROC curves from retained end-to-end probabilities.",
        "generation": "Curves use frozen matched-100%-exposure case probabilities; scalar bootstrap uncertainty remains in the metric matrices.",
    },
    "diagnostic/30_long_roc_curves": {
        "figure_number": 31,
        "section": "Task-level diagnostic curves",
        "subfigures": "Every task/horizon ROC panel is square, uses common limits slightly beyond [0,1], and has no inter-panel gutter.",
        "shows": "Long-horizon ROC curves from retained end-to-end probabilities.",
        "generation": "Curves use frozen matched-100%-exposure case probabilities; scalar bootstrap uncertainty remains in the metric matrices.",
    },
    "diagnostic/31_short_calibration_curves": {
        "figure_number": 32,
        "section": "Task-level diagnostic curves",
        "subfigures": "Every short-horizon reliability panel is square, uses common limits slightly beyond [0,1], and has no inter-panel gutter.",
        "shows": "Observed event frequency versus assigned short-horizon probability.",
        "generation": "Ten fixed-width probability bins are reconstructed from retained matched-100%-exposure case probabilities.",
    },
    "diagnostic/32_long_calibration_curves": {
        "figure_number": 33,
        "section": "Task-level diagnostic curves",
        "subfigures": "Every long-horizon reliability panel is square, uses common limits slightly beyond [0,1], and has no inter-panel gutter.",
        "shows": "Observed event frequency versus assigned long-horizon probability for long-horizon forecasting.",
        "generation": "Ten fixed-width probability bins are reconstructed from retained matched-100%-exposure case probabilities.",
    },
}


# These captions explicitly distinguish the numbered one-pass result from its
# lettered repeated-exposure or retained-artifact companion.
_INTEGRATED_CAPTION_OVERRIDES: dict[str, dict[str, Any]] = {
    "core/01_heldout_nll_learning": {
        "figure_number": 2,
        "section": "Core sequence modeling",
        "subfigures": "Figure 2a is the original one-pass SEEK-T/S/M/L held-out NLL scaling curve. A lettered alternate extends SEEK-M to independently planned 2× and 4× training-stream budgets using the same SEEK-M color and a dashed continuation.",
        "shows": "Generic held-out sequence-modeling loss across model scale and training exposure, with repeated optimization of SEEK-M shown separately rather than folded into the original scaling experiment.",
        "generation": "The primary uses the frozen one-pass packed-window evaluations. The repeated-exposure alternate uses the same frozen held-out sample and paired packed-window bootstrap intervals; 2×/4× reuse the same unique training corpus and are not unique-data scaling points.",
    },
    "core/01b_training_nll_learning": {
        "figure_number": 3,
        "section": "Core sequence modeling",
        "subfigures": "Figure 3a shows one-pass T/S/M/L optimization traces. A lettered alternate shows the independently planned SEEK-M 1×, 2×, and 4× runs in the same SEEK-M hue with distinct line styles against absolute training-stream exposure.",
        "shows": "Optimization NLL for the original scaling experiment and, separately, how SEEK-M optimization behaves when the planned budget is increased on the same corpus.",
        "generation": "Persisted trainer metrics are plotted directly. Repeated-exposure runs are not concatenated into one optimizer trajectory: each run starts from its own initialization and follows its own planned learning-rate schedule. No pseudo-confidence interval is assigned to stochastic optimization logs.",
    },
    "core/02_current_encounter_learning": {
        "figure_number": 4,
        "section": "Current encounter",
        "subfigures": "The primary one-pass figure separates rollout usability/task score from the two clinical-content F1 definitions. Lettered alternates repeat those same estimands while extending SEEK-M to 2× and 4× with the same model color.",
        "shows": "Current-encounter generation performance across the one-pass scaling experiment and the separate fixed-architecture repeated-exposure diagnostic.",
        "generation": "All one-pass estimates and supported intervals come from the frozen current-encounter evaluation. Repeated-exposure terminal FULL estimates are added only in alternates; no interval is fabricated when the repeated run lacks a retained/recoverable case-bootstrap interval.",
    },
    "core/02b_downstream_vs_training_loss": {
        "figure_number": 5,
        "section": "Core sequence modeling",
        "subfigures": "The primary relates downstream performance to trainer NLL across the one-pass model/checkpoint grid. A lettered retained-artifact alternate instead uses frozen held-out token NLL on the x-axis and adds descriptive fits.",
        "shows": "Whether downstream clinical performance tracks generic sequence-model optimization and held-out generative quality.",
        "generation": "Both views join already completed frozen evaluations and persisted loss artifacts. The held-out-loss alternate is descriptive; its fitted relationships are not asserted as universal scaling laws.",
    },
    "token/03_decomposition_by_model": {
        "figure_number": 6,
        "section": "Token decomposition",
        "subfigures": "The primary one-pass 2×2 model grid shows overall, clinical-content, structural-scaffolding, and encounter-context NLL. A lettered alternate extends only the SEEK-M panel to 2×/4× using the same SEEK-M hue and the same within-model role encodings.",
        "shows": "Which token roles drive held-out sequence loss across model scale and whether their behavior continues under additional SEEK-M optimization on the same corpus.",
        "generation": "One-pass curves use the frozen packed-window bootstrap. Repeated overall/clinical intervals use retained repeated-exposure bootstrap summaries; role values without retained intervals are shown as point estimates rather than assigned pseudo-intervals.",
    },
    "token/04_family_nll_by_model": {
        "figure_number": 7,
        "section": "Token decomposition",
        "subfigures": "The primary one-pass 2×2 grid shows diagnosis, medication, procedure, numeric-lab, and quantile NLL. A lettered alternate extends the SEEK-M family trajectories through 2×/4× in the same model hue.",
        "shows": "Clinical token-family sequence modeling across the original scaling experiment and the separate SEEK-M repeated-exposure diagnostic.",
        "generation": "One-pass family intervals use the frozen packed-window bootstrap. Repeated-exposure family point estimates are read directly from the frozen family_metrics artifacts and are not given fabricated confidence intervals.",
    },
    "future/08_long_horizon_metric_matrix": {
        "figure_number": 12,
        "section": "Long-horizon forecasting",
        "subfigures": "Figure 12a is the matched one-pass T/S/M/L outcome × horizon × metric matrix. A lettered alternate inserts SEEK-M 2× and 4× beside SEEK-M 1× while retaining endpoint-level results; all M budgets use the same hue with lighter fill/hatching for the repeated budgets.",
        "shows": "Long-horizon discrimination, probability error, calibration, and coverage without collapsing repeated-exposure effects into an across-endpoint mean.",
        "generation": "The primary uses locked v1.1 end-to-end probabilities at matched one-pass exposure. The alternate uses exact terminal repeated-exposure run/checkpoint identities and retained/recovered endpoint intervals where available.",
    },
    "future/09_short_horizon_metric_matrix": {
        "figure_number": 13,
        "section": "Short-horizon forecasting",
        "subfigures": "Figure 13a is the matched one-pass T/S/M/L task × horizon × metric matrix. A lettered alternate inserts SEEK-M 2× and 4× beside SEEK-M 1× while preserving every endpoint; all M budgets use the same hue with lighter fill/hatching for repeated budgets.",
        "shows": "Short-horizon discrimination, probability error, calibration, and coverage while making endpoint-specific repeated-exposure improvements or regressions visible.",
        "generation": "The primary uses locked v1.1 end-to-end probabilities at matched one-pass exposure. The alternate uses exact terminal repeated-exposure run/checkpoint identities and retained/recovered endpoint intervals where available.",
    },
    "future/09b_rollout_convergence": {
        "figure_number": 14,
        "section": "Simulation convergence",
        "subfigures": "The primary and distributional alternates characterize convergence of p(N) toward p(32). A further lettered retained-artifact alternate shows macro clinical AUROC, AUPRC, and Brier score as rollout count increases.",
        "shows": "Both probability-level Monte Carlo convergence and the resulting test-time simulation-budget effect on downstream clinical performance.",
        "generation": "All views are reconstructed from retained trajectories. Clinical-performance bands quantify Monte Carlo subset variability rather than population-sampling uncertainty; no additional model generation is performed.",
    },
    "supervised/34_seek_l_endpoint_forest": {
        "figure_number": 35,
        "section": "Task-specific risk model benchmark",
        "subfigures": "Figure 35a retains the endpoint-level terminal SEEK-L versus prespecified XGBoost paired forest. A lettered alternate overlays SEEK-M 1×, 2×, and 4× plus SEEK-L 1× for every endpoint; all SEEK-M budgets share the same hue and use distinct markers.",
        "shows": "Endpoint-specific paired discrimination differences versus the dedicated task-specific XGBoost model, including whether additional optimization of a fixed SEEK-M architecture changes the gap.",
        "generation": "All methods are aligned by exact frozen evaluation_case_id. The alternate recomputes the locked 2,000-sample paired case bootstrap from retained probabilities only. XGBoost remains the prespecified primary comparator and no held-out information is used for model selection.",
    },
}


def _install_v11_components() -> None:
    """Install the active renderers and the current manuscript grouping policy."""
    _v10._install_v10_components()
    _base.training_loss_figure = training_loss_figure
    _base.performance_vs_training_loss = performance_vs_training_loss
    _base.history_figures = history_figures
    _base.future_matrix = future_matrix
    _base.rollout_convergence_figure = rollout_convergence_figure
    _base.token_decomposition = token_decomposition
    _base.token_families = token_families
    _base.evaluation_systems = evaluation_systems
    _base.build_review_packets = build_review_packets
    _revision.encounter_learning = encounter_learning

    # Late standalone repeated-exposure/near-term figures are intentionally not
    # appended here. They are attached to their conceptual parent figures after
    # the one-pass battery has been rendered.
    def diagnostics_plus_supervised(
        frame: Any,
        root: Path,
        matched_exposure: float,
    ) -> list[dict[str, Any]]:
        records = list(diagnostic_task_curves(frame, root, float(matched_exposure)))
        project_root = _v9._project_root_from_figure_root(root)
        supervised, gaps, _metadata = supervised_baseline_figures(
            frame,
            project_root=project_root,
            root=root,
            seek_exposure=1.0,
        )
        if supervised:
            print(
                f"[scaling-figures] added {len(supervised)} task-specific risk-model comparison figures",
                flush=True,
            )
            records.extend(supervised)
        elif gaps:
            print(
                f"[scaling-figures] task-specific risk-model comparison not rendered: {gaps[0]}",
                flush=True,
            )
        return records

    _base.task_curve_figures = diagnostics_plus_supervised
    _base._EXTRA_FIGURE_METADATA.update(_PRESENTATION_CAPTION_OVERRIDES)
    _base._EXTRA_FIGURE_METADATA.update(TASK_SPECIFIC_CAPTION_METADATA)
    _base._EXTRA_FIGURE_METADATA.update(_INTEGRATED_CAPTION_OVERRIDES)


def _primary_results_view(results_path: Path) -> tuple[Path, Path | None, dict[str, Any]]:
    """Materialize a temporary one-pass cube when repeated runs are present."""
    import polars as pl

    results_path = Path(results_path).resolve()
    frame = pl.read_parquet(results_path)
    project_root = results_path.parents[3]
    primary, metadata = primary_reporting_frame(frame, project_root)
    excluded = list(metadata.get("excluded_run_names") or [])
    if not excluded:
        return results_path, None, metadata
    temporary = results_path.with_name(
        f".{results_path.stem}.one_pass.{uuid.uuid4().hex}.parquet"
    )
    primary.write_parquet(temporary, compression="zstd", statistics=True)
    return temporary, temporary, metadata


def _rewrite_readme(root: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# SEEK manuscript reporting battery",
        "",
        "Generated reproducibly by `scripts/plot_scaling_results.py`.",
        "The numbered battery uses the original one-pass SEEK scaling experiment.",
        "SEEK-M 2×/4× repeated-exposure results appear only as lettered alternates of the figures they update.",
        "All inferential recovery is performed from retained frozen case-level artifacts; no model inference is rerun.",
        f"Figure rendering processes: {int(manifest.get('render_jobs') or 1)}.",
        f"Recovered v1.1 CI rows: {int(manifest.get('recovered_v11_ci_rows') or 0):,}.",
        "",
        "## Figures",
        "",
    ]
    for figure in manifest.get("figures") or []:
        lines.append(
            f"- Figure {int(figure['figure_number'])}: `{figure['key']}` — {figure['title']}"
        )
        if figure.get("html"):
            lines.append(f"  - Interactive HTML: `{figure['html']}`")
        for alternate in figure.get("alternates") or []:
            lines.append(
                f"  - Alternate: {alternate.get('label')} — `{alternate.get('png')}`"
            )
    lines.extend(["", "## Tables", ""])
    for table in manifest.get("tables") or []:
        lines.append(
            f"- Table {int(table['table_number'])}: `{table['key']}` — {table['title']} (text/vector review rendering)"
        )
    lines.extend(["", "## CI/data gaps", ""])
    lines.extend(f"- {gap}" for gap in manifest.get("ci_gaps") or [])
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rebuild_review_and_bundle(
    result: dict[str, Any],
    manifest: dict[str, Any],
    *,
    build_review_packet: bool,
) -> None:
    root = Path(result["output_root"]).resolve()
    if build_review_packet:
        provenance = {
            key: manifest.get(key)
            for key in (
                "created_at_utc", "results_path", "matched_exposure", "source_commit", "render_jobs"
            )
            if key in manifest
        }
        packet_outputs = build_review_packets(
            figures=manifest.get("figures") or [],
            tables=manifest.get("tables") or [],
            output_root=root,
            provenance=provenance,
        )
        manifest["review_outputs"] = {
            key: str(path.relative_to(root)) for key, path in packet_outputs.items()
        }
        result["review_outputs"] = {key: str(path) for key, path in packet_outputs.items()}
    manifest_path = Path(result["manifest_path"]).resolve()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rewrite_readme(root, manifest)
    zip_path = Path(result["zip_path"]).resolve()
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=str(path.relative_to(root)))


def _integrate_alternates(
    result: dict[str, Any],
    *,
    results_path: Path,
    matched_exposure: float,
    primary_policy: dict[str, Any],
    build_review_packet: bool,
) -> dict[str, Any]:
    import polars as pl

    results_path = Path(results_path).resolve()
    root = Path(result["output_root"]).resolve()
    project_root = results_path.parents[3]
    full_frame = pl.read_parquet(results_path)
    primary_frame, _ = primary_reporting_frame(full_frame, project_root)

    # Future-metric alternates need the same retained-case interval recovery used
    # by the primary matrices. This modifies only an in-memory frame and writes
    # audit tables under the reporting output.
    full_frame, recovered, recovery_gaps = recover_v11_intervals(
        full_frame,
        output_root=root / "uncertainty" / "integrated_alternates",
        bootstrap_samples=2000,
        bootstrap_seed=1729,
        confidence_level=.95,
        reliability_bins=10,
    )
    token_ci, family_ci, token_gaps = token_bootstrap(primary_frame)
    encounter_ci, encounter_gaps = encounter_bootstrap(primary_frame)
    training = training_loss_rows(project_root, full_frame)

    manifest_path = Path(result["manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    figures, alternate_gaps = attach_integrated_alternates(
        list(manifest.get("figures") or []),
        frame=full_frame,
        training=training,
        token_ci=token_ci,
        family_ci=family_ci,
        encounter_ci=encounter_ci,
        project_root=project_root,
        root=root,
        matched_exposure=float(matched_exposure),
    )
    manifest["figures"] = figures
    manifest["figure_count"] = len(figures)
    manifest["results_path"] = str(results_path)
    manifest["repeated_exposure_policy"] = primary_policy
    manifest["integrated_alternate_recovered_ci_rows"] = len(recovered)
    manifest["ci_gaps"] = list(
        dict.fromkeys(
            str(value)
            for value in (
                list(manifest.get("ci_gaps") or [])
                + list(recovery_gaps)
                + list(token_gaps)
                + list(encounter_gaps)
                + list(alternate_gaps)
            )
        )
    )
    result["results_path"] = str(results_path)
    result["figure_count"] = len(figures)
    result["integrated_alternate_recovered_ci_rows"] = len(recovered)
    result["ci_gaps"] = manifest["ci_gaps"]
    _rebuild_review_and_bundle(
        result, manifest, build_review_packet=build_review_packet
    )
    return result


def _register_repeated_exposure_table(
    result: dict[str, Any],
    *,
    results_path: Path,
    build_review_packet: bool,
) -> dict[str, Any]:
    """Keep the transparent numeric repeated-exposure summary as Table 5."""
    root = Path(result["output_root"]).resolve()
    project_root = Path(results_path).resolve().parents[3]
    table = repeated_exposure_table(project_root, root)
    if table is None:
        return result

    manifest_path = Path(result["manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tables = [
        row for row in manifest.get("tables") or []
        if str(row.get("key")) != str(table["key"])
    ]
    tables.append(table)
    tables.sort(key=lambda row: int(row["table_number"]))
    manifest["tables"] = tables
    manifest["table_count"] = len(tables)
    result["table_count"] = len(tables)
    _rebuild_review_and_bundle(
        result, manifest, build_review_packet=build_review_packet
    )
    return result


def build_scaling_figure_battery(
    *,
    results_path: Path,
    output_root: Path,
    version: str = "current",
    matched_exposure: float = 1.0,
    build_review_packet: bool = True,
    jobs: int = 1,
) -> dict[str, Any]:
    """Build the one-pass manuscript battery and attach integrated alternates."""
    _install_v11_components()
    original_results = Path(results_path).resolve()
    primary_results, temporary, policy = _primary_results_view(original_results)
    try:
        result = _base.build_scaling_figure_battery(
            results_path=primary_results,
            output_root=output_root,
            version=version,
            matched_exposure=float(matched_exposure),
            build_review_packet=build_review_packet,
            jobs=int(jobs),
            parallel_worker_setup="seek.reporting.scaling_figures_v11_entry:_install_v11_components",
        )
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    result = _integrate_alternates(
        result,
        results_path=original_results,
        matched_exposure=float(matched_exposure),
        primary_policy=policy,
        build_review_packet=build_review_packet,
    )
    return _register_repeated_exposure_table(
        result,
        results_path=original_results,
        build_review_packet=build_review_packet,
    )
