"""v6 manuscript plot revisions from the second review pass.

This module changes presentation only and reconstructs simulation-stability
visualizations from retained compact artifacts. It performs no model inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_plots_revision import (
    HISTORY_EFFECTS,
    LONG_OUTCOMES,
    SHORT_OUTCOMES,
    _completed_evaluation_records,
    _matched,
    _metric_ylim,
    history_figures as _old_history_figures,
    evaluation_systems as _old_evaluation_systems,
)
from seek.reporting.scaling_stats import finite
from seek.reporting.scaling_style import (
    MODEL_COLORS,
    MODEL_MARKERS,
    MODEL_ORDER,
    apply_training_exposure_axis,
    model_offset_x,
    plot_with_ci,
    save_figure,
    style_axes,
)

FUTURE_METRICS_V6 = (
    ("auroc", "AUROC", .5, 1.0),
    ("auprc", "AUPRC", 0.0, 1.0),
    ("brier_skill_score", "Brier skill", None, None),
    ("brier_score", "Brier score", 0.0, None),
    ("expected_calibration_error", "ECE", 0.0, None),
)


def _record(root: Path, key: str, title: str, ci_note: str, fig: Any, **extra: Any) -> dict[str, Any]:
    png, pdf = save_figure(fig, root, key)
    return {"key": key, "title": title, "png": png, "pdf": pdf, "ci_note": ci_note, **extra}


def _plot_token_loss(frame: Any, token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], root: Path, *, models: Sequence[str], key: str, title: str) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl

    current = frame.filter((pl.col("evaluation_type") == "token_loss") & (pl.col("metric") == "overall_nll"))
    if current.height == 0:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    any_rows = False
    for model in models:
        rows = current.filter(pl.col("model_label") == model).sort("exposure_fraction").to_dicts()
        if not rows:
            continue
        any_rows = True
        cis = [token_ci.get((str(row["run_name"]), int(row["artifact_step"]), "overall_nll")) for row in rows]
        exposure = [100 * float(row["exposure_fraction"]) for row in rows]
        plot_with_ci(
            ax,
            x=model_offset_x(exposure, model),
            y=[float(row["estimate"]) for row in rows],
            lower=[None if ci is None else finite(ci.get("ci_lower")) for ci in cis],
            upper=[None if ci is None else finite(ci.get("ci_upper")) for ci in cis],
            color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model,
            capsize=0,
        )
    if not any_rows:
        plt.close(fig); return None
    ax.set_ylabel("Held-out NLL")
    ax.set_title(title)
    apply_training_exposure_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(root, key, title, "95% packed-window bootstrap CIs. Small model-specific x offsets are display-only and keep overlapping capless CI lines visible at common scientific exposure checkpoints.", fig)


def nll_learning(frame: Any, token_ci: Mapping[tuple[str, int, str], Mapping[str, Any]], root: Path) -> dict[str, Any] | None:
    primary = _plot_token_loss(frame, token_ci, root, models=MODEL_ORDER, key="core/01_heldout_nll_learning", title="Held-out token loss vs training exposure")
    alternate = _plot_token_loss(frame, token_ci, root, models=MODEL_ORDER[1:], key="core/01_heldout_nll_learning_no_t", title="Held-out token loss vs training exposure (SEEK-S/M/L)")
    if primary is not None and alternate is not None:
        primary["alternates"] = [{"label": "without SEEK-T", "png": alternate["png"], "pdf": alternate["pdf"]}]
    return primary


def _training_loss_plot(rows: list[dict[str, Any]], root: Path, *, models: Sequence[str], key: str, title: str) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    any_rows = False
    for model in models:
        current = sorted([row for row in rows if row["model_label"] == model], key=lambda row: row["step"])
        if not current:
            continue
        any_rows = True
        x = np.asarray(model_offset_x([float(row["exposure_percent"]) for row in current], model), dtype=float)
        y = np.asarray([float(row["train_loss"]) for row in current], dtype=float)
        ax.plot(x, y, color=MODEL_COLORS[model], alpha=.16, linewidth=.75)
        window = min(5, len(y))
        if window > 1:
            smooth = np.convolve(y, np.ones(window) / window, mode="valid")
            smooth_x = x[window - 1:]
        else:
            smooth, smooth_x = y, x
        ax.plot(smooth_x, smooth, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], markevery=max(1, len(smooth)//8), linewidth=2, markersize=4, label=model)
    if not any_rows:
        plt.close(fig); return None
    ax.set_ylabel("Training NLL")
    ax.set_title(title)
    ax.set_ylim(.45, 2.05)
    apply_training_exposure_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _record(root, key, title, "Trainer metrics.jsonl values; raw log windows are faint and a five-log moving average is emphasized. Model-specific x offsets follow the common multi-model training-exposure style. No inferential CI is attached to stochastic optimization minibatches.", fig)


def training_loss_figure(rows: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    primary = _training_loss_plot(rows, root, models=MODEL_ORDER, key="core/01b_training_nll_learning", title="Training loss vs training exposure")
    alternate = _training_loss_plot(rows, root, models=MODEL_ORDER[1:], key="core/01b_training_nll_learning_no_t", title="Training loss vs training exposure (SEEK-S/M/L)")
    if primary is not None and alternate is not None:
        primary["alternates"] = [{"label": "without SEEK-T", "png": alternate["png"], "pdf": alternate["pdf"]}]
    return primary


def _history_effects_figure(effects: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not effects:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), sharex=True)
    for panel_index, (ax, effect) in enumerate(zip(axes.flat, HISTORY_EFFECTS, strict=True)):
        title, equation = HISTORY_EFFECTS[effect]
        for model in MODEL_ORDER:
            rows = sorted([row for row in effects if row.get("model_label") == model and row.get("effect_name") == effect], key=lambda row: float(row.get("exposure_fraction") or 0))
            if not rows:
                continue
            exposure = [100 * float(row["exposure_fraction"]) for row in rows]
            plot_with_ci(
                ax, x=model_offset_x(exposure, model), y=[float(row["effect"]) for row in rows],
                lower=[finite(row.get("ci_lower")) for row in rows], upper=[finite(row.get("ci_upper")) for row in rows],
                color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model, capsize=0,
            )
        ax.axhline(0, color="black", lw=.8)
        ax.set_title(f"({chr(65 + panel_index)}) {title}\n{equation}", fontsize=9.5)
        ax.set_ylabel("Clinical-token ΔNLL")
        apply_training_exposure_axis(ax, xlabel=panel_index >= 2)
        style_axes(ax)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Patient-history ablation effects", y=.985)
    fig.subplots_adjust(wspace=.18, hspace=.24, bottom=.11, top=.89)
    return _record(root, "history/05_history_effects", "Patient-history ablation effects", "Native paired-case 95% bootstrap CIs. Model-specific x offsets and capless CI lines follow the shared multi-model training-exposure style.", fig)


def _history_depth_figure(depth: list[dict[str, Any]], root: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    if not depth:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    full_means: list[tuple[str, float]] = []
    any_rows = False
    history_offsets = {"SEEK-T": -.18, "SEEK-S": -.06, "SEEK-M": .06, "SEEK-L": .18}
    for model in MODEL_ORDER:
        rows = [row for row in depth if row.get("model_label") == model]
        if not rows:
            continue
        exposures = sorted({float(row["exposure_fraction"]) for row in rows})
        nearest = min(exposures, key=lambda exposure: abs(exposure - .25))
        rows = [row for row in rows if abs(float(row["exposure_fraction"]) - nearest) < 1e-9]
        full_candidates = [row for row in rows if str(row.get("condition")) in {"true_history", "full_history"}]
        if full_candidates:
            value = finite(full_candidates[0].get("mean_prior_encounters_included"))
            if value is not None:
                full_means.append((model, value))
        prepared = []
        for row in rows:
            x = finite(row.get("mean_prior_encounters_included"))
            if x is None:
                x = finite(row.get("requested_prior_encounters"))
            if x is None or x > 10.5 or row.get("nll_penalty_vs_full") is None:
                continue
            prepared.append((float(x), row))
        prepared.sort(key=lambda item: item[0])
        if not prepared:
            continue
        any_rows = True
        offset = history_offsets[model]
        plot_with_ci(
            ax,
            x=[x + offset for x, _ in prepared],
            y=[float(row["nll_penalty_vs_full"]) for _, row in prepared],
            lower=[finite(row.get("penalty_ci_lower")) for _, row in prepared],
            upper=[finite(row.get("penalty_ci_upper")) for _, row in prepared],
            color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=model, capsize=0,
        )
    if not any_rows:
        plt.close(fig); return None
    ax.axhline(0, color="black", lw=.8)
    ax.set_xlim(-.7, 10.7)
    ax.set_xticks([0,1,3,5,10])
    ax.set_xlabel("Prior encounters retained")
    ax.set_ylabel("NLL(condition) − NLL(full history)")
    ax.set_title("History-depth response at matched ~25% exposure")
    style_axes(ax)
    ax.legend(frameon=False)
    if full_means:
        note = "Full history (not plotted): " + ", ".join(f"{model.removeprefix('SEEK-')} mean {value:.1f}" for model, value in full_means) + " prior encounters"
        ax.text(.02, .03, note, transform=ax.transAxes, fontsize=8, va="bottom", ha="left")
    fig.tight_layout()
    return _record(root, "history/06_history_depth_response", "History-depth response", "Native paired-case 95% bootstrap CIs. The plotted x-range stops at 10 prior encounters; full-history points are summarized in-figure by their measured mean prior-encounter counts rather than using a broken axis.", fig)


def history_figures(effects: list[dict[str, Any]], depth: list[dict[str, Any]], incremental: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    records = _old_history_figures(effects, depth, incremental, root)
    replacement = {
        "history/05_history_effects": _history_effects_figure(effects, root),
        "history/06_history_depth_response": _history_depth_figure(depth, root),
    }
    output = []
    seen = set()
    for record in records:
        key = str(record["key"])
        if key in replacement and replacement[key] is not None:
            output.append(replacement[key]); seen.add(key)
        else:
            output.append(record)
    for key, record in replacement.items():
        if record is not None and key not in seen:
            output.append(record)
    return output


def future_matrix(frame: Any, root: Path, matched_exposure: float, long_horizon: bool) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt
    import polars as pl
    from matplotlib.lines import Line2D

    future = _matched(frame.filter((pl.col("evaluation_type") == "shared_future_forecast") & (pl.col("probability_mode") == "end_to_end")), matched_exposure)
    if future.height == 0:
        return None
    outcomes = LONG_OUTCOMES if long_horizon else SHORT_OUTCOMES
    ylimits = {metric: _metric_ylim(future, metric, ymin, ymax) for metric, _, ymin, ymax in FUTURE_METRICS_V6}
    # Same physical figure size for long and short matrices so review-PDF pages
    # do not make the two otherwise identical designs appear inconsistently sized.
    fig, axes = plt.subplots(len(outcomes), len(FUTURE_METRICS_V6), figsize=(18.0, 12.2), squeeze=False)
    for row_index, definition in enumerate(outcomes):
        if long_horizon:
            outcome, row_label = definition; panel = "long_term_shared"
        else:
            panel, outcome, row_label = definition
        endpoint = future.filter((pl.col("panel") == panel) & (pl.col("outcome_name") == outcome))
        horizons = sorted(int(value) for value in endpoint.get_column("horizon_days").drop_nulls().unique())
        x = np.arange(len(horizons), dtype=float)
        for col_index, (metric, label, _, _) in enumerate(FUTURE_METRICS_V6):
            ax = axes[row_index, col_index]
            metric_frame = endpoint.filter(pl.col("metric") == metric)
            available = [model for model in MODEL_ORDER if metric_frame.filter(pl.col("model_label") == model).height]
            width = .82 / max(1, len(available))
            for model_index, model in enumerate(available):
                yy=[]; lo=[]; hi=[]
                for horizon in horizons:
                    q = metric_frame.filter((pl.col("model_label") == model) & (pl.col("horizon_days") == horizon))
                    yy.append(float(q.get_column("estimate")[0]) if q.height else np.nan)
                    lo.append(finite(q.get_column("ci_lower")[0]) if q.height else None)
                    hi.append(finite(q.get_column("ci_upper")[0]) if q.height else None)
                values = np.asarray(yy, dtype=float)
                low = np.asarray([np.nan if v is None else v for v in lo]); high = np.asarray([np.nan if v is None else v for v in hi])
                valid = np.isfinite(values) & np.isfinite(low) & np.isfinite(high)
                kwargs: dict[str, Any] = {}
                if bool(valid.any()):
                    kwargs["yerr"] = np.vstack([np.where(valid, values-low, 0), np.where(valid, high-values, 0)])
                    kwargs["capsize"] = 2.0
                ax.bar(x - .41 + width/2 + model_index*width, values, width=width, color=MODEL_COLORS[model], alpha=.88, **kwargs)
            if row_index == 0:
                ax.set_title(label, fontsize=10.5, weight="bold", pad=9)
            if col_index == 0:
                ax.set_ylabel(row_label, fontsize=9.5, weight="bold")
            ax.set_xticks(x, [f"{h//365}y" if long_horizon else f"{h}d" for h in horizons], fontsize=8)
            ymin, ymax = ylimits[metric]
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
            style_axes(ax)
    handles = [plt.Rectangle((0,0),1,1,color=MODEL_COLORS[m]) for m in MODEL_ORDER]
    fig.legend(handles, MODEL_ORDER, loc="lower center", ncol=4, frameon=False)
    title = "Long-horizon forecasting at matched training exposure" if long_horizon else "Short-horizon forecasting at matched training exposure"
    fig.suptitle(title, y=.995, fontsize=15, weight="bold")
    fig.tight_layout(rect=[.025,.05,1,.965], w_pad=1.15, h_pad=1.05)
    # The requested conceptual divider sits between Brier skill and raw Brier score.
    right = axes[0,2].get_position().x1; left = axes[0,3].get_position().x0; xpos=(right+left)/2
    fig.add_artist(Line2D([xpos,xpos],[.075,.94], transform=fig.transFigure, color="#B8B8B8", linewidth=1.0))
    coverage = future.filter(pl.col("metric") == "coverage_fraction")
    coverage_note = ""
    if coverage.height:
        parts=[]
        for model in MODEL_ORDER:
            vals=[float(v) for v in coverage.filter(pl.col("model_label")==model).get_column("estimate").drop_nulls().to_list()]
            if vals:
                parts.append(f"{model.removeprefix('SEEK-')} {100*min(vals):.1f}–{100*max(vals):.1f}%")
        if parts:
            coverage_note = " End-to-end trajectory coverage across the plotted endpoints: " + "; ".join(parts) + "."
    key = "future/08_long_horizon_metric_matrix" if long_horizon else "future/09_short_horizon_metric_matrix"
    return _record(root, key, title, "AUROC/AUPRC/Brier-skill/Brier/ECE CIs are recovered by the locked case bootstrap where retained case probabilities permit. Higher is better for AUROC, AUPRC, and Brier skill; lower is better for Brier score and ECE." + coverage_note, fig)


def _compact_path(source_path: str) -> Path | None:
    root = Path(str(source_path))
    for path in (root/"compact_rollouts.parquet", root/"scoring"/"compact_rollouts.parquet", root.parent/"scoring"/"compact_rollouts.parquet"):
        if path.exists(): return path
    if root.exists():
        matches=sorted(root.rglob("compact_rollouts.parquet"))
        if matches: return matches[0]
    return None


def _rollout_deviation_distributions(table: Any) -> dict[int, np.ndarray]:
    import polars as pl

    result: dict[int, list[np.ndarray]] = {n: [] for n in (1,2,4,8,16)}
    for panel in table.get_column("panel").drop_nulls().unique().to_list():
        p = table.filter(pl.col("panel") == panel).sort(["evaluation_case_id", "rollout_id"])
        if str(panel) == "long_term_shared":
            endpoints=[(outcome,h) for outcome,_ in LONG_OUTCOMES for h in (730,1825,3650)]
        else:
            outcomes=[outcome for p_name,outcome,_ in SHORT_OUTCOMES if p_name == str(panel)]
            endpoints=[(outcome,h) for outcome in outcomes for h in (30,60,90)]
        expressions=[]; aliases=[]
        for outcome,horizon in endpoints:
            column=f"first_{outcome}_days"
            if column not in p.columns: continue
            alias=f"p__{outcome}__{horizon}"
            expressions.append((pl.col(column).is_not_null() & (pl.col(column) <= float(horizon))).mean().alias(alias)); aliases.append(alias)
        if not expressions: continue
        full=p.group_by("evaluation_case_id").agg(expressions)
        for n in result:
            subset=p.filter(pl.col("rollout_id") < n).group_by("evaluation_case_id").agg(expressions)
            joined=subset.join(full, on="evaluation_case_id", how="inner", suffix="__32")
            for alias in aliases:
                vals=joined.select((pl.col(alias)-pl.col(alias+"__32")).abs().alias("d")).get_column("d").drop_nulls().to_numpy()
                if vals.size: result[n].append(vals.astype(float, copy=False))
    return {n: np.concatenate(parts) if parts else np.asarray([],dtype=float) for n,parts in result.items()}


def _violin_convergence(records: Mapping[str, Mapping[int,np.ndarray]], root: Path, *, key: str, ylim: tuple[float,float] | None) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    counts=(1,2,4,8,16); centers=np.arange(len(counts),dtype=float)
    offsets={"SEEK-T":-.27,"SEEK-S":-.09,"SEEK-M":.09,"SEEK-L":.27}
    fig,ax=plt.subplots(figsize=(9.0,5.6)); rng=np.random.default_rng(1729)
    for model in MODEL_ORDER:
        by_n=records.get(model) or {}; positions=[]; datasets=[]
        for i,n in enumerate(counts):
            values=np.asarray(by_n.get(n,[]),dtype=float); values=values[np.isfinite(values)]
            if values.size==0: continue
            if values.size>20000:
                values=values[rng.choice(values.size,size=20000,replace=False)]
            positions.append(centers[i]+offsets[model]); datasets.append(values)
        if not datasets: continue
        parts=ax.violinplot(datasets, positions=positions, widths=.16, showmeans=False, showmedians=True, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(MODEL_COLORS[model]); body.set_edgecolor(MODEL_COLORS[model]); body.set_alpha(.35)
        if "cmedians" in parts:
            parts["cmedians"].set_color(MODEL_COLORS[model]); parts["cmedians"].set_linewidth(1.5)
        ax.scatter(positions, [float(np.mean(v)) for v in datasets], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], s=22, label=model, zorder=3)
    ax.set_xticks(centers,[str(n) for n in counts]); ax.set_xlabel("Simulated trajectories per case")
    ax.set_ylabel("|probability(N) − probability(32)|")
    ax.set_title("Monte Carlo rollout convergence at matched training exposure")
    if ylim is not None: ax.set_ylim(*ylim)
    style_axes(ax); ax.legend(frameon=False,ncol=4); fig.tight_layout()
    return _record(root,key,"Monte Carlo rollout convergence","Violins show the distribution of absolute end-to-end probability deviation from the N=32 reference across frozen case/outcome/horizon combinations. N=32 is the reference and is therefore omitted. Dots mark means and violin center bars mark medians; no connecting lines are drawn. Rendering uses a deterministic maximum of 20,000 observations per violin only when the retained distribution is larger.",fig)


def rollout_convergence_figure(frame: Any, root: Path, matched_exposure: float) -> dict[str, Any] | None:
    import polars as pl

    future=_matched(frame.filter(pl.col("evaluation_type")=="shared_future_forecast"),matched_exposure)
    if future.height==0: return None
    sources=future.select(["model_label","source_path"]).drop_nulls().unique().to_dicts(); records={}
    for source in sources:
        model=str(source["model_label"]); path=_compact_path(str(source["source_path"]))
        if path is None: continue
        try: table=pl.read_parquet(path)
        except Exception: continue
        records[model]=_rollout_deviation_distributions(table)
    if not records: return None
    primary=_violin_convergence(records,root,key="future/09b_rollout_convergence",ylim=None)
    alternate=_violin_convergence(records,root,key="future/09b_rollout_convergence_y0_0p1",ylim=(0.0,.1))
    primary["alternates"]=[{"label":"y-axis 0–0.1","png":alternate["png"],"pdf":alternate["pdf"]}]
    return primary


def evaluation_systems(frame: Any, complete: set[tuple[str,int]], root: Path) -> list[dict[str,Any]]:
    records=_old_evaluation_systems(frame,complete,root)
    import matplotlib.pyplot as plt
    current=_completed_evaluation_records(frame,complete)
    replacements={}
    for metric,ylabel,key,title,scale in (
        ("wall_seconds","Cumulative evaluation wall time (h)","systems/12_evaluation_cumulative_wall","Cumulative evaluation wall time",1/3600),
        ("gpu_energy_kwh","Cumulative evaluation GPU energy (kWh)","systems/13_evaluation_cumulative_energy","Cumulative evaluation GPU energy",1),
    ):
        fig,ax=plt.subplots(figsize=(8.2,5.2))
        for model in MODEL_ORDER:
            rows=sorted([r for r in current if r["model_label"]==model],key=lambda r:r["exposure_fraction"])
            if not rows: continue
            exposure=[100*float(r["exposure_fraction"]) for r in rows]
            ax.plot(model_offset_x(exposure,model),np.cumsum([float(r[metric])*scale for r in rows]),marker=MODEL_MARKERS[model],color=MODEL_COLORS[model],lw=2,label=model,alpha=.86)
        ax.set_ylabel(ylabel); ax.set_title(title); apply_training_exposure_axis(ax); style_axes(ax); ax.legend(frameon=False); fig.tight_layout()
        replacements[key]=_record(root,key,title,"Completed checkpoints only; direct systems measurements. Model-specific x offsets follow the shared multi-model training-exposure style.",fig)
    return [replacements.get(str(record["key"]),record) for record in records]
