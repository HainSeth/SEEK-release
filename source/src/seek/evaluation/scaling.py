"""Cross-model SEEK scaling summaries using matched token exposure and parameter count."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.evaluation.contract import load_evaluation_contract
from seek.inference.artifacts import load_run_metadata, resolve_artifact, resolve_run_root


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _training_metadata(*, project_root: Path, run_name: str, selector: str) -> dict[str, Any]:
    run_root = resolve_run_root(project_root / "models" / "foundation", run_name)
    metadata = load_run_metadata(run_root)
    artifact = resolve_artifact(run_root, selector)
    state: dict[str, Any] = {}
    for filename in ("artifact_manifest.json", "trainer_state.json"):
        path = artifact.path / filename
        if path.exists():
            state.update(_json(path))
    return {
        "run_name": run_name,
        "run_identity": metadata.run_identity,
        "model_name": metadata.run_manifest.get("model_name"),
        "model_display_name": metadata.run_manifest.get("model_display_name"),
        "parameter_count": metadata.run_manifest.get("parameter_count"),
        "runtime_profile": metadata.run_manifest.get("runtime_profile"),
        "hardware": metadata.run_manifest.get("hardware") or metadata.run_manifest.get("hardware_summary"),
        "world_size": metadata.run_manifest.get("world_size"),
        "artifact_name": artifact.name,
        "artifact_step": artifact.step,
        "tokens_seen": state.get("tokens_seen"),
        "training_elapsed_seconds": state.get("cumulative_elapsed_seconds"),
    }


def _headline(root: Path, evaluation_type: str) -> dict[str, Any]:
    summary = _json(root / "summary.json")
    if evaluation_type == "token_loss":
        return {"overall_nll": summary.get("overall_mean_nll") or summary.get("overall_nll")}
    if evaluation_type == "encounter_completion":
        overall = summary.get("overall") or summary
        return {
            "end_to_end_macro_case_f1": overall.get("end_to_end_macro_case_f1"),
            "macro_task_score": overall.get("macro_task_score"),
            "usable_fraction": overall.get("usable_fraction"),
        }
    if evaluation_type == "forecast_calibration":
        try:
            import polars as pl
            rows = pl.read_parquet(root / "summary_rows.parquet").filter(
                (pl.col("probability_mode") == "end_to_end")
                & (pl.col("group_type") == "overall")
                & (pl.col("group_value") == "clinical_events")
            ).to_dicts()
            return {} if not rows else {
                "end_to_end_brier": rows[0].get("brier_score"),
                "end_to_end_brier_skill": rows[0].get("brier_skill_score"),
            }
        except Exception:
            return {}
    if evaluation_type == "history_utilization":
        try:
            import polars as pl
            rows = pl.read_parquet(root / "effect_summary.parquet").to_dicts()
            return {str(row["effect_name"]): row.get("effect") for row in rows}
        except Exception:
            return {}
    if evaluation_type.startswith("future_"):
        rows = summary.get("summary_rows") or []
        headline: dict[str, Any] = {}
        for row in rows:
            if row.get("probability_mode") != "end_to_end":
                continue
            group = str(row.get("group_type"))
            group_value = row.get("group_value")
            group_label = group if group_value in (None, "") else f"{group}_{group_value}"
            horizon = row.get("horizon_days")
            prefix = group_label if horizon is None else f"{group_label}_{horizon}d"
            if row.get("brier_score") is not None:
                headline[f"{prefix}_brier"] = row.get("brier_score")
            if row.get("brier_skill_score") is not None:
                headline[f"{prefix}_brier_skill"] = row.get("brier_skill_score")
            if row.get("auroc") is not None:
                headline[f"{prefix}_auroc"] = row.get("auroc")
            if row.get("auprc") is not None:
                headline[f"{prefix}_auprc"] = row.get("auprc")
        return headline
    return {}



def _scientific_contract_signature(contract: Mapping[str, Any]) -> dict[str, Any]:
    evaluation_type = str(contract.get("evaluation_type"))
    extra = contract.get("extra") or {}
    if evaluation_type == "token_loss":
        keys = ("split", "selection_mode")
    elif evaluation_type == "encounter_completion":
        keys = ("boundary_policy", "scored_event_types", "sampling")
    elif evaluation_type == "forecast_calibration":
        keys = ("event_universe_scope", "event_universe_identity", "probability_modes", "reliability_bins")
    elif evaluation_type == "history_utilization":
        keys = ("context_contract", "conditions", "resampling_unit")
    elif evaluation_type.startswith("future_"):
        keys = ("task", "sampling", "minimum_event_cases", "reliability_bins", "cohort_parameters", "next_time_bins")
    else:
        keys = tuple(sorted(extra))
    return {key: extra.get(key) for key in keys}

def summarize_scaling_evaluations(*, inputs: Sequence[Path], project_root: Path, labels: Sequence[str | None] | None = None) -> dict[str, Any]:
    if len(inputs) < 2:
        raise ValueError("Scaling comparison requires at least two evaluation artifacts")
    labels = list(labels or [None] * len(inputs))
    if len(labels) != len(inputs):
        raise ValueError("labels must align with inputs")
    rows: list[dict[str, Any]] = []
    baseline_contract = None
    for path, label in zip(inputs, labels, strict=True):
        root = Path(path).resolve()
        if root.is_file(): root = root.parent
        contract = load_evaluation_contract(root)
        if baseline_contract is None:
            baseline_contract = contract
        else:
            if contract.get("contract_version") != baseline_contract.get("contract_version"):
                raise ValueError("Evaluation contract versions differ")
            if contract.get("taxonomy_version") != baseline_contract.get("taxonomy_version"):
                raise ValueError("Taxonomy versions differ")
            ldata, rdata = baseline_contract.get("data") or {}, contract.get("data") or {}
            for key in ("vocabulary_sha256", "sample_identity", "cohort_identity", "context_identity"):
                if ldata.get(key) and rdata.get(key) and ldata.get(key) != rdata.get(key):
                    raise ValueError(f"Cross-model scaling requires identical {key}")
            if contract.get("evaluation_type") != baseline_contract.get("evaluation_type"):
                raise ValueError("Scaling inputs must have the same evaluation type")
            if _scientific_contract_signature(contract) != _scientific_contract_signature(baseline_contract):
                raise ValueError("Cross-model scaling requires identical task/inference metric contracts")
        model = contract.get("model") or {}
        run_name = str(model.get("run_name"))
        selector = str(model.get("artifact_name"))
        training = _training_metadata(project_root=project_root, run_name=run_name, selector=selector)
        rows.append({
            "label": label or f"{run_name}:{selector}",
            "evaluation_type": contract.get("evaluation_type"),
            "source_path": str(root),
            **training,
            **_headline(root, str(contract.get("evaluation_type"))),
        })
    return {
        "format_version": "seek-scaling-comparison-v1",
        "evaluation_type": rows[0]["evaluation_type"],
        "primary_exposure_axis": "tokens_seen",
        "secondary_scaling_axis": "parameter_count",
        "rows": rows,
    }


def write_scaling_summary(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    path = root / "scaling_summary.parquet"
    pl.DataFrame(result["rows"], infer_schema_length=None).write_parquet(path, compression="zstd", statistics=True)
    json_path = root / "summary.json"
    json_path.write_text(json.dumps(dict(result), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return {"scaling_summary": path, "summary_json": json_path}
