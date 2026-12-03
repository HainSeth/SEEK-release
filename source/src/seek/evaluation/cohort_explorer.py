"""Build a self-contained interactive HTML explorer for SEEK cohort comparisons."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


PROMPT_TAIL_LIMIT = 96

CATEGORY_LABELS = {
    "special": "Special",
    "time": "Time",
    "age_start": "Age / start year",
    "diagnosis": "Diagnosis",
    "medication": "Medication",
    "numeric_lab": "Lab",
    "quantile": "Lab quantile",
    "procedure": "Procedure",
    "encounter_start": "Encounter",
    "encounter_end": "Encounter",
    "department_specialty": "Specialty",
    "chief_complaint": "Chief complaint",
    "chief_complaint_body_location": "Body location",
    "sex": "Sex",
    "race": "Race",
    "timeline_start": "Timeline",
    "timeline_end": "Timeline",
    "death": "Death",
    "other": "Other",
}

_EVENT_PREFIX = {
    "diagnosis": "Diagnosis",
    "medication": "Medication",
    "numeric_lab": "Lab",
    "procedure": "Procedure",
    "encounter_start": "Encounter start",
    "encounter_end": "Encounter end",
    "department_specialty": "Specialty",
    "chief_complaint": "Chief complaint",
    "chief_complaint_body_location": "Body location",
    "sex": "Sex",
    "race": "Race",
    "age_start": "Age / start year",
    "timeline_start": "Timeline start",
    "timeline_end": "Timeline end",
    "death": "Death",
}


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _case_evaluation_root(cohort_root: Path, case_id: str) -> Path:
    # <step>/cohorts/<cohort>/encounter_completion -> <step>/<case>/encounter_completion
    checkpoint_root = cohort_root.parents[2]
    return checkpoint_root / case_id.replace(":", "_") / "encounter_completion"


def _project_root_from_report_path(path: Path) -> Path | None:
    for candidate in (path, *path.parents):
        if candidate.name == "reports":
            return candidate.parent
    return None


def _case_inference_root(
    *, project_root: Path, checkpoint: Mapping[str, Any], case_id: str
) -> Path:
    run_name = str(checkpoint.get("run_name") or "")
    artifact_name = str(checkpoint.get("artifact_name") or "")
    return (
        project_root
        / "reports"
        / "inference"
        / run_name
        / artifact_name
        / case_id.replace(":", "_")
    )


def _read_optional_parquet(
    path: Path, *, columns: tuple[str, ...] | None = None
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    import polars as pl

    frame = pl.read_parquet(path)
    if columns is not None:
        available = [column for column in columns if column in frame.columns]
        if available:
            frame = frame.select(available)
    return [_jsonable(dict(row)) for row in frame.iter_rows(named=True)]


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return _jsonable(value) if isinstance(value, dict) else {}


def _compact_code_key(code: str) -> str:
    """Normalize punctuation-insensitive clinical codes for metadata lookup."""

    text = str(code).strip()
    if "//" not in text:
        return text.upper()
    system, value = text.split("//", 1)
    if system in {"ICD10CM", "ATC", "CPT"}:
        value = re.sub(r"[^A-Za-z0-9|]", "", value).upper()
    return f"{system.upper()}//{value}"


def _load_code_descriptions(
    project_root: Path | None,
    *,
    run_name: str | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Load MEDS human-readable code metadata when the local project is available."""

    status: dict[str, Any] = {
        "human_readable_metadata": False,
        "metadata_path": None,
        "dataset_size": None,
    }
    if project_root is None or not run_name:
        return {}, status

    run_root = project_root / "models" / "foundation" / str(run_name)
    manifest = _read_optional_json(run_root / "run_manifest.json")
    size = manifest.get("size")
    if size is None:
        return {}, status
    size = str(size)
    status["dataset_size"] = size

    candidates = (
        project_root / "data" / "interim" / "meds" / size / "metadata" / "codes.parquet",
        project_root
        / "data"
        / "interim"
        / "meds_staging"
        / size
        / "input"
        / "code_metadata.parquet",
    )
    metadata_path = next((path for path in candidates if path.exists()), None)
    if metadata_path is None:
        return {}, status

    rows = _read_optional_parquet(metadata_path, columns=("code", "description"))
    lookup: dict[str, str] = {}
    for row in rows:
        code = row.get("code")
        description = row.get("description")
        if not code or not description:
            continue
        description = str(description).strip()
        if not description:
            continue
        code = str(code)
        lookup[code] = description
        lookup.setdefault(_compact_code_key(code), description)
    status.update(
        {
            "human_readable_metadata": bool(lookup),
            "metadata_path": str(metadata_path),
        }
    )
    return lookup, status


def _description_for_code(code: str, descriptions: Mapping[str, str]) -> str | None:
    if code in descriptions:
        return str(descriptions[code])
    return descriptions.get(_compact_code_key(code))


def _pretty_slug(value: str) -> str:
    return str(value).replace("_", " ").strip().title()


def _time_token_label(token: str) -> str:
    value = token.removeprefix("TIME//")
    replacements = {
        "m": " min",
        "h": " h",
        "d": " d",
        "w": " wk",
        "mo": " mo",
    }
    parts = value.split("-")

    def pretty(part: str) -> str:
        match = re.fullmatch(r"([0-9]+)(mo|[mhdw])", part)
        if not match:
            return part
        return f"{match.group(1)}{replacements[match.group(2)]}"

    if len(parts) == 2:
        return f"Time gap · {pretty(parts[0])}–{pretty(parts[1])}"
    return f"Time gap · {value}"


def _token_fallback_label(token: str, category: str) -> str:
    if token.startswith("TIME//"):
        return _time_token_label(token)
    if token.startswith("ENCOUNTER_START//"):
        return f"Encounter starts · {_pretty_slug(token.split('//')[-1])}"
    if token.startswith("ENCOUNTER_END//"):
        return f"Encounter ends · {_pretty_slug(token.split('//')[-1])}"
    if token.startswith("DEPARTMENT_SPECIALTY//"):
        return f"Specialty · {_pretty_slug(token.split('//')[-1])}"
    if token.startswith("CHIEF_COMPLAINT_BODY_LOCATION//"):
        return f"Body location · {_pretty_slug(token.split('//')[-1])}"
    if token.startswith("SEX//"):
        return f"Sex · {_pretty_slug(token.split('//')[-1])}"
    if token.startswith("RACE//"):
        return f"Race · {_pretty_slug(token.split('//')[-1])}"
    if token.startswith("AGEBIN_STARTYEARBIN//"):
        suffix = token.split("//", 1)[1].replace(",", " · timeline start ")
        return f"Age / start year · {suffix}"
    if token.startswith("ICD10CM//"):
        return f"Diagnosis token · {token.split('//')[-1]}"
    if token.startswith("ATC//"):
        return f"Medication token · {token.split('//')[-1]}"
    if token.startswith("LOINC//"):
        return f"Lab · {token.split('//')[-1]}"
    if token.startswith("CPT//"):
        return f"Procedure · {token.split('//')[-1]}"
    if token.startswith("CHIEF_COMPLAINT//"):
        return f"Chief complaint · {token.split('//')[-1]}"
    if re.fullmatch(r"Q(?:10|[1-9])", token):
        return f"Lab quantile · {token}"
    special = {
        "[TIMELINE_START]": "Timeline starts",
        "[TIMELINE_END]": "Timeline ends",
        "[DEATH]": "Death",
        "[UNK]": "Unknown token",
        "[PAD]": "Padding",
        "[PATIENT_SEPARATOR]": "Patient separator",
    }
    if token in special:
        return special[token]
    return f"{CATEGORY_LABELS.get(category, _pretty_slug(category))} · {token}"


def _human_event_label(
    event_type: str,
    code: str,
    value: str | None,
    descriptions: Mapping[str, str],
) -> str:
    description = _description_for_code(code, descriptions)
    prefix = _EVENT_PREFIX.get(event_type, CATEGORY_LABELS.get(event_type, _pretty_slug(event_type)))
    if description:
        label = f"{prefix} · {description}"
    elif code.startswith("ENCOUNTER_START//"):
        label = f"Encounter starts · {_pretty_slug(code.split('//')[-1])}"
    elif code.startswith("ENCOUNTER_END//"):
        label = f"Encounter ends · {_pretty_slug(code.split('//')[-1])}"
    elif code.startswith("DEPARTMENT_SPECIALTY//"):
        label = f"Specialty · {_pretty_slug(code.split('//')[-1])}"
    elif code.startswith("CHIEF_COMPLAINT_BODY_LOCATION//"):
        label = f"Body location · {_pretty_slug(code.split('//')[-1])}"
    elif code in {"[TIMELINE_START]", "[TIMELINE_END]", "[DEATH]"}:
        label = _token_fallback_label(code, event_type)
    else:
        suffix = code.split("//", 1)[-1] if "//" in code else code
        label = f"{prefix} · {suffix}"
    if value:
        label = f"{label} · {value}"
    return label


def _enrich_events(
    rows: Sequence[Mapping[str, Any]], descriptions: Mapping[str, str]
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        row["human_label"] = _human_event_label(
            str(row.get("event_type") or "other"),
            str(row.get("code") or ""),
            None if row.get("value") is None else str(row.get("value")),
            descriptions,
        )
        enriched.append(row)
    return enriched


def _annotate_token_ids(
    token_ids: Sequence[int],
    *,
    vocabulary: Any,
    descriptions: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Decode token IDs and attach event-level human labels where possible."""

    records: list[dict[str, Any]] = []
    for index, token_id in enumerate(token_ids):
        token_id = int(token_id)
        token = vocabulary.token(token_id)
        category = vocabulary.category(token_id)
        records.append(
            {
                "sequence_index": index,
                "token_id": token_id,
                "token": token,
                "category": category,
                "human_label": _token_fallback_label(token, category),
                "event_type": None,
                "event_code": None,
                "event_part": None,
                "event_parts": None,
            }
        )

    try:
        from seek.inference.parsing import parse_timeline

        parsed = parse_timeline(token_ids, vocabulary=vocabulary, mode="continuation")
        for event in parsed.events:
            label = _human_event_label(
                event.event_type, event.code, event.value, descriptions
            )
            width = max(1, event.token_end_exclusive - event.token_start)
            for offset, index in enumerate(
                range(event.token_start, event.token_end_exclusive), start=1
            ):
                if not 0 <= index < len(records):
                    continue
                records[index].update(
                    {
                        "human_label": label,
                        "event_type": event.event_type,
                        "event_code": event.code,
                        "event_part": offset,
                        "event_parts": width,
                    }
                )
    except Exception:
        # The Explorer is a visualization layer. Missing optional parsing context
        # should not prevent the evaluation dashboard from being written.
        pass
    return records


def _event_span(row: Mapping[str, Any]) -> tuple[int | None, int | None]:
    start = row.get("generated_token_start", row.get("token_start"))
    end = row.get("generated_token_end_exclusive", row.get("token_end_exclusive"))
    try:
        return int(start), int(end)
    except (TypeError, ValueError):
        return None, None


def _enrich_rollout_tokens(
    token_rows: Sequence[Mapping[str, Any]],
    event_rows: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
) -> list[dict[str, Any]]:
    events_by_rollout: dict[int, list[dict[str, Any]]] = {}
    for event in _enrich_events(event_rows, descriptions):
        rollout_id = event.get("rollout_id")
        if rollout_id is None:
            continue
        events_by_rollout.setdefault(int(rollout_id), []).append(event)

    result: list[dict[str, Any]] = []
    for raw in token_rows:
        row = dict(raw)
        rollout_id = int(row.get("rollout_id", -1))
        index = int(row.get("generated_token_index", -1))
        token = str(row.get("token") or "")
        category = str(row.get("category") or "other")
        row["human_label"] = _token_fallback_label(token, category)
        row["event_type"] = None
        row["event_code"] = None
        for event in events_by_rollout.get(rollout_id, []):
            start, end = _event_span(event)
            if start is None or end is None or not (start <= index < end):
                continue
            row["human_label"] = event["human_label"]
            row["event_type"] = event.get("event_type")
            row["event_code"] = event.get("code")
            row["event_part"] = index - start + 1
            row["event_parts"] = end - start
            break
        result.append(row)
    return result


def _load_vocabulary(
    project_root: Path | None, *, run_name: str | None
) -> Any | None:
    if project_root is None or not run_name:
        return None
    path = project_root / "models" / "foundation" / str(run_name) / "vocabulary.parquet"
    if not path.exists():
        return None
    try:
        from seek.inference.vocabulary import SeekVocabulary

        return SeekVocabulary.from_parquet(path)
    except Exception:
        return None


def build_explorer_payload(
    result: Mapping[str, Any],
    *,
    token_loss_comparison: Mapping[str, Any] | None = None,
    history_ablation_comparison: Mapping[str, Any] | None = None,
    forecast_calibration_comparison: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect comparison data plus optional per-case rollout/event detail."""

    case_rows = list(result.get("case_checkpoint_metrics", []))
    hard_rows = list(result.get("hard_cases", []))
    hard_by_case = {
        str(row["evaluation_case_id"]): dict(row) for row in hard_rows
    }
    case_ids = sorted({str(row["evaluation_case_id"]) for row in case_rows})
    cases: dict[str, dict[str, Any]] = {}
    for case_id in case_ids:
        checkpoint_rows = [
            dict(row)
            for row in case_rows
            if str(row["evaluation_case_id"]) == case_id
        ]
        exemplar = checkpoint_rows[0]
        cases[case_id] = {
            "evaluation_case_id": case_id,
            "encounter_type": exemplar.get("encounter_type"),
            "target_length_bin": exemplar.get("target_length_bin"),
            "stratum": exemplar.get("stratum"),
            "hardness": hard_by_case.get(case_id, {}),
            "checkpoints": checkpoint_rows,
            "observed_events": [],
            "rollouts": {},
            "parsed_events": {},
            "event_prevalence": {},
            "case_summaries": {},
            "case_record": {},
            "prompt_tail": [],
            "prompt_token_count": None,
            "prompt_tail_start_index": None,
            "observed_target_tokens": [],
            "rollout_tokens": {},
        }

    inputs = list(result.get("summary", {}).get("inputs", []))
    first_root = Path(str(inputs[0]["root"])) if inputs else None
    project_root = (
        _project_root_from_report_path(first_root) if first_root is not None else None
    )
    first_run_name = str(inputs[0].get("run_name") or "") if inputs else None
    descriptions, metadata_status = _load_code_descriptions(
        project_root, run_name=first_run_name
    )
    vocabulary = _load_vocabulary(project_root, run_name=first_run_name)

    # Per-case files are optional: the overview remains usable if case-level
    # evaluation or raw inference artifacts were intentionally not retained.
    for checkpoint_index, checkpoint in enumerate(inputs):
        label = str(checkpoint["label"])
        cohort_root = Path(str(checkpoint["root"]))
        if not cohort_root.exists():
            continue
        for case_id, case in cases.items():
            case_root = _case_evaluation_root(cohort_root, case_id)
            if not case_root.exists():
                continue
            summary = _read_optional_json(case_root / "summary.json")
            if summary:
                case["case_summaries"][label] = summary
            observed = _enrich_events(
                _read_optional_parquet(
                    case_root / "observed_events.parquet",
                    columns=("event_type", "code", "value", "is_valid"),
                ),
                descriptions,
            )
            if observed and not case["observed_events"]:
                case["observed_events"] = observed
            boundaries = _read_optional_parquet(
                case_root / "rollout_boundaries.parquet",
                columns=(
                    "rollout_id",
                    "seed",
                    "evaluation_usable",
                    "evaluation_stop_reason",
                    "evaluated_token_count",
                    "tokens_discarded_after_boundary",
                ),
            )
            metrics = _read_optional_parquet(
                case_root / "rollout_metrics.parquet",
                columns=(
                    "rollout_id",
                    "observed_events",
                    "predicted_events",
                    "true_positives",
                    "false_positives",
                    "false_negatives",
                    "precision",
                    "recall",
                    "f1",
                    "exact_set_match",
                ),
            )
            metric_by_rollout = {
                int(row["rollout_id"]): row
                for row in metrics
                if row.get("rollout_id") is not None
            }
            merged_rollouts: list[dict[str, Any]] = []
            for boundary in boundaries:
                rollout_id = int(boundary.get("rollout_id", -1))
                merged = dict(boundary)
                merged.update(metric_by_rollout.get(rollout_id, {}))
                merged_rollouts.append(merged)
            case["rollouts"][label] = merged_rollouts

            parsed_events = _enrich_events(
                _read_optional_parquet(
                    case_root / "parsed_events.parquet",
                    columns=(
                        "rollout_id",
                        "event_type",
                        "code",
                        "value",
                        "is_valid",
                        "token_start",
                        "token_end_exclusive",
                        "generated_token_start",
                        "generated_token_end_exclusive",
                        "elapsed_lower_seconds",
                        "elapsed_upper_seconds",
                        "elapsed_representative_seconds",
                    ),
                ),
                descriptions,
            )
            case["parsed_events"][label] = parsed_events
            case["event_prevalence"][label] = _enrich_events(
                _read_optional_parquet(
                    case_root / "event_prevalence.parquet",
                    columns=(
                        "event_type",
                        "code",
                        "value",
                        "rollouts",
                        "rollout_probability",
                        "observed",
                    ),
                ),
                descriptions,
            )

            if project_root is None:
                continue
            inference_root = _case_inference_root(
                project_root=project_root,
                checkpoint=checkpoint,
                case_id=case_id,
            )
            if not inference_root.exists():
                continue

            raw_token_rows = _read_optional_parquet(
                inference_root / "rollout_tokens.parquet",
                columns=(
                    "rollout_id",
                    "generated_token_index",
                    "token_id",
                    "token",
                    "category",
                    "log_probability",
                ),
            )
            case["rollout_tokens"][label] = _enrich_rollout_tokens(
                raw_token_rows, parsed_events, descriptions
            )

            if checkpoint_index != 0 or case["case_record"]:
                continue
            case_records = _read_optional_parquet(inference_root / "case.parquet")
            if not case_records:
                continue
            raw_case = dict(case_records[0])
            case["case_record"] = {
                key: raw_case.get(key)
                for key in (
                    "subject_id",
                    "split",
                    "encounter_index",
                    "encounter_type",
                    "encounter_id",
                    "cutoff_time",
                    "target_end_time",
                    "timeline_start_time",
                    "timeline_end_time",
                )
            }
            prompt_ids = [int(value) for value in raw_case.get("prompt_token_ids", [])]
            target_ids = [
                int(value) for value in raw_case.get("observed_target_token_ids", [])
            ]
            case["prompt_token_count"] = len(prompt_ids)
            if vocabulary is not None and prompt_ids:
                prompt_annotated = _annotate_token_ids(
                    prompt_ids, vocabulary=vocabulary, descriptions=descriptions
                )
                prompt_tail = prompt_annotated[-PROMPT_TAIL_LIMIT:]
                case["prompt_tail"] = prompt_tail
                case["prompt_tail_start_index"] = (
                    prompt_tail[0]["sequence_index"] if prompt_tail else None
                )
            if vocabulary is not None and target_ids:
                combined = _annotate_token_ids(
                    [*prompt_ids, *target_ids],
                    vocabulary=vocabulary,
                    descriptions=descriptions,
                )
                target_start = len(prompt_ids)
                case["observed_target_tokens"] = [
                    {**row, "target_token_index": row["sequence_index"] - target_start}
                    for row in combined[target_start:]
                ]

    generation_available = any(
        any(case.get("rollout_tokens", {}).values()) for case in cases.values()
    )
    metadata_status.update(
        {
            "generation_replay_available": generation_available,
            "prompt_tail_limit": PROMPT_TAIL_LIMIT,
        }
    )

    return _jsonable(
        {
            "summary": result["summary"],
            "checkpoint_summary": result.get("checkpoint_summary", []),
            "checkpoint_bootstrap": result.get("checkpoint_bootstrap", []),
            "paired_checkpoint_deltas": result.get("paired_checkpoint_deltas", []),
            "stratum_summary": result.get("stratum_summary", []),
            "hard_cases": hard_rows,
            "explorer_metadata": metadata_status,
            "category_labels": CATEGORY_LABELS,
            "token_loss": (
                None if token_loss_comparison is None else _jsonable(dict(token_loss_comparison))
            ),
            "history_ablation": (
                None
                if history_ablation_comparison is None
                else _jsonable(dict(history_ablation_comparison))
            ),
            "forecast_calibration": (
                None
                if forecast_calibration_comparison is None
                else _jsonable(dict(forecast_calibration_comparison))
            ),
            "cases": cases,
        }
    )


def _render_html(payload: Mapping[str, Any]) -> str:
    data_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str)
    data_json = data_json.replace("</", "<\\/")
    title = html.escape(
        f"SEEK Explorer: {payload.get('summary', {}).get('cohort_name', 'cohort')}"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  color-scheme: light dark;
  --bg:#f3f5f9; --panel:#ffffff; --panel-2:#f8fafc; --text:#172033;
  --muted:#687386; --border:#d8dee8; --accent:#3157d5; --bad:#b42318;
  --good:#067647; --shadow:0 1px 2px rgba(16,24,40,.04);
  --encounter:#f59e0b; --specialty:#f97316; --complaint:#a855f7;
  --diagnosis:#14b8a6; --medication:#ef5d62; --lab:#db3ea7;
  --procedure:#3584e4; --time:#94a3b8; --demographic:#6366f1;
  --special:#64748b; --other:#7c8aa0;
  --role-packing:#94a3b8; --role-sequence:#f59e0b; --role-temporal:#7c8aa0;
  --role-demographic:#6366f1; --role-context:#a855f7; --role-clinical:#0f9f8f;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg:#0c1320; --panel:#141e2d; --panel-2:#101927; --text:#edf2f7;
    --muted:#9ba8bb; --border:#2f3b4f; --accent:#7da2ff; --bad:#ff8a80;
    --good:#55d6a6; --shadow:none;
  }}
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); }}
header {{ padding:24px 30px 14px; max-width:1680px; margin:auto; }}
h1 {{ margin:0 0 4px; font-size:26px; letter-spacing:-.02em; }}
.subtitle {{ color:var(--muted); font-size:14px; }}
main {{ padding:0 30px 36px; display:grid; gap:16px; max-width:1680px; margin:auto; }}
.panel {{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; box-shadow:var(--shadow); overflow:auto; }}
.metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }}
.metric {{ border:1px solid var(--border); border-radius:11px; padding:11px 12px; background:var(--panel-2); }}
.metric .value {{ font-size:22px; font-weight:700; letter-spacing:-.02em; }}
.metric .label {{ font-size:12px; color:var(--muted); margin-top:2px; }}
.grid2 {{ display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:16px; }}
@media(max-width:980px) {{ .grid2 {{ grid-template-columns:1fr; }} header,main {{ padding-left:14px; padding-right:14px; }} }}
.controls {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }}
input,select,button {{ padding:7px 10px; border:1px solid var(--border); border-radius:8px; background:var(--panel); color:var(--text); font:inherit; }}
button {{ cursor:pointer; }} button:hover {{ border-color:var(--accent); }} button.primary {{ background:var(--accent); color:white; border-color:var(--accent); }}
button:disabled {{ cursor:not-allowed; opacity:.5; }}
.tabs {{ display:flex; gap:6px; margin-top:14px; }} .tab {{ border-radius:999px; padding:7px 12px; }} .tab.active {{ background:var(--accent); color:white; border-color:var(--accent); }}
.view {{ display:none; }} .view.active {{ display:grid; gap:16px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }} th,td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--border); white-space:nowrap; }} th {{ position:sticky; top:0; background:var(--panel); z-index:1; color:var(--muted); font-weight:600; }}
tr.clickable {{ cursor:pointer; }} tr.clickable:hover, tr.selected {{ background:color-mix(in srgb,var(--accent) 9%,transparent); }}
.bad {{ color:var(--bad); font-weight:600; }} .good {{ color:var(--good); font-weight:600; }} .muted {{ color:var(--muted); }}
.chips {{ display:flex; flex-wrap:wrap; gap:7px; }}
.chip {{ border:1px solid var(--border); border-radius:999px; padding:5px 9px; font-size:12px; background:var(--panel-2); }}
.section-title {{ margin:0 0 10px; font-size:17px; }} .section-note {{ color:var(--muted); font-size:12px; margin:-4px 0 10px; }}
.case-title {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; overflow-wrap:anywhere; }}
.legend {{ display:flex; flex-wrap:wrap; gap:7px; margin-top:12px; }} .legend-item {{ display:flex; gap:6px; align-items:center; font-size:12px; color:var(--muted); }} .legend-dot {{ width:10px; height:10px; border-radius:3px; background:var(--family); }}
.event-card {{ display:inline-flex; flex-direction:column; gap:1px; border-left:5px solid var(--family); border-radius:9px; padding:7px 9px; background:color-mix(in srgb,var(--family) 10%,var(--panel)); min-width:120px; max-width:330px; }}
.event-card .human {{ font-size:12px; font-weight:650; }} .event-card .raw {{ font-size:10px; color:var(--muted); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; overflow-wrap:anywhere; }}
.token-flow {{ display:flex; flex-wrap:wrap; gap:5px; align-items:stretch; }}
.token-card {{ --family:var(--other); border:1px solid color-mix(in srgb,var(--family) 48%,var(--border)); border-top:5px solid var(--family); border-radius:8px; padding:6px 7px; min-width:90px; max-width:230px; background:color-mix(in srgb,var(--family) 8%,var(--panel)); }}
.token-card.current {{ outline:2px solid var(--accent); outline-offset:2px; transform:translateY(-1px); }}
.token-card .human {{ font-size:11px; font-weight:650; line-height:1.25; }} .token-card .raw {{ font-size:9px; color:var(--muted); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; margin-top:3px; overflow-wrap:anywhere; }}
.token-ribbon {{ display:flex; gap:3px; align-items:center; flex-wrap:wrap; padding:8px 0; }} .token-block {{ width:12px; height:25px; border-radius:3px; background:var(--family); opacity:.88; }} .token-block.prompt {{ opacity:.38; height:18px; }} .token-block.current {{ outline:3px solid var(--text); outline-offset:2px; opacity:1; height:31px; }}
.cutoff {{ width:3px; height:34px; background:var(--text); border-radius:3px; margin:0 5px; position:relative; }} .cutoff::after {{ content:'cutoff'; position:absolute; top:36px; left:50%; transform:translateX(-50%); font-size:9px; color:var(--muted); }}
.demo-process {{ display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-bottom:14px; }} .process-step {{ padding:10px; border:1px solid var(--border); border-radius:10px; background:var(--panel-2); font-size:12px; }} .process-step strong {{ display:block; margin-bottom:2px; }} @media(max-width:760px) {{ .demo-process {{ grid-template-columns:1fr 1fr; }} }}
.demo-current {{ border:1px solid var(--border); border-radius:12px; padding:13px; background:var(--panel-2); min-height:96px; }} .demo-current .big {{ font-size:18px; font-weight:700; margin:4px 0; }} .demo-current code {{ color:var(--muted); }}
.demo-slider {{ flex:1 1 260px; padding:0; }}
.timeline-header {{ display:flex; align-items:baseline; justify-content:space-between; gap:10px; }}
.prob-row {{ display:grid; grid-template-columns:minmax(220px,1fr) minmax(120px,260px) 64px; gap:10px; align-items:center; padding:6px 0; border-bottom:1px solid var(--border); }} .bar {{ height:10px; background:color-mix(in srgb,var(--border) 70%,transparent); border-radius:999px; overflow:hidden; }} .bar > span {{ display:block; height:100%; border-radius:999px; background:var(--family); }}
.loss-contrib-row {{ display:grid; grid-template-columns:minmax(150px,220px) minmax(180px,1fr) 82px; gap:10px; align-items:center; padding:7px 0; border-bottom:1px solid var(--border); }} .loss-track {{ height:12px; background:color-mix(in srgb,var(--border) 65%,transparent); border-radius:999px; position:relative; overflow:hidden; }} .loss-track::after {{ content:''; position:absolute; left:50%; top:0; bottom:0; width:1px; background:var(--muted); opacity:.5; }} .loss-fill {{ position:absolute; top:1px; bottom:1px; border-radius:999px; background:var(--accent); }}
.chart-svg {{ width:100%; height:280px; }} .chart-legend {{ display:flex; flex-wrap:wrap; gap:12px; margin-top:4px; font-size:12px; color:var(--muted); }} .chart-key {{ display:flex; align-items:center; gap:5px; }} .chart-swatch {{ width:16px; height:3px; border-radius:4px; }}
.fam-encounter_start,.fam-encounter_end {{ --family:var(--encounter); }} .fam-department_specialty {{ --family:var(--specialty); }} .fam-chief_complaint,.fam-chief_complaint_body_location {{ --family:var(--complaint); }} .fam-diagnosis {{ --family:var(--diagnosis); }} .fam-medication {{ --family:var(--medication); }} .fam-numeric_lab,.fam-quantile {{ --family:var(--lab); }} .fam-procedure {{ --family:var(--procedure); }} .fam-time {{ --family:var(--time); }} .fam-sex,.fam-race,.fam-age_start {{ --family:var(--demographic); }} .fam-special,.fam-timeline_start,.fam-timeline_end,.fam-death {{ --family:var(--special); }} .fam-other {{ --family:var(--other); }}
.role-packing {{ --family:var(--role-packing); }} .role-sequence_structure {{ --family:var(--role-sequence); }} .role-temporal_structure {{ --family:var(--role-temporal); }} .role-demographics {{ --family:var(--role-demographic); }} .role-encounter_context {{ --family:var(--role-context); }} .role-clinical_content {{ --family:var(--role-clinical); }} .role-other {{ --family:var(--other); }}
</style>
</head>
<body>
<header>
  <h1>SEEK Explorer</h1>
  <div class="subtitle" id="subtitle"></div>
  <div class="tabs"><button class="tab active" data-view="overviewView">Evaluation explorer</button><button class="tab" data-view="lossView">Loss decomposition</button><button class="tab" data-view="historyView">History utilization</button><button class="tab" data-view="forecastView">Forecast calibration</button><button class="tab" data-view="demoView">Generation demo</button></div>
  <div class="controls" style="margin:12px 0 0"><label class="muted">Color sequence by <select id="colorMode"><option value="family">Clinical event family</option><option value="role">Evaluation role</option></select></label></div>
  <div class="legend" id="tokenLegend"></div>
</header>
<main>
<div class="view active" id="overviewView">
<section class="panel"><div class="metrics" id="overviewMetrics"></div></section>
<section class="grid2">
  <div class="panel"><h2 class="section-title">Learning curve</h2><div class="section-note">Case-bootstrap 95% CIs; axis zoomed to the observed range.</div><div id="learningChart"></div></div>
  <div class="panel"><h2 class="section-title">Structural completion</h2><div class="section-note">Usable encounter completions and typed closure accuracy.</div><div id="completionChart"></div></div>
</section>
<section class="panel">
  <h2 class="section-title">Case explorer</h2>
  <div class="controls">
    <input id="caseSearch" placeholder="Search case ID">
    <select id="encounterFilter"><option value="">All encounter types</option></select>
    <select id="lengthFilter"><option value="">All target lengths</option></select>
    <select id="caseSort"><option value="hardness">Hardest first</option><option value="task">Latest task score</option><option value="id">Case ID</option></select>
  </div>
  <div style="max-height:420px;overflow:auto"><table><thead><tr><th>Rank</th><th>Case</th><th>Stratum</th><th>Latest usable</th><th>Latest E2E</th><th>Latest task</th><th>Zero-usable checkpoints</th></tr></thead><tbody id="caseTable"></tbody></table></div>
</section>
<section class="panel" id="detailPanel" style="display:none">
  <div class="controls"><strong class="case-title" id="caseTitle"></strong><select id="checkpointSelect"></select><button id="openDemo" class="primary">Replay rollout</button></div>
  <div class="grid2">
    <div><h3>Checkpoint trajectory</h3><div id="caseTrajectory"></div></div>
    <div><h3>Observed hidden events</h3><div class="chips" id="observedEvents"></div></div>
  </div>
  <h3>Rollouts</h3>
  <div style="max-height:320px;overflow:auto"><table><thead><tr><th>ID</th><th>Seed</th><th>Usable</th><th>Stop</th><th>F1</th><th>Predicted events</th></tr></thead><tbody id="rolloutTable"></tbody></table></div>
  <h3>Selected rollout generated events</h3><div id="rolloutEvents"><span class="muted">Select a rollout.</span></div>
  <h3>Aggregate generated-event prevalence</h3>
  <div class="controls"><input id="eventSearch" placeholder="Filter event or human-readable name"><select id="observedFilter"><option value="">All generated events</option><option value="observed">Observed target events only</option><option value="novel">Generated non-target events only</option></select></div>
  <div id="eventPrevalence"></div>
</section>
</div>

<div class="view" id="lossView">
<section class="panel">
  <div class="timeline-header"><div><h2 class="section-title">Structure versus clinical information</h2><div class="section-note">Teacher-forced next-token loss on identical held-out packed windows. Lower NLL is better.</div></div><div class="case-title" id="lossSampleLabel"></div></div>
  <div class="metrics" id="lossMetrics"></div>
</section>
<section class="grid2">
  <div class="panel"><h2 class="section-title">Token-loss learning curve</h2><div class="section-note">Overall, structural scaffolding, clinical content, and encounter context.</div><div id="lossChart"></div></div>
  <div class="panel"><h2 class="section-title">Where improvement came from</h2><div class="section-note">Baseline → latest contribution to reduction in overall NLL. The center line is zero.</div><div id="lossContributions"></div></div>
</section>
<section class="grid2">
  <div class="panel">
    <h2 class="section-title">Clinical token families</h2>
    <div class="section-note">Latest checkpoint mean NLL, with the same clinical-content taxonomy used by the evaluator.</div>
    <div id="lossFamilies"></div>
  </div>
  <div class="panel">
    <h2 class="section-title">Structural share by interval</h2>
    <div class="section-note">Fraction of each NLL reduction attributable to structural scaffolding. Ratios are not clipped to 0–100%.</div>
    <div id="lossStructuralShares"></div>
  </div>
</section>
</div>

<div class="view" id="historyView">
<section class="panel">
  <div class="timeline-header"><div><h2 class="section-title">Patient-specific history utilization</h2><div class="section-note">The hidden clinical target is identical. Positive NLL penalty means removing or replacing the correct longitudinal history made prediction worse.</div></div><div class="case-title" id="historySampleLabel"></div></div>
  <div class="metrics" id="historyMetrics"></div>
</section>
<section class="grid2">
  <div class="panel"><h2 class="section-title">Distinct history effects across training</h2><div class="section-note">Separates useful correct-history gain, patient specificity, wrong-history interference, and long-range-history benefit.</div><div id="historyBenefitChart"></div></div>
  <div class="panel"><h2 class="section-title">Clinical NLL by context</h2><div class="section-note">Teacher-forced clinical target loss under each history condition.</div><div id="historyNllTable"></div></div>
</section>
<section class="grid2">
  <div class="panel"><h2 class="section-title">Clinical-family history effects</h2><div class="section-note">Latest checkpoint contrasts by diagnosis, medication, procedure, and lab families.</div><div id="historyFamilyTable"></div></div>
  <div class="panel"><h2 class="section-title">Checkpoint changes</h2><div class="section-note">Change in each explicit history effect between matched checkpoints.</div><div id="historyDeltaTable"></div></div>
</section>
<section class="panel"><h2 class="section-title">History-depth dose response</h2><div class="section-note">Clinical NLL as progressively more prior encounters are retained while the target scaffold remains fixed.</div><div id="historyDepthTable"></div></section>
</div>

<div class="view" id="forecastView">
<section class="panel">
  <div class="timeline-header"><div><h2 class="section-title">Monte Carlo forecast calibration</h2><div class="section-note">Brier score evaluates rollout frequencies as probabilities over the frozen observed-event universe. Lower is better.</div></div><div class="case-title" id="forecastUniverseLabel"></div></div>
  <div class="metrics" id="forecastMetrics"></div>
</section>
<section class="grid2">
  <div class="panel"><h2 class="section-title">Checkpoint calibration</h2><div class="section-note">End-to-end probabilities include failed rollouts as no-event outcomes; conditional probabilities use usable rollouts only.</div><div id="forecastTable"></div></div>
  <div class="panel"><h2 class="section-title">Paired checkpoint changes</h2><div class="section-note">Negative Δ Brier indicates improvement on the same cases and event universe.</div><div id="forecastDeltaTable"></div></div>
</section>
<section class="panel"><h2 class="section-title">Clinical-family calibration</h2><div id="forecastFamilyTable"></div></section>
</div>

<div class="view" id="demoView">
<section class="panel">
  <div class="timeline-header"><div><h2 class="section-title">Autoregressive rollout replay</h2><div class="section-note">Replay of the exact saved rollout. The browser is not rerunning the model.</div></div><div class="case-title" id="demoCaseTitle"></div></div>
  <div class="demo-process">
    <div class="process-step"><strong>1 · Context</strong>SEEK receives the patient history through the encounter cutoff.</div>
    <div class="process-step"><strong>2 · Predict</strong>The model produces a distribution over the next token.</div>
    <div class="process-step"><strong>3 · Sample + append</strong>One token is sampled and appended to the sequence.</div>
    <div class="process-step"><strong>4 · Repeat</strong>Generation continues until the strict encounter boundary or another stop condition.</div>
  </div>
  <div class="controls">
    <select id="demoCaseSelect"></select><select id="demoCheckpointSelect"></select><select id="demoRolloutSelect"></select>
    <button id="demoReset">Reset</button><button id="demoPrev">◀ Previous</button><button id="demoNext" class="primary">Next token ▶</button><button id="demoPlay">Play</button>
    <input class="demo-slider" id="demoSlider" type="range" min="0" max="0" value="0">
    <span id="demoCounter" class="muted"></span>
  </div>
  <div class="grid2">
    <div class="demo-current" id="demoCurrent"></div>
    <div class="demo-current"><strong>Rollout outcome</strong><div id="demoOutcome" style="margin-top:8px"></div></div>
  </div>
</section>
<section class="panel">
  <div class="timeline-header"><div><h2 class="section-title">Sequence</h2><div class="section-note" id="promptNote"></div></div><button id="toggleTruth">Reveal held-out target</button></div>
  <div id="demoRibbon"></div>
  <h3>Recent prompt context</h3><div class="token-flow" id="demoPrompt"></div>
  <h3>Generated continuation</h3><div class="token-flow" id="demoGenerated"></div>
  <div id="truthPanel" style="display:none"><h3>Observed held-out continuation</h3><div class="token-flow" id="demoTruth"></div></div>
</section>
</div>
</main>
<script>
const DATA={data_json};
const tokenLoss=DATA.token_loss||null;
const historyAblation=DATA.history_ablation||null;
const forecastCalibration=DATA.forecast_calibration||null;
const fmt=v=>v===null||v===undefined||Number.isNaN(Number(v))?'NA':Number(v).toFixed(3);
const pct=v=>v===null||v===undefined?'NA':(100*Number(v)).toFixed(1)+'%';
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const family=e=>String(e?.event_type||e?.category||'other');
function evaluationRole(e){{const token=String(e?.token||e?.code||''),category=family(e);if(token==='[PATIENT_SEPARATOR]'||token==='[PAD]')return'packing';if(token==='[TIMELINE_START]'||token==='[TIMELINE_END]'||category==='timeline_start'||category==='timeline_end')return'sequence_structure';if(token==='[DEATH]'||category==='death')return'clinical_content';if(category==='time')return'temporal_structure';if(['age_start','sex','race'].includes(category))return'demographics';if(['encounter_start','encounter_end'].includes(category))return'sequence_structure';if(['department_specialty','chief_complaint','chief_complaint_body_location'].includes(category))return'encounter_context';if(['diagnosis','medication','procedure','numeric_lab','quantile'].includes(category))return'clinical_content';return'other';}}
let tokenColorMode='family';
const familyClass=e=>tokenColorMode==='role'?'role-'+evaluationRole(e):'fam-'+family(e).replace(/[^A-Za-z0-9_]/g,'_');
const checkpoints=DATA.checkpoint_summary||[];
const latest=checkpoints[checkpoints.length-1]||{{}};
const cases=Object.values(DATA.cases||{{}});
const categoryColors={{encounter_start:'var(--encounter)',encounter_end:'var(--encounter)',department_specialty:'var(--specialty)',chief_complaint:'var(--complaint)',chief_complaint_body_location:'var(--complaint)',diagnosis:'var(--diagnosis)',medication:'var(--medication)',numeric_lab:'var(--lab)',quantile:'var(--lab)',procedure:'var(--procedure)',time:'var(--time)',sex:'var(--demographic)',race:'var(--demographic)',age_start:'var(--demographic)',special:'var(--special)',timeline_start:'var(--special)',timeline_end:'var(--special)',death:'var(--special)',other:'var(--other)'}};
const roleColors={{packing:'var(--role-packing)',sequence_structure:'var(--role-sequence)',temporal_structure:'var(--role-temporal)',demographics:'var(--role-demographic)',encounter_context:'var(--role-context)',clinical_content:'var(--role-clinical)',other:'var(--other)'}};
function renderTokenLegend(){{const familyEntries=[['encounter_start','Encounter'],['department_specialty','Specialty'],['chief_complaint','Chief complaint'],['diagnosis','Diagnosis'],['medication','Medication'],['numeric_lab','Lab'],['procedure','Procedure'],['time','Time'],['sex','Demographics']],roleEntries=[['packing','Packing'],['sequence_structure','Sequence structure'],['temporal_structure','Time structure'],['demographics','Demographics'],['encounter_context','Encounter context'],['clinical_content','Clinical content']];const entries=tokenColorMode==='role'?roleEntries:familyEntries,colors=tokenColorMode==='role'?roleColors:categoryColors;document.getElementById('tokenLegend').innerHTML=entries.map(([k,l])=>`<span class="legend-item"><span class="legend-dot" style="--family:${{colors[k]}}"></span>${{l}}</span>`).join('');}}
renderTokenLegend();
const meta=DATA.explorer_metadata||{{}};
document.getElementById('subtitle').textContent=`${{DATA.summary.cohort_name}} · ${{DATA.summary.cohort_cases}} cases · ${{DATA.summary.boundary_policy}} · ${{meta.human_readable_metadata?'human-readable MEDS labels':'code labels'}}`;
function metricCard(label,value,sub=''){{return `<div class="metric"><div class="value">${{value}}</div><div class="label">${{label}}${{sub?'<br>'+sub:''}}</div></div>`;}}
document.getElementById('overviewMetrics').innerHTML=[metricCard('Latest checkpoint',latest.label||'NA'),metricCard('Usable',pct(latest.usable_fraction)),metricCard('E2E macro F1',fmt(latest.end_to_end_macro_case_f1)),metricCard('Task score',fmt(latest.macro_task_score)),metricCard('Conditional micro F1',fmt(latest.micro_f1)),metricCard('Zero-usable cases',latest.cases_with_zero_usable_rollouts??'NA')].join('');
function ciFor(label,metric){{return (DATA.checkpoint_bootstrap||[]).find(r=>r.label===label&&r.metric===metric);}}
function chartColor(i){{return [`var(--diagnosis)`,`var(--procedure)`,`var(--medication)`][i%3];}}
function lineChart(target,series){{
 const el=document.getElementById(target),W=760,H=270,L=54,R=18,T=20,B=40;if(!checkpoints.length)return;
 const xs=checkpoints.map((d,i)=>Number(d.artifact_step??i));const xmin=Math.min(...xs),xmax=Math.max(...xs);const x=v=>L+(W-L-R)*(xmax===xmin?.5:(v-xmin)/(xmax-xmin));
 let values=[];series.forEach(s=>checkpoints.forEach(d=>{{const ci=ciFor(d.label,s.key);values.push(Number(d[s.key]));if(ci)values.push(Number(ci.ci_lower),Number(ci.ci_upper));}}));values=values.filter(Number.isFinite);let ymin=Math.max(0,Math.min(...values)-.04),ymax=Math.min(1,Math.max(...values)+.04);if(ymax-ymin<.14){{const mid=(ymax+ymin)/2;ymin=Math.max(0,mid-.07);ymax=Math.min(1,mid+.07);}}const y=v=>H-B-(H-T-B)*(Number(v)-ymin)/(ymax-ymin);
 let s=`<svg class="chart-svg" viewBox="0 0 ${{W}} ${{H}}" role="img">`;
 const ticks=5;for(let i=0;i<ticks;i++){{const v=ymin+(ymax-ymin)*i/(ticks-1);s+=`<line x1="${{L}}" y1="${{y(v)}}" x2="${{W-R}}" y2="${{y(v)}}" stroke="currentColor" opacity=".08"/><text x="${{L-8}}" y="${{y(v)+4}}" text-anchor="end" font-size="10" fill="currentColor" opacity=".7">${{v.toFixed(2)}}</text>`;}}
 s+=`<line x1="${{L}}" y1="${{H-B}}" x2="${{W-R}}" y2="${{H-B}}" stroke="currentColor" opacity=".3"/>`;
 series.forEach((ser,si)=>{{const color=chartColor(si);const pts=checkpoints.map((d,i)=>`${{x(xs[i])}},${{y(d[ser.key])}}`).join(' ');s+=`<polyline points="${{pts}}" fill="none" stroke="${{color}}" stroke-width="2.5"/>`;checkpoints.forEach((d,i)=>{{const ci=ciFor(d.label,ser.key);if(ci){{s+=`<line x1="${{x(xs[i])}}" y1="${{y(ci.ci_lower)}}" x2="${{x(xs[i])}}" y2="${{y(ci.ci_upper)}}" stroke="${{color}}" stroke-width="1.5"/><line x1="${{x(xs[i])-4}}" y1="${{y(ci.ci_lower)}}" x2="${{x(xs[i])+4}}" y2="${{y(ci.ci_lower)}}" stroke="${{color}}"/><line x1="${{x(xs[i])-4}}" y1="${{y(ci.ci_upper)}}" x2="${{x(xs[i])+4}}" y2="${{y(ci.ci_upper)}}" stroke="${{color}}"/>`;}}s+=`<circle cx="${{x(xs[i])}}" cy="${{y(d[ser.key])}}" r="4" fill="${{color}}"/>`;}});}});
 checkpoints.forEach((d,i)=>s+=`<text x="${{x(xs[i])}}" y="${{H-14}}" text-anchor="middle" font-size="10" fill="currentColor">${{d.artifact_step}}</text>`);s+='</svg><div class="chart-legend">'+series.map((z,i)=>`<span class="chart-key"><span class="chart-swatch" style="background:${{chartColor(i)}}"></span>${{z.label}}</span>`).join('')+'</div>';el.innerHTML=s;
}}
lineChart('learningChart',[{{key:'micro_f1',label:'Conditional micro F1'}},{{key:'end_to_end_macro_case_f1',label:'E2E macro F1'}},{{key:'macro_task_score',label:'Task score'}}]);
lineChart('completionChart',[{{key:'usable_fraction',label:'Usable fraction'}},{{key:'closure_accuracy',label:'Closure accuracy'}}]);

function lossCi(label,metric){{return (tokenLoss?.checkpoint_bootstrap||[]).find(r=>r.label===label&&r.metric===metric);}}
function lossChartColor(i){{return [`var(--accent)`,`var(--time)`,`var(--diagnosis)`,`var(--specialty)`][i%4];}}
function renderLossChart(){{
 if(!tokenLoss)return;const rows=tokenLoss.checkpoint_summary||[],el=document.getElementById('lossChart');if(!rows.length){{el.innerHTML='<span class="muted">No checkpoint loss data.</span>';return;}}
 const W=760,H=280,L=58,R=18,T=20,B=40;const xs=rows.map((d,i)=>Number(d.artifact_step??i)),xmin=Math.min(...xs),xmax=Math.max(...xs),x=v=>L+(W-L-R)*(xmax===xmin?.5:(v-xmin)/(xmax-xmin));
 const series=[['overall_nll','Overall'],['structural_nll','Structural'],['clinical_nll','Clinical'],['encounter_context_nll','Encounter context']];let vals=[];series.forEach(([key])=>rows.forEach(d=>{{if(Number.isFinite(Number(d[key])))vals.push(Number(d[key]));const ci=lossCi(d.label,key);if(ci)vals.push(Number(ci.ci_lower),Number(ci.ci_upper));}}));vals=vals.filter(Number.isFinite);let ymin=Math.min(...vals),ymax=Math.max(...vals);const span=Math.max(.08,ymax-ymin);ymin=Math.max(0,ymin-.12*span);ymax=ymax+.12*span;const y=v=>H-B-(H-T-B)*(Number(v)-ymin)/(ymax-ymin);
 let out=`<svg class="chart-svg" viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="Token loss by training checkpoint">`;for(let i=0;i<5;i++){{const v=ymin+(ymax-ymin)*i/4;out+=`<line x1="${{L}}" y1="${{y(v)}}" x2="${{W-R}}" y2="${{y(v)}}" stroke="currentColor" opacity=".08"/><text x="${{L-8}}" y="${{y(v)+4}}" text-anchor="end" font-size="10" fill="currentColor" opacity=".7">${{v.toFixed(2)}}</text>`;}}
 series.forEach(([key,label],si)=>{{const color=lossChartColor(si),pts=rows.filter(d=>Number.isFinite(Number(d[key]))).map((d,i)=>`${{x(Number(d.artifact_step??i))}},${{y(d[key])}}`).join(' ');out+=`<polyline points="${{pts}}" fill="none" stroke="${{color}}" stroke-width="2.5"/>`;rows.forEach((d,i)=>{{if(!Number.isFinite(Number(d[key])))return;const ci=lossCi(d.label,key);if(ci)out+=`<line x1="${{x(xs[i])}}" y1="${{y(ci.ci_lower)}}" x2="${{x(xs[i])}}" y2="${{y(ci.ci_upper)}}" stroke="${{color}}" stroke-width="1.4"/><line x1="${{x(xs[i])-4}}" y1="${{y(ci.ci_lower)}}" x2="${{x(xs[i])+4}}" y2="${{y(ci.ci_lower)}}" stroke="${{color}}"/><line x1="${{x(xs[i])-4}}" y1="${{y(ci.ci_upper)}}" x2="${{x(xs[i])+4}}" y2="${{y(ci.ci_upper)}}" stroke="${{color}}"/>`;out+=`<circle cx="${{x(xs[i])}}" cy="${{y(d[key])}}" r="4" fill="${{color}}"/>`;}});}});
 rows.forEach((d,i)=>out+=`<text x="${{x(xs[i])}}" y="${{H-14}}" text-anchor="middle" font-size="10" fill="currentColor">${{d.artifact_step}}</text>`);out+='</svg><div class="chart-legend">'+series.map(([k,l],i)=>`<span class="chart-key"><span class="chart-swatch" style="background:${{lossChartColor(i)}}"></span>${{l}}</span>`).join('')+'</div>';el.innerHTML=out;
}}
function renderLossView(){{
 if(!tokenLoss)return;const rows=tokenLoss.checkpoint_summary||[],latestLoss=rows[rows.length-1]||{{}},headline=tokenLoss.baseline_to_latest||{{}},share=headline.fraction_of_total_nll_improvement_from_structural_scaffolding;const shareCi=headline.structural_share_ci_lower!==null&&headline.structural_share_ci_lower!==undefined&&headline.structural_share_ci_upper!==null&&headline.structural_share_ci_upper!==undefined?`${{(100*Number(headline.structural_share_ci_lower)).toFixed(1)}}–${{(100*Number(headline.structural_share_ci_upper)).toFixed(1)}}% CI`:'';document.getElementById('lossMetrics').innerHTML=[metricCard('Latest checkpoint',latestLoss.label||'NA'),metricCard('Overall NLL',fmt(latestLoss.overall_nll)),metricCard('Structural NLL',fmt(latestLoss.structural_nll)),metricCard('Clinical NLL',fmt(latestLoss.clinical_nll)),metricCard('Structural share of improvement',share===null||share===undefined?'NA':(100*Number(share)).toFixed(1)+'%',shareCi)].join('');const sample=tokenLoss.token_loss_sample||{{}};document.getElementById('lossSampleLabel').textContent=sample.name?`${{sample.name}} · ${{String(sample.identity||'').slice(0,10)}}…`:'';renderLossChart();
 const contrib=(tokenLoss.role_changes||[]).filter(r=>r.comparison_kind==='baseline'&&r.to_label===tokenLoss.latest_label);const maxAbs=Math.max(...contrib.map(r=>Math.abs(Number(r.weighted_overall_nll_improvement||0))),1e-12);document.getElementById('lossContributions').innerHTML=contrib.map(r=>{{const v=Number(r.weighted_overall_nll_improvement||0),width=50*Math.abs(v)/maxAbs,left=v>=0?50:50-width;return `<div class="loss-contrib-row"><div>${{esc(String(r.role).replaceAll('_',' '))}}</div><div class="loss-track"><span class="loss-fill" style="left:${{left}}%;width:${{width}}%"></span></div><div>${{v>=0?'+':''}}${{v.toFixed(4)}}</div></div>`;}}).join('')||'<span class="muted">Contribution data unavailable.</span>';
 const familyNames=['diagnosis','medication','procedure','numeric_lab','quantile'];const families=(tokenLoss.family_checkpoint_summary||[]).filter(r=>r.label===tokenLoss.latest_label&&familyNames.includes(r.family));document.getElementById('lossFamilies').innerHTML=families.length?'<table><thead><tr><th>Family</th><th>Target fraction</th><th>Mean NLL</th><th>Perplexity</th></tr></thead><tbody>'+families.map(r=>`<tr><td>${{esc(String(r.family).replaceAll('_',' '))}}</td><td>${{pct(r.target_fraction)}}</td><td>${{fmt(r.mean_nll)}}</td><td>${{fmt(r.perplexity)}}</td></tr>`).join('')+'</tbody></table>':'<span class="muted">Clinical family loss data unavailable.</span>';
 const shares=tokenLoss.structural_share_bootstrap||[];document.getElementById('lossStructuralShares').innerHTML=shares.length?'<table><thead><tr><th>Comparison</th><th>Scope</th><th>Structural share</th><th>95% CI</th></tr></thead><tbody>'+shares.map(r=>{{const estimate=r.estimate===null||r.estimate===undefined?'NA':(100*Number(r.estimate)).toFixed(1)+'%',ci=r.ci_lower===null||r.ci_lower===undefined||r.ci_upper===null||r.ci_upper===undefined?'NA':(100*Number(r.ci_lower)).toFixed(1)+'–'+(100*Number(r.ci_upper)).toFixed(1)+'%';return `<tr><td>${{esc(r.from_label)}} → ${{esc(r.to_label)}}</td><td>${{esc(r.comparison_scope)}}</td><td>${{estimate}}</td><td>${{ci}}</td></tr>`;}}).join('')+'</tbody></table>':'<span class="muted">Interval attribution requires window-level bootstrap data.</span>';
}}
if(!tokenLoss){{const lossTab=document.querySelector('[data-view="lossView"]');if(lossTab)lossTab.style.display='none';}}
const encounter=[...new Set(cases.map(c=>c.encounter_type).filter(Boolean))].sort();const lengths=[...new Set(cases.map(c=>c.target_length_bin).filter(Boolean))].sort();
for(const v of encounter)document.getElementById('encounterFilter').insertAdjacentHTML('beforeend',`<option>${{v}}</option>`);for(const v of lengths)document.getElementById('lengthFilter').insertAdjacentHTML('beforeend',`<option>${{v}}</option>`);
function latestRow(c){{return c.checkpoints[c.checkpoints.length-1]||{{}};}}
let selectedCase=null,selectedRolloutId=null;
function renderCases(){{const q=document.getElementById('caseSearch').value.toLowerCase(),ef=document.getElementById('encounterFilter').value,lf=document.getElementById('lengthFilter').value,sort=document.getElementById('caseSort').value;let rows=cases.filter(c=>(!q||c.evaluation_case_id.toLowerCase().includes(q))&&(!ef||c.encounter_type===ef)&&(!lf||c.target_length_bin===lf));rows.sort((a,b)=>{{if(sort==='id')return a.evaluation_case_id.localeCompare(b.evaluation_case_id);if(sort==='task')return Number(latestRow(a).task_score??0)-Number(latestRow(b).task_score??0);return Number(a.hardness.hardness_rank??999)-Number(b.hardness.hardness_rank??999);}});document.getElementById('caseTable').innerHTML=rows.map(c=>{{const l=latestRow(c);return `<tr class="clickable ${{selectedCase?.evaluation_case_id===c.evaluation_case_id?'selected':''}}" data-case="${{c.evaluation_case_id}}"><td>${{c.hardness.hardness_rank??''}}</td><td class="case-title">${{c.evaluation_case_id}}</td><td>${{c.stratum}}</td><td>${{pct(l.usable_fraction)}}</td><td>${{fmt(l.end_to_end_case_f1)}}</td><td>${{fmt(l.task_score)}}</td><td>${{c.hardness.zero_usable_checkpoint_count??0}}</td></tr>`;}}).join('');document.querySelectorAll('#caseTable tr[data-case]').forEach(tr=>tr.addEventListener('click',()=>selectCase(tr.dataset.case)));}}
['caseSearch','encounterFilter','lengthFilter','caseSort'].forEach(id=>document.getElementById(id).addEventListener('input',renderCases));renderCases();
document.getElementById('colorMode').addEventListener('input',e=>{{tokenColorMode=e.target.value;renderTokenLegend();if(selectedCase){{document.getElementById('observedEvents').innerHTML=(selectedCase.observed_events||[]).map(eventCard).join('')||'<span class="muted">Per-case observed-event artifacts unavailable.</span>';renderCaseDetail();}}if(document.getElementById('demoView').classList.contains('active'))renderDemo();}});
function eventRaw(e){{return [e.code,e.value].filter(v=>v!==null&&v!==undefined&&v!=='').join(' · ');}}
function eventCard(e){{return `<span class="event-card ${{familyClass(e)}}"><span class="human">${{esc(e.human_label||eventRaw(e))}}</span><span class="raw">${{esc(eventRaw(e))}}</span></span>`;}}
function tokenCard(t,current=false){{return `<span class="token-card ${{familyClass(t)}} ${{current?'current':''}}" title="${{esc(t.token)}}"><span class="human">${{esc(t.human_label||t.token)}}</span><span class="raw">${{esc(t.token)}}${{t.event_parts>1?' · part '+t.event_part+'/'+t.event_parts:''}}</span></span>`;}}
function selectCase(id){{selectedCase=DATA.cases[id];selectedRolloutId=null;renderCases();document.getElementById('detailPanel').style.display='block';document.getElementById('caseTitle').textContent=id+' · '+selectedCase.stratum;const sel=document.getElementById('checkpointSelect');sel.innerHTML=selectedCase.checkpoints.map(r=>`<option value="${{r.label}}">${{r.label}}</option>`).join('');sel.value=selectedCase.checkpoints[selectedCase.checkpoints.length-1].label;sel.onchange=renderCaseDetail;document.getElementById('caseTrajectory').innerHTML='<table><thead><tr><th>Checkpoint</th><th>Usable</th><th>Micro F1</th><th>E2E</th><th>Task</th></tr></thead><tbody>'+selectedCase.checkpoints.map(r=>`<tr><td>${{r.label}}</td><td>${{pct(r.usable_fraction)}}</td><td>${{fmt(r.micro_f1)}}</td><td>${{fmt(r.end_to_end_case_f1)}}</td><td>${{fmt(r.task_score)}}</td></tr>`).join('')+'</tbody></table>';document.getElementById('observedEvents').innerHTML=(selectedCase.observed_events||[]).map(eventCard).join('')||'<span class="muted">Per-case observed-event artifacts unavailable.</span>';renderCaseDetail();}}
function renderCaseDetail(){{if(!selectedCase)return;const label=document.getElementById('checkpointSelect').value;const rollouts=selectedCase.rollouts[label]||[];document.getElementById('rolloutTable').innerHTML=rollouts.map(r=>`<tr class="clickable ${{Number(selectedRolloutId)===Number(r.rollout_id)?'selected':''}}" data-rollout="${{r.rollout_id}}"><td>${{r.rollout_id}}</td><td>${{r.seed??''}}</td><td class="${{r.evaluation_usable?'good':'bad'}}">${{r.evaluation_usable?'yes':'no'}}</td><td>${{r.evaluation_stop_reason??''}}</td><td>${{fmt(r.f1)}}</td><td>${{r.predicted_events??'NA'}}</td></tr>`).join('')||'<tr><td colspan="6" class="muted">Per-case rollout artifacts unavailable.</td></tr>';document.querySelectorAll('#rolloutTable tr[data-rollout]').forEach(tr=>tr.addEventListener('click',()=>{{selectedRolloutId=Number(tr.dataset.rollout);renderRolloutEvents(label,selectedRolloutId);renderCaseDetail();}}));document.getElementById('eventSearch').oninput=renderEventPrevalence;document.getElementById('observedFilter').oninput=renderEventPrevalence;renderEventPrevalence();if(selectedRolloutId!==null)renderRolloutEvents(label,selectedRolloutId);else document.getElementById('rolloutEvents').innerHTML='<span class="muted">Select a rollout.</span>';}}
function renderEventPrevalence(){{if(!selectedCase)return;const label=document.getElementById('checkpointSelect').value;const q=document.getElementById('eventSearch').value.toLowerCase();const observedMode=document.getElementById('observedFilter').value;let prevalence=selectedCase.event_prevalence[label]||[];prevalence=prevalence.filter(e=>{{const text=(e.human_label+' '+eventRaw(e)).toLowerCase();const observedOk=!observedMode||(observedMode==='observed'?Boolean(e.observed):!e.observed);return(!q||text.includes(q))&&observedOk;}});document.getElementById('eventPrevalence').innerHTML=prevalence.length?prevalence.slice(0,120).map(e=>`<div class="prob-row ${{familyClass(e)}}"><div>${{eventCard(e)}}</div><div class="bar"><span style="width:${{100*Number(e.rollout_probability||0)}}%"></span></div><div>${{pct(e.rollout_probability)}}</div></div>`).join(''):'<span class="muted">No generated events match the current filter.</span>';}}
function renderRolloutEvents(label,id){{const events=(selectedCase.parsed_events[label]||[]).filter(e=>Number(e.rollout_id)===id);document.getElementById('rolloutEvents').innerHTML=events.length?'<div class="chips">'+events.map(eventCard).join('')+'</div>':'<span class="muted">No parsed generated events for this rollout.</span>';}}
function historyEffectLabel(name){{const labels={{useful_history_gain:'Useful history gain',patient_specificity:'Patient specificity',wrong_history_interference:'Wrong-history interference',long_range_history_benefit:'Long-range history benefit'}};return labels[String(name)]||String(name||'').replaceAll('_',' ');}}
function renderHistoryBenefitChart(){{
 const el=document.getElementById('historyBenefitChart');if(!historyAblation){{el.innerHTML='<span class="muted">No history-ablation comparison embedded.</span>';return;}}
 const effectRows=historyAblation.effect_summary||[],legacyRows=historyAblation.checkpoint_summary||[],useEffects=effectRows.length>0,rows=useEffects?effectRows:legacyRows,inputs=historyAblation.inputs||[];if(!rows.length){{el.innerHTML='<span class="muted">No history-effect data.</span>';return;}}
 const labels=inputs.map(x=>String(x.label)),steps=inputs.map((x,i)=>Number(x.artifact?.step??i));const W=760,H=280,L=58,R=18,T=20,B=40,xmin=Math.min(...steps),xmax=Math.max(...steps),x=v=>L+(W-L-R)*(xmax===xmin?.5:(v-xmin)/(xmax-xmin));
 const series=[...new Set(rows.map(r=>String(useEffects?r.effect_name:r.ablated_condition)))];let vals=[];rows.forEach(r=>{{const value=Number(useEffects?r.effect:r.nll_penalty);if(Number.isFinite(value))vals.push(value);if(Number.isFinite(Number(r.ci_lower)))vals.push(Number(r.ci_lower));if(Number.isFinite(Number(r.ci_upper)))vals.push(Number(r.ci_upper));}});let ymin=Math.min(0,...vals),ymax=Math.max(0,...vals);const span=Math.max(.1,ymax-ymin);ymin-=.08*span;ymax+=.08*span;const y=v=>H-B-(H-T-B)*(Number(v)-ymin)/(ymax-ymin);
 let out=`<svg class="chart-svg" viewBox="0 0 ${{W}} ${{H}}" role="img">`;for(let i=0;i<5;i++){{const v=ymin+(ymax-ymin)*i/4;out+=`<line x1="${{L}}" y1="${{y(v)}}" x2="${{W-R}}" y2="${{y(v)}}" stroke="currentColor" opacity=".08"/><text x="${{L-8}}" y="${{y(v)+4}}" text-anchor="end" font-size="10" fill="currentColor" opacity=".7">${{v.toFixed(2)}}</text>`;}}out+=`<line x1="${{L}}" y1="${{y(0)}}" x2="${{W-R}}" y2="${{y(0)}}" stroke="currentColor" opacity=".35"/>`;
 series.forEach((seriesName,ci)=>{{const color=lossChartColor(ci);const lookup=Object.fromEntries(rows.filter(r=>String(useEffects?r.effect_name:r.ablated_condition)===seriesName).map(r=>[String(r.label),r]));const pts=labels.filter(l=>lookup[l]).map(l=>{{const i=labels.indexOf(l),value=useEffects?lookup[l].effect:lookup[l].nll_penalty;return `${{x(steps[i])}},${{y(value)}}`;}}).join(' ');out+=`<polyline points="${{pts}}" fill="none" stroke="${{color}}" stroke-width="2.5"/>`;labels.forEach((label,i)=>{{const r=lookup[label];if(!r)return;const value=useEffects?r.effect:r.nll_penalty;if(r.ci_lower!==null&&r.ci_lower!==undefined&&r.ci_upper!==null&&r.ci_upper!==undefined)out+=`<line x1="${{x(steps[i])}}" y1="${{y(r.ci_lower)}}" x2="${{x(steps[i])}}" y2="${{y(r.ci_upper)}}" stroke="${{color}}" stroke-width="1.4"/>`;out+=`<circle cx="${{x(steps[i])}}" cy="${{y(value)}}" r="4" fill="${{color}}"/>`;}});}});steps.forEach((step,i)=>out+=`<text x="${{x(step)}}" y="${{H-14}}" text-anchor="middle" font-size="10" fill="currentColor">${{step}}</text>`);out+='</svg><div class="chart-legend">'+series.map((name,i)=>`<span class="chart-key"><span class="chart-swatch" style="background:${{lossChartColor(i)}}"></span>${{useEffects?historyEffectLabel(name):name.replaceAll('_',' ')}}</span>`).join('')+'</div>';el.innerHTML=out;
}}
function renderHistoryView(){{
 if(!historyAblation){{document.getElementById('historyMetrics').innerHTML=metricCard('History ablation','Not embedded');document.getElementById('historyBenefitChart').innerHTML='<span class="muted">Run compare-history-ablation and pass it to compare-cohorts.</span>';return;}}
 const sample=historyAblation.history_ablation_sample||{{}},latestLabel=historyAblation.latest_label,effectRows=historyAblation.effect_summary||[],latestEffects=effectRows.filter(r=>String(r.label)===String(latestLabel));document.getElementById('historySampleLabel').textContent=sample.name?`${{sample.name}} · ${{String(sample.identity||'').slice(0,10)}}…`:'';
 if(latestEffects.length){{const byName=Object.fromEntries(latestEffects.map(r=>[String(r.effect_name),r]));document.getElementById('historyMetrics').innerHTML=[metricCard('Latest checkpoint',latestLabel||'NA'),metricCard('Useful history gain',fmt(byName.useful_history_gain?.effect)),metricCard('Patient specificity',fmt(byName.patient_specificity?.effect),byName.patient_specificity?`${{pct(byName.patient_specificity.fraction_cases_positive)}} positive cases`:''),metricCard('Wrong-history interference',fmt(byName.wrong_history_interference?.effect)),metricCard('Long-range history benefit',fmt(byName.long_range_history_benefit?.effect))].join('');}}else{{const rows=historyAblation.checkpoint_summary||[],latestRows=rows.filter(r=>String(r.label)===String(latestLabel)),wrong=latestRows.find(r=>r.ablated_condition==='wrong_patient_history'),encounter=latestRows.find(r=>r.ablated_condition==='no_prior_history')||latestRows.find(r=>r.ablated_condition==='encounter_only'),recent=latestRows.find(r=>r.ablated_condition==='recent_history');document.getElementById('historyMetrics').innerHTML=[metricCard('Latest checkpoint',latestLabel||'NA'),metricCard('Wrong-patient penalty',fmt(wrong?.nll_penalty),wrong?`${{pct(wrong.fraction_cases_positive)}} positive cases`:''),metricCard('No-prior-history penalty',fmt(encounter?.nll_penalty)),metricCard('Recent-history penalty',fmt(recent?.nll_penalty))].join('');}}renderHistoryBenefitChart();
 const nllRows=historyAblation.condition_nll_summary||[];document.getElementById('historyNllTable').innerHTML='<table><thead><tr><th>Checkpoint</th><th>Context</th><th>Clinical NLL</th><th>95% CI</th></tr></thead><tbody>'+nllRows.map(r=>`<tr><td>${{esc(r.label)}}</td><td>${{esc(String(r.condition).replaceAll('_',' '))}}</td><td>${{fmt(r.mean_nll)}}</td><td>${{r.ci_lower===null||r.ci_lower===undefined?'NA':fmt(r.ci_lower)+'–'+fmt(r.ci_upper)}}</td></tr>`).join('')+'</tbody></table>';
 const familyEffects=(historyAblation.family_effect_summary||[]).filter(r=>String(r.label)===String(latestLabel));if(familyEffects.length){{document.getElementById('historyFamilyTable').innerHTML='<table><thead><tr><th>Family</th><th>Effect</th><th>NLL contrast</th><th>Cases</th></tr></thead><tbody>'+familyEffects.map(r=>`<tr><td>${{esc(String(r.group_value).replaceAll('_',' '))}}</td><td>${{esc(historyEffectLabel(r.effect_name))}}</td><td>${{fmt(r.effect)}}</td><td>${{r.defined_cases??'NA'}}</td></tr>`).join('')+'</tbody></table>';}}else{{let familyRows=(historyAblation.family_checkpoint_summary||[]).filter(r=>String(r.label)===String(latestLabel)&&r.ablated_condition==='wrong_patient_history');if(!familyRows.length)familyRows=(historyAblation.family_checkpoint_summary||[]).filter(r=>String(r.label)===String(latestLabel));document.getElementById('historyFamilyTable').innerHTML=familyRows.length?'<table><thead><tr><th>Family</th><th>Ablation</th><th>Penalty</th><th>Cases</th></tr></thead><tbody>'+familyRows.map(r=>`<tr><td>${{esc(String(r.family).replaceAll('_',' '))}}</td><td>${{esc(String(r.ablated_condition).replaceAll('_',' '))}}</td><td>${{fmt(r.nll_penalty)}}</td><td>${{r.defined_cases??'NA'}}</td></tr>`).join('')+'</tbody></table>':'<span class="muted">No represented clinical-family rows.</span>';}}
 const effectDeltas=historyAblation.effect_checkpoint_deltas||[];if(effectDeltas.length){{document.getElementById('historyDeltaTable').innerHTML='<table><thead><tr><th>From → to</th><th>Effect</th><th>Δ effect</th><th>95% CI</th></tr></thead><tbody>'+effectDeltas.map(r=>`<tr><td>${{esc(r.from_label)}} → ${{esc(r.to_label)}}</td><td>${{esc(historyEffectLabel(r.effect_name))}}</td><td>${{fmt(r.effect_change)}}</td><td>${{r.ci_lower===null||r.ci_lower===undefined?'NA':fmt(r.ci_lower)+'–'+fmt(r.ci_upper)}}</td></tr>`).join('')+'</tbody></table>';}}else{{const deltaRows=historyAblation.paired_checkpoint_deltas||[];document.getElementById('historyDeltaTable').innerHTML=deltaRows.length?'<table><thead><tr><th>From → to</th><th>Ablation</th><th>Δ benefit</th><th>95% CI</th></tr></thead><tbody>'+deltaRows.map(r=>`<tr><td>${{esc(r.from_label)}} → ${{esc(r.to_label)}}</td><td>${{esc(String(r.ablated_condition).replaceAll('_',' '))}}</td><td>${{fmt(r.history_benefit_change)}}</td><td>${{r.ci_lower===null||r.ci_lower===undefined?'NA':fmt(r.ci_lower)+'–'+fmt(r.ci_upper)}}</td></tr>`).join('')+'</tbody></table>':'<span class="muted">Checkpoint deltas unavailable.</span>';}}
 const depthRows=historyAblation.history_depth_checkpoint_summary||[];document.getElementById('historyDepthTable').innerHTML=depthRows.length?'<table><thead><tr><th>Checkpoint</th><th>Prior encounters</th><th>Clinical NLL</th><th>Penalty vs full</th></tr></thead><tbody>'+depthRows.map(r=>`<tr><td>${{esc(r.label)}}</td><td>${{esc(r.depth_label)}}</td><td>${{fmt(r.mean_nll)}}</td><td>${{fmt(r.nll_penalty_vs_full)}}</td></tr>`).join('')+'</tbody></table>':'<span class="muted">History-depth conditions were not embedded.</span>';
}}

function renderForecastView(){{
 if(!forecastCalibration){{document.getElementById('forecastMetrics').innerHTML=metricCard('Forecast calibration','Not embedded');return;}}
 const rows=forecastCalibration.checkpoint_summary||[],latestLabel=(forecastCalibration.inputs||[]).slice(-1)[0]?.label,overall=rows.filter(r=>String(r.label)===String(latestLabel)&&r.group_type==='overall'),end=overall.find(r=>r.probability_mode==='end_to_end'),cond=overall.find(r=>r.probability_mode==='conditional_usable');
 document.getElementById('forecastUniverseLabel').textContent=`${{forecastCalibration.event_universe_size??'NA'}} observed events · ${{String(forecastCalibration.event_universe_identity||'').slice(0,10)}}…`;
 document.getElementById('forecastMetrics').innerHTML=[metricCard('Latest checkpoint',latestLabel||'NA'),metricCard('End-to-end Brier',fmt(end?.brier_score)),metricCard('End-to-end skill',fmt(end?.brier_skill_score)),metricCard('Conditional Brier',fmt(cond?.brier_score)),metricCard('Conditional skill',fmt(cond?.brier_skill_score))].join('');
 document.getElementById('forecastTable').innerHTML='<table><thead><tr><th>Checkpoint</th><th>Mode</th><th>Brier</th><th>Baseline</th><th>Skill</th><th>ECE</th></tr></thead><tbody>'+rows.filter(r=>r.group_type==='overall').map(r=>`<tr><td>${{esc(r.label)}}</td><td>${{esc(String(r.probability_mode).replaceAll('_',' '))}}</td><td>${{fmt(r.brier_score)}}</td><td>${{fmt(r.prevalence_baseline_brier)}}</td><td>${{fmt(r.brier_skill_score)}}</td><td>${{fmt(r.expected_calibration_error)}}</td></tr>`).join('')+'</tbody></table>';
 const deltas=(forecastCalibration.paired_checkpoint_deltas||[]).filter(r=>r.group_type==='overall');document.getElementById('forecastDeltaTable').innerHTML=deltas.length?'<table><thead><tr><th>From → to</th><th>Mode</th><th>Δ Brier</th><th>95% CI</th></tr></thead><tbody>'+deltas.map(r=>`<tr><td>${{esc(r.from_label)}} → ${{esc(r.to_label)}}</td><td>${{esc(String(r.probability_mode).replaceAll('_',' '))}}</td><td>${{fmt(r.brier_change)}}</td><td>${{fmt(r.ci_lower)}}–${{fmt(r.ci_upper)}}</td></tr>`).join('')+'</tbody></table>':'<span class="muted">No paired checkpoint deltas.</span>';
 const fam=rows.filter(r=>String(r.label)===String(latestLabel)&&r.group_type==='family');document.getElementById('forecastFamilyTable').innerHTML=fam.length?'<table><thead><tr><th>Family</th><th>Mode</th><th>Brier</th><th>Skill</th><th>ECE</th></tr></thead><tbody>'+fam.map(r=>`<tr><td>${{esc(String(r.group_value).replaceAll('_',' '))}}</td><td>${{esc(String(r.probability_mode).replaceAll('_',' '))}}</td><td>${{fmt(r.brier_score)}}</td><td>${{fmt(r.brier_skill_score)}}</td><td>${{fmt(r.expected_calibration_error)}}</td></tr>`).join('')+'</tbody></table>':'<span class="muted">No family calibration rows.</span>';
}}
if(!forecastCalibration){{const forecastTab=document.querySelector('[data-view="forecastView"]');if(forecastTab)forecastTab.style.display='none';}}
function activateView(id){{document.querySelectorAll('.view').forEach(v=>v.classList.toggle('active',v.id===id));document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('active',b.dataset.view===id));if(id==='demoView')initDemo();if(id==='lossView')renderLossView();if(id==='historyView')renderHistoryView();if(id==='forecastView')renderForecastView();}}
document.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>activateView(b.dataset.view)));
document.getElementById('openDemo').addEventListener('click',()=>activateView('demoView'));

let demoStep=0,demoTimer=null,truthVisible=false;
function representativeCase(){{const candidates=cases.filter(c=>Object.values(c.rollout_tokens||{{}}).some(v=>v?.length));if(!candidates.length)return cases[0]||null;const good=candidates.filter(c=>Number(latestRow(c).usable_fraction||0)>=.75&&Number(latestRow(c).task_score||0)>=.35);return good[Math.floor(good.length/2)]||candidates[0];}}
function initDemo(){{if(!selectedCase||!Object.values(selectedCase.rollout_tokens||{{}}).some(v=>v?.length))selectedCase=representativeCase();const caseSel=document.getElementById('demoCaseSelect');caseSel.innerHTML=cases.filter(c=>Object.values(c.rollout_tokens||{{}}).some(v=>v?.length)).map(c=>`<option value="${{c.evaluation_case_id}}">${{c.stratum}} · ${{c.evaluation_case_id}}</option>`).join('');if(selectedCase)caseSel.value=selectedCase.evaluation_case_id;caseSel.onchange=()=>{{selectedCase=DATA.cases[caseSel.value];setupDemoCheckpoint();}};setupDemoCheckpoint();}}
function setupDemoCheckpoint(){{if(!selectedCase)return;document.getElementById('demoCaseTitle').textContent=selectedCase.evaluation_case_id;const labels=selectedCase.checkpoints.map(r=>r.label).filter(l=>(selectedCase.rollout_tokens[l]||[]).length);const sel=document.getElementById('demoCheckpointSelect');sel.innerHTML=labels.map(l=>`<option>${{l}}</option>`).join('');sel.value=labels[labels.length-1]||'';sel.onchange=setupDemoRollout;setupDemoRollout();}}
function demoTokens(){{if(!selectedCase)return[];const label=document.getElementById('demoCheckpointSelect').value;const rid=Number(document.getElementById('demoRolloutSelect').value);return (selectedCase.rollout_tokens[label]||[]).filter(t=>Number(t.rollout_id)===rid).sort((a,b)=>Number(a.generated_token_index)-Number(b.generated_token_index));}}
function setupDemoRollout(){{const label=document.getElementById('demoCheckpointSelect').value;const rollouts=selectedCase?.rollouts[label]||[];const sel=document.getElementById('demoRolloutSelect');sel.innerHTML=rollouts.map(r=>`<option value="${{r.rollout_id}}">Rollout ${{r.rollout_id}} · seed ${{r.seed}} · ${{r.evaluation_usable?'usable':r.evaluation_stop_reason}}</option>`).join('');sel.onchange=()=>{{demoStep=0;renderDemo();}};demoStep=0;renderDemo();}}
function renderDemo(){{if(!selectedCase)return;const tokens=demoTokens();demoStep=Math.max(0,Math.min(demoStep,tokens.length));const slider=document.getElementById('demoSlider');slider.max=tokens.length;slider.value=demoStep;document.getElementById('demoCounter').textContent=`${{demoStep}} / ${{tokens.length}} generated tokens`;document.getElementById('demoPrev').disabled=demoStep<=0;document.getElementById('demoNext').disabled=demoStep>=tokens.length;const current=demoStep?tokens[demoStep-1]:null;document.getElementById('demoCurrent').innerHTML=current?`<strong>Token ${{demoStep}}</strong><div class="big">${{esc(current.human_label||current.token)}}</div><code>${{esc(current.token)}}</code><div class="muted" style="margin-top:5px">${{DATA.category_labels[current.category]||current.category}}${{current.log_probability!==null&&current.log_probability!==undefined?' · log p '+Number(current.log_probability).toFixed(3):''}}</div>`:'<strong>Prompt ready</strong><div class="big">Predict the next token</div><div class="muted">Press Next token to append the first saved sample.</div>';const label=document.getElementById('demoCheckpointSelect').value;const rid=Number(document.getElementById('demoRolloutSelect').value);const outcome=(selectedCase.rollouts[label]||[]).find(r=>Number(r.rollout_id)===rid)||{{}};document.getElementById('demoOutcome').innerHTML=`<div><span class="${{outcome.evaluation_usable?'good':'bad'}}">${{outcome.evaluation_usable?'Usable completion':'Failed strict completion'}}</span></div><div class="muted">Stop: ${{esc(outcome.evaluation_stop_reason||'NA')}} · F1: ${{fmt(outcome.f1)}} · seed: ${{outcome.seed??'NA'}}</div>`;const prompt=selectedCase.prompt_tail||[];document.getElementById('promptNote').textContent=selectedCase.prompt_token_count?`Showing the most recent ${{prompt.length}} of ${{selectedCase.prompt_token_count}} prompt tokens before the cutoff.`:'Prompt-token artifact unavailable.';document.getElementById('demoPrompt').innerHTML=prompt.slice(-32).map(t=>tokenCard(t)).join('')||'<span class="muted">Prompt token details unavailable.</span>';document.getElementById('demoGenerated').innerHTML=tokens.slice(0,demoStep).map((t,i)=>tokenCard(t,i===demoStep-1)).join('')||'<span class="muted">No generated tokens appended yet.</span>';document.getElementById('demoTruth').innerHTML=(selectedCase.observed_target_tokens||[]).map(t=>tokenCard(t)).join('')||'<span class="muted">Observed target token details unavailable.</span>';let ribbon='<div class="token-ribbon">'+prompt.slice(-64).map(t=>`<span class="token-block prompt ${{familyClass(t)}}" title="${{esc(t.human_label||t.token)}}"></span>`).join('')+'<span class="cutoff"></span>'+tokens.slice(0,demoStep).map((t,i)=>`<span class="token-block ${{familyClass(t)}} ${{i===demoStep-1?'current':''}}" title="${{esc(t.human_label||t.token)}}"></span>`).join('')+'</div>';document.getElementById('demoRibbon').innerHTML=ribbon;}}
document.getElementById('demoReset').addEventListener('click',()=>{{demoStep=0;renderDemo();}});document.getElementById('demoPrev').addEventListener('click',()=>{{demoStep--;renderDemo();}});document.getElementById('demoNext').addEventListener('click',()=>{{demoStep++;renderDemo();}});document.getElementById('demoSlider').addEventListener('input',e=>{{demoStep=Number(e.target.value);renderDemo();}});document.getElementById('demoPlay').addEventListener('click',()=>{{if(demoTimer){{clearInterval(demoTimer);demoTimer=null;document.getElementById('demoPlay').textContent='Play';return;}}document.getElementById('demoPlay').textContent='Pause';demoTimer=setInterval(()=>{{const tokens=demoTokens();if(demoStep>=tokens.length){{clearInterval(demoTimer);demoTimer=null;document.getElementById('demoPlay').textContent='Play';return;}}demoStep++;renderDemo();}},650);}});document.getElementById('toggleTruth').addEventListener('click',()=>{{truthVisible=!truthVisible;document.getElementById('truthPanel').style.display=truthVisible?'block':'none';document.getElementById('toggleTruth').textContent=truthVisible?'Hide held-out target':'Reveal held-out target';}});
</script>
</body></html>"""


def write_cohort_explorer(
    *,
    result: Mapping[str, Any],
    output_root: Path,
    token_loss_comparison: Mapping[str, Any] | None = None,
    history_ablation_comparison: Mapping[str, Any] | None = None,
    forecast_calibration_comparison: Mapping[str, Any] | None = None,
) -> Path:
    """Write a portable, self-contained HTML cohort and generation explorer."""

    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    payload = build_explorer_payload(
        result,
        token_loss_comparison=token_loss_comparison,
        history_ablation_comparison=history_ablation_comparison,
        forecast_calibration_comparison=forecast_calibration_comparison,
    )
    path = output_root / "explorer.html"
    path.write_text(_render_html(payload), encoding="utf-8")
    return path
