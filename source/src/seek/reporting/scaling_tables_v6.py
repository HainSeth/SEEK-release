"""Vector/text manuscript tables for the v6 SEEK review battery."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.reporting.scaling_manuscript_assets import CATEGORY_LABELS, ENCODING_RULES

SPLITS = ("train", "tuning", "held_out")
DISPLAY_SPLITS = {"train": "Train", "tuning": "Tuning", "held_out": "Held out"}


def _text_table_record(
    *,
    root: Path,
    key: str,
    title: str,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    table_number: int,
    caption: str,
) -> dict[str, Any]:
    base = root / key
    base.parent.mkdir(parents=True, exist_ok=True)
    csv_path = base.with_suffix(".csv")
    md_path = base.with_suffix(".md")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")).replace("\n", "<br>") for column in columns) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "table_number": int(table_number),
        "key": key,
        "title": title,
        "caption": caption,
        "columns": list(columns),
        "rows": [dict(row) for row in rows],
        "csv": str(csv_path.relative_to(root)),
        "md": str(md_path.relative_to(root)),
        "render_mode": "text",
    }


def _decode_demographic_token(token: str) -> tuple[str, str] | None:
    if token.startswith("SEX//"):
        return "sex", token.split("//", 1)[1]
    if token.startswith("RACE//"):
        return "race", token.split("//", 1)[1]
    if token.startswith("AGEBIN_STARTYEARBIN//"):
        payload = token.split("//", 1)[1]
        return "age", payload.split(",", 1)[0]
    return None


def _age_label(value: str) -> str:
    if value == "UNSEEN_TRAIN":
        return "Unseen-train fallback"
    if value.startswith("LT"):
        return f"<{re.sub(r'\\D', '', value)}"
    if value.startswith("GE"):
        return f"{re.sub(r'\\D', '', value)}+"
    match = re.fullmatch(r"(\d+)-(\d+)", value)
    if match:
        return f"{match.group(1)}–{match.group(2)}"
    return value


def _age_sort(value: str) -> tuple[int, int, str]:
    if value.startswith("LT"):
        return (0, int(re.sub(r"\D", "", value) or -1), value)
    match = re.fullmatch(r"(\d+)-(\d+)", value)
    if match:
        return (1, int(match.group(1)), value)
    if value.startswith("GE"):
        return (2, int(re.sub(r"\D", "", value) or 999), value)
    return (3, 999, value)


def _population_counts(project_root: Path) -> tuple[dict[str, int], dict[tuple[str, str, str], int], str | None]:
    import polars as pl

    token_root = project_root / "data/processed/tokenized/full"
    vocabulary_path = token_root / "metadata/vocabulary.parquet"
    if not vocabulary_path.exists():
        return {}, {}, None
    vocab = pl.read_parquet(vocabulary_path, columns=["token_id", "token"])
    mapping = {int(token_id): str(token) for token_id, token in vocab.iter_rows()}
    split_counts: dict[str, int] = {}
    counts: dict[tuple[str, str, str], int] = {}
    for split in SPLITS:
        paths = sorted((token_root / "data" / split).glob("*.parquet"))
        if not paths:
            continue
        q = (
            pl.scan_parquet([str(path) for path in paths])
            .select(
                pl.col("subject_id"),
                pl.col("token_ids").list.get(0).alias("t0"),
                pl.col("token_ids").list.get(1).alias("t1"),
                pl.col("token_ids").list.get(2).alias("t2"),
            )
            .collect()
        )
        split_counts[split] = int(q.height)
        for row in q.iter_rows(named=True):
            for field in ("t0", "t1", "t2"):
                value = row[field]
                token = mapping.get(int(value)) if value is not None else None
                if token is None:
                    continue
                decoded = _decode_demographic_token(token)
                if decoded is None:
                    continue
                group, category = decoded
                key = (split, group, category)
                counts[key] = counts.get(key, 0) + 1
    return split_counts, counts, str(token_root)


def _format_count(count: int | None, denominator: int | None) -> str:
    if count is None or denominator is None or denominator <= 0:
        return "—"
    return f"{int(count):,} ({100.0 * int(count) / int(denominator):.1f}%)"


def population_outcome_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    split_counts, counts, source = _population_counts(project_root)
    manifest_path = project_root / "benchmarks/seek-foundation-v1.1.0/cohorts/cohort_set_manifest.json"
    if not split_counts and not manifest_path.exists():
        return None
    columns = ("Characteristic", "Train", "Tuning", "Held out", "Overall")
    rows: list[dict[str, str]] = []
    overall_n = sum(split_counts.values())
    rows.append({
        "Characteristic": "Population, N",
        "Train": f"{split_counts.get('train', 0):,}" if "train" in split_counts else "—",
        "Tuning": f"{split_counts.get('tuning', 0):,}" if "tuning" in split_counts else "—",
        "Held out": f"{split_counts.get('held_out', 0):,}" if "held_out" in split_counts else "—",
        "Overall": f"{overall_n:,}" if overall_n else "—",
    })
    if not split_counts:
        rows.append({"Characteristic": "Demographic tokenized population", "Train": "not found", "Tuning": "not found", "Held out": "not found", "Overall": "not found"})
    else:
        for group, label in (("sex", "Sex"), ("race", "Race")):
            categories = sorted({category for (_split, kind, category) in counts if kind == group})
            for category in categories:
                row: dict[str, str] = {"Characteristic": f"{label}: {category}"}
                total = 0
                for split in SPLITS:
                    count = counts.get((split, group, category), 0)
                    if split in split_counts:
                        total += count
                    row[DISPLAY_SPLITS[split]] = _format_count(count if split in split_counts else None, split_counts.get(split))
                row["Overall"] = _format_count(total, overall_n)
                rows.append(row)
        age_categories = sorted({category for (_split, kind, category) in counts if kind == "age"}, key=_age_sort)
        for category in age_categories:
            row = {"Characteristic": f"Age at timeline start: {_age_label(category)} y"}
            total = 0
            for split in SPLITS:
                count = counts.get((split, "age", category), 0)
                if split in split_counts:
                    total += count
                row[DISPLAY_SPLITS[split]] = _format_count(count if split in split_counts else None, split_counts.get(split))
            row["Overall"] = _format_count(total, overall_n)
            rows.append(row)

    if manifest_path.exists():
        rows.append({"Characteristic": "— Frozen held-out forecast cohorts —", "Train": "", "Tuning": "", "Held out": "", "Overall": ""})
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for panel, payload in (manifest.get("panels") or {}).items():
            rows.append({
                "Characteristic": f"{str(panel).replace('_', ' ')}: sampled cases",
                "Train": "—", "Tuning": "—", "Held out": f"{int(payload.get('case_count') or 0):,}", "Overall": "—",
            })
            for outcome, outcome_counts in (payload.get("outcome_label_counts") or {}).items():
                # Cohort manifests may store one count record per endpoint label or
                # a nested mapping by horizon. Flatten both forms without changing
                # their frozen terminology.
                records: list[tuple[str, Mapping[str, Any]]] = []
                if isinstance(outcome_counts, Mapping) and any(k in outcome_counts for k in ("positive", "negative")):
                    records.append((str(outcome), outcome_counts))
                elif isinstance(outcome_counts, Mapping):
                    for horizon, value in outcome_counts.items():
                        if isinstance(value, Mapping):
                            records.append((f"{outcome}@{horizon}", value))
                for endpoint, value in records:
                    positive = int(value.get("positive") or 0); negative = int(value.get("negative") or 0); denom = positive + negative
                    text = "NA" if denom == 0 else f"{positive:,}/{denom:,} ({100.0 * positive / denom:.2f}%)"
                    rows.append({"Characteristic": str(endpoint).replace("_", " "), "Train": "—", "Tuning": "—", "Held out": text, "Overall": "—"})
    return _text_table_record(
        root=root,
        key="tables/table1_population_outcomes",
        title="Population and frozen outcome characteristics",
        columns=columns,
        rows=rows,
        table_number=1,
        caption=(
            "Demographics are decoded directly from each subject's frozen SEX, RACE, and joint age-at-timeline-start token and are reported separately for train, tuning, held-out, and overall populations. Age uses the tokenizer's prespecified five-year bins rather than an aggregate adult-age summary. Frozen future-outcome rows apply to the held-out evaluation cohorts only."
            + (f" Tokenized source: {source}." if source else "")
        ),
    )


def _pretty_token(token: str) -> str:
    if token.startswith("SEX//"):
        return f"Sex = {token.split('//',1)[1]}"
    if token.startswith("RACE//"):
        return f"Race = {token.split('//',1)[1]}"
    if token.startswith("AGEBIN_STARTYEARBIN//"):
        payload = token.split("//",1)[1]
        parts = payload.split(",",1)
        return f"Age {_age_label(parts[0])} y; start year {parts[1] if len(parts)>1 else '?'}"
    if token.startswith("ENCOUNTER_START//"):
        return f"Encounter start: {token.split('//',1)[1].replace('_',' ').title()}"
    if token.startswith("ENCOUNTER_END//"):
        return f"Encounter end: {token.split('//',1)[1].replace('_',' ').title()}"
    if token.startswith("CHIEF_COMPLAINT//"):
        return "Chief complaint: " + token.split("//",1)[1].replace("_", " ").title()
    if token.startswith("CHIEF_COMPLAINT_BODY_LOCATION//"):
        return "Body location: " + token.split("//",1)[1].replace("_", " ").title()
    if token.startswith("DEPARTMENT_SPECIALTY//"):
        return "Specialty: " + token.split("//",1)[1].replace("_", " ").title()
    if token.startswith("LOINC//"):
        return "LOINC " + token.split("//",1)[1]
    if token.startswith("CPT//"):
        return "CPT " + token.split("//",1)[1]
    if token.startswith("TIME//"):
        return "Elapsed " + token.split("//",1)[1]
    if token.startswith("ICD10CM//") or token.startswith("ATC//"):
        parts = token.split("//")
        return f"{parts[0]} {parts[1]}: {parts[2]}" if len(parts) == 3 else token
    return token


def _vocabulary(project_root: Path) -> tuple[Any | None, Path | None]:
    import polars as pl

    path = project_root / "data/processed/tokenized/full/metadata/vocabulary.parquet"
    if not path.exists():
        return None, None
    return pl.read_parquet(path), path


def _hierarchical_group_examples(project_root: Path, token_by_id: Mapping[int, str]) -> dict[str, str]:
    """Find real adjacent 1-3/4-5/6-7 token groups in frozen train sequences."""
    import polars as pl

    token_root = project_root / "data/processed/tokenized/full"
    examples: dict[str, str] = {}
    paths = sorted((token_root / "data" / "train").glob("*.parquet"))
    for path in paths:
        frame = pl.read_parquet(path, columns=["token_ids"])
        for (ids,) in frame.head(2000).iter_rows():
            values = [int(v) for v in ids]
            index = 0
            while index < len(values) and len(examples) < 2:
                first = token_by_id.get(values[index], "")
                if first.startswith("ICD10CM//1-3//"):
                    system, category = "ICD10CM", "diagnosis"
                elif first.startswith("ATC//1-3//"):
                    system, category = "ATC", "medication"
                else:
                    index += 1; continue
                group = [first]
                for part in ("4-5", "6-7"):
                    next_index = index + len(group)
                    if next_index >= len(values): break
                    token = token_by_id.get(values[next_index], "")
                    if token.startswith(f"{system}//{part}//"):
                        group.append(token)
                    else:
                        break
                if len(group) >= 2 and category not in examples:
                    code = "".join(token.split("//",2)[2] for token in group)
                    examples[category] = f"{system} {code}\n" + "\n".join(f"  {token}" for token in group)
                index += len(group)
            if len(examples) >= 2:
                return examples
    return examples


def tokenization_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    import polars as pl

    vocab, vocab_path = _vocabulary(project_root)
    if vocab is None:
        return None
    counts = {str(row["category"]): int(row["len"]) for row in vocab.group_by("category").len().to_dicts()} if "category" in vocab.columns else {}
    if not counts:
        return None
    token_by_id = {int(row["token_id"]): str(row["token"]) for row in vocab.select(["token_id","token"]).to_dicts()}
    hierarchical = _hierarchical_group_examples(project_root, token_by_id)
    preferred = (
        "sex", "race", "age_start", "encounter_start", "encounter_end",
        "department_specialty", "chief_complaint", "chief_complaint_body_location",
        "diagnosis", "numeric_lab", "quantile", "medication", "procedure", "time", "special", "other",
    )
    rows: list[dict[str, str]] = []
    for category in preferred:
        if category not in counts:
            continue
        examples = vocab.filter(pl.col("category") == category).get_column("token").head(3).to_list()
        readable = "\n".join(f"• {_pretty_token(str(token))}" for token in examples)
        rows.append({
            "Token family": CATEGORY_LABELS.get(category, category.replace("_", " ").title()),
            "Encoding": ENCODING_RULES.get(category, "Tokenizer-defined"),
            "Unique tokens": f"{counts[category]:,}",
            "Readable examples": readable,
            "Hierarchical token group example": hierarchical.get(category, "—"),
        })
    return _text_table_record(
        root=root,
        key="tables/table2_tokenization_details",
        title="SEEK tokenization details",
        columns=("Token family", "Encoding", "Unique tokens", "Readable examples", "Hierarchical token group example"),
        rows=rows,
        table_number=2,
        caption=(
            "Vocabulary sizes and examples are read from the frozen vocabulary. Readable examples translate raw token strings without replacing them. For ICD-10-CM and ATC, the final column shows a real contiguous hierarchical token group observed in a frozen training sequence, preserving the 1–3 / 4–5 / 6–7 factorization."
        ),
    )


def model_architecture_table(project_root: Path, frame: Any, root: Path) -> dict[str, Any] | None:
    import polars as pl
    import yaml

    config_path = project_root / "config/training/seek.yaml"
    if not config_path.exists():
        return None
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    models = config.get("models") or {}
    context = int((config.get("model_defaults") or {}).get("max_position_embeddings") or 8192)
    properties: dict[str, dict[str, str]] = {}
    for profile, label in (("seek-t","SEEK-T"),("seek-s","SEEK-S"),("seek-m","SEEK-M"),("seek-l","SEEK-L")):
        model = models.get(profile) or {}; q = frame.filter(pl.col("model_label") == label)
        params = None; planned = None
        if q.height:
            p=q.get_column("parameter_count").drop_nulls().unique().to_list(); params=int(p[0]) if p else None
            t=q.get_column("planned_total_tokens").drop_nulls().unique().to_list(); planned=int(t[0]) if t else None
        flops = None if params is None or planned is None else 6.0*params*planned
        properties[label] = {
            "Parameters": "NA" if params is None else (f"{params/1e6:.1f}M" if params < 1e9 else f"{params/1e9:.2f}B"),
            "Transformer layers": str(model.get("num_hidden_layers","NA")),
            "Hidden size": str(model.get("hidden_size","NA")),
            "Attention heads": str(model.get("num_attention_heads","NA")),
            "KV heads": str(model.get("num_key_value_heads","NA")),
            "MLP intermediate size": str(model.get("intermediate_size","NA")),
            "Context length": f"{context:,}",
            "Matched training tokens": "NA" if planned is None else f"{planned/1e6:.1f}M",
            "Approx. training compute": "NA" if flops is None else f"{flops/1e15:.1f} PFLOP",
        }
    characteristics = list(next(iter(properties.values())).keys()) if properties else []
    rows = [{"Architecture / compute": characteristic, **{model: properties[model][characteristic] for model in ("SEEK-T","SEEK-S","SEEK-M","SEEK-L")}} for characteristic in characteristics]
    return _text_table_record(
        root=root,
        key="tables/table3_model_architecture",
        title="SEEK model architecture and matched training compute",
        columns=("Architecture / compute", "SEEK-T", "SEEK-S", "SEEK-M", "SEEK-L"),
        rows=rows,
        table_number=3,
        caption="Architecture hyperparameters are read from config/training/seek.yaml and parameter counts/training-token budgets from scaling metadata. Approximate compute uses FLOPs ≈ 6 × parameters × training tokens and is not an accelerator hardware counter.",
    )


def experiment_coverage_table(project_root: Path, frame: Any, root: Path) -> dict[str, Any]:
    present_types = set(frame.get_column("evaluation_type").drop_nulls().unique().to_list())
    rows = [
        {"Experiment":"Held-out token loss","Contract":"v1.0.2 core","Representation":"Figures 2, 6, 7","Artifact evidence":"token_loss" if "token_loss" in present_types else "MISSING"},
        {"Experiment":"Current encounter completion","Contract":"v1.0.2 core","Representation":"Figure 4","Artifact evidence":"encounter_completion" if "encounter_completion" in present_types else "MISSING"},
        {"Experiment":"Current probability calibration","Contract":"v1.0.2 core","Representation":"Figure 24","Artifact evidence":"forecast_calibration" if "forecast_calibration" in present_types else "MISSING"},
        {"Experiment":"Current rollout-count convergence","Contract":"v1.0.2 core","Representation":"Figure 25","Artifact evidence":"paired convergence tables retained"},
        {"Experiment":"Longitudinal history ablations/depth","Contract":"v1.0.2 core","Representation":"Figures 8–11","Artifact evidence":"history_utilization" if "history_utilization" in present_types else "MISSING"},
        {"Experiment":"Next encounter: type, timing, content","Contract":"v1.0.2 core","Representation":"Figure 26","Artifact evidence":"future_next_encounter" if "future_next_encounter" in present_types else "MISSING"},
        {"Experiment":"Next-encounter rollout convergence","Contract":"v1.0.2 core","Representation":"Figure 27","Artifact evidence":"paired convergence tables retained"},
        {"Experiment":"Short-horizon utilization/readmission","Contract":"v1.1 frozen panels","Representation":"Figure 13","Artifact evidence":"shared_future_forecast" if "shared_future_forecast" in present_types else "MISSING"},
        {"Experiment":"Long-horizon incident disease","Contract":"v1.1 frozen shared future","Representation":"Figure 12","Artifact evidence":"shared_future_forecast" if "shared_future_forecast" in present_types else "MISSING"},
        {"Experiment":"v1.1 Monte Carlo convergence","Contract":"v1.1 N=1…32","Representation":"Figure 14","Artifact evidence":"compact rollouts retained"},
        {"Experiment":"Matched-exposure paired scaling inference","Contract":"post hoc paired bootstrap on frozen cases","Representation":"Figures 28–29","Artifact evidence":"case_metrics + case_probabilities"},
        {"Experiment":"Training/evaluation systems telemetry","Contract":"systems measurement","Representation":"Figures 15–22","Artifact evidence":"evaluation_telemetry" if "evaluation_telemetry" in present_types else "partial"},
        {"Experiment":"Legacy v1.0.2 short/disease lanes","Contract":"superseded","Representation":"Not shown separately; replaced scientifically by v1.1","Artifact evidence":"documented as superseded"},
    ]
    return _text_table_record(
        root=root,
        key="tables/table4_experiment_coverage",
        title="Scientific experiment coverage audit",
        columns=("Experiment","Contract","Representation","Artifact evidence"),
        rows=rows,
        table_number=4,
        caption="Traceability from the locked SEEK v1.0.2/v1.1 scientific evaluation contracts to manuscript figures and retained artifact evidence. Legacy future lanes superseded by v1.1 are not double-counted as primary experiments.",
    )
