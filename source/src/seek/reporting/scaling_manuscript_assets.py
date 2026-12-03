"""Manuscript-oriented SEEK overview figure and descriptive tables.

All assets are generated from repository configuration, frozen cohort manifests,
or tokenized artifacts.  The overview is explicitly schematic and does not invent
patient-level performance estimates.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_style import MODEL_COLORS, MODEL_ORDER, save_figure


CATEGORY_LABELS = {
    "special": "Special / sequence control",
    "sex": "Sex",
    "race": "Race",
    "age_start": "Age × timeline-start bin",
    "encounter_start": "Encounter start",
    "encounter_end": "Encounter end",
    "department_specialty": "Department specialty",
    "chief_complaint": "Chief complaint",
    "chief_complaint_body_location": "Chief complaint body location",
    "diagnosis": "Diagnosis (ICD-10-CM)",
    "numeric_lab": "Numeric laboratory (LOINC)",
    "quantile": "Laboratory quantile",
    "medication": "Medication order (ATC)",
    "procedure": "Procedure (CPT)",
    "time": "Elapsed time",
    "other": "Other",
}
ENCODING_RULES = {
    "special": "Reserved control token",
    "sex": "1 categorical token",
    "race": "1 categorical token",
    "age_start": "1 joint age/start-year bin token",
    "encounter_start": "1 encounter-type token",
    "encounter_end": "1 encounter-type token",
    "department_specialty": "1 categorical token",
    "chief_complaint": "1 categorical token",
    "chief_complaint_body_location": "1 categorical token",
    "diagnosis": "1–3 hierarchical ICD-10-CM tokens",
    "numeric_lab": "LOINC token; numeric results followed by quantile token",
    "quantile": "Adaptive Q1–Q10 token fitted on train only",
    "medication": "1–3 hierarchical ATC tokens",
    "procedure": "1 retained CPT token",
    "time": "0+ elapsed-time bucket tokens",
    "other": "Tokenizer-defined categorical token",
}


def _table_paths(root: Path, key: str) -> dict[str, Path]:
    base = root / key
    base.parent.mkdir(parents=True, exist_ok=True)
    return {
        "png": base.with_suffix(".png"),
        "pdf": base.with_suffix(".pdf"),
        "csv": base.with_suffix(".csv"),
        "md": base.with_suffix(".md"),
    }


def _write_rows(paths: Mapping[str, Path], columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with paths["csv"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    paths["md"].write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_table(
    *,
    root: Path,
    key: str,
    title: str,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    caption: str,
    table_number: int,
    font_size: float = 8.5,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    paths = _table_paths(root, key)
    _write_rows(paths, columns, rows)
    height = max(4.0, 1.4 + .31 * len(rows))
    width = max(9.0, 2.0 + 1.8 * len(columns))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    table = ax.table(
        cellText=[[str(row.get(column, "")) for column in columns] for row in rows],
        colLabels=list(columns),
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.25)
    for (row_index, _), cell in table.get_celld().items():
        if row_index == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#F1F3F5")
        cell.set_edgecolor("#D7DCE1")
    ax.set_title(title, fontsize=14, weight="bold", pad=14)
    fig.tight_layout()
    print(f"[tables] {key}: saving PNG/PDF/CSV/MD ...", flush=True)
    fig.savefig(paths["png"], dpi=220, bbox_inches="tight")
    fig.savefig(paths["pdf"], bbox_inches="tight")
    plt.close(fig)
    return {
        "table_number": int(table_number),
        "key": key,
        "title": title,
        "caption": caption,
        **{name: str(path.relative_to(root)) for name, path in paths.items()},
    }


def overview_figure(root: Path) -> dict[str, str]:
    """Generate a code-only schematic of SEEK tokenization and simulation."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    family_colors = {
        "context": "#6C757D",
        "encounter": "#E69F00",
        "diagnosis": "#009E73",
        "lab": "#CC79A7",
        "medication": "#D55E00",
        "procedure": "#0072B2",
        "time": "#8C8C8C",
    }

    def box(x: float, y: float, w: float, h: float, title: str, number: str) -> None:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=.12", facecolor="#F7F9FC", edgecolor="#B8C4D6", linewidth=1.2)
        ax.add_patch(patch)
        ax.text(x + .18, y + h - .28, number, fontsize=22, weight="bold", color="#2B4C7E", va="top")
        ax.text(x + .56, y + h - .30, title, fontsize=14, weight="bold", color="#2B4C7E", va="top")

    box(.2, .35, 3.0, 6.5, "Tokenize longitudinal record", "1")
    box(3.4, 3.9, 2.2, 2.95, "Condition SEEK", "2")
    box(5.8, .35, 4.2, 6.5, "Simulate possible futures", "3")
    box(10.2, .35, 2.8, 6.5, "Aggregate clinical questions", "4")

    # Patient stream: schematic but token strings follow the actual SEEK vocabulary contract.
    token_rows = [
        ("SEX//F", "context"),
        ("RACE//...", "context"),
        ("AGEBIN_STARTYEARBIN//...", "context"),
        ("[TIMELINE_START]", "context"),
        ("ENCOUNTER_START//AMBULATORY", "encounter"),
        ("ICD10CM//1-3//I10", "diagnosis"),
        ("LOINC//...", "lab"),
        ("Q7", "lab"),
        ("ATC//1-3//A10", "medication"),
        ("ENCOUNTER_END//AMBULATORY", "encounter"),
        ("TIME//1mo-3mo", "time"),
        ("ENCOUNTER_START//ED", "encounter"),
        ("CHIEF_COMPLAINT//...", "context"),
    ]
    y = 5.9
    for text, family in token_rows:
        ax.add_patch(Rectangle((.55, y - .24), .18, .28, facecolor=family_colors[family], edgecolor="none"))
        ax.text(.82, y - .10, text, fontsize=8.2, va="center")
        y -= .39
    ax.text(.55, .63, "Illustrative token stream; no patient identifiers", fontsize=7.5, color="0.38")

    # SEEK model block.
    model = FancyBboxPatch((3.78, 4.55), 1.45, 1.20, boxstyle="round,pad=.08,rounding_size=.18", facecolor="#E8F1FA", edgecolor="#4E79A7", linewidth=1.4)
    ax.add_patch(model)
    ax.text(4.505, 5.25, "SEEK", ha="center", va="center", fontsize=18, weight="bold", color="#2B4C7E")
    ax.text(4.505, 4.88, "autoregressive\nevent model", ha="center", va="center", fontsize=8.5, color="#2B4C7E")
    ax.add_patch(FancyArrowPatch((3.05, 3.8), (4.0, 4.55), arrowstyle="->", mutation_scale=16, linewidth=1.4, color="#607D9D"))

    # Simulated futures: shared prefix and branching token sequences.
    base_y = [5.75, 4.65, 3.55, 2.45, 1.35]
    stream_colors = ["encounter", "diagnosis", "lab", "medication", "procedure", "time"]
    for idx, yy in enumerate(base_y):
        ax.text(6.05, yy + .13, f"simulation {idx + 1 if idx < 4 else 'N'}", fontsize=8, color="0.35")
        x = 7.0
        for j in range(14):
            family = stream_colors[(j + idx) % len(stream_colors)]
            width = .15 + .025 * ((j + idx) % 3)
            ax.add_patch(Rectangle((x, yy), width, .32, facecolor=family_colors[family], edgecolor="white", linewidth=.35))
            x += width + .018
        if idx == 3:
            ax.text(8.75, yy + .12, "⋮", fontsize=16, color="0.4", ha="center")
    ax.add_patch(FancyArrowPatch((5.25, 5.05), (6.1, 5.75), arrowstyle="->", mutation_scale=14, linewidth=1.2, color="#607D9D"))
    ax.add_patch(FancyArrowPatch((5.25, 5.05), (6.1, 1.55), arrowstyle="->", mutation_scale=14, linewidth=1.2, color="#607D9D", connectionstyle="arc3,rad=.22"))

    # Aggregation panel: formulas instead of invented example probabilities.
    items = [
        ("Current encounter", "event frequencies / completion"),
        ("Next encounter", "type, timing, content"),
        ("30–90 day", "acute-care outcomes"),
        ("2–10 year", "incident disease outcomes"),
    ]
    yy = 5.65
    for title, subtitle in items:
        ax.text(10.55, yy, title, fontsize=10.5, weight="bold", color="#1B6E5F")
        ax.text(10.55, yy - .28, subtitle, fontsize=8.2, color="0.34")
        yy -= 1.12
    ax.text(10.55, 1.02, "P(event) = trajectories containing event / N", fontsize=8.5, family="monospace", color="#2B4C7E")

    ax.text(.2, 7.02, "SEEK: longitudinal event modeling and simulation-based inference", fontsize=17, weight="bold", color="#26384A")
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "overview/00_seek_overview")
    return {
        "key": "overview/00_seek_overview",
        "title": "SEEK tokenization, pretraining, and simulation-based inference",
        "png": png,
        "pdf": pdf,
        "ci_note": "Schematic generated from SEEK's tokenizer and evaluation contracts. Example token strings are illustrative and no numerical patient prediction is asserted.",
    }


def _decode_demo_token(token: str) -> tuple[str, str] | None:
    if token.startswith("SEX//"):
        return "sex", token.split("//", 1)[1]
    if token.startswith("RACE//"):
        return "race", token.split("//", 1)[1]
    if token.startswith("AGEBIN_STARTYEARBIN//"):
        value = token.split("//", 1)[1]
        return "age_start", value.split(",", 1)[0]
    return None


def _age_group(label: str) -> str:
    if label.startswith("LT"):
        upper = int(re.sub(r"\D", "", label) or 0)
        return f"<{upper}"
    if label.startswith("GE"):
        lower = int(re.sub(r"\D", "", label) or 0)
        return f"{lower}+"
    match = re.match(r"(\d+)-(\d+)", label)
    if not match:
        return label
    left = int(match.group(1))
    if left < 40:
        return "18–39"
    if left < 60:
        return "40–59"
    if left < 80:
        return "60–79"
    return "80+"


def _population_rows(project_root: Path) -> tuple[list[dict[str, str]], str | None]:
    """Characterize the model population from the first three serialized tokens."""
    import polars as pl

    token_root = project_root / "data/processed/tokenized/full"
    vocabulary_path = token_root / "metadata/vocabulary.parquet"
    if not vocabulary_path.exists():
        return [], None
    vocab = pl.read_parquet(vocabulary_path, columns=["token_id", "token"])
    mapping = {int(row[0]): str(row[1]) for row in vocab.iter_rows()}
    split_counts: dict[str, int] = {}
    demo_counts: dict[tuple[str, str], int] = {}
    total = 0
    for split in ("train", "tuning", "held_out"):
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
        split_counts[split] = q.height
        total += q.height
        for row in q.iter_rows(named=True):
            for field in ("t0", "t1", "t2"):
                token = mapping.get(int(row[field])) if row[field] is not None else None
                if token is None:
                    continue
                decoded = _decode_demo_token(token)
                if decoded is None:
                    continue
                group, value = decoded
                if group == "age_start":
                    value = _age_group(value)
                demo_counts[(group, value)] = demo_counts.get((group, value), 0) + 1
    if total == 0:
        return [], None
    rows: list[dict[str, str]] = [
        {"Characteristic": "Population, N", "Value": f"{total:,}"},
        *[
            {"Characteristic": f"Split: {split}", "Value": f"{count:,} ({count / total:.1%})"}
            for split, count in split_counts.items()
        ],
    ]
    for group, label in (("sex", "Sex"), ("race", "Race"), ("age_start", "Age at timeline start")):
        values = sorted(
            ((value, count) for (kind, value), count in demo_counts.items() if kind == group),
            key=lambda item: (-item[1], item[0]),
        )
        for value, count in values:
            rows.append({"Characteristic": f"{label}: {value}", "Value": f"{count:,} ({count / total:.1%})"})
    return rows, str(token_root)


def population_outcome_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    population, source = _population_rows(project_root)
    manifest_path = project_root / "benchmarks/seek-foundation-v1.1.0/cohorts/cohort_set_manifest.json"
    if not manifest_path.exists() and not population:
        return None
    rows: list[dict[str, str]] = []
    rows.extend(population)
    if rows:
        rows.append({"Characteristic": "— Frozen forecast cohorts —", "Value": ""})
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for panel, payload in (manifest.get("panels") or {}).items():
            rows.append({"Characteristic": f"{panel}: sampled cases", "Value": f"{int(payload.get('case_count') or 0):,}"})
            for outcome, counts in (payload.get("outcome_label_counts") or {}).items():
                positive = int(counts.get("positive") or 0)
                negative = int(counts.get("negative") or 0)
                denom = positive + negative
                prevalence = positive / denom if denom else float("nan")
                rows.append({
                    "Characteristic": outcome,
                    "Value": f"{positive:,}/{denom:,} ({prevalence:.2%})" if denom else "NA",
                })
    return _render_table(
        root=root,
        key="tables/table1_population_outcomes",
        title="Table 1. Population and frozen outcome characteristics",
        columns=("Characteristic", "Value"),
        rows=rows,
        table_number=1,
        font_size=7.8,
        caption=(
            "Population characteristics are derived from the first three demographic/context tokens in the frozen full tokenized dataset (sex, race, and age-at-timeline-start bin) when those artifacts are available. Outcome rows are read from the frozen seek-foundation-v1.1.0 cohort-set manifest and report positive/scored cases and prevalence for each prespecified horizon."
        ),
    )


def tokenization_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    import polars as pl

    summary_path = project_root / "reports/tokenization/full/vocabulary_summary.csv"
    vocab_path = project_root / "data/processed/tokenized/full/metadata/vocabulary.parquet"
    counts: dict[str, int] = {}
    if summary_path.exists():
        try:
            summary = pl.read_csv(summary_path)
            category_col = next((column for column in ("category", "token_category", "event_type") if column in summary.columns), None)
            count_col = next((column for column in ("unique_tokens", "number_of_unique_tokens", "vocabulary_size", "count") if column in summary.columns), None)
            if category_col and count_col:
                for row in summary.select([category_col, count_col]).iter_rows(named=True):
                    counts[str(row[category_col])] = int(row[count_col])
        except Exception:
            counts = {}
    if not counts and vocab_path.exists():
        vocab = pl.read_parquet(vocab_path)
        if "category" in vocab.columns:
            grouped = vocab.group_by("category").len().sort("category")
            counts = {str(row["category"]): int(row["len"]) for row in grouped.to_dicts()}
    if not counts:
        return None
    preferred = (
        "sex", "race", "age_start", "encounter_start", "encounter_end",
        "department_specialty", "chief_complaint", "chief_complaint_body_location",
        "diagnosis", "numeric_lab", "quantile", "medication", "procedure", "time", "special", "other",
    )
    rows = [
        {
            "Token family": CATEGORY_LABELS.get(category, category.replace("_", " ").title()),
            "Encoding": ENCODING_RULES.get(category, "Tokenizer-defined"),
            "Unique tokens": f"{counts[category]:,}",
        }
        for category in preferred
        if category in counts
    ]
    return _render_table(
        root=root,
        key="tables/table2_tokenization_details",
        title="Table 2. SEEK tokenization details",
        columns=("Token family", "Encoding", "Unique tokens"),
        rows=rows,
        table_number=2,
        font_size=7.8,
        caption=(
            "SEEK token families and frozen vocabulary sizes. Counts reuse the Curiosity-style vocabulary summary already produced by the tokenizer when available, falling back to grouping the frozen vocabulary.parquet by its tokenizer-assigned category. Hierarchical ICD-10-CM and ATC encodings may use up to three tokens; numeric laboratory values use retained LOINC tokens plus train-fitted adaptive quantile tokens."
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
    rows: list[dict[str, str]] = []
    for profile, label in (("seek-t", "SEEK-T"), ("seek-s", "SEEK-S"), ("seek-m", "SEEK-M"), ("seek-l", "SEEK-L")):
        model = models.get(profile) or {}
        q = frame.filter(pl.col("model_label") == label)
        params = None
        planned_tokens = None
        if q.height:
            p = q.get_column("parameter_count").drop_nulls().unique().to_list()
            params = int(p[0]) if p else None
            t = q.get_column("planned_total_tokens").drop_nulls().unique().to_list()
            planned_tokens = int(t[0]) if t else None
        flops = None if params is None or planned_tokens is None else 6.0 * params * planned_tokens
        rows.append({
            "Model": label,
            "Parameters": "NA" if params is None else f"{params / 1e6:.1f}M" if params < 1e9 else f"{params / 1e9:.2f}B",
            "Layers": str(model.get("num_hidden_layers", "NA")),
            "Hidden": str(model.get("hidden_size", "NA")),
            "Heads": str(model.get("num_attention_heads", "NA")),
            "KV heads": str(model.get("num_key_value_heads", "NA")),
            "MLP": str(model.get("intermediate_size", "NA")),
            "Context": f"{context:,}",
            "Train tokens": "NA" if planned_tokens is None else f"{planned_tokens / 1e6:.1f}M",
            "Approx. compute": "NA" if flops is None else f"{flops / 1e15:.1f} PFLOP",
        })
    return _render_table(
        root=root,
        key="tables/table3_model_architecture",
        title="Table 3. SEEK model architecture and matched training compute",
        columns=("Model", "Parameters", "Layers", "Hidden", "Heads", "KV heads", "MLP", "Context", "Train tokens", "Approx. compute"),
        rows=rows,
        table_number=3,
        font_size=7.4,
        caption=(
            "Architecture hyperparameters are read from config/training/seek.yaml and parameter counts/training-token budgets from the scaling run metadata. Approximate training compute uses the common dense-transformer proxy FLOPs ≈ 6 × trainable parameters × training tokens; it is an algorithmic comparison metric rather than a hardware FLOP counter."
        ),
    )
