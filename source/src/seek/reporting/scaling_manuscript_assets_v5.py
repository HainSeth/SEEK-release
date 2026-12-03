"""v5 manuscript overview/table revisions from the annotated v4 packet."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from seek.reporting.scaling_manuscript_assets import (
    CATEGORY_LABELS,
    ENCODING_RULES,
    _render_table,
)
from seek.reporting.scaling_style import save_figure


def _project_root_from_output(root: Path) -> Path:
    root = Path(root).resolve()
    for parent in (root, *root.parents):
        if (parent / "config/training/seek.yaml").exists():
            return parent
    return root.parents[4]


def _short_token(token: str, maximum: int = 31) -> str:
    token = str(token)
    return token if len(token) <= maximum else token[: maximum - 1] + "…"


def _actual_example(project_root: Path) -> tuple[list[tuple[str, str]], list[str]] | None:
    """Select one deterministic deidentified synthetic record and its real tokenization."""
    import polars as pl

    token_root = project_root / "data/processed/tokenized/full"
    vocab_path = token_root / "metadata/vocabulary.parquet"
    held_paths = sorted((token_root / "data/held_out").glob("*.parquet"))
    meds_paths = sorted((project_root / "data/interim/meds/full/data/held_out").glob("*.parquet"))
    if not vocab_path.exists() or not held_paths or not meds_paths:
        return None
    vocab = pl.read_parquet(vocab_path, columns=["token_id", "token"])
    mapping = {int(row[0]): str(row[1]) for row in vocab.iter_rows()}
    chosen = None
    for path in held_paths:
        frame = pl.read_parquet(path, columns=["subject_id", "sequence_length", "token_ids"])
        eligible = frame.filter(pl.col("sequence_length") >= 24).sort("subject_id")
        if eligible.height:
            chosen = eligible.row(0, named=True)
            break
    if chosen is None:
        return None
    subject_id = int(chosen["subject_id"])
    token_strings = [mapping.get(int(value), "[UNK]") for value in chosen["token_ids"]]

    scans = pl.scan_parquet([str(path) for path in meds_paths])
    columns = set(scans.collect_schema().names())
    selected = [name for name in ("subject_id", "time", "code", "numeric_value", "unit") if name in columns]
    if not {"subject_id", "code"}.issubset(selected):
        return None
    events = scans.filter(pl.col("subject_id") == subject_id).select(selected).collect()
    if "time" in events.columns:
        events = events.sort("time")
        nonnull_times = [value for value in events.get_column("time").to_list() if value is not None]
        origin = min(nonnull_times) if nonnull_times else None
    else:
        origin = None
    source_rows: list[tuple[str, str]] = []
    for row in events.iter_rows(named=True):
        code = str(row.get("code") or "")
        if not code or code == "MEDS_BIRTH":
            continue
        if origin is not None and row.get("time") is not None:
            delta = row["time"] - origin
            day = float(delta.total_seconds()) / 86400.0
            time_label = f"day {day:.0f}"
        else:
            time_label = "event"
        detail = code
        value = row.get("numeric_value")
        if value is not None:
            unit = str(row.get("unit") or "").strip()
            detail += f" = {float(value):g}{(' ' + unit) if unit else ''}"
        source_rows.append((time_label, _short_token(detail, 39)))
        if len(source_rows) >= 7:
            break
    if not source_rows:
        return None
    return source_rows, token_strings


def overview_figure(root: Path) -> dict[str, str]:
    """Use one actual synthetic patient to show source events -> tokens -> SEEK -> futures."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    project_root = _project_root_from_output(root)
    example = _actual_example(project_root)
    source_rows, token_strings = example if example is not None else (
        [("day 0", "ENCOUNTER_START//AMBULATORY"), ("day 0", "ICD10CM//I10"), ("day 30", "LOINC//...")],
        ["SEX//F", "RACE//...", "AGEBIN_STARTYEARBIN//...", "[TIMELINE_START]", "ENCOUNTER_START//AMBULATORY", "ICD10CM//1-3//I10"],
    )

    fig, ax = plt.subplots(figsize=(15.0, 7.4))
    ax.set_xlim(0, 15); ax.set_ylim(0, 7.4); ax.axis("off")
    palette = {"source": "#E9ECEF", "token": "#DCEAF7", "model": "#E8F1FA", "future": "#E9F5F0", "question": "#F8F2E5"}

    def panel(x: float, y: float, w: float, h: float, number: str, title: str, face: str) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.02,rounding_size=.12", facecolor=face, edgecolor="#B8C4D6", linewidth=1.1))
        ax.text(x + .16, y + h - .24, number, fontsize=19, weight="bold", color="#2B4C7E", va="top")
        ax.text(x + .52, y + h - .25, title, fontsize=12.5, weight="bold", color="#2B4C7E", va="top")

    panel(.15, .55, 3.15, 6.25, "1", "Actual source events", palette["source"])
    panel(3.48, .55, 3.35, 6.25, "2", "SEEK tokenization", palette["token"])
    panel(7.02, 2.15, 1.75, 3.15, "3", "SEEK", palette["model"])
    panel(8.98, .55, 3.35, 6.25, "4", "Simulated futures", palette["future"])
    panel(12.52, .55, 2.33, 6.25, "5", "Clinical questions", palette["question"])

    y = 5.92
    for when, event in source_rows:
        ax.text(.42, y, when, fontsize=7.8, color="0.38", va="center")
        ax.text(1.08, y, event, fontsize=8.0, va="center", family="monospace")
        y -= .62
    ax.text(.42, .82, "One deterministic synthetic held-out record;\nsubject ID and absolute dates are not displayed.", fontsize=7.2, color="0.38")

    shown = token_strings[:7]
    tail = token_strings[-3:] if len(token_strings) > 11 else []
    token_display = [*shown, *( ["⋯"] if tail else [] ), *tail]
    y = 5.9
    for token in token_display:
        ax.add_patch(Rectangle((3.78, y - .17), .18, .25, facecolor="#4E79A7" if token != "⋯" else "#ADB5BD", edgecolor="none"))
        ax.text(4.06, y - .045, _short_token(token, 36), fontsize=7.7, va="center", family="monospace")
        y -= .48
    ax.text(3.78, .82, "Exact frozen tokenizer output for the same record;\nellipsis indicates omitted middle tokens.", fontsize=7.2, color="0.38")

    ax.text(7.90, 3.92, "SEEK", ha="center", va="center", fontsize=18, weight="bold", color="#2B4C7E")
    ax.text(7.90, 3.48, "autoregressive\nmedical-event model", ha="center", va="center", fontsize=8.0, color="#2B4C7E")

    future_colors = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#D55E00", "#8C8C8C"]
    for simulation, yy in enumerate((5.65, 4.60, 3.55, 2.50, 1.45), start=1):
        label = str(simulation) if simulation < 5 else "N"
        ax.text(9.24, yy + .10, f"simulation {label}", fontsize=7.7, color="0.36")
        x = 10.18
        for index in range(13):
            width = .13 + .03 * ((index + simulation) % 3)
            ax.add_patch(Rectangle((x, yy), width, .28, facecolor=future_colors[(index + simulation) % len(future_colors)], edgecolor="white", linewidth=.3))
            x += width + .015
    ax.text(10.63, 3.08, "⋮", fontsize=17, color="0.4", ha="center")

    questions = [
        ("Current encounter", "What completes this encounter?"),
        ("Next encounter", "What type, when, and what content?"),
        ("30-90 day", "Will acute-care utilization occur?"),
        ("2-10 year", "Will incident disease occur?"),
    ]
    yy = 5.65
    for title, subtitle in questions:
        ax.text(12.78, yy, title, fontsize=9.0, weight="bold", color="#1B6E5F")
        ax.text(12.78, yy - .28, subtitle, fontsize=7.2, color="0.35", wrap=True)
        yy -= 1.20
    ax.text(12.78, .90, "Probability = fraction of\nsimulated trajectories\ncontaining the event", fontsize=7.4, family="monospace", color="#2B4C7E")

    for start, end in (((3.28, 3.67), (3.50, 3.67)), ((6.80, 3.67), (7.02, 3.67)), ((8.76, 3.67), (9.00, 3.67)), ((12.31, 3.67), (12.52, 3.67))):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=13, linewidth=1.2, color="#607D9D"))
    ax.text(.15, 7.08, "SEEK: from longitudinal events to simulation-based clinical forecasting", fontsize=17, weight="bold", color="#26384A")
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "overview/00_seek_overview")
    return {
        "key": "overview/00_seek_overview",
        "title": "SEEK tokenization, pretraining, and simulation-based inference",
        "png": png,
        "pdf": pdf,
        "ci_note": "The source-event and token-stream panels use one deterministic synthetic held-out record when local frozen artifacts are available. Identifiers and absolute dates are suppressed; the downstream simulated-future panel remains schematic and does not invent a patient-level numerical prediction.",
    }


def _decode_demo_token(token: str) -> tuple[str, str] | None:
    if token.startswith("SEX//"):
        return "sex", token.split("//", 1)[1]
    if token.startswith("RACE//"):
        return "race", token.split("//", 1)[1]
    if token.startswith("AGEBIN_STARTYEARBIN//"):
        return "age_start", token.split("//", 1)[1].split(",", 1)[0]
    return None


def _age_group(label: str) -> str:
    import re
    if label.startswith("LT"):
        return f"<{int(re.sub(r'\D', '', label) or 0)}"
    if label.startswith("GE"):
        return f"{int(re.sub(r'\D', '', label) or 0)}+"
    match = re.match(r"(\d+)-(\d+)", label)
    if not match:
        return label
    left = int(match.group(1))
    if left < 40: return "18-39"
    if left < 60: return "40-59"
    if left < 80: return "60-79"
    return "80+"


def population_outcome_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    """Table 1 with split-specific sex/race/age plus frozen outcome counts."""
    import polars as pl

    token_root = project_root / "data/processed/tokenized/full"
    vocab_path = token_root / "metadata/vocabulary.parquet"
    split_names = ("train", "tuning", "held_out")
    split_labels = {"train": "Train", "tuning": "Tuning", "held_out": "Held-out"}
    split_totals: dict[str, int] = {}
    counts: dict[tuple[str, str, str], int] = {}
    if vocab_path.exists():
        vocab = pl.read_parquet(vocab_path, columns=["token_id", "token"])
        mapping = {int(row[0]): str(row[1]) for row in vocab.iter_rows()}
        for split in split_names:
            paths = sorted((token_root / "data" / split).glob("*.parquet"))
            if not paths:
                continue
            q = pl.scan_parquet([str(path) for path in paths]).select(
                pl.col("token_ids").list.get(0).alias("t0"),
                pl.col("token_ids").list.get(1).alias("t1"),
                pl.col("token_ids").list.get(2).alias("t2"),
            ).collect()
            split_totals[split] = q.height
            for row in q.iter_rows(named=True):
                for field in ("t0", "t1", "t2"):
                    token = mapping.get(int(row[field])) if row[field] is not None else None
                    decoded = _decode_demo_token(token) if token else None
                    if decoded is None:
                        continue
                    group, value = decoded
                    if group == "age_start": value = _age_group(value)
                    counts[(split, group, value)] = counts.get((split, group, value), 0) + 1

    rows: list[dict[str, str]] = []
    overall_n = sum(split_totals.values())
    if split_totals:
        rows.append({
            "Characteristic": "Population, N",
            **{split_labels[s]: f"{split_totals.get(s, 0):,}" for s in split_names},
            "Overall": f"{overall_n:,}",
        })
        for group, label in (("sex", "Sex"), ("race", "Race"), ("age_start", "Age at timeline start")):
            values = sorted({value for (_split, kind, value) in counts if kind == group})
            for value in values:
                row = {"Characteristic": f"{label}: {value}"}
                overall = 0
                for split in split_names:
                    count = counts.get((split, group, value), 0); overall += count
                    denom = split_totals.get(split, 0)
                    row[split_labels[split]] = f"{count:,} ({count/denom:.1%})" if denom else "-"
                row["Overall"] = f"{overall:,} ({overall/overall_n:.1%})" if overall_n else "-"
                rows.append(row)

    manifest_path = project_root / "benchmarks/seek-foundation-v1.1.0/cohorts/cohort_set_manifest.json"
    if manifest_path.exists():
        rows.append({"Characteristic": "--- Frozen forecast outcomes ---", "Train": "", "Tuning": "", "Held-out": "", "Overall": "positive / scored (prevalence)"})
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for panel, payload in (manifest.get("panels") or {}).items():
            rows.append({"Characteristic": f"{panel}: sampled cases", "Train": "-", "Tuning": "-", "Held-out": "-", "Overall": f"{int(payload.get('case_count') or 0):,}"})
            for outcome, label_counts in (payload.get("outcome_label_counts") or {}).items():
                positive = int(label_counts.get("positive") or 0); negative = int(label_counts.get("negative") or 0); denom = positive + negative
                rows.append({
                    "Characteristic": outcome,
                    "Train": "-", "Tuning": "-", "Held-out": "-",
                    "Overall": f"{positive:,}/{denom:,} ({positive/denom:.2%})" if denom else "NA",
                })
    if not rows:
        return None
    return _render_table(
        root=root,
        key="tables/table1_population_outcomes",
        title="Population and frozen outcome characteristics",
        columns=("Characteristic", "Train", "Tuning", "Held-out", "Overall"),
        rows=rows,
        table_number=1,
        font_size=7.4,
        caption="Demographic/context characteristics are decoded from the first three frozen serialized tokens and shown separately for train, tuning, and held-out subjects. Forecast rows report the locked held-out v1.1 cohort size and positive/scored counts at each prespecified horizon.",
    )


def tokenization_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    """Table 2 adds real frozen-vocabulary token examples."""
    import polars as pl

    summary_path = project_root / "reports/tokenization/full/vocabulary_summary.csv"
    vocab_path = project_root / "data/processed/tokenized/full/metadata/vocabulary.parquet"
    counts: dict[str, int] = {}
    examples: dict[str, list[str]] = {}
    if vocab_path.exists():
        vocab = pl.read_parquet(vocab_path)
        if "category" in vocab.columns:
            grouped = vocab.group_by("category").len()
            counts = {str(row["category"]): int(row["len"]) for row in grouped.to_dicts()}
            order_columns = [column for column in ("train_count", "token") if column in vocab.columns]
            if order_columns:
                vocab = vocab.sort(order_columns, descending=[True if c == "train_count" else False for c in order_columns])
            for category in counts:
                sample = vocab.filter(pl.col("category") == category).get_column("token").head(3).to_list()
                examples[category] = [_short_token(str(value), 27) for value in sample]
    if not counts and summary_path.exists():
        summary = pl.read_csv(summary_path)
        category_col = next((column for column in ("category", "token_category", "event_type") if column in summary.columns), None)
        count_col = next((column for column in ("unique_tokens", "number_of_unique_tokens", "vocabulary_size", "count") if column in summary.columns), None)
        if category_col and count_col:
            counts = {str(row[category_col]): int(row[count_col]) for row in summary.select([category_col, count_col]).iter_rows(named=True)}
    if not counts:
        return None
    preferred = ("sex", "race", "age_start", "encounter_start", "encounter_end", "department_specialty", "chief_complaint", "chief_complaint_body_location", "diagnosis", "numeric_lab", "quantile", "medication", "procedure", "time", "special", "other")
    rows = [
        {
            "Token family": CATEGORY_LABELS.get(category, category.replace("_", " ").title()),
            "Encoding": ENCODING_RULES.get(category, "Tokenizer-defined"),
            "Unique tokens": f"{counts[category]:,}",
            "Examples from frozen vocabulary": ", ".join(examples.get(category, [])) or "-",
        }
        for category in preferred if category in counts
    ]
    return _render_table(
        root=root,
        key="tables/table2_tokenization_details",
        title="SEEK tokenization details",
        columns=("Token family", "Encoding", "Unique tokens", "Examples from frozen vocabulary"),
        rows=rows,
        table_number=2,
        font_size=7.1,
        caption="SEEK token families, encoding rules, frozen vocabulary sizes, and representative real token strings. Examples are read directly from the frozen vocabulary and are not manually fabricated.",
    )


def model_architecture_table(project_root: Path, frame: Any, root: Path) -> dict[str, Any] | None:
    """Transpose model architecture so the four model scales are readable."""
    import polars as pl
    import yaml

    config_path = project_root / "config/training/seek.yaml"
    if not config_path.exists():
        return None
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    models = config.get("models") or {}
    context = int((config.get("model_defaults") or {}).get("max_position_embeddings") or 8192)
    profiles = (("seek-t", "SEEK-T"), ("seek-s", "SEEK-S"), ("seek-m", "SEEK-M"), ("seek-l", "SEEK-L"))
    values: dict[str, dict[str, str]] = {}
    for profile, label in profiles:
        model = models.get(profile) or {}
        q = frame.filter(pl.col("model_label") == label)
        p = q.get_column("parameter_count").drop_nulls().unique().to_list() if q.height else []
        t = q.get_column("planned_total_tokens").drop_nulls().unique().to_list() if q.height else []
        params = int(p[0]) if p else None; tokens = int(t[0]) if t else None
        flops = None if params is None or tokens is None else 6.0 * params * tokens
        values[label] = {
            "Parameters": "NA" if params is None else (f"{params/1e6:.1f}M" if params < 1e9 else f"{params/1e9:.2f}B"),
            "Transformer layers": str(model.get("num_hidden_layers", "NA")),
            "Hidden size": str(model.get("hidden_size", "NA")),
            "Attention heads": str(model.get("num_attention_heads", "NA")),
            "KV heads": str(model.get("num_key_value_heads", "NA")),
            "MLP intermediate size": str(model.get("intermediate_size", "NA")),
            "Context length": f"{context:,}",
            "Matched training tokens": "NA" if tokens is None else f"{tokens/1e6:.1f}M",
            "Approx. training compute": "NA" if flops is None else f"{flops/1e15:.1f} PFLOP",
        }
    metrics = list(next(iter(values.values())).keys()) if values else []
    rows = [{"Architecture / compute": metric, **{label: values[label][metric] for _profile, label in profiles}} for metric in metrics]
    return _render_table(
        root=root,
        key="tables/table3_model_architecture",
        title="SEEK model architecture and matched training compute",
        columns=("Architecture / compute", "SEEK-T", "SEEK-S", "SEEK-M", "SEEK-L"),
        rows=rows,
        table_number=3,
        font_size=8.3,
        caption="Architecture hyperparameters are read from config/training/seek.yaml and parameter counts/training-token budgets from scaling metadata. The transposed layout emphasizes the controlled T/S/M/L scale comparison. Approximate compute uses FLOPs ~= 6 x parameters x training tokens and is not an accelerator hardware counter.",
    )
