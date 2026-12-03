"""Second-pass review refinements for SEEK manuscript text tables."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from seek.reporting.scaling_tables_v6 import (
    _text_table_record,
    population_outcome_table as _population_outcome_table,
    tokenization_table as _tokenization_table,
)


_TABLE1_LAYOUT = {
    # A deliberately wider characteristic column keeps long age/outcome labels
    # on one line whenever possible instead of spending vertical space wrapping.
    "figsize": (12.0, 8.5),
    "col_widths": (0.36, 0.16, 0.16, 0.16, 0.16),
    "wrap_widths": (48, 18, 18, 18, 18),
    "font_size": 7.1,
    "line_weight_factor": 0.42,
    "max_row_weight": 2.6,
    "height_budget": 0.95,
    "cell_pad": 0.04,
    "caption_wrap": 160,
}

_TABLE2_LAYOUT = {
    # Table 2 is intentionally larger than the other review tables because both
    # example columns contain multi-line token strings. Explicit column widths
    # make the examples readable while preserving selectable/vector PDF text.
    "figsize": (14.0, 10.5),
    "col_widths": (0.15, 0.20, 0.08, 0.24, 0.33),
    "wrap_widths": (20, 30, 12, 36, 48),
    "font_size": 7.25,
    "line_weight_factor": 0.60,
    "max_row_weight": 3.8,
    "height_budget": 0.97,
    "cell_pad": 0.05,
    "caption_wrap": 180,
}

# These are contract examples, used only when no observed contiguous hierarchy
# can be recovered from the local frozen train sequences. They follow the
# tokenizer's documented punctuation-stripped 1-3 / 4-5 / 6-7 factorization.
_FALLBACK_HIERARCHIES = {
    "diagnosis": (
        "Illustrative ICD-10-CM E11.9\n"
        "  ICD10CM//1-3//E11\n"
        "  ICD10CM//4-5//9"
    ),
    "medication": (
        "Illustrative ATC N02BE01\n"
        "  ATC//1-3//N02\n"
        "  ATC//4-5//BE\n"
        "  ATC//6-7//01"
    ),
}


def population_outcome_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    record = _population_outcome_table(project_root, root)
    if record is not None:
        record["review_layout"] = dict(_TABLE1_LAYOUT)
    return record


def _hierarchy_kind(token_family: str) -> str | None:
    normalized = str(token_family).strip().lower()
    if "diagnos" in normalized or "icd" in normalized:
        return "diagnosis"
    if "medication" in normalized or "atc" in normalized:
        return "medication"
    return None


def tokenization_table(project_root: Path, root: Path) -> dict[str, Any] | None:
    record = _tokenization_table(project_root, root)
    if record is None:
        return None

    rows = [dict(row) for row in record.get("rows") or []]
    hierarchy_column = "Hierarchical token group example"
    for row in rows:
        kind = _hierarchy_kind(str(row.get("Token family") or ""))
        current = str(row.get(hierarchy_column) or "").strip()
        if kind is not None and current in {"", "—", "-", "NA", "N/A"}:
            row[hierarchy_column] = _FALLBACK_HIERARCHIES[kind]
        elif kind is None and current in {"", "—", "-"}:
            row[hierarchy_column] = "Not applicable"

    caption = (
        "Vocabulary sizes and readable examples are derived from the frozen vocabulary. "
        "For ICD-10-CM and ATC, the final column shows a real contiguous hierarchical "
        "token group from a frozen training sequence when one can be recovered. If local "
        "training shards do not expose an observed group, a clearly labeled illustrative "
        "example is supplied using the documented punctuation-stripped 1–3 / 4–5 / 6–7 "
        "tokenizer contract."
    )
    rewritten = _text_table_record(
        root=root,
        key=str(record["key"]),
        title=str(record["title"]),
        columns=tuple(str(value) for value in record["columns"]),
        rows=rows,
        table_number=int(record["table_number"]),
        caption=caption,
    )
    rewritten["review_layout"] = dict(_TABLE2_LAYOUT)
    return rewritten