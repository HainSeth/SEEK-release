"""v6 review packet: native PDF links plus vector/text manuscript tables."""
from __future__ import annotations

import csv
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.reporting.scaling_review_packet import (
    _add_internal_links,
    _asset_title,
    _front_matter,
    _image_page,
    _ordered_figures,
    _ordered_tables,
)


def write_caption_exports(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]] = (),
    output_root: Path,
) -> dict[str, Path]:
    root = Path(output_root).resolve()
    ordered = _ordered_figures(figures)
    ordered_tables = _ordered_tables(tables)
    markdown = root / "captions.md"
    tsv = root / "captions.tsv"
    table_tsv = root / "table_captions.tsv"

    lines = ["# SEEK manuscript captions", "", "## Figures", ""]
    for row in ordered:
        title = _asset_title(row, prefix="Figure", number_key="figure_number")
        lines.extend([
            f"### Figure {int(row['figure_number'])}. {title}", "", str(row["caption"]), "",
            f"- Section: `{row['section']}`", f"- Figure key: `{row['key']}`",
            f"- PNG: `{row['png']}`", f"- PDF: `{row['pdf']}`", "",
        ])
        for alternate in row.get("alternates") or []:
            lines.append(f"  - Alternate ({alternate.get('label')}): `{alternate.get('png')}` / `{alternate.get('pdf')}`")
    if ordered_tables:
        lines.extend(["## Tables", ""])
        for row in ordered_tables:
            title = _asset_title(row, prefix="Table", number_key="table_number")
            lines.extend([
                f"### Table {int(row['table_number'])}. {title}", "", str(row["caption"]), "",
                f"- Table key: `{row['key']}`", f"- CSV: `{row['csv']}`", f"- Markdown: `{row['md']}`",
                f"- Review rendering: `{row.get('render_mode', 'text')}`", "",
            ])
    markdown.write_text("\n".join(lines), encoding="utf-8")

    fields = (
        "figure_number", "key", "section", "title", "subfigures", "shows",
        "generation", "ci_note", "caption", "png", "pdf",
    )
    with tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader(); writer.writerows(ordered)
    table_fields = ("table_number", "key", "title", "caption", "csv", "md", "render_mode")
    with table_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table_fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader(); writer.writerows(ordered_tables)
    return {"captions_markdown": markdown, "captions_tsv": tsv, "table_captions_tsv": table_tsv}


def _expanded_review_figures(figures: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand requested alternates into real review-PDF pages and TOC entries."""

    expanded: list[dict[str, Any]] = []
    for source in _ordered_figures(figures):
        row = dict(source)
        expanded.append(row)
        for alternate in row.get("alternates") or []:
            label = str(alternate.get("label") or "alternate")
            alternate_row = {
                **row,
                "key": f"{row['key']}::alternate::{label}",
                "title": f"{row['title']} — alternate: {label}",
                "png": str(alternate["png"]),
                "pdf": str(alternate.get("pdf") or ""),
                "caption": f"{row['caption']} Alternate view: {label}.",
                "alternates": [],
            }
            expanded.append(alternate_row)
    return expanded


def _table_payload(row: Mapping[str, Any], root: Path) -> tuple[list[str], list[dict[str, str]]]:
    columns = [str(value) for value in row.get("columns") or []]
    rows = [dict(value) for value in row.get("rows") or []]
    if columns and rows:
        return columns, [{column: str(value.get(column, "")) for column in columns} for value in rows]
    csv_path = root / str(row["csv"])
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = [{column: str(value.get(column, "")) for column in columns} for value in reader]
    return columns, rows


def _wrap_cell(text: str, width: int) -> str:
    parts = str(text).splitlines() or [""]
    wrapped: list[str] = []
    for part in parts:
        wrapped.extend(textwrap.wrap(part, width=width, break_long_words=False, break_on_hyphens=False) or [""])
    return "\n".join(wrapped)


def _table_page(
    pdf: Any,
    *,
    row: Mapping[str, Any],
    root: Path,
    with_caption: bool,
    page_number: int,
) -> None:
    """Render a selectable vector-text table directly into the review PDF."""
    import matplotlib.pyplot as plt

    columns, data = _table_payload(row, root)
    if not columns:
        return
    layout = dict(row.get("review_layout") or {})
    figsize = tuple(float(value) for value in layout.get("figsize", (11.0, 8.5)))
    fig = plt.figure(figsize=figsize)
    title = _asset_title(row, prefix="Table", number_key="table_number")
    fig.text(0.045, 0.965, f"Table {int(row['table_number'])}. {title}", fontsize=13, weight="bold", va="top")

    nrows = max(1, len(data)); ncols = max(1, len(columns))
    caption_space = float(layout.get("caption_space", 0.17 if with_caption else 0.06))
    ax_height = float(layout.get("ax_height", 0.75 if with_caption else 0.84))
    ax = fig.add_axes([0.035, caption_space, 0.93, ax_height])
    ax.axis("off")

    requested_wrap = layout.get("wrap_widths")
    if requested_wrap is not None and len(requested_wrap) == ncols:
        wrap_widths = [max(8, int(value)) for value in requested_wrap]
    else:
        common = max(12, int(95 / ncols))
        wrap_widths = [common] * ncols
    display = [
        [_wrap_cell(value.get(column, ""), wrap_widths[index]) for index, column in enumerate(columns)]
        for value in data
    ]
    labels = [_wrap_cell(column, max(10, wrap_widths[index])) for index, column in enumerate(columns)]

    requested_widths = layout.get("col_widths")
    col_widths = None
    if requested_widths is not None and len(requested_widths) == ncols:
        values = [float(value) for value in requested_widths]
        total = sum(values)
        col_widths = [value / total for value in values] if total > 0 else None
    table = ax.table(
        cellText=display,
        colLabels=labels,
        loc="center",
        cellLoc="left",
        colLoc="left",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    default_font = max(4.5, min(7.6, 8.0 - 0.075 * max(0, nrows - 16) - 0.18 * max(0, ncols - 5)))
    table.set_fontsize(float(layout.get("font_size", default_font)))

    # Allocate a fixed total vertical budget across rows. Multi-line example
    # rows receive more space; a taller table-specific page makes those rows
    # physically taller without rasterizing the table.
    line_factor = float(layout.get("line_weight_factor", 0.48))
    max_weight = float(layout.get("max_row_weight", 3.0))
    row_weights = [float(layout.get("header_weight", 1.15))]
    for rendered_row in display:
        max_lines = max(1, max(str(value).count("\n") + 1 for value in rendered_row))
        row_weights.append(min(max_weight, 0.85 + line_factor * max_lines))
    height_budget = float(layout.get("height_budget", 0.93))
    height_unit = height_budget / max(sum(row_weights), 1.0)
    for (r, _c), cell in table.get_celld().items():
        weight = row_weights[min(r, len(row_weights) - 1)]
        cell.set_height(height_unit * weight)
        cell.set_edgecolor("0.82")
        cell.set_linewidth(0.5)
        cell.PAD = float(layout.get("cell_pad", 0.035))
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.95")
    if col_widths is None:
        try:
            table.auto_set_column_width(col=list(range(ncols)))
        except Exception:
            pass

    if with_caption:
        caption = "\n".join(textwrap.wrap(str(row["caption"]), width=int(layout.get("caption_wrap", 145)), break_long_words=False))
        fig.text(0.05, 0.045, caption, fontsize=7.8, va="bottom", ha="left")
    fig.text(0.965, 0.018, str(page_number), fontsize=7.5, ha="right", va="bottom")
    pdf.savefig(fig)
    plt.close(fig)


def build_review_packets(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]] = (),
    output_root: Path,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    from matplotlib.backends.backend_pdf import PdfPages

    root = Path(output_root).resolve()
    ordered = _ordered_figures(figures)
    review_figures = _expanded_review_figures(ordered)
    ordered_tables = _ordered_tables(tables)
    if not ordered and not ordered_tables:
        return {}
    caption_exports = write_caption_exports(figures=ordered, tables=ordered_tables, output_root=root)
    plain_path = root / "review_packet.pdf"; captioned_path = root / "review_packet_with_captions.pdf"
    for path, with_caption, title in (
        (plain_path, False, "SEEK manuscript assets - review packet"),
        (captioned_path, True, "SEEK manuscript assets - review packet with captions"),
    ):
        with PdfPages(path) as pdf:
            # Alternates are first-class review assets: they receive their own TOC
            # entry/page immediately after the parent figure, so requested
            # alternatives can never be silently omitted from the PDF packet.
            front_pages, links = _front_matter(
                pdf,
                figures=review_figures,
                tables=ordered_tables,
                title=title,
                provenance=provenance,
            )
            page_number = front_pages + 1
            for row in review_figures:
                _image_page(pdf, row=row, root=root, with_caption=with_caption, page_number=page_number, prefix="Figure", number_key="figure_number")
                page_number += 1
            for row in ordered_tables:
                _table_page(pdf, row=row, root=root, with_caption=with_caption, page_number=page_number)
                page_number += 1
            _add_internal_links(pdf, links)
    return {**caption_exports, "review_packet": plain_path, "review_packet_with_captions": captioned_path}