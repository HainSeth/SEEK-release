"""v8 review packet with first-class, distinctly numbered alternate figures."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.reporting.scaling_review_packet import (
    _add_internal_links,
    _asset_title,
    _page_size_for_image,
    _provenance_rows,
    _wrap,
)
from seek.reporting.scaling_review_packet_v6 import (
    _ordered_tables,
    _table_page,
)


def _base_number(value: Any) -> int:
    return int(value)


def _expanded_review_figures(figures: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand alternates and assign stable display numbers such as 3a/3b.

    A figure without alternates keeps its integer manuscript number.  If a
    figure has one or more requested alternatives, the primary becomes ``Na``
    and alternatives are ``Nb``, ``Nc``, ... in their declared order.  The
    scientific base figure number is retained separately for sorting/manifest
    compatibility.
    """
    ordered = sorted((dict(row) for row in figures), key=lambda row: _base_number(row["figure_number"]))
    expanded: list[dict[str, Any]] = []
    for source in ordered:
        base = _base_number(source["figure_number"])
        alternatives = list(source.get("alternates") or [])
        primary = dict(source)
        primary["display_number"] = f"{base}a" if alternatives else str(base)
        primary["variant_label"] = "primary"
        primary["alternates"] = []
        expanded.append(primary)
        for index, alternate in enumerate(alternatives, start=1):
            suffix = chr(ord("a") + index)
            label = str(alternate.get("label") or f"alternate {index}")
            alternate_row = {
                **source,
                "key": f"{source['key']}::alternate::{label}",
                "display_number": f"{base}{suffix}",
                "variant_label": label,
                "title": f"{source['title']} — {label}",
                "png": str(alternate["png"]),
                "pdf": str(alternate.get("pdf") or ""),
                "caption": f"{source['caption']} Alternate view: {label}.",
                "alternates": [],
            }
            expanded.append(alternate_row)
    return expanded


def _caption_rows(figures: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return _expanded_review_figures(figures)


def write_caption_exports(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]] = (),
    output_root: Path,
) -> dict[str, Path]:
    root = Path(output_root).resolve()
    expanded = _caption_rows(figures)
    ordered_tables = _ordered_tables(tables)
    markdown = root / "captions.md"
    tsv = root / "captions.tsv"
    table_tsv = root / "table_captions.tsv"

    lines = ["# SEEK manuscript captions", "", "## Figures", ""]
    for row in expanded:
        display = str(row["display_number"])
        title = str(row["title"])
        lines.extend(
            [
                f"### Figure {display}. {title}", "", str(row["caption"]), "",
                f"- Section: `{row['section']}`",
                f"- Figure key: `{row['key']}`",
                f"- Variant: `{row.get('variant_label', 'primary')}`",
                f"- PNG: `{row['png']}`",
                f"- PDF: `{row['pdf']}`", "",
            ]
        )
    if ordered_tables:
        lines.extend(["## Tables", ""])
        for row in ordered_tables:
            title = _asset_title(row, prefix="Table", number_key="table_number")
            lines.extend(
                [
                    f"### Table {int(row['table_number'])}. {title}", "", str(row["caption"]), "",
                    f"- Table key: `{row['key']}`", f"- CSV: `{row['csv']}`",
                    f"- Markdown: `{row['md']}`", f"- Review rendering: `{row.get('render_mode', 'text')}`", "",
                ]
            )
    markdown.write_text("\n".join(lines), encoding="utf-8")

    fields = (
        "figure_number", "display_number", "variant_label", "key", "section", "title",
        "subfigures", "shows", "generation", "ci_note", "caption", "png", "pdf", "html",
    )
    with tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader(); writer.writerows(expanded)
    table_fields = ("table_number", "key", "title", "caption", "csv", "md", "render_mode")
    with table_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table_fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader(); writer.writerows(ordered_tables)
    return {"captions_markdown": markdown, "captions_tsv": tsv, "table_captions_tsv": table_tsv}


def _toc_layout(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any] | None,
) -> list[list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    current_section: str | None = None
    asset_index = 0
    for row in figures:
        section = str(row["section"])
        if section != current_section:
            items.append({"kind": "section", "label": section})
            current_section = section
        items.append(
            {
                "kind": "asset",
                "label": f"Figure {row['display_number']}. {row['title']}",
                "asset_index": asset_index,
            }
        )
        asset_index += 1
    if tables:
        items.append({"kind": "section", "label": "Tables"})
        for row in tables:
            title = _asset_title(row, prefix="Table", number_key="table_number")
            items.append({"kind": "asset", "label": f"Table {int(row['table_number'])}. {title}", "asset_index": asset_index})
            asset_index += 1

    first_y = 0.84 - 0.022 * len(_provenance_rows(provenance)) - 0.02 - 0.032
    pages: list[list[dict[str, Any]]] = [[]]
    y = first_y
    for item in items:
        if y < 0.12:
            pages.append([]); y = 0.90
        pages[-1].append({**item, "y": y})
        y -= 0.025 if item["kind"] == "section" else 0.023
    return pages


def _front_matter(
    pdf: Any,
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]],
    title: str,
    provenance: Mapping[str, Any] | None,
) -> tuple[int, list[dict[str, Any]]]:
    import matplotlib.pyplot as plt

    pages = _toc_layout(figures=figures, tables=tables, provenance=provenance)
    front_pages = len(pages); links: list[dict[str, Any]] = []
    for toc_page_index, rows in enumerate(pages):
        fig = plt.figure(figsize=(8.5, 11.0))
        if toc_page_index == 0:
            fig.text(0.08, 0.93, title, fontsize=20, weight="bold", va="top")
            fig.text(0.08, 0.885, "Automatically generated review packet. Captions describe experiment inputs, estimands, retained artifacts, uncertainty, and rendering choices without interpretive conclusions.", fontsize=10, va="top", wrap=True)
            y = 0.84
            for label, value in _provenance_rows(provenance):
                fig.text(0.08, y, f"{label}: {value}", fontsize=8.5, va="top"); y -= 0.022
            y -= 0.02; fig.text(0.08, y, "Contents", fontsize=13, weight="bold", va="top")
        else:
            fig.text(0.08, 0.95, "Contents (continued)", fontsize=13, weight="bold", va="top")
        for item in rows:
            y = float(item["y"])
            if item["kind"] == "section":
                fig.text(0.08, y, str(item["label"]), fontsize=9.5, weight="bold", va="top"); continue
            target_page_index = front_pages + int(item["asset_index"])
            fig.text(0.10, y, str(item["label"]), fontsize=8.3, va="top")
            fig.text(0.93, y, str(target_page_index + 1), fontsize=8.3, va="top", ha="right")
            links.append(
                {
                    "source_page_index": toc_page_index,
                    "target_page_index": target_page_index,
                    "rect": [0.095 * 8.5 * 72.0, (y - .018) * 11.0 * 72.0, .94 * 8.5 * 72.0, (y + .008) * 11.0 * 72.0],
                }
            )
        pdf.savefig(fig); plt.close(fig)
    return front_pages, links


def _image_page(
    pdf: Any,
    *,
    row: Mapping[str, Any],
    root: Path,
    with_caption: bool,
    page_number: int,
) -> None:
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    image = mpimg.imread(root / str(row["png"]))
    width, height = _page_size_for_image(image); landscape = width > height
    fig = plt.figure(figsize=(width, height))
    fig.text(0.055, 0.965, f"Figure {row['display_number']}. {row['title']}", fontsize=13, weight="bold", va="top")
    image_bottom = (0.30 if landscape else 0.28) if with_caption else 0.075
    image_height = (0.62 if landscape else 0.64) if with_caption else 0.82
    ax = fig.add_axes([0.045, image_bottom, 0.91, image_height]); ax.imshow(image); ax.axis("off")
    if with_caption:
        fig.text(0.06, 0.055, _wrap(str(row["caption"]), landscape=landscape, caption=True), fontsize=8.25, va="bottom", ha="left")
    fig.text(0.95, 0.02, str(page_number), fontsize=7.5, ha="right", va="bottom")
    pdf.savefig(fig); plt.close(fig)


def build_review_packets(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]] = (),
    output_root: Path,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    from matplotlib.backends.backend_pdf import PdfPages

    root = Path(output_root).resolve()
    review_figures = _expanded_review_figures(figures)
    ordered_tables = _ordered_tables(tables)
    if not review_figures and not ordered_tables:
        return {}
    exports = write_caption_exports(figures=figures, tables=ordered_tables, output_root=root)
    plain = root / "review_packet.pdf"; captioned = root / "review_packet_with_captions.pdf"
    for path, with_caption, title in (
        (plain, False, "SEEK manuscript assets - review packet"),
        (captioned, True, "SEEK manuscript assets - review packet with captions"),
    ):
        with PdfPages(path) as pdf:
            front_pages, links = _front_matter(pdf, figures=review_figures, tables=ordered_tables, title=title, provenance=provenance)
            page_number = front_pages + 1
            for row in review_figures:
                _image_page(pdf, row=row, root=root, with_caption=with_caption, page_number=page_number); page_number += 1
            for row in ordered_tables:
                _table_page(pdf, row=row, root=root, with_caption=with_caption, page_number=page_number); page_number += 1
            _add_internal_links(pdf, links)
    return {**exports, "review_packet": plain, "review_packet_with_captions": captioned}
