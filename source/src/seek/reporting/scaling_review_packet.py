"""Build review PDFs and caption exports for the SEEK manuscript battery."""
from __future__ import annotations

import csv
import re
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence


def _ordered_figures(figures: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return sorted((dict(row) for row in figures), key=lambda row: int(row["figure_number"]))


def _ordered_tables(tables: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return sorted((dict(row) for row in tables), key=lambda row: int(row["table_number"]))


def _asset_title(row: Mapping[str, Any], *, prefix: str, number_key: str) -> str:
    """Return title text without duplicating an embedded ``Figure/Table N.`` prefix."""
    number = int(row[number_key])
    title = str(row["title"]).strip()
    pattern = rf"^{re.escape(prefix)}\s+{number}\s*[.:]\s*"
    return re.sub(pattern, "", title, count=1, flags=re.IGNORECASE).strip()


def write_caption_exports(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]] = (),
    output_root: Path,
) -> dict[str, Path]:
    """Write human- and machine-readable figure/table caption files."""
    root = Path(output_root).resolve()
    ordered = _ordered_figures(figures)
    ordered_tables = _ordered_tables(tables)
    markdown = root / "captions.md"
    tsv = root / "captions.tsv"
    table_tsv = root / "table_captions.tsv"

    lines = ["# SEEK manuscript captions", "", "## Figures", ""]
    for row in ordered:
        title = _asset_title(row, prefix="Figure", number_key="figure_number")
        lines.extend(
            [
                f"### Figure {int(row['figure_number'])}. {title}",
                "",
                str(row["caption"]),
                "",
                f"- Section: `{row['section']}`",
                f"- Figure key: `{row['key']}`",
                f"- PNG: `{row['png']}`",
                f"- PDF: `{row['pdf']}`",
                "",
            ]
        )
    if ordered_tables:
        lines.extend(["## Tables", ""])
        for row in ordered_tables:
            title = _asset_title(row, prefix="Table", number_key="table_number")
            lines.extend(
                [
                    f"### Table {int(row['table_number'])}. {title}",
                    "",
                    str(row["caption"]),
                    "",
                    f"- Table key: `{row['key']}`",
                    f"- PNG: `{row['png']}`",
                    f"- PDF: `{row['pdf']}`",
                    f"- CSV: `{row['csv']}`",
                    f"- Markdown: `{row['md']}`",
                    "",
                ]
            )
    markdown.write_text("\n".join(lines), encoding="utf-8")

    fields = (
        "figure_number", "key", "section", "title", "subfigures", "shows",
        "generation", "ci_note", "caption", "png", "pdf",
    )
    with tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)

    table_fields = ("table_number", "key", "title", "caption", "png", "pdf", "csv", "md")
    with table_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table_fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered_tables)
    return {
        "captions_markdown": markdown,
        "captions_tsv": tsv,
        "table_captions_tsv": table_tsv,
    }


def _page_size_for_image(image: Any) -> tuple[float, float]:
    height, width = image.shape[:2]
    return (11.0, 8.5) if width >= 1.08 * height else (8.5, 11.0)


def _wrap(text: str, *, landscape: bool, caption: bool = False) -> str:
    width = 125 if landscape else 92
    if caption:
        width -= 8
    return "\n".join(textwrap.wrap(str(text), width=width, break_long_words=False))


def _provenance_rows(provenance: Mapping[str, Any] | None) -> list[tuple[str, Any]]:
    if not provenance:
        return []
    rows: list[tuple[str, Any]] = []
    for label, key in (
        ("Created", "created_at_utc"),
        ("Results", "results_path"),
        ("Matched exposure", "matched_exposure"),
        ("Source commit", "source_commit"),
    ):
        value = provenance.get(key)
        if value is not None:
            rows.append((label, value))
    return rows


def _toc_layout(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any] | None,
) -> list[list[dict[str, Any]]]:
    """Lay out TOC rows before rendering so physical target pages are known."""
    ordered = _ordered_figures(figures)
    ordered_tables = _ordered_tables(tables)
    items: list[dict[str, Any]] = []
    current_section: str | None = None
    asset_index = 0
    for row in ordered:
        section = str(row["section"])
        if section != current_section:
            items.append({"kind": "section", "label": section})
            current_section = section
        title = _asset_title(row, prefix="Figure", number_key="figure_number")
        items.append(
            {
                "kind": "asset",
                "label": f"Figure {int(row['figure_number'])}. {title}",
                "asset_index": asset_index,
            }
        )
        asset_index += 1
    if ordered_tables:
        items.append({"kind": "section", "label": "Tables"})
        for row in ordered_tables:
            title = _asset_title(row, prefix="Table", number_key="table_number")
            items.append(
                {
                    "kind": "asset",
                    "label": f"Table {int(row['table_number'])}. {title}",
                    "asset_index": asset_index,
                }
            )
            asset_index += 1

    first_y = 0.84 - 0.022 * len(_provenance_rows(provenance)) - 0.02 - 0.032
    pages: list[list[dict[str, Any]]] = [[]]
    y = first_y
    for item in items:
        if y < 0.12:
            pages.append([])
            y = 0.90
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
    """Render the TOC and return physical-page internal-link specifications."""
    import matplotlib.pyplot as plt

    pages = _toc_layout(figures=figures, tables=tables, provenance=provenance)
    front_pages = len(pages)
    links: list[dict[str, Any]] = []

    for toc_page_index, rows in enumerate(pages):
        fig = plt.figure(figsize=(8.5, 11.0))
        if toc_page_index == 0:
            fig.text(0.08, 0.93, title, fontsize=20, weight="bold", va="top")
            fig.text(
                0.08,
                0.885,
                "Automatically generated review packet. Captions describe contents and generation methods without interpretive conclusions.",
                fontsize=10,
                va="top",
                wrap=True,
            )
            y = 0.84
            for label, value in _provenance_rows(provenance):
                fig.text(0.08, y, f"{label}: {value}", fontsize=8.5, va="top")
                y -= 0.022
            y -= 0.02
            fig.text(0.08, y, "Contents", fontsize=13, weight="bold", va="top")
        else:
            fig.text(0.08, 0.95, "Contents (continued)", fontsize=13, weight="bold", va="top")

        for item in rows:
            y = float(item["y"])
            if item["kind"] == "section":
                fig.text(0.08, y, str(item["label"]), fontsize=9.5, weight="bold", va="top")
                continue
            target_page_index = front_pages + int(item["asset_index"])
            target_page_number = target_page_index + 1
            fig.text(0.10, y, str(item["label"]), fontsize=8.3, va="top")
            fig.text(0.93, y, str(target_page_number), fontsize=8.3, va="top", ha="right")
            links.append(
                {
                    "source_page_index": toc_page_index,
                    "target_page_index": target_page_index,
                    # Coordinates are PDF points on the fixed 8.5 x 11 TOC page.
                    "rect": [
                        0.095 * 8.5 * 72.0,
                        (y - 0.018) * 11.0 * 72.0,
                        0.94 * 8.5 * 72.0,
                        (y + 0.008) * 11.0 * 72.0,
                    ],
                }
            )
        pdf.savefig(fig)
        plt.close(fig)
    return front_pages, links


def _add_internal_links(pdf: Any, links: Sequence[Mapping[str, Any]]) -> None:
    """Add true PDF GoTo annotations instead of URI fragments such as #page=2.

    Matplotlib's public ``url=`` artist property always emits a URI action.  A
    relative URI fragment is therefore handed to the OS by macOS Preview rather
    than interpreted as an in-document destination.  We use Matplotlib's own PDF
    page references and deferred annotation list to emit native ``/Dest`` links.
    """
    from matplotlib.backends.backend_pdf import Name

    backend = pdf._ensure_file()  # Matplotlib has no public internal-link API.
    page_count = len(backend.pageList)
    for link in links:
        source = int(link["source_page_index"])
        target = int(link["target_page_index"])
        if not (0 <= source < page_count and 0 <= target < page_count):
            raise ValueError(
                f"Invalid review-packet PDF link source={source} target={target} pages={page_count}"
            )
        annotation = {
            "Type": Name("Annot"),
            "Subtype": Name("Link"),
            "Rect": list(link["rect"]),
            "Border": [0, 0, 0],
            "Dest": [backend.pageList[target], Name("Fit")],
        }
        backend._annotations[source][1].append(annotation)


def _image_page(
    pdf: Any,
    *,
    row: Mapping[str, Any],
    root: Path,
    with_caption: bool,
    page_number: int,
    prefix: str,
    number_key: str,
) -> None:
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    image_path = root / str(row["png"])
    image = mpimg.imread(image_path)
    width, height = _page_size_for_image(image)
    landscape = width > height
    fig = plt.figure(figsize=(width, height))

    clean_title = _asset_title(row, prefix=prefix, number_key=number_key)
    title = f"{prefix} {int(row[number_key])}. {clean_title}"
    fig.text(0.055, 0.965, title, fontsize=13, weight="bold", va="top")
    if with_caption:
        image_bottom = 0.30 if landscape else 0.28
        image_height = 0.62 if landscape else 0.64
    else:
        image_bottom = 0.075
        image_height = 0.82
    ax = fig.add_axes([0.045, image_bottom, 0.91, image_height])
    ax.imshow(image)
    ax.axis("off")

    if with_caption:
        caption = _wrap(str(row["caption"]), landscape=landscape, caption=True)
        fig.text(0.06, 0.055, caption, fontsize=8.4, va="bottom", ha="left")
    fig.text(0.95, 0.02, str(page_number), fontsize=7.5, ha="right", va="bottom")
    pdf.savefig(fig)
    plt.close(fig)


def build_review_packets(
    *,
    figures: Sequence[Mapping[str, Any]],
    tables: Sequence[Mapping[str, Any]] = (),
    output_root: Path,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Build one-asset-per-page markup and captioned review PDFs."""
    from matplotlib.backends.backend_pdf import PdfPages

    root = Path(output_root).resolve()
    ordered = _ordered_figures(figures)
    ordered_tables = _ordered_tables(tables)
    if not ordered and not ordered_tables:
        return {}

    caption_exports = write_caption_exports(figures=ordered, tables=ordered_tables, output_root=root)
    plain_path = root / "review_packet.pdf"
    captioned_path = root / "review_packet_with_captions.pdf"

    for path, with_caption, title in (
        (plain_path, False, "SEEK manuscript assets - review packet"),
        (captioned_path, True, "SEEK manuscript assets - review packet with captions"),
    ):
        with PdfPages(path) as pdf:
            front_pages, links = _front_matter(
                pdf,
                figures=ordered,
                tables=ordered_tables,
                title=title,
                provenance=provenance,
            )
            page_number = front_pages + 1
            for row in ordered:
                _image_page(
                    pdf,
                    row=row,
                    root=root,
                    with_caption=with_caption,
                    page_number=page_number,
                    prefix="Figure",
                    number_key="figure_number",
                )
                page_number += 1
            for row in ordered_tables:
                _image_page(
                    pdf,
                    row=row,
                    root=root,
                    with_caption=with_caption,
                    page_number=page_number,
                    prefix="Table",
                    number_key="table_number",
                )
                page_number += 1
            _add_internal_links(pdf, links)

    return {
        **caption_exports,
        "review_packet": plain_path,
        "review_packet_with_captions": captioned_path,
    }
