"""v10 review packet: preserve lettered alternates and use full caption width."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.reporting.scaling_review_packet import (
    _add_internal_links,
    _page_size_for_image,
)
from seek.reporting.scaling_review_packet_v6 import _ordered_tables, _table_page
from seek.reporting.scaling_review_packet_v8 import (
    _expanded_review_figures,
    _front_matter,
    write_caption_exports,
)


def _caption_wrap(text: str, *, landscape: bool) -> str:
    # Previous review packets inherited conservative manuscript-column wrapping,
    # leaving visibly unused space to the right.  These values are sized for the
    # actual review page width at ~8 pt STIX text.
    width = 165 if landscape else 120
    return "\n".join(
        textwrap.wrap(str(text), width=width, break_long_words=False, break_on_hyphens=False)
    )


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
    width, height = _page_size_for_image(image)
    landscape = width > height
    fig = plt.figure(figsize=(width, height))
    fig.text(
        .05, .968,
        f"Figure {row['display_number']}. {row['title']}",
        fontsize=13, weight="bold", va="top", ha="left",
    )
    image_bottom = (.30 if landscape else .285) if with_caption else .07
    image_height = (.625 if landscape else .635) if with_caption else .83
    ax = fig.add_axes([.04, image_bottom, .92, image_height])
    ax.imshow(image)
    ax.axis("off")
    if with_caption:
        fig.text(
            .05,
            .045,
            _caption_wrap(str(row["caption"]), landscape=landscape),
            fontsize=7.9,
            linespacing=1.04,
            va="bottom",
            ha="left",
        )
    fig.text(.955, .018, str(page_number), fontsize=7.5, ha="right", va="bottom")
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
    review_figures = _expanded_review_figures(figures)
    ordered_tables = _ordered_tables(tables)
    if not review_figures and not ordered_tables:
        return {}

    exports = write_caption_exports(
        figures=figures,
        tables=ordered_tables,
        output_root=root,
    )
    plain = root / "review_packet.pdf"
    captioned = root / "review_packet_with_captions.pdf"
    for path, with_caption, title in (
        (plain, False, "SEEK manuscript assets - review packet"),
        (captioned, True, "SEEK manuscript assets - review packet with captions"),
    ):
        with PdfPages(path) as pdf:
            front_pages, links = _front_matter(
                pdf,
                figures=review_figures,
                tables=ordered_tables,
                title=title,
                provenance=provenance,
            )
            page_number = front_pages + 1
            for row in review_figures:
                _image_page(
                    pdf,
                    row=row,
                    root=root,
                    with_caption=with_caption,
                    page_number=page_number,
                )
                page_number += 1
            for row in ordered_tables:
                _table_page(
                    pdf,
                    row=row,
                    root=root,
                    with_caption=with_caption,
                    page_number=page_number,
                )
                page_number += 1
            _add_internal_links(pdf, links)
    return {
        **exports,
        "review_packet": plain,
        "review_packet_with_captions": captioned,
    }
