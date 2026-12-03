"""Stable visual style for SEEK scaling figures."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

MODEL_ORDER = ("SEEK-T", "SEEK-S", "SEEK-M", "SEEK-L")
MODEL_COLORS = {
    "SEEK-T": "#0072B2",
    "SEEK-S": "#009E73",
    "SEEK-M": "#E69F00",
    "SEEK-L": "#CC79A7",
}
MODEL_MARKERS = {"SEEK-T": "o", "SEEK-S": "s", "SEEK-M": "^", "SEEK-L": "D"}
# Tiny display-only offsets keep overlapping confidence intervals visible while
# preserving the visual impression that all observations share a checkpoint.
MODEL_X_OFFSETS = {"SEEK-T": -1.5, "SEEK-S": -0.5, "SEEK-M": 0.5, "SEEK-L": 1.5}
STANDARD_TRAINING_EXPOSURE_TICKS = (25.0, 50.0, 75.0, 100.0)
FIGURE_PNG_DPI = 360
DEFAULT_LINEWIDTH = 1.45
DEFAULT_MARKERSIZE = 4.2
WITHIN_MODEL_STYLES = {
    "overall_nll": ("Overall", "-", "o"),
    "clinical_nll": ("Clinical content", "--", "s"),
    "structural_nll": ("Structural scaffolding", ":", "^"),
    "encounter_context_nll": ("Encounter context", "-.", "D"),
}
FAMILY_STYLES = {
    "diagnosis": ("Diagnosis", "-", "o"),
    "medication": ("Medication", "--", "s"),
    "procedure": ("Procedure", ":", "^"),
    "numeric_lab": ("Numeric lab", "-.", "D"),
    "quantile": ("Quantile", (0, (3, 1, 1, 1)), "P"),
}


def configure_manuscript_style() -> None:
    """Apply a robust LaTeX-like manuscript style without requiring TeX.

    EFabric does not guarantee a system TeX installation, so ``text.usetex`` is
    intentionally avoided. Matplotlib ships the STIX text/math families with
    broad Unicode, bold, symbol, and mathematical coverage. They provide a
    publication/LaTeX-like serif appearance without the missing-glyph and
    synthetic-bold warnings produced by forcing the limited ``cmr10`` face.
    """
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "font.monospace": ["STIXGeneral", "DejaVu Sans Mono"],
            "mathtext.fontset": "stix",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.titlesize": 14.0,
            "lines.linewidth": DEFAULT_LINEWIDTH,
            "lines.markersize": DEFAULT_MARKERSIZE,
            "patch.linewidth": 0.8,
            "savefig.dpi": FIGURE_PNG_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax: Any) -> None:
    # Keep grid lines as orientation aids rather than a second visual layer.
    ax.grid(True, alpha=0.08, linewidth=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


def anchor_y_at_zero(ax: Any, *, force: bool = False) -> None:
    """Remove unnecessary padding below zero for non-negative quantities."""
    bottom, top = ax.get_ylim()
    if force or bottom >= 0.0:
        ax.set_ylim(bottom=0.0, top=top)


def anchor_x_at_zero(ax: Any, *, force: bool = False) -> None:
    """Remove unnecessary padding to the left of zero for non-negative x data."""
    left, right = ax.get_xlim()
    if force or left >= 0.0:
        ax.set_xlim(left=0.0, right=right)


def zero_on_horizontal_axis(ax: Any, *, xlabel_y: float = -0.12) -> None:
    """Make y=0 coincide with the visible horizontal axis without clipping data.

    If the plotted interval is non-negative, this simply removes autoscale
    padding below zero. If a signed confidence interval genuinely extends below
    zero, the limits are preserved and the bottom spine is moved to y=0 instead.
    """
    bottom, top = ax.get_ylim()
    if bottom >= 0.0:
        ax.set_ylim(bottom=0.0, top=top)
        return
    if top <= 0.0:
        return
    ax.spines["bottom"].set_position(("data", 0.0))
    ax.spines["bottom"].set_zorder(4)
    ax.xaxis.set_ticks_position("bottom")
    ax.xaxis.set_label_position("bottom")
    ax.xaxis.set_label_coords(0.5, float(xlabel_y))


def apply_training_exposure_axis(ax: Any, *, xlabel: bool = True) -> None:
    """Apply the shared training-exposure presentation contract."""
    ax.set_xlim(8, 104)
    ax.set_xticks(STANDARD_TRAINING_EXPOSURE_TICKS)
    # Exposure guides are intentionally lighter than the data and axes.
    for exposure in STANDARD_TRAINING_EXPOSURE_TICKS:
        ax.axvline(exposure, color="0.84", linewidth=0.65, alpha=0.20, zorder=0)
    if xlabel:
        ax.set_xlabel("Training exposure (%)")


def model_offset_x(values: Sequence[float], model: str) -> list[float]:
    offset = float(MODEL_X_OFFSETS.get(str(model), 0.0))
    return [float(value) + offset for value in values]


def black_style_handles(styles: Sequence[tuple[str, Any, str]]) -> list[Any]:
    """Legend handles for within-model encodings where color is not informative."""
    from matplotlib.lines import Line2D

    return [
        Line2D(
            [0], [0], color="black", linestyle=linestyle, marker=marker,
            linewidth=DEFAULT_LINEWIDTH, markersize=DEFAULT_MARKERSIZE, label=label,
        )
        for label, linestyle, marker in styles
    ]


def save_figure(fig: Any, root: Path, key: str) -> tuple[str, str]:
    """Save high-resolution PNG and vector PDF variants with progress heartbeats."""
    png = root / f"{key}.png"
    pdf = root / f"{key}.pdf"
    png.parent.mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    print(f"[figures] {key}: saving PNG ({FIGURE_PNG_DPI} dpi) ...", flush=True)
    png_started = perf_counter()
    fig.savefig(png, dpi=FIGURE_PNG_DPI, bbox_inches="tight")
    print(
        f"[figures] {key}: PNG done in {perf_counter() - png_started:.1f}s; saving PDF ...",
        flush=True,
    )
    pdf_started = perf_counter()
    fig.savefig(pdf, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(
        f"[figures] {key}: done in {perf_counter() - started:.1f}s "
        f"(PDF {perf_counter() - pdf_started:.1f}s)",
        flush=True,
    )
    return str(png.relative_to(root)), str(pdf.relative_to(root))


def plot_with_ci(
    ax: Any,
    *,
    x: Sequence[float],
    y: Sequence[float],
    lower: Sequence[float | None] | None,
    upper: Sequence[float | None] | None,
    color: str,
    marker: str | None,
    linestyle: Any = "-",
    label: str | None = None,
    markersize: float = DEFAULT_MARKERSIZE,
    capsize: float = 0.0,
    alpha: float = 0.84,
    linewidth: float = DEFAULT_LINEWIDTH,
) -> None:
    """Plot a line with optional asymmetric confidence intervals."""
    yy = np.asarray(y, dtype=float)
    if lower is not None and upper is not None:
        lo = np.asarray([np.nan if value is None else float(value) for value in lower])
        hi = np.asarray([np.nan if value is None else float(value) for value in upper])
        valid = np.isfinite(yy) & np.isfinite(lo) & np.isfinite(hi)
        if bool(valid.any()):
            ax.errorbar(
                x,
                yy,
                yerr=np.vstack(
                    [
                        np.where(valid, yy - lo, 0),
                        np.where(valid, hi - yy, 0),
                    ]
                ),
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=linewidth,
                markersize=markersize,
                capsize=capsize,
                label=label,
                alpha=alpha,
            )
            return
    ax.plot(
        x,
        yy,
        color=color,
        marker=marker,
        linestyle=linestyle,
        linewidth=linewidth,
        markersize=markersize,
        label=label,
        alpha=alpha,
    )
