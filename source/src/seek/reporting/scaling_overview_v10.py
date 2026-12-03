"""v10 artifact-backed SEEK overview with full-sequence ribbon views.

The scientific payload is inherited from v9: one deterministic frozen v1.1 case,
actual upstream MEDS history, exact prompt tokens, retained generated token IDs
when available, and retained case probabilities.  This module changes only the
static/HTML presentation.
"""
from __future__ import annotations

import html
import math
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_overview_v9 import (
    TOKEN_COLORS,
    _category,
    _payload,
    _target,
)
from seek.reporting.scaling_style import save_figure


def _ribbon_html(tokens: Sequence[str], *, outcome: str = "") -> str:
    """Render every token as a proportional colored stripe with a tooltip."""
    values = list(map(str, tokens))
    if not values:
        return "<span class='muted'>No tokens available.</span>"
    blocks = []
    for token in values:
        target = _target(token, outcome) if outcome else False
        cls = "rblock target" if target else "rblock"
        blocks.append(
            f"<span class='{cls}' style='--c:{TOKEN_COLORS[_category(token)]}' "
            f"title='{html.escape(token, quote=True)}'></span>"
        )
    return "<div class='ribbon'>" + "".join(blocks) + "</div>"


def _full_chip_html(token: str) -> str:
    token = str(token)
    return (
        f"<span class='detail-token' style='--c:{TOKEN_COLORS[_category(token)]}' "
        f"title='{html.escape(token, quote=True)}'>{html.escape(token)}</span>"
    )


def _zoom_groups(case: Mapping[str, Any], groups: Sequence[Mapping[str, Any]]) -> list[tuple[str, list[str]]]:
    tokens = list(map(str, case.get("tokens") or []))
    output: list[tuple[str, list[str]]] = []
    if tokens:
        output.append(("Patient header / timeline start", tokens[: min(7, len(tokens))]))
    if groups:
        output.append(
            (
                f"One {groups[0]['family']} event ({groups[0]['code']}) → separate SEEK tokens",
                list(map(str, groups[0]["tokens"])),
            )
        )
    if len(groups) > 1:
        output.append(
            (
                f"One {groups[1]['family']} event ({groups[1]['code']}) → separate SEEK tokens",
                list(map(str, groups[1]["tokens"])),
            )
        )
    elif tokens:
        output.append(("Recent pre-index token sequence", tokens[-min(7, len(tokens)) :]))
    return output[:3]


def _future_zoom(tokens: Sequence[str], outcome: str, radius: int = 3) -> tuple[list[str], int | None]:
    values = list(map(str, tokens))
    matches = [index for index, token in enumerate(values) if outcome and _target(token, outcome)]
    if matches:
        center = matches[0]
        start = max(0, center - radius)
        end = min(len(values), center + radius + 1)
        return values[start:end], center - start
    return values[: min(7, len(values))], None


def _write_html(payload: Mapping[str, Any], root: Path) -> str:
    path = Path(root) / "overview/00_seek_overview.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    case = payload.get("case") or {}
    questions = list(payload.get("questions") or [])
    groups = list(payload.get("groups") or [])
    main_outcome = str(questions[0]["outcome"]) if questions else ""

    demographics = "".join(
        f"<span class='demo'>{html.escape(str(value))}</span>"
        for value in payload.get("demographics", [])
    )
    timeline = "".join(
        f"<div class='event'><span>{html.escape(str(when))}</span>"
        f"<b>{html.escape(str(label))}</b></div>"
        for when, label in payload.get("timeline", [])
    )
    prompt_ribbon = _ribbon_html(case.get("tokens", []))
    zoom_html = "".join(
        "<div class='zoom'><b>" + html.escape(label) + "</b><div class='detail-chips'>"
        + "".join(_full_chip_html(token) for token in tokens)
        + "</div></div>"
        for label, tokens in _zoom_groups(case, groups)
    )

    future_rows: list[str] = []
    for label, rollout_id in (("1", 0), ("2", 1), ("3", 2), ("4", 3), ("N = 32", 31)):
        tokens = list((payload.get("futures") or {}).get(rollout_id, []))
        if tokens:
            zoom, target_index = _future_zoom(tokens, main_outcome)
            detail = "".join(
                (
                    f"<span class='detail-token target-detail' style='--c:{TOKEN_COLORS[_category(token)]}'>"
                    f"{html.escape(str(token))}</span>"
                    if target_index is not None and index == target_index
                    else _full_chip_html(str(token))
                )
                for index, token in enumerate(zoom)
            )
            future_rows.append(
                f"<div class='future'><b>Simulation {label}</b>"
                f"<div>{_ribbon_html(tokens, outcome=main_outcome)}<div class='detail-chips future-detail'>{detail}</div></div></div>"
            )
        if label == "4":
            future_rows.append("<div class='vertical-dots'>&vellip;</div>")
    if not any((payload.get("futures") or {}).values()):
        future_rows = [
            "<p class='muted'>Raw generated token IDs were pruned or unavailable; "
            "no simulated trajectory is invented.</p>"
        ]

    qhtml = "".join(
        "<div class='q'>"
        f"<b>{html.escape(str(question['question']))}</b>"
        f"<strong>{html.escape(str(question['answer']))}</strong>"
        + (
            f"<small>Observed label: {int(question['label'])}</small>"
            if question.get("label") is not None
            else ""
        )
        + "</div>"
        for question in questions
    ) or "<p class='muted'>No retained case-probability table was found for this example.</p>"

    css = """
body{font-family:STIXGeneral,"Times New Roman",serif;margin:0;color:#17202a;background:#f7f8fa}
main{max-width:1500px;margin:20px auto;padding:0 22px}h1{margin:0 0 6px}
section{background:white;border:1px solid #c7d0d9;border-radius:10px;padding:15px 18px;margin:12px 0}
.flow{text-align:center;color:#607d9d;font-size:24px;line-height:18px}.demos{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:11px}
.demo{background:#f2ecf7;border-left:5px solid #7A5195;padding:5px 8px;border-radius:4px}
.timeline{display:grid;grid-template-columns:repeat(5,1fr);gap:7px;margin-bottom:10px}.event{border-top:3px solid #4C78A8;padding:5px;font-size:11px;min-height:54px}
.event span{display:block;color:#68737d}.ribbon{height:16px;display:flex;width:100%;overflow:hidden;border:1px solid #ccd3da;border-radius:3px;background:#fff}
.rblock{display:block;flex:1 1 0;min-width:1px;background:var(--c)}.rblock.target{outline:2px solid #c0392b;outline-offset:-2px;z-index:2;min-width:3px}
.zoom{margin-top:10px;padding:8px;border:1px dashed #aab4bf;border-radius:6px}.detail-chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.detail-token{display:inline-flex;align-items:center;min-height:30px;padding:4px 7px;border-left:6px solid var(--c);border-top:1px solid #ddd;border-right:1px solid #ddd;border-bottom:1px solid #ddd;border-radius:4px;font-size:10px;background:white;white-space:normal;overflow-wrap:anywhere}
.target-detail{outline:3px solid #c0392b;background:#fdecea}.model-flow{display:grid;grid-template-columns:1fr auto 1.8fr auto 1fr;gap:12px;align-items:center;text-align:center}
.model-box{border:1px solid #9fb2c5;border-radius:8px;padding:12px;background:#f8fbff}.decoder{border:2px solid #2b4c7e}.decoder small{display:block;margin-top:5px;color:#51606f}
.arrow{font-size:28px;color:#607d9d}.future{display:grid;grid-template-columns:110px 1fr;gap:12px;align-items:start;margin:10px 0}.future-detail{margin-top:5px}.vertical-dots{font-size:25px;margin-left:48px;line-height:14px}
.questions{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}.q{border:1px solid #d5d8dc;border-radius:7px;padding:11px;background:#fff;min-height:88px;box-sizing:border-box}
.q strong{display:block;color:#1b6e5f;font-size:17px;margin-top:7px}.q small{display:block;color:#68737d;margin-top:5px}.muted{color:#707b7c}
@media(max-width:900px){.timeline,.questions{grid-template-columns:1fr 1fr}.model-flow{grid-template-columns:1fr}.arrow{transform:rotate(90deg)}}
"""
    content = f"""<!doctype html><html><head><meta charset='utf-8'><title>SEEK overview review</title><style>{css}</style></head>
<body><main><h1>SEEK: longitudinal history to simulated clinical futures</h1>
<p>Artifact-backed review view. Example: {html.escape(str(case.get('panel') or 'unavailable'))}; {int(case.get('encounter_count_in_prompt') or 0)} encounter starts; {int(case.get('prompt_token_count') or len(case.get('tokens', [])))} prompt tokens.</p>
<section><h2>1. Longitudinal patient history</h2><div class='demos'>{demographics}</div><div class='timeline'>{timeline}</div><b>Serialized history</b>{prompt_ribbon}</section><div class='flow'>&darr;</div>
<section><h2>2. SEEK tokenization</h2><p>Every colored stripe is one separate token; enlarged regions show exact token text.</p>{prompt_ribbon}{zoom_html}</section><div class='flow'>&darr;</div>
<section><h2>3. SEEK medical-event foundation model</h2><div class='model-flow'><div class='model-box'>Token IDs<br><small>+ positions</small></div><div class='arrow'>&rarr;</div><div class='model-box decoder'><b>Qwen2-style decoder-only Transformer</b><small>masked self-attention + MLP<br>stacked decoder blocks</small></div><div class='arrow'>&rarr;</div><div class='model-box'>Next-token<br>distribution</div></div></section><div class='flow'>&darr;</div>
<section><h2>4. Simulated future trajectories</h2><p>Full generated sequence ribbon at left-to-right token resolution; red outlines identify tokens matching the first displayed endpoint.</p>{''.join(future_rows)}</section><div class='flow'>&darr;</div>
<section><h2>5. Clinical questions from the same simulations</h2><div class='questions'>{qhtml}</div></section>
</main></body></html>"""
    path.write_text(content, encoding="utf-8")
    return str(path.relative_to(root))


def _draw_ribbon(
    ax: Any,
    tokens: Sequence[str],
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    outcome: str = "",
) -> None:
    """Draw one stripe per exact token using an image-like categorical ribbon."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle

    values = list(map(str, tokens))
    if not values:
        return
    rgba = np.asarray([to_rgba(TOKEN_COLORS[_category(token)]) for token in values], dtype=float)[None, :, :]
    ax.imshow(
        rgba,
        extent=(x, x + width, y, y + height),
        interpolation="nearest",
        aspect="auto",
        origin="lower",
        zorder=1,
    )
    ax.add_patch(Rectangle((x, y), width, height, facecolor="none", edgecolor="#CCD3DA", linewidth=.45, zorder=2))
    if outcome:
        n = len(values)
        for index, token in enumerate(values):
            if not _target(token, outcome):
                continue
            token_x = x + width * index / n
            token_w = max(width / n, .035)
            ax.add_patch(
                Rectangle(
                    (token_x - max(0.0, (token_w - width / n) / 2), y - .012),
                    token_w,
                    height + .024,
                    facecolor="none",
                    edgecolor="#C0392B",
                    linewidth=1.65,
                    zorder=4,
                )
            )


def _draw_chip_row(
    ax: Any,
    *,
    label: str,
    tokens: Sequence[str],
    x: float,
    y: float,
    width: float,
    height: float,
    target_index: int | None = None,
) -> None:
    from matplotlib.patches import FancyBboxPatch

    values = list(map(str, tokens))
    if not values:
        return
    ax.text(x, y + height + .045, label, fontsize=5.8, weight="bold", va="bottom", color="#34495E")
    gap = .055
    usable = width - gap * max(0, len(values) - 1)
    weights = np.asarray([max(6.0, min(24.0, len(token) / 2.2)) for token in values], dtype=float)
    widths = usable * weights / weights.sum()
    cursor = x
    for index, (token, chip_w) in enumerate(zip(values, widths, strict=True)):
        face = TOKEN_COLORS[_category(token)]
        edge = "#C0392B" if target_index is not None and index == target_index else "white"
        lw = 1.8 if target_index is not None and index == target_index else .45
        ax.add_patch(
            FancyBboxPatch(
                (cursor, y), float(chip_w), height,
                boxstyle="round,pad=.01,rounding_size=.025",
                facecolor=face, edgecolor=edge, linewidth=lw,
            )
        )
        wrapped = textwrap.fill(token, width=max(8, min(19, int(7 + chip_w * 2.3))))
        ax.text(
            cursor + float(chip_w) / 2,
            y + height / 2,
            wrapped,
            fontsize=4.0,
            ha="center",
            va="center",
            color="white",
            linespacing=.88,
        )
        cursor += float(chip_w) + gap


def overview_figure(root: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    payload = _payload(root)
    case = payload.get("case") or {}
    groups = list(payload.get("groups") or [])
    questions = list(payload.get("questions") or [])
    main_outcome = str(questions[0]["outcome"]) if questions else ""
    html_path = _write_html(payload, root)

    fig, ax = plt.subplots(figsize=(14.0, 18.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 19)
    ax.axis("off")

    panels = [
        (15.75, 2.45, "1", "Longitudinal patient history"),
        (12.15, 3.05, "2", "SEEK tokenization"),
        (9.70, 1.90, "3", "SEEK medical-event foundation model"),
        (5.45, 3.70, "4", "Simulated future trajectories"),
        (.55, 4.30, "5", "Clinical questions from the same simulations"),
    ]
    for y, height, number, title in panels:
        ax.add_patch(
            FancyBboxPatch(
                (.35, y), 13.3, height,
                boxstyle="round,pad=.02,rounding_size=.10",
                facecolor="#FBFCFD", edgecolor="#B8C4D6", linewidth=.75,
            )
        )
        ax.text(.58, y + height - .20, number, fontsize=15, weight="bold", color="#2B4C7E", va="top")
        ax.text(.95, y + height - .21, title, fontsize=11, weight="bold", color="#2B4C7E", va="top")

    # 1. Actual upstream MEDS history, demographics, and the corresponding full token ribbon.
    x = .75
    for value in payload.get("demographics") or []:
        width = min(3.0, .095 * len(str(value)) + .72)
        ax.add_patch(FancyBboxPatch((x, 17.48), width, .31, boxstyle="round,pad=.02", facecolor="#F2ECF7", edgecolor="#7A5195", linewidth=.55))
        ax.text(x + .07, 17.635, str(value), fontsize=6.8, va="center")
        x += width + .14
    events = list(payload.get("timeline") or [])
    if events:
        xs = np.linspace(.80, 13.05, len(events))
        baseline = 16.82
        ax.plot([xs[0], xs[-1]], [baseline, baseline], color="#4C78A8", lw=.85)
        for index, ((when, label), xpos) in enumerate(zip(events, xs, strict=True)):
            ax.scatter([xpos], [baseline], s=10, color="#4C78A8", zorder=3)
            ytext = 16.58 if index % 2 == 0 else 16.24
            ax.plot([xpos, xpos], [baseline, ytext + .15], color="#AFC3D6", lw=.42)
            ax.text(xpos, ytext, str(when), fontsize=5.25, color="0.38", ha="center", va="top")
            ax.text(
                xpos,
                ytext - .10,
                textwrap.fill(str(label), width=18),
                fontsize=4.7,
                ha="center",
                va="top",
                rotation=24,
                linespacing=.88,
            )
    ax.text(.75, 15.98, "Exact serialized prompt sequence", fontsize=5.8, weight="bold", color="#34495E")
    _draw_ribbon(ax, case.get("tokens", []), x=.75, y=15.83, width=12.35, height=.12)
    ax.text(
        13.10, 15.84,
        f"{int(case.get('prompt_token_count') or len(case.get('tokens', []))):,} tokens",
        fontsize=5.4, ha="right", va="bottom", color="0.38",
    )

    # 2. Full token ribbon plus enlarged exact-text regions.
    ax.text(.75, 14.62, "Every stripe is one separate token; enlarged regions show exact token text.", fontsize=6.3, color="0.34")
    _draw_ribbon(ax, case.get("tokens", []), x=.75, y=14.34, width=12.35, height=.18)
    zoom_y = 13.67
    for label, tokens in _zoom_groups(case, groups):
        _draw_chip_row(ax, label=label, tokens=tokens, x=.78, y=zoom_y, width=12.25, height=.40)
        zoom_y -= .66

    # 3. Architecture-faithful decoder-only Transformer flow instead of a generic NN icon.
    boxes = (
        (.90, 10.22, 2.15, .72, "Token IDs + positions", "frozen SEEK vocabulary"),
        (4.05, 10.07, 5.75, 1.02, "Qwen2-style decoder-only Transformer", "masked self-attention  +  MLP\nstacked decoder blocks"),
        (10.85, 10.22, 2.15, .72, "Next-token distribution", "autoregressive sampling"),
    )
    for index, (bx, by, bw, bh, title, subtitle) in enumerate(boxes):
        ax.add_patch(
            FancyBboxPatch(
                (bx, by), bw, bh, boxstyle="round,pad=.025,rounding_size=.06",
                facecolor="#F7FAFD" if index != 1 else "#EEF4FA",
                edgecolor="#7F9DB9" if index != 1 else "#2B4C7E",
                linewidth=.8 if index != 1 else 1.4,
            )
        )
        ax.text(bx + bw / 2, by + bh * .63, title, fontsize=7.1 if index != 1 else 8.0, weight="bold", ha="center", va="center", color="#2B4C7E")
        ax.text(bx + bw / 2, by + bh * .28, subtitle, fontsize=5.7, ha="center", va="center", color="#52606D", linespacing=1.0)
    ax.annotate("", xy=(4.00, 10.58), xytext=(3.10, 10.58), arrowprops={"arrowstyle": "->", "color": "#607D9D", "lw": 1.0})
    ax.annotate("", xy=(10.80, 10.58), xytext=(9.85, 10.58), arrowprops={"arrowstyle": "->", "color": "#607D9D", "lw": 1.0})
    for y in (10.32, 10.52, 10.72, 10.92):
        ax.plot([4.52, 9.33], [y, y], color="#B5C5D4", lw=.45)
    ax.text(6.93, 9.90, "SEEK-T/S/M/L vary decoder depth and width; the prediction mechanism is shared.", fontsize=5.6, ha="center", color="0.38")

    # 4. Full generated ribbons plus readable zoom windows around a matching endpoint token.
    futures = payload.get("futures") or {}
    if any(futures.values()):
        rows = (("1", 0, 8.50), ("2", 1, 7.86), ("3", 2, 7.22), ("4", 3, 6.58), ("N = 32", 31, 5.83))
        for label, rollout_id, y in rows:
            tokens = list(futures.get(rollout_id, []))
            ax.text(.72, y + .13, f"Simulation {label}", fontsize=6.5, color="0.34", va="center")
            if tokens:
                _draw_ribbon(ax, tokens, x=2.05, y=y + .09, width=5.55, height=.13, outcome=main_outcome)
                zoom, target_index = _future_zoom(tokens, main_outcome)
                _draw_chip_row(
                    ax,
                    label="zoom" if target_index is None else "highlighted endpoint neighborhood",
                    tokens=zoom,
                    x=7.85,
                    y=y - .04,
                    width=5.15,
                    height=.36,
                    target_index=target_index,
                )
        ax.text(1.18, 6.25, "⋮", fontsize=12, ha="center", va="center")
        if main_outcome:
            ax.text(12.95, 8.90, "Red outline = event token matching first displayed endpoint", fontsize=5.7, ha="right", color="#8E2A20")
    else:
        ax.text(.75, 7.20, "Raw generated token IDs were pruned or unavailable; no simulated trajectory is invented.", fontsize=8, color="0.45")

    # 5. Equal-size aligned question cards.
    if questions:
        ncols = 3
        nrows = max(1, int(math.ceil(len(questions) / ncols)))
        panel_x, panel_y, panel_w, panel_h = .72, .82, 12.35, 3.45
        gap_x, gap_y = .18, .18
        card_w = (panel_w - gap_x * (ncols - 1)) / ncols
        card_h = (panel_h - gap_y * (nrows - 1)) / nrows
        for index, question in enumerate(questions):
            row, col = divmod(index, ncols)
            x = panel_x + col * (card_w + gap_x)
            y = panel_y + (nrows - 1 - row) * (card_h + gap_y)
            ax.add_patch(
                FancyBboxPatch(
                    (x, y), card_w, card_h,
                    boxstyle="round,pad=.02,rounding_size=.05",
                    facecolor="#FFFFFF", edgecolor="#D5D8DC", linewidth=.6,
                )
            )
            question_text = textwrap.fill(str(question["question"]), width=35)
            ax.text(x + .12, y + card_h - .16, question_text, fontsize=6.45, weight="bold", va="top", linespacing=.95)
            ax.text(x + .12, y + .40 * card_h, str(question["answer"]), fontsize=8.7, weight="bold", color="#1B6E5F", va="center")
            if question.get("label") is not None:
                ax.text(x + .12, y + .10, f"Observed label: {int(question['label'])}", fontsize=5.55, color="0.42")
    else:
        ax.text(.75, 2.65, "No retained end-to-end case-probability table was found for this example.", fontsize=8, color="0.45")

    # Flow arrows and title.
    for upper_bottom, lower_top in ((15.75, 15.20), (12.15, 11.60), (9.70, 9.15), (5.45, 4.85)):
        ax.annotate("", xy=(7.0, lower_top + .04), xytext=(7.0, upper_bottom - .04), arrowprops={"arrowstyle": "->", "color": "#607D9D", "lw": .8})
    ax.text(.38, 18.65, "SEEK: longitudinal medical history → tokenized sequence → simulated futures → clinical probabilities", fontsize=14.0, weight="bold", color="#26384A")

    fig.tight_layout()
    png, pdf = save_figure(fig, root, "overview/00_seek_overview")
    return {
        "key": "overview/00_seek_overview",
        "title": "SEEK tokenization, pretraining, and simulation-based inference",
        "png": png,
        "pdf": pdf,
        "html": html_path,
        "ci_note": (
            "The example is selected deterministically from frozen v1.1 cohorts, prioritizing a long-history inpatient-discharge case with retained end-to-end probabilities. The longitudinal timeline is read from the upstream canonical MEDS record and demographics are decoded from the frozen prompt header. Full prompt and generated-sequence ribbons contain one colored stripe per actual token; enlarged callouts print complete token strings and explicitly show that hierarchical ICD-10-CM/ATC events are serialized as multiple adjacent tokens. When retained raw rollout token IDs exist, simulations 1-4 and 32 are actual generated trajectories for the same evaluation case; endpoint-matching generated tokens receive a thick red outline and a readable local zoom. All clinical questions and answers come from one retained case-probability scoring artifact for that evaluation_case_id. No patient-level probability or trajectory is invented when an artifact is absent. The sibling HTML is generated from the identical payload."
        ),
    }
