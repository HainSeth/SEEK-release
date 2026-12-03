"""Reviewed v9 SEEK overview rendering.

This thin layer reuses the artifact-selection/data payload from
``scaling_overview_v9`` and owns only the final HTML/static layout. Keeping the
payload separate makes visual iteration cheap without changing scientific source
data or example-selection semantics.
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from seek.reporting.scaling_overview_v9 import (
    TOKEN_COLORS,
    _category,
    _payload,
    _prompt_excerpt,
    _target,
)
from seek.reporting.scaling_style import save_figure


def _chip_html(token: str, *, target: bool = False) -> str:
    cls = "token target" if target else "token"
    return (
        f'<span class="{cls}" style="--c:{TOKEN_COLORS[_category(token)]}" '
        f'title="{html.escape(str(token))}">{html.escape(str(token))}</span>'
    )


def _neural_svg() -> str:
    edges = []
    for y1 in (15, 35, 55, 75):
        for y2 in (20, 47, 74):
            edges.append(f"<line x1='35' y1='{y1}' x2='110' y2='{y2}'/>")
    for y1 in (20, 47, 74):
        for y2 in (20, 47, 74):
            edges.append(f"<line x1='110' y1='{y1}' x2='185' y2='{y2}'/>")
    nodes = []
    nodes.extend(f"<circle cx='35' cy='{y}' r='6'/>" for y in (15, 35, 55, 75))
    nodes.extend(f"<circle cx='110' cy='{y}' r='6'/>" for y in (20, 47, 74))
    nodes.extend(f"<circle cx='185' cy='{y}' r='6'/>" for y in (20, 47, 74))
    return (
        "<svg class='nn' viewBox='0 0 220 95'>"
        "<g stroke='#9fb2c5' stroke-width='1'>" + "".join(edges) + "</g>"
        "<g fill='#2b4c7e'>" + "".join(nodes) + "</g></svg>"
    )


def _write_html(payload: Mapping[str, Any], root: Path) -> str:
    path = Path(root) / "overview/00_seek_overview.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    case = payload.get("case") or {}
    questions = list(payload.get("questions") or [])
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
    excerpt = "".join(
        _chip_html(token) if token != "..." else "<b class='omit'>...</b>"
        for token in _prompt_excerpt(case.get("tokens", []))
    )
    group_html = "".join(
        "<div class='group'>"
        f"<b>One {html.escape(str(group['family']))} event "
        f"({html.escape(str(group['code']))}) is serialized as separate tokens:</b>"
        "<div class='chips'>"
        + "".join(_chip_html(token) for token in group["tokens"])
        + "</div></div>"
        for group in payload.get("groups", [])[:2]
    )

    future_rows: list[str] = []
    for label, rollout_id in (("1", 0), ("2", 1), ("3", 2), ("4", 3), ("N = 32", 31)):
        tokens = list((payload.get("futures") or {}).get(rollout_id, []))
        if tokens:
            future_rows.append(
                f"<div class='future'><b>Simulation {label}</b><div class='chips'>"
                + "".join(
                    _chip_html(token, target=_target(token, main_outcome))
                    for token in tokens[:18]
                )
                + "</div></div>"
            )
        if label == "4":
            future_rows.append("<div class='vertical-dots'>&vellip;</div>")
    if not any((payload.get("futures") or {}).values()):
        future_rows = [
            "<p class='muted'>Raw generated token IDs were pruned or unavailable; "
            "no simulated trajectory is invented.</p>"
        ]

    qhtml = "".join(
        f"<div class='q'><b>{html.escape(str(q['question']))}</b>"
        f"<strong>{html.escape(str(q['answer']))}</strong>"
        f"<small>Observed label: {html.escape(str(q.get('label')))}</small></div>"
        for q in questions[:9]
    ) or "<p class='muted'>No retained case-probability table was found for this example.</p>"

    css = """
body{font-family:STIXGeneral,"Times New Roman",serif;margin:0;color:#17202a;background:#f7f8fa}
main{max-width:1500px;margin:20px auto;padding:0 22px} h1{margin:0 0 6px}
section{background:white;border:1px solid #c7d0d9;border-radius:10px;padding:15px 18px;margin:12px 0}
.flow{text-align:center;color:#607d9d;font-size:24px;line-height:18px}.demos{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.demo{background:#f2ecf7;border-left:5px solid #7A5195;padding:5px 8px;border-radius:4px}
.timeline{display:grid;grid-template-columns:repeat(5,1fr);gap:7px}.event{border-top:3px solid #4C78A8;padding:5px;font-size:11px;min-height:55px}
.event span{display:block;color:#68737d}.chips{display:flex;flex-wrap:wrap;gap:5px}
.token{box-sizing:border-box;width:150px;min-height:34px;display:flex;align-items:center;padding:4px 6px;border-left:6px solid var(--c);border-top:1px solid #ddd;border-right:1px solid #ddd;border-bottom:1px solid #ddd;border-radius:4px;font-size:10px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;background:#fff}
.target{outline:3px solid #c0392b;background:#fdecea}.omit{padding:8px 18px}.group{margin-top:9px;padding:8px;border:1px dashed #9aa6b2;border-radius:5px}
.model{display:flex;justify-content:center;align-items:center;gap:25px}.nn{width:220px;height:95px}.future{display:grid;grid-template-columns:105px 1fr;gap:10px;align-items:start;margin:7px 0}
.vertical-dots{font-size:24px;margin-left:48px}.questions{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}.q{border:1px solid #d5d8dc;border-radius:7px;padding:10px;background:#fff}
.q strong{display:block;color:#1b6e5f;font-size:17px;margin-top:6px}.q small{display:block;color:#68737d;margin-top:5px}.muted{color:#707b7c}
@media(max-width:900px){.timeline,.questions{grid-template-columns:1fr 1fr}}
"""
    content = f"""<!doctype html><html><head><meta charset='utf-8'><title>SEEK overview review</title><style>{css}</style></head>
<body><main><h1>SEEK: longitudinal history to simulated clinical futures</h1>
<p>Artifact-backed review view. Example: {html.escape(str(case.get('panel') or 'unavailable'))}; {int(case.get('encounter_count_in_prompt') or 0)} encounter starts in the serialized prompt.</p>
<section><h2>1. Longitudinal patient history</h2><div class='demos'>{demographics}</div><div class='timeline'>{timeline}</div></section><div class='flow'>&darr;</div>
<section><h2>2. SEEK tokenization</h2><div class='chips'>{excerpt}</div>{group_html}</section><div class='flow'>&darr;</div>
<section><h2>3. SEEK medical-event foundation model</h2><div class='model'>{_neural_svg()}<b>Autoregressively predict the next medical-event token</b></div></section><div class='flow'>&darr;</div>
<section><h2>4. Simulated future trajectories</h2>{''.join(future_rows)}</section><div class='flow'>&darr;</div>
<section><h2>5. Clinical questions from the same simulations</h2><div class='questions'>{qhtml}</div></section>
</main></body></html>"""
    path.write_text(content, encoding="utf-8")
    return str(path.relative_to(root))


def overview_figure(root: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Rectangle

    payload = _payload(root)
    case = payload.get("case") or {}
    questions = list(payload.get("questions") or [])
    main_outcome = str(questions[0]["outcome"]) if questions else ""
    html_path = _write_html(payload, root)

    fig, ax = plt.subplots(figsize=(14.0, 18.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 19)
    ax.axis("off")
    panels = [
        (15.75, 2.35, "1", "Longitudinal patient history"),
        (12.65, 2.55, "2", "SEEK tokenization"),
        (10.10, 1.85, "3", "SEEK medical-event foundation model"),
        (6.30, 3.15, "4", "Simulated future trajectories"),
        (.85, 4.80, "5", "Clinical questions from the same simulations"),
    ]
    for y, height, number, title in panels:
        ax.add_patch(
            FancyBboxPatch(
                (.35, y), 13.3, height,
                boxstyle="round,pad=.02,rounding_size=.10",
                facecolor="#FBFCFD", edgecolor="#B8C4D6", linewidth=.8,
            )
        )
        ax.text(.58, y + height - .20, number, fontsize=15, weight="bold", color="#2B4C7E", va="top")
        ax.text(.95, y + height - .21, title, fontsize=11, weight="bold", color="#2B4C7E", va="top")

    # Demographic chips.
    x = .75
    for value in payload.get("demographics") or []:
        width = min(3.0, .10 * len(str(value)) + .75)
        ax.add_patch(FancyBboxPatch((x, 17.35), width, .32, boxstyle="round,pad=.02", facecolor="#F2ECF7", edgecolor="#7A5195", linewidth=.6))
        ax.text(x + .08, 17.51, str(value), fontsize=7.0, va="center")
        x += width + .15

    # Sample the complete pre-index timeline across the horizontal width.
    events = list(payload.get("timeline") or [])
    if events:
        xs = np.linspace(.78, 13.05, len(events))
        baseline = 16.65
        ax.plot([xs[0], xs[-1]], [baseline, baseline], color="#4C78A8", lw=.9)
        for index, ((when, label), xpos) in enumerate(zip(events, xs, strict=True)):
            ax.scatter([xpos], [baseline], s=11, color="#4C78A8", zorder=2)
            ytext = 16.42 if index % 2 == 0 else 16.10
            ax.plot([xpos, xpos], [baseline, ytext + .17], color="#AFC3D6", lw=.45)
            ax.text(xpos, ytext, str(when), fontsize=5.5, color="0.38", ha="center", va="top")
            ax.text(xpos, ytext - .10, str(label)[:24], fontsize=5.2, ha="center", va="top", rotation=27)
    ax.text(
        .72, 15.95,
        f"Prompt contains {int(case.get('encounter_count_in_prompt') or 0)} encounter starts and "
        f"{int(case.get('prompt_token_count') or len(case.get('tokens', [])))} serialized tokens before the prediction boundary.",
        fontsize=6.6, color="0.35",
    )

    # Prompt-token excerpt plus explicit separate factor tokens for hierarchical codes.
    xx, yy = .72, 14.18
    for token in _prompt_excerpt(case.get("tokens", []), 22):
        if token == "...":
            ax.text(xx + .35, yy + .14, "...", fontsize=10, ha="center", va="center")
            xx += .78
            continue
        width = .52
        ax.add_patch(Rectangle((xx, yy), width, .29, facecolor=TOKEN_COLORS[_category(token)], edgecolor="white", linewidth=.25))
        ax.text(xx + width / 2, yy + .145, str(token).rsplit("//", 1)[-1][:8], fontsize=4.6, ha="center", va="center", color="white")
        xx += width + .025
        if xx > 13.0:
            xx = .72
            yy -= .36
    group_y = 13.18
    for group in (payload.get("groups") or [])[:2]:
        ax.text(.75, group_y + .17, f"One {group['family']} event {group['code']} = separate tokens:", fontsize=6.5, weight="bold", va="center")
        gx = 4.55
        for token_index, token in enumerate(group["tokens"]):
            width = min(2.25, .054 * len(str(token)) + .38)
            ax.add_patch(FancyBboxPatch((gx, group_y), width, .33, boxstyle="round,pad=.015", facecolor=TOKEN_COLORS[_category(token)], edgecolor="white", linewidth=.35))
            ax.text(gx + width / 2, group_y + .165, str(token), fontsize=5.2, ha="center", va="center", color="white")
            gx += width + .17
            if token_index < len(group["tokens"]) - 1:
                ax.text(gx - .085, group_y + .165, "+", fontsize=8, ha="center", va="center")
        group_y -= .48

    # Neural-network glyph.
    layers = ((4.7, (10.45, 10.72, 10.99, 11.26)), (7.0, (10.50, 10.86, 11.22)), (9.3, (10.50, 10.86, 11.22)))
    for (x1, ys1), (x2, ys2) in zip(layers[:-1], layers[1:]):
        for y1 in ys1:
            for y2 in ys2:
                ax.add_line(Line2D([x1, x2], [y1, y2], color="#9FB2C5", linewidth=.45, zorder=1))
    for layer_x, layer_y in layers:
        ax.scatter([layer_x] * len(layer_y), layer_y, s=25, color="#2B4C7E", zorder=2)
    ax.text(10.15, 10.86, "Autoregressive next-event-token prediction", fontsize=8.0, va="center", color="#2B4C7E")

    # Full-width trajectory rows; ellipsis is between simulation 4 and N=32.
    futures = payload.get("futures") or {}
    if any(futures.values()):
        for label, rollout_id, y in (("1", 0, 8.75), ("2", 1, 8.20), ("3", 2, 7.65), ("4", 3, 7.10), ("N = 32", 31, 6.50)):
            ax.text(.72, y + .11, f"Simulation {label}", fontsize=6.7, color="0.35")
            tx = 2.10
            for token in list(futures.get(rollout_id, []))[:19]:
                width = .54
                match = _target(token, main_outcome)
                ax.add_patch(Rectangle((tx, y), width, .29, facecolor=TOKEN_COLORS[_category(token)], edgecolor="#C0392B" if match else "white", linewidth=1.35 if match else .25))
                ax.text(tx + width / 2, y + .145, str(token).rsplit("//", 1)[-1][:8], fontsize=4.4, ha="center", va="center", color="white")
                tx += width + .025
        ax.text(1.22, 6.83, "...", fontsize=11, ha="center", va="center")
        if main_outcome:
            ax.text(10.35, 9.16, "Red outline = token matching first displayed endpoint", fontsize=6.1, color="#8E2A20")
    else:
        ax.text(.75, 7.65, "Raw generated token IDs were pruned or unavailable; no simulated trajectory is invented.", fontsize=8, color="0.45")

    # Multiple questions/answers from the same scoring artifact.
    if questions:
        for index, question in enumerate(questions[:9]):
            row, col = divmod(index, 3)
            x = .72 + col * 4.28
            y = 4.88 - row * 1.34
            ax.add_patch(FancyBboxPatch((x, y), 4.05, 1.18, boxstyle="round,pad=.02", facecolor="#FFFFFF", edgecolor="#D5D8DC", linewidth=.65))
            ax.text(x + .12, y + .84, str(question["question"]), fontsize=6.7, weight="bold", va="top", wrap=True)
            ax.text(x + .12, y + .41, str(question["answer"]), fontsize=8.8, weight="bold", color="#1B6E5F", va="center")
            if question.get("label") is not None:
                ax.text(x + .12, y + .12, f"Observed label: {int(question['label'])}", fontsize=5.7, color="0.42")
    else:
        ax.text(.75, 3.2, "No retained end-to-end case-probability table was found for this example.", fontsize=8, color="0.45")

    # Flow arrows between panels.
    for upper_bottom, lower_top in ((15.75, 15.20), (12.65, 11.95), (10.10, 9.45), (6.30, 5.65)):
        ax.annotate("", xy=(7.0, lower_top + .05), xytext=(7.0, upper_bottom - .05), arrowprops={"arrowstyle": "->", "color": "#607D9D", "lw": .8})
    ax.text(.38, 18.60, "SEEK: longitudinal medical history -> tokenized sequence -> simulated futures -> clinical probabilities", fontsize=14.2, weight="bold", color="#26384A")
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "overview/00_seek_overview")
    return {
        "key": "overview/00_seek_overview",
        "title": "SEEK tokenization, pretraining, and simulation-based inference",
        "png": png,
        "pdf": pdf,
        "html": html_path,
        "ci_note": (
            "The example is selected deterministically from frozen v1.1 cohorts, prioritizing a long-history inpatient-discharge case with retained end-to-end probabilities. Demographics are decoded from frozen header tokens; the timeline samples the complete pre-index synthetic history; and adjacent ICD-10-CM/ATC factors explicitly demonstrate that one hierarchical medical event is serialized as multiple separate SEEK tokens. When retained raw rollout token IDs exist, simulations 1-4 and 32 are actual generated trajectories for the same evaluation case, with the ellipsis only between 4 and N=32. All displayed questions and answers are read from one retained case-probability scoring artifact for that same evaluation_case_id. No patient-level probability or trajectory is invented when an artifact is absent. The sibling HTML is generated from the identical payload."
        ),
    }
