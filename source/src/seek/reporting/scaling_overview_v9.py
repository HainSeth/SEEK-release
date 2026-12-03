"""Vertical, artifact-backed SEEK overview for manuscript iteration.

The overview is generated entirely from frozen synthetic-patient/tokenization and
retained evaluation artifacts.  A sibling HTML page uses the same payload so the
layout/content can be iterated without diverging from the manuscript figure.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.reporting.scaling_overview_v8 import (
    TOKEN_COLORS,
    _category,
    _project_root,
    _readable_event,
    _target,
    _vocabulary,
)
from seek.reporting.scaling_style import save_figure


QUESTION_LABELS = {
    "inpatient_readmission": "Inpatient readmission",
    "post_inpatient_acute_care_reutilization": "Acute-care reutilization",
    "ed_revisit": "ED revisit",
    "post_ed_hospitalization": "Hospitalization after ED discharge",
    "acute_care_utilization": "Acute-care utilization",
    "type_2_diabetes": "Incident type 2 diabetes",
    "heart_failure": "Incident heart failure",
    "ckd_stage3_plus": "Incident CKD stage 3+",
    "major_ascvd_event": "Major ASCVD event",
}


def _case_probability_path_rank(path: Path) -> tuple[int, int, str]:
    text = str(path).lower()
    model_rank = 4 if "seek-l" in text else 3 if "seek-m" in text else 2 if "seek-s" in text else 1
    matches = re.findall(r"step[_-](\d+)", text)
    step = max((int(value) for value in matches), default=0)
    return model_rank, step, text


def _probability_rows(project_root: Path, case_id: str) -> tuple[list[dict[str, Any]], str | None]:
    """Return one deterministic highest-rank retained probability set for a case."""
    import polars as pl

    candidates: list[tuple[tuple[int, int, str], Path, list[dict[str, Any]]]] = []
    for path in sorted((project_root / "reports").rglob("case_probabilities.parquet")):
        if "seek-foundation-v1.1.0" not in str(path):
            continue
        try:
            q = (
                pl.scan_parquet(path)
                .filter(
                    (pl.col("evaluation_case_id") == case_id)
                    & (pl.col("probability_mode") == "end_to_end")
                    & pl.col("probability").is_not_null()
                )
                .select(["outcome_name", "horizon_days", "label", "probability", "rollouts_usable"])
                .collect()
            )
        except Exception:
            continue
        if q.height:
            candidates.append((_case_probability_path_rank(path), path, q.to_dicts()))
    if not candidates:
        return [], None
    _rank, path, rows = max(candidates, key=lambda item: item[0])
    rows.sort(key=lambda row: (int(row["horizon_days"]), str(row["outcome_name"])))
    return rows, str(path)


def _select_case(project_root: Path, vocab: Mapping[int, str]) -> dict[str, Any] | None:
    """Pick a long-history frozen case, preferring inpatient discharge + scored probabilities."""
    import polars as pl

    cohort_root = project_root / "benchmarks/seek-foundation-v1.1.0/cohorts"
    panel_order = ("inpatient_discharge", "ed_discharge", "ambulatory", "long_term_shared")
    candidates: list[dict[str, Any]] = []
    for panel_priority, panel in enumerate(panel_order[::-1]):
        path = cohort_root / panel / "future_cohort.parquet"
        if not path.exists():
            continue
        try:
            rows = pl.read_parquet(path).to_dicts()
        except Exception:
            continue
        for row in rows:
            tokens = [vocab.get(int(value), f"[token {value}]") for value in row.get("prompt_token_ids", [])]
            encounters = sum(str(token).startswith("ENCOUNTER_START//") for token in tokens)
            row = dict(row)
            row["panel"] = panel
            row["tokens"] = tokens
            row["encounter_count_in_prompt"] = encounters
            row["panel_priority"] = panel_priority
            candidates.append(row)
    if not candidates:
        return None

    # Inspect the longest-history candidates first and stop once a scored case is
    # found. This makes Figure 1 informative without scanning every score file for
    # every frozen case.
    candidates.sort(
        key=lambda row: (
            str(row.get("panel")) == "inpatient_discharge",
            int(row.get("encounter_count_in_prompt") or 0),
            int(row.get("prompt_token_count") or len(row.get("tokens", []))),
            -int(row.get("selection_order") or 0),
        ),
        reverse=True,
    )
    for row in candidates[:120]:
        probabilities, source = _probability_rows(project_root, str(row["evaluation_case_id"]))
        if probabilities:
            row["probabilities"] = probabilities
            row["probability_source"] = source
            return row
    row = candidates[0]
    row["probabilities"] = []
    row["probability_source"] = None
    return row


def _demographics(tokens: Sequence[str]) -> list[str]:
    values: list[str] = []
    for token in tokens[:6]:
        text = str(token)
        if text.startswith("SEX//"):
            values.append("Sex: " + text.split("//", 1)[1].replace("_", " ").title())
        elif text.startswith("RACE//"):
            values.append("Race: " + text.split("//", 1)[1].replace("_", " ").title())
        elif text.startswith("AGEBIN_STARTYEARBIN//"):
            value = text.split("//", 1)[1]
            age, _sep, start = value.partition(",")
            values.append("Age at timeline start: " + age.replace("_", " ") + " y")
            if start:
                values.append("Timeline-start year bin: " + start.replace("_", " "))
    return values


def _history_events(project_root: Path, case: Mapping[str, Any], maximum: int = 20) -> list[tuple[str, str]]:
    """Return a spread of readable pre-index events across the patient's history."""
    import polars as pl

    subject_id = int(case["subject_id"])
    paths = sorted((project_root / "data/interim/meds/full/data/held_out").glob("*.parquet"))
    if not paths:
        return []
    scan = pl.scan_parquet([str(path) for path in paths])
    columns = set(scan.collect_schema().names())
    keep = [name for name in ("subject_id", "time", "code", "numeric_value", "unit") if name in columns]
    q = scan.filter(pl.col("subject_id") == subject_id)
    index_time = case.get("index_time")
    if index_time is not None and "time" in columns:
        q = q.filter(pl.col("time").is_null() | (pl.col("time") <= index_time))
    rows = q.select(keep).collect().sort("time" if "time" in keep else keep[0]).to_dicts()
    rows = [row for row in rows if str(row.get("code") or "") not in {"", "MEDS_BIRTH"}]
    if not rows:
        return []
    times = [row.get("time") for row in rows if row.get("time") is not None]
    origin = min(times) if times else None

    # Evenly sample the entire pre-index record but make the recent history denser.
    if len(rows) > maximum:
        early_n = max(6, maximum // 2)
        early_idx = np.linspace(0, max(0, len(rows) - 8), early_n, dtype=int).tolist()
        recent_idx = list(range(max(0, len(rows) - (maximum - early_n)), len(rows)))
        indices = sorted(dict.fromkeys([*early_idx, *recent_idx]))[-maximum:]
        selected = [rows[index] for index in indices]
    else:
        selected = rows

    output: list[tuple[str, str]] = []
    for row in selected:
        when = "Event"
        if origin is not None and row.get("time") is not None:
            days = (row["time"] - origin).total_seconds() / 86400.0
            when = f"Year {days / 365.25:.1f}" if days >= 365 else f"Day {days:.0f}"
        label = _readable_event(str(row.get("code") or ""))
        if row.get("numeric_value") is not None:
            unit = str(row.get("unit") or "").strip()
            label += f" = {float(row['numeric_value']):g}{(' ' + unit) if unit else ''}"
        output.append((when, label))
    return output


def _hierarchical_groups(tokens: Sequence[str]) -> list[dict[str, Any]]:
    """Recover adjacent ICD/ATC factors that jointly encode one source event."""
    groups: list[dict[str, Any]] = []
    i = 0
    values = list(map(str, tokens))
    while i < len(values):
        token = values[i]
        if token.startswith("ICD10CM//1-3//"):
            group = [token]; j = i + 1
            while j < len(values) and values[j].startswith(("ICD10CM//4-5//", "ICD10CM//6-7//")):
                group.append(values[j]); j += 1
            if len(group) > 1:
                code = "".join(part.rsplit("//", 1)[-1] for part in group)
                groups.append({"family": "ICD-10-CM", "code": code, "tokens": group})
                i = j; continue
        if token.startswith("ATC//1-3//"):
            group = [token]; j = i + 1
            while j < len(values) and values[j].startswith(("ATC//4-5//", "ATC//6-7//")):
                group.append(values[j]); j += 1
            if len(group) > 1:
                code = "".join(part.rsplit("//", 1)[-1] for part in group)
                groups.append({"family": "ATC", "code": code, "tokens": group})
                i = j; continue
        i += 1
    return groups


def _prompt_excerpt(tokens: Sequence[str], maximum: int = 24) -> list[str]:
    values = list(map(str, tokens))
    if len(values) <= maximum:
        return values
    # Header + early history + recent history, with a literal omitted-history token.
    return [*values[:8], "...", *values[-(maximum - 9):]]


def _raw_future_for_case(project_root: Path, case_id: str, vocab: Mapping[int, str]) -> tuple[dict[int, list[str]], str | None]:
    wanted = {0, 1, 2, 3, 31}
    for path in sorted((project_root / "reports").rglob("raw_rollouts.jsonl"), reverse=True):
        if "seek-foundation-v1.1.0" not in str(path):
            continue
        found: dict[int, list[str]] = {}
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    if str(row.get("evaluation_case_id") or "") != case_id:
                        continue
                    rollout = int(row["rollout_id"])
                    if rollout not in wanted:
                        continue
                    found[rollout] = [vocab.get(int(value), f"[token {value}]") for value in row.get("generated_token_ids", [])]
                    if wanted.issubset(found):
                        return found, str(path)
        except Exception:
            continue
    return {}, None


def _questions(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        probability = float(row["probability"])
        horizon = int(row["horizon_days"])
        outcome = str(row["outcome_name"])
        result.append(
            {
                "outcome": outcome,
                "horizon_days": horizon,
                "question": f"{QUESTION_LABELS.get(outcome, outcome.replace('_', ' ').title())} within {horizon} days?",
                "answer": f"{int(round(32 * probability))}/32 futures = {probability:.1%}",
                "probability": probability,
                "label": row.get("label"),
                "rollouts_usable": row.get("rollouts_usable"),
            }
        )
    return result


def _payload(root: Path) -> dict[str, Any]:
    project_root = _project_root(root)
    vocab = _vocabulary(project_root)
    case = _select_case(project_root, vocab) if vocab else None
    if case is None:
        return {"project_root": project_root, "case": None, "demographics": [], "timeline": [], "groups": [], "futures": {}, "questions": []}
    timeline = _history_events(project_root, case)
    groups = _hierarchical_groups(case["tokens"])
    futures, future_source = _raw_future_for_case(project_root, str(case["evaluation_case_id"]), vocab)
    return {
        "project_root": project_root,
        "case": case,
        "demographics": _demographics(case["tokens"]),
        "timeline": timeline,
        "groups": groups,
        "futures": futures,
        "future_source": future_source,
        "questions": _questions(case.get("probabilities") or []),
    }


def _chip_html(token: str, *, target: bool = False) -> str:
    cls = "token target" if target else "token"
    return f'<span class="{cls}" style="--c:{TOKEN_COLORS[_category(token)]}" title="{html.escape(token)}">{html.escape(token)}</span>'


def _write_html(payload: Mapping[str, Any], root: Path) -> str:
    path = root / "overview/00_seek_overview.html"; path.parent.mkdir(parents=True, exist_ok=True)
    case = payload.get("case") or {}; questions = list(payload.get("questions") or [])
    main_outcome = str(questions[0]["outcome"]) if questions else ""
    demographics = "".join(f"<span class='demo'>{html.escape(value)}</span>" for value in payload.get("demographics", []))
    timeline = "".join(f"<div class='event'><span>{html.escape(when)}</span><b>{html.escape(label)}</b></div>" for when, label in payload.get("timeline", []))
    excerpt = "".join(_chip_html(token) if token != "..." else "<b class='omit'>...</b>" for token in _prompt_excerpt(case.get("tokens", [])))
    group_html = "".join(
        f"<div class='group'><b>One {html.escape(group['family'])} event ({html.escape(group['code'])}) is serialized as separate tokens:</b><div class='chips'>" + "".join(_chip_html(token) for token in group["tokens"]) + "</div></div>"
        for group in payload.get("groups", [])[:2]
    )
    futures = []
    for label, rid in (("1", 0), ("2", 1), ("3", 2), ("4", 3), ("N = 32", 31)):
        tokens = list((payload.get("futures") or {}).get(rid, []))
        if not tokens:
            continue
        shown = tokens[:14]
        futures.append(f"<div class='future'><b>Simulation {label}</b><div class='chips'>" + "".join(_chip_html(token, target=_target(token, main_outcome)) for token in shown) + "</div></div>")
        if label == "4": futures.append("<div class='vertical-dots'>...</div>")
    if not futures:
        futures.append("<p class='muted'>Raw generated token IDs were pruned or unavailable; no simulated trajectory is invented.</p>")
    qhtml = "".join(f"<div class='q'><b>{html.escape(q['question'])}</b><strong>{html.escape(q['answer'])}</strong></div>" for q in questions[:8])
    if not qhtml:
        qhtml = "<p class='muted'>No retained case-probability table was found for this example.</p>"
    content = f'''<!doctype html><html><head><meta charset="utf-8"><title>SEEK overview review</title><style>
body{{font-family:STIXGeneral,"Times New Roman",serif;margin:0;color:#17202a;background:#f7f8fa}}main{{max-width:1500px;margin:20px auto;padding:0 22px}}h1{{margin:0 0 6px}}section{{background:white;border:1px solid #c7d0d9;border-radius:10px;padding:15px 18px;margin:12px 0}}.flow{{text-align:center;color:#607d9d;font-size:24px;line-height:18px}}.demos{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}}.demo{{background:#f2ecf7;border-left:5px solid #7A5195;padding:5px 8px;border-radius:4px}}.timeline{{display:grid;grid-template-columns:repeat(5,1fr);gap:7px}}.event{{border-top:3px solid #4C78A8;padding:5px;font-size:11px;min-height:55px}}.event span{{display:block;color:#68737d}}.chips{{display:flex;flex-wrap:wrap;gap:5px}}.token{{box-sizing:border-box;width:150px;min-height:34px;display:flex;align-items:center;padding:4px 6px;border-left:6px solid var(--c);border-top:1px solid #ddd;border-right:1px solid #ddd;border-bottom:1px solid #ddd;border-radius:4px;font-family:STIXGeneral,"Times New Roman",serif;font-size:10px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;background:#fff}}.target{{outline:3px solid #c0392b;background:#fdecea}}.omit{{padding:8px 18px}}.group{{margin-top:9px;padding:8px;border:1px dashed #9aa6b2;border-radius:5px}}.model{{display:flex;justify-content:center;align-items:center;gap:25px}}.nn{{width:220px;height:95px}}.future{{display:grid;grid-template-columns:105px 1fr;gap:10px;align-items:start;margin:7px 0}}.vertical-dots{{font-size:21px;margin-left:45px}}.questions{{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}}.q{{border:1px solid #d5d8dc;border-radius:7px;padding:10px;background:#fff}}.q strong{{display:block;color:#1b6e5f;font-size:17px;margin-top:6px}}.muted{{color:#707b7c}}@media(max-width:900px){{.timeline,.questions{{grid-template-columns:1fr 1fr}}}}</style></head><body><main>
<h1>SEEK: longitudinal history to simulated clinical futures</h1><p>Artifact-backed review view. Example: {html.escape(str(case.get('panel') or 'unavailable'))}; {int(case.get('encounter_count_in_prompt') or 0)} encounter starts in the serialized prompt.</p>
<section><h2>1. Longitudinal patient history</h2><div class='demos'>{demographics}</div><div class='timeline'>{timeline}</div></section><div class='flow'>↓</div>
<section><h2>2. SEEK tokenization</h2><div class='chips'>{excerpt}</div>{group_html}</section><div class='flow'>↓</div>
<section><h2>3. SEEK medical-event foundation model</h2><div class='model'><svg class='nn' viewBox='0 0 220 95'><g stroke='#9fb2c5' stroke-width='1'>" + "".join(f"<line x1='35' y1='{y1}' x2='110' y2='{y2}'/>" for y1 in (15,35,55,75) for y2 in (20,47,74)) + "".join(f"<line x1='110' y1='{y1}' x2='185' y2='{y2}'/>" for y1 in (20,47,74) for y2 in (20,47,74)) + "</g><g fill='#2b4c7e'>" + "".join(f"<circle cx='35' cy='{y}' r='6'/>" for y in (15,35,55,75)) + "".join(f"<circle cx='110' cy='{y}' r='6'/>" for y in (20,47,74)) + "".join(f"<circle cx='185' cy='{y}' r='6'/>" for y in (20,47,74)) + "</g></svg><b>Autoregressively predict the next medical-event token</b></div></section><div class='flow'>↓</div>
<section><h2>4. Simulated future trajectories</h2>{''.join(futures)}</section><div class='flow'>↓</div>
<section><h2>5. Clinical questions from the same simulations</h2><div class='questions'>{qhtml}</div></section>
</main></body></html>'''
    path.write_text(content, encoding="utf-8")
    return str(path.relative_to(root))


def overview_figure(root: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Rectangle

    payload = _payload(root); case = payload.get("case") or {}; questions = list(payload.get("questions") or [])
    main_outcome = str(questions[0]["outcome"]) if questions else ""
    html_path = _write_html(payload, root)

    # Vertical flow gives each trajectory the full manuscript width.
    fig, ax = plt.subplots(figsize=(14.0, 18.0)); ax.set_xlim(0, 14); ax.set_ylim(0, 18); ax.axis("off")
    panels = [
        (16.0, 2.55, "1", "Longitudinal patient history"),
        (12.95, 2.55, "2", "SEEK tokenization"),
        (10.05, 1.75, "3", "SEEK medical-event foundation model"),
        (6.30, 3.15, "4", "Simulated future trajectories"),
        (1.05, 4.65, "5", "Clinical questions from the same simulations"),
    ]
    for y, h, number, title in panels:
        ax.add_patch(FancyBboxPatch((.35, y), 13.3, h, boxstyle="round,pad=.02,rounding_size=.10", facecolor="#FBFCFD", edgecolor="#B8C4D6", linewidth=.8))
        ax.text(.58, y+h-.22, number, fontsize=16, weight="bold", color="#2B4C7E", va="top")
        ax.text(.95, y+h-.23, title, fontsize=11.2, weight="bold", color="#2B4C7E", va="top")
    for y in (15.78, 12.73, 9.82, 6.08):
        ax.annotate("", xy=(7.0, y-.20), xytext=(7.0, y+.08), arrowprops={"arrowstyle": "->", "color": "#607D9D", "lw": .8})

    # Panel 1: demographics + a spread of real pre-index events.
    demographics = payload.get("demographics") or []
    x = .75
    for value in demographics:
        width = min(3.0, .10 * len(value) + .75)
        ax.add_patch(FancyBboxPatch((x, 17.43), width, .34, boxstyle="round,pad=.02", facecolor="#F2ECF7", edgecolor="#7A5195", linewidth=.6))
        ax.text(x+.08, 17.60, value, fontsize=7.2, va="center"); x += width + .15
    events = payload.get("timeline") or []
    if events:
        xs = np.linspace(.75, 13.05, len(events))
        y0 = 16.72
        ax.plot([xs[0], xs[-1]], [y0, y0], color="#4C78A8", lw=.9)
        for index, ((when, label), xpos) in enumerate(zip(events, xs, strict=True)):
            ax.scatter([xpos], [y0], s=12, color="#4C78A8", zorder=2)
            ytext = 16.48 if index % 2 == 0 else 16.13
            ax.plot([xpos, xpos], [y0, ytext+.18], color="#AFC3D6", lw=.5)
            ax.text(xpos, ytext, when, fontsize=5.6, color="0.38", ha="center", va="top")
            ax.text(xpos, ytext-.12, str(label)[:24], fontsize=5.4, ha="center", va="top", rotation=28)
    ax.text(.72, 16.00, f"Prompt contains {int(case.get('encounter_count_in_prompt') or 0)} encounter starts and {int(case.get('prompt_token_count') or len(case.get('tokens', [])))} serialized tokens before the prediction boundary.", fontsize=6.7, color="0.35")

    # Panel 2: token excerpt plus explicit multi-token hierarchy examples.
    excerpt = _prompt_excerpt(case.get("tokens", []), 22)
    xx, yy = .72, 14.48
    for token in excerpt:
        if token == "...":
            ax.text(xx+.38, yy+.15, "...", fontsize=10, ha="center", va="center"); xx += .85; continue
        width = .52
        ax.add_patch(Rectangle((xx, yy), width, .30, facecolor=TOKEN_COLORS[_category(token)], edgecolor="white", linewidth=.3))
        ax.text(xx+width/2, yy+.15, str(token).rsplit("//",1)[-1][:8], fontsize=4.8, ha="center", va="center", color="white")
        xx += width + .025
        if xx > 13.0:
            xx = .72; yy -= .38
    group_y = 13.45
    for group in (payload.get("groups") or [])[:2]:
        ax.text(.75, group_y+.18, f"One {group['family']} event {group['code']} is represented by separate tokens:", fontsize=6.8, weight="bold", va="center")
        gx = 5.25
        for token in group["tokens"]:
            width = min(2.1, .055 * len(token) + .35)
            ax.add_patch(FancyBboxPatch((gx, group_y), width, .34, boxstyle="round,pad=.015", facecolor=TOKEN_COLORS[_category(token)], edgecolor="white", linewidth=.4))
            ax.text(gx+width/2, group_y+.17, token, fontsize=5.5, ha="center", va="center", color="white")
            gx += width + .16
            if token != group["tokens"][-1]:
                ax.text(gx-.08, group_y+.17, "+", fontsize=8, ha="center", va="center")
        group_y -= .52

    # Panel 3: code-drawn neural network glyph, not a second SEEK wordmark.
    layers = ((4.8,(10.45,10.75,11.05,11.35)),(7.0,(10.52,10.90,11.28)),(9.2,(10.52,10.90,11.28)))
    for (x1, ys1), (x2, ys2) in zip(layers[:-1], layers[1:]):
        for y1 in ys1:
            for y2 in ys2:
                ax.add_line(Line2D([x1,x2],[y1,y2],color="#9FB2C5",linewidth=.45,zorder=1))
    for lx, ys in layers:
        ax.scatter([lx]*len(ys), ys, s=26, color="#2B4C7E", zorder=2)
    ax.text(10.1, 10.91, "Autoregressive next-event-token prediction", fontsize=8.2, va="center", color="#2B4C7E")

    # Panel 4: full-width horizontal trajectory rows, with dots only between 4 and N.
    futures = payload.get("futures") or {}
    if futures:
        rows = (("1",0,8.78),("2",1,8.22),("3",2,7.66),("4",3,7.10),("N = 32",31,6.52))
        for label, rid, y in rows:
            ax.text(.72, y+.12, f"Simulation {label}", fontsize=6.8, color="0.35")
            tx = 2.10
            tokens = list(futures.get(rid, []))[:19]
            for token in tokens:
                width = .54
                match = _target(token, main_outcome)
                ax.add_patch(Rectangle((tx,y),width,.30,facecolor=TOKEN_COLORS[_category(token)],edgecolor="#C0392B" if match else "white",linewidth=1.4 if match else .3))
                ax.text(tx+width/2,y+.15,str(token).rsplit("//",1)[-1][:8],fontsize=4.6,ha="center",va="center",color="white")
                tx += width + .025
        ax.text(1.22, 6.86, "...", fontsize=12, ha="center", va="center")
        if main_outcome:
            ax.text(10.45, 9.18, "Red outline = token matching first displayed endpoint", fontsize=6.2, color="#8E2A20")
    else:
        ax.text(.75, 7.65, "Raw generated token IDs were pruned or unavailable; no simulated trajectory is invented.", fontsize=8, color="0.45")

    # Panel 5: several questions from the same probability table.
    if questions:
        ncols = 3; card_w = 4.05; card_h = 1.20
        for index, q in enumerate(questions[:9]):
            row, col = divmod(index, ncols)
            x = .72 + col * 4.28; y = 4.95 - row * 1.34
            ax.add_patch(FancyBboxPatch((x,y),card_w,card_h,boxstyle="round,pad=.02",facecolor="#FFFFFF",edgecolor="#D5D8DC",linewidth=.65))
            ax.text(x+.12,y+.86,q["question"],fontsize=6.9,weight="bold",va="top",wrap=True)
            ax.text(x+.12,y+.42,q["answer"],fontsize=9.0,weight="bold",color="#1B6E5F",va="center")
            observed = q.get("label")
            if observed is not None:
                ax.text(x+.12,y+.12,f"Observed label: {int(observed)}",fontsize=5.8,color="0.42")
    else:
        ax.text(.75, 3.30, "No retained end-to-end case-probability table was found for this example.", fontsize=8, color="0.45")

    ax.text(.38, 17.85, "SEEK: longitudinal medical history -> tokenized sequence -> simulated futures -> clinical probabilities", fontsize=14.5, weight="bold", color="#26384A")
    fig.tight_layout()
    png, pdf = save_figure(fig, root, "overview/00_seek_overview")
    return {
        "key": "overview/00_seek_overview",
        "title": "SEEK tokenization, pretraining, and simulation-based inference",
        "png": png, "pdf": pdf, "html": html_path,
        "ci_note": (
            "The example is selected deterministically from the frozen v1.1 cohorts, prioritizing an inpatient-discharge case with a long serialized history and retained end-to-end probabilities. Demographics are decoded from the frozen header tokens, and the timeline samples events across the complete pre-index synthetic record rather than only its first events. The token panel shows exact SEEK prompt tokens and explicitly groups adjacent ICD-10-CM/ATC factors to demonstrate that one hierarchical medical code is serialized as multiple separate tokens. When retained raw_rollouts.jsonl is available, simulations 1-4 and 32 show actual generated token IDs; otherwise no trajectory is invented. All displayed clinical questions and answers are read from one retained case_probabilities.parquet scoring artifact for the same evaluation_case_id, so multiple endpoints reuse the same Monte Carlo simulations. Identifiers and absolute dates are suppressed. The sibling HTML is generated from this same payload for rapid iteration."
        ),
    }
