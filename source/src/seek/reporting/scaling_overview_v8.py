"""Artifact-backed SEEK overview figure plus an interactive HTML review view."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.reporting.scaling_style import save_figure

TOKEN_COLORS = {
    "demographic": "#7A5195",
    "time": "#4C78A8",
    "encounter": "#59A14F",
    "diagnosis": "#E45756",
    "medication": "#F28E2B",
    "procedure": "#B279A2",
    "lab": "#76B7B2",
    "structural": "#8E9AAF",
    "other": "#9D9D9D",
}


def _project_root(root: Path) -> Path:
    root = Path(root).resolve()
    for parent in (root, *root.parents):
        if (parent / "config/training/seek.yaml").exists():
            return parent
    return root.parents[4]


def _category(token: str) -> str:
    value = str(token).upper()
    if value.startswith(("SEX//", "RACE//", "AGEBIN_STARTYEARBIN//")):
        return "demographic"
    if "TIME" in value or "DELTA" in value or "TIMELINE" in value:
        return "time"
    if "ENCOUNTER" in value:
        return "encounter"
    if "ICD" in value or "SNOMED" in value or "DIAG" in value:
        return "diagnosis"
    if value.startswith(("ATC//", "RX", "MED")):
        return "medication"
    if "CPT" in value or "PROC" in value:
        return "procedure"
    if "LOINC" in value or "LAB" in value or "QUANTILE" in value:
        return "lab"
    if value.startswith("["):
        return "structural"
    return "other"


def _readable_event(code: str) -> str:
    value = str(code)
    upper = value.upper()
    if upper.startswith("ENCOUNTER_START//"):
        return value.split("//", 1)[1].replace("_", " ").title() + " encounter begins"
    if upper.startswith("ENCOUNTER_END//"):
        return value.split("//", 1)[1].replace("_", " ").title() + " encounter ends"
    if "ICD10" in upper:
        return "Diagnosis · " + value.rsplit("//", 1)[-1]
    if upper.startswith("ATC//"):
        return "Medication · ATC " + value.rsplit("//", 1)[-1]
    if "LOINC" in upper:
        return "Lab · LOINC " + value.rsplit("//", 1)[-1]
    if "CPT" in upper:
        return "Procedure · CPT " + value.rsplit("//", 1)[-1]
    return value.replace("//", " · ").replace("_", " ")


def _vocabulary(project_root: Path) -> dict[int, str]:
    import polars as pl

    path = project_root / "data/processed/tokenized/full/metadata/vocabulary.parquet"
    if not path.exists():
        return {}
    frame = pl.read_parquet(path, columns=["token_id", "token"])
    return {int(token_id): str(token) for token_id, token in frame.iter_rows()}


def _raw_future(project_root: Path, vocab: Mapping[int, str]) -> dict[str, Any] | None:
    """Find one subject with actual retained rollouts 1-4 and 32."""
    wanted = {0, 1, 2, 3, 31}
    for path in sorted((project_root / "reports").rglob("raw_rollouts.jsonl")):
        if "seek-foundation-v1.1.0" not in str(path):
            continue
        by_subject: dict[int, dict[int, list[str]]] = {}
        case_id: dict[int, str] = {}
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_index, line in enumerate(handle):
                    if line_index >= 6000:
                        break
                    row = json.loads(line)
                    subject = int(row["subject_id"]); rollout = int(row["rollout_id"])
                    tokens = [vocab.get(int(token_id), f"[token {token_id}]") for token_id in row.get("generated_token_ids", [])]
                    by_subject.setdefault(subject, {})[rollout] = tokens
                    case_id[subject] = str(row.get("evaluation_case_id") or "")
                    if wanted.issubset(by_subject[subject]):
                        return {
                            "subject_id": subject,
                            "evaluation_case_id": case_id[subject],
                            "rollouts": by_subject[subject],
                            "source": str(path),
                        }
        except Exception:
            continue
    return None


def _patient(project_root: Path, vocab: Mapping[int, str], subject_id: int | None) -> dict[str, Any] | None:
    import polars as pl

    token_root = project_root / "data/processed/tokenized/full"
    held = sorted((token_root / "data/held_out").glob("*.parquet"))
    meds = sorted((project_root / "data/interim/meds/full/data/held_out").glob("*.parquet"))
    if not held or not meds:
        return None
    selected: dict[str, Any] | None = None
    for path in held:
        frame = pl.read_parquet(path, columns=["subject_id", "sequence_length", "token_ids"])
        q = frame.filter(pl.col("subject_id") == int(subject_id)) if subject_id is not None else frame.filter(pl.col("sequence_length") >= 32).sort("subject_id")
        if q.height:
            selected = q.row(0, named=True); break
    if selected is None:
        return None
    subject = int(selected["subject_id"])
    tokens = [vocab.get(int(value), f"[token {value}]") for value in selected["token_ids"]]
    scan = pl.scan_parquet([str(path) for path in meds])
    columns = set(scan.collect_schema().names())
    keep = [name for name in ("subject_id", "time", "code", "numeric_value", "unit") if name in columns]
    events = scan.filter(pl.col("subject_id") == subject).select(keep).collect()
    if "time" in events.columns:
        events = events.sort("time")
        times = [value for value in events.get_column("time").to_list() if value is not None]
        origin = min(times) if times else None
    else:
        origin = None
    timeline: list[tuple[str, str]] = []
    for row in events.iter_rows(named=True):
        code = str(row.get("code") or "")
        if not code or code == "MEDS_BIRTH":
            continue
        when = "Event"
        if origin is not None and row.get("time") is not None:
            when = f"Day {(row['time'] - origin).total_seconds() / 86400.0:.0f}"
        label = _readable_event(code)
        if row.get("numeric_value") is not None:
            unit = str(row.get("unit") or "").strip()
            label += f" = {float(row['numeric_value']):g}{(' ' + unit) if unit else ''}"
        timeline.append((when, label))
        if len(timeline) >= 11:
            break
    return {"subject_id": subject, "tokens": tokens, "timeline": timeline}


def _question(project_root: Path, case_id: str) -> dict[str, Any] | None:
    import polars as pl

    if not case_id:
        return None
    names = {
        "inpatient_readmission": "30-day inpatient readmission?",
        "post_inpatient_acute_care_reutilization": "30-day acute-care reutilization?",
        "ed_revisit": "30-day ED revisit?",
        "post_ed_hospitalization": "30-day hospitalization after ED discharge?",
        "acute_care_utilization": "30-day acute-care utilization?",
    }
    for path in sorted((project_root / "reports").rglob("case_probabilities.parquet")):
        if "seek-foundation-v1.1.0" not in str(path):
            continue
        try:
            q = pl.scan_parquet(path).filter(
                (pl.col("evaluation_case_id") == case_id)
                & (pl.col("horizon_days") == 30)
                & (pl.col("probability_mode") == "end_to_end")
            ).select(["outcome_name", "probability"]).collect()
        except Exception:
            continue
        if q.height:
            rows = sorted(q.to_dicts(), key=lambda row: (float(row.get("probability") or 0) <= 0, str(row.get("outcome_name"))))
            row = rows[0]; probability = float(row.get("probability") or 0.0); outcome = str(row.get("outcome_name") or "")
            return {
                "question": names.get(outcome, "30-day " + outcome.replace("_", " ") + "?"),
                "answer": f"{int(round(32 * probability))}/32 futures → {probability:.1%}",
                "outcome": outcome,
            }
    return None


def _target(token: str, outcome: str) -> bool:
    value = str(token).upper()
    if outcome in {"inpatient_readmission", "post_ed_hospitalization"}:
        return "ENCOUNTER_START" in value and any(x in value for x in ("INPATIENT", "HOSPITAL"))
    if outcome == "ed_revisit":
        return "ENCOUNTER_START" in value and any(x in value for x in ("EMERGENCY", "//ED"))
    if outcome in {"acute_care_utilization", "post_inpatient_acute_care_reutilization"}:
        return "ENCOUNTER_START" in value and any(x in value for x in ("EMERGENCY", "//ED", "INPATIENT", "HOSPITAL"))
    return False


def _abbrev(token: str, length: int = 10) -> str:
    value = str(token).rsplit("//", 1)[-1]
    return value if len(value) <= length else value[: length - 1] + "…"


def _subset(tokens: Sequence[str], n: int) -> list[str]:
    tokens = list(map(str, tokens))
    return tokens[:n] if len(tokens) <= n else [*tokens[: n - 1], "…"]


def _payload(root: Path) -> dict[str, Any]:
    project_root = _project_root(root)
    vocab = _vocabulary(project_root)
    future = _raw_future(project_root, vocab) if vocab else None
    patient = _patient(project_root, vocab, None if future is None else int(future["subject_id"])) if vocab else None
    if patient is None:
        patient = {
            "subject_id": None,
            "timeline": [("Day 0", "Ambulatory encounter begins"), ("Day 0", "Diagnosis · I10")],
            "tokens": ["SEX//F", "RACE//05", "AGEBIN_STARTYEARBIN//43-48,2015-2020", "[TIMELINE_START]", "ENCOUNTER_START//AMBULATORY", "ICD10CM//1-3//I10"],
        }
    question = _question(project_root, str(future.get("evaluation_case_id") or "")) if future else None
    return {"project_root": project_root, "patient": patient, "future": future, "question": question}


def _html_chip(token: str, outcome: str = "") -> str:
    color = TOKEN_COLORS[_category(token)]
    target = " target" if _target(token, outcome) else ""
    return f'<span class="token{target}" style="--c:{color}" title="{html.escape(token)}">{html.escape(token)}</span>'


def _write_html(payload: Mapping[str, Any], root: Path) -> str:
    path = root / "overview/00_seek_overview.html"; path.parent.mkdir(parents=True, exist_ok=True)
    patient = payload["patient"]; future = payload.get("future"); question = payload.get("question"); outcome = str((question or {}).get("outcome") or "")
    timeline = "".join(f'<div class="event"><span>{html.escape(when)}</span><b>{html.escape(label)}</b></div>' for when, label in patient.get("timeline", []))
    tokens = "".join(_html_chip(token) for token in _subset(patient.get("tokens", []), 16))
    futures: list[str] = []
    if future:
        for label, rollout in (("1", 0), ("2", 1), ("3", 2), ("4", 3), ("N = 32", 31)):
            futures.append(f'<div class="future"><strong>Simulation {label}</strong><div class="chips">' + "".join(_html_chip(token, outcome) for token in _subset(future["rollouts"].get(rollout, []), 10)) + "</div></div>")
            if label == "4": futures.append('<div class="ellipsis">⋮</div>')
    else:
        futures.append('<p class="muted">Raw generated token IDs were pruned or unavailable; no simulated token stream is invented.</p>')
    answer = f'<div class="q"><b>{html.escape(question["question"])}</b><strong>{html.escape(question["answer"])}</strong></div>' if question else '<div class="q"><b>Clinical event probability</b><strong>fraction of 32 simulated futures containing the event</strong></div>'
    legend = "".join(f'<span><i style="background:{color}"></i>{name}</span>' for name, color in TOKEN_COLORS.items())
    svg = '<svg viewBox="0 0 160 170"><g stroke="#9fb2c5" stroke-width="1">' + "".join(f'<line x1="30" y1="{a}" x2="80" y2="{b}"/>' for a in (30,65,100,135) for b in (40,85,130)) + "".join(f'<line x1="80" y1="{a}" x2="130" y2="{b}"/>' for a in (40,85,130) for b in (50,95,140)) + '</g><g fill="#2b4c7e">' + "".join(f'<circle cx="30" cy="{y}" r="7"/>' for y in (30,65,100,135)) + "".join(f'<circle cx="80" cy="{y}" r="7"/>' for y in (40,85,130)) + "".join(f'<circle cx="130" cy="{y}" r="7"/>' for y in (50,95,140)) + '</g></svg>'
    content = f'''<!doctype html><html><head><meta charset="utf-8"><title>SEEK overview</title><style>
body{{font-family:"Computer Modern Roman","CMU Serif",Georgia,serif;margin:0;color:#17202a}}main{{max-width:1500px;margin:20px auto;padding:0 22px}}h1{{margin-bottom:4px}}.legend{{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}}.legend span{{font-size:12px}}.legend i{{display:inline-block;width:10px;height:10px;margin-right:4px}}.grid{{display:grid;grid-template-columns:1.15fr 1.45fr .72fr 2fr 1.2fr;gap:12px}}section{{border:1px solid #c7d0d9;border-radius:8px;padding:12px;background:#fbfcfd;min-height:500px}}h2{{font-size:17px}}.event{{display:grid;grid-template-columns:55px 1fr;gap:7px;margin:8px 0;font-size:13px}}.event span{{color:#68737d}}.chips{{display:flex;flex-wrap:wrap;gap:5px;margin:6px 0}}.token{{box-sizing:border-box;width:134px;min-height:34px;display:flex;align-items:center;padding:4px 6px;border-left:6px solid var(--c);border-top:1px solid #d7dbdd;border-right:1px solid #d7dbdd;border-bottom:1px solid #d7dbdd;border-radius:4px;font-family:monospace;font-size:10px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;background:#fff}}.target{{outline:3px solid #c0392b;background:#fdecea}}.model{{display:flex;flex-direction:column;align-items:center;justify-content:center}}.model svg{{width:145px}}.ellipsis{{font-size:26px;margin-left:35px;line-height:22px}}.q{{border:1px solid #d5d8dc;border-radius:7px;padding:10px;margin:10px 0;background:white}}.q strong{{display:block;color:#1b6e5f;font-size:18px;margin-top:7px}}.muted{{color:#707b7c}}@media(max-width:1100px){{.grid{{grid-template-columns:1fr 1fr}}}}</style></head><body><main><h1>SEEK: longitudinal events → simulated futures → clinical probabilities</h1><p>Interactive review view. Hover token boxes to see exact serialized tokens; red outlines identify tokens matching the displayed endpoint.</p><div class="legend">{legend}</div><div class="grid"><section><h2>1 · Longitudinal timeline</h2>{timeline}</section><section><h2>2 · Exact SEEK tokens</h2><div class="chips">{tokens}</div></section><section class="model"><h2>3 · SEEK</h2>{svg}<span>autoregressive medical-event model</span></section><section><h2>4 · Actual retained simulated futures</h2>{''.join(futures)}</section><section><h2>5 · Clinical questions</h2>{answer}<div class="q"><b>Current encounter?</b><span>What completes the active encounter?</span></div><div class="q"><b>Next encounter?</b><span>What type, when, and what content?</span></div><div class="q"><b>2/5/10-year outcome?</b><span>Does the endpoint occur by the horizon?</span></div></section></div></main></body></html>'''
    path.write_text(content, encoding="utf-8")
    return str(path.relative_to(root))


def overview_figure(root: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    payload = _payload(root); patient = payload["patient"]; future = payload.get("future"); question = payload.get("question"); outcome = str((question or {}).get("outcome") or "")
    html_path = _write_html(payload, root)
    fig, ax = plt.subplots(figsize=(16.0, 8.0)); ax.set_xlim(0, 16); ax.set_ylim(0, 8); ax.axis("off")
    panels = ((.10,.65,3.00,6.55,"1","Longitudinal timeline"),(3.28,.65,3.45,6.55,"2","Exact SEEK tokens"),(6.92,2.15,1.75,3.55,"3","SEEK"),(8.86,.65,4.15,6.55,"4","Simulated futures"),(13.20,.65,2.68,6.55,"5","Clinical questions"))
    faces = ("#F5F6F7", "#F4F8FC", "#F6F9FD", "#F4FAF7", "#FCF8F1")
    for face, (x,y,w,h,number,title) in zip(faces, panels, strict=True):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02,rounding_size=.12",facecolor=face,edgecolor="#B8C4D6",linewidth=.8)); ax.text(x+.13,y+h-.22,number,fontsize=17,weight="bold",color="#2B4C7E",va="top"); ax.text(x+.44,y+h-.23,title,fontsize=11,weight="bold",color="#2B4C7E",va="top")
    yy=6.48
    for when,label in patient.get("timeline",[])[:10]:
        ax.text(.32,yy,when,fontsize=7.1,color="0.40",va="center"); ax.text(.88,yy,str(label)[:39],fontsize=7.1,va="center"); yy-=.52
    yy=6.45
    for token in _subset(patient.get("tokens",[]),13):
        color=TOKEN_COLORS[_category(token)]; ax.add_patch(Rectangle((3.52,yy-.14),.16,.22,facecolor=color,edgecolor="none")); ax.text(3.78,yy-.03,str(token)[:44],fontsize=6.6,va="center",family="monospace"); yy-=.40
    layers=((7.22,(3.0,3.6,4.2,4.8)),(7.79,(3.2,4.0,4.8)),(8.35,(3.35,4.05,4.75)))
    for (x1,ys1),(x2,ys2) in zip(layers[:-1],layers[1:]):
        for y1 in ys1:
            for y2 in ys2: ax.add_line(Line2D([x1,x2],[y1,y2],color="#9FB2C5",linewidth=.5,zorder=1))
    for x,ys in layers: ax.scatter([x]*len(ys),ys,s=30,color="#2B4C7E",zorder=2)
    ax.text(7.79,2.58,"autoregressive\nmedical-event model",ha="center",va="center",fontsize=7.1,color="#2B4C7E")
    if future:
        for label,rid,y in (("1",0,6.28),("2",1,5.38),("3",2,4.48),("4",3,3.58),("N = 32",31,1.72)):
            ax.text(9.08,y+.10,f"Sim {label}",fontsize=7,color="0.36"); x=9.75
            for token in _subset(future["rollouts"].get(rid,[]),7):
                color=TOKEN_COLORS[_category(token)]; match=_target(token,outcome); ax.add_patch(Rectangle((x,y-.10),.40,.31,facecolor=color,edgecolor="#C0392B" if match else "white",linewidth=1.5 if match else .3,alpha=.90)); ax.text(x+.20,y+.055,_abbrev(token,8),fontsize=5.0,ha="center",va="center",color="white"); x+=.435
        ax.text(9.38,2.78,"⋮",fontsize=18,color="0.40",ha="center")
    else:
        ax.text(9.18,4.0,"Raw generated token IDs\nwere not retained; no\nsimulated token stream\nis invented.",fontsize=8,color="0.45")
    if question:
        ax.text(13.46,5.90,str(question["question"]),fontsize=8.5,weight="bold",wrap=True); ax.text(13.46,5.24,str(question["answer"]),fontsize=9.7,weight="bold",color="#1B6E5F",wrap=True); ax.text(13.46,4.58,"Red outlines mark endpoint\ntokens in displayed futures.",fontsize=7,color="0.38")
    for y,title,text in ((3.55,"Current encounter?","What completes the active encounter?"),(2.55,"Next encounter?","What type, when, and what content?"),(1.55,"Long-term outcome?","Does the event occur by 2/5/10 years?")):
        ax.text(13.46,y,title,fontsize=8.0,weight="bold"); ax.text(13.46,y-.30,text,fontsize=6.7,color="0.38",wrap=True)
    for start,end in (((3.08,3.9),(3.30,3.9)),((6.70,3.9),(6.94,3.9)),((8.65,3.9),(8.88,3.9)),((12.98,3.9),(13.22,3.9))): ax.add_patch(FancyArrowPatch(start,end,arrowstyle="->",mutation_scale=11,linewidth=.8,color="#607D9D"))
    ax.text(.12,7.55,"SEEK: from longitudinal medical events to simulation-based clinical probabilities",fontsize=15.5,weight="bold",color="#26384A"); fig.tight_layout()
    png,pdf=save_figure(fig,root,"overview/00_seek_overview")
    return {
        "key":"overview/00_seek_overview","title":"SEEK tokenization, pretraining, and simulation-based inference",
        "png":png,"pdf":pdf,"html":html_path,
        "ci_note":"The longitudinal timeline uses one deterministic synthetic held-out patient and is rendered in clinical-event language rather than serialized token syntax. The token panel shows exact frozen SEEK vocabulary strings, including hierarchical factor tokens, color-coded by semantic family. When an unpruned v1.1 raw-rollout shard is available, simulations 1-4 and 32 use actual retained generated token IDs for the same subject and a retained 30-day case probability supplies the displayed question/answer; matching event tokens are outlined. If raw generated token IDs have already been pruned, the figure states that explicitly rather than inventing a simulated sequence. The sibling HTML file is generated from the same payload for iterative review.",
    }
