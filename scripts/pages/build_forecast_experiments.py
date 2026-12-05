"""Build shared SEEK-T paths for the ED discharge teaching experiments.

Install the release CPU quickstart dependencies, then run:
    python scripts/pages/build_forecast_experiments.py --model downloads/SEEK-T \
      --benchmark downloads/SEEK-benchmark --dataset downloads/SEEK-dataset
Only the two ED discharge panel parquets and data/held_out/0.parquet are required
from the benchmark and dataset. Their public revisions are recorded in the output.
The summary and one token-trace file per patient are generated from the same draws.
Add --verify to compare a fresh run with every archived file without writing.
"""
import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from transformers import Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/src"))
from seek.evaluation.incremental_future_semantics import IncrementalFutureSemanticMatcher
from seek.tokenization.core import SEEK_TIME_BUCKETS

from build_tutorial import MODEL_MANIFEST, MODEL_REVISION, checked_files

BENCHMARK_REVISION = "c35602bae8b157ebc80a72067b80d502ff0927be"
DATASET_REVISION = "e70707c4d36dce21dd1c780c650ff627972010de"
PANEL = "panels/shared_future/ed_discharge"
COHORT_DIGEST = "16d48da8d07c865832b38cfe512f188efeed4496633be8d3182301a01653f028"
OUTCOMES_DIGEST = "1a5fbb93a57e8d0d8a25ce8d41105f9f5eca92cd0e2d0f8e0fe21d6d527b3221"
MEDS_DIGEST = "6bf1af40dadfdc655effc58f65363e14c8563a4ec6e98d1f3f12ac84cf9c0937"
COUNT, DRAWS, MAX_PROMPT, MAX_NEW = 32, 32, 1024, 512
HORIZONS = [7, 30, 60, 90]
SEED = 20261205
REFERENCE_SOFTWARE = {"python": "3.12.16", "torch": "2.6.0+cpu", "transformers": "4.53.2",
                      "pyarrow": "19.0.1", "safetensors": "0.8.0", "threads": 2,
                      "attention": "sdpa", "precision": "float32"}
STOP = {"horizon_reached": "horizon", "death_before_horizon": "death",
        "timeline_end_before_horizon": "timeline_end", "patient_boundary_before_horizon": "patient_boundary"}

# Match identical clinical concepts in MEDS records and generated token sequences.
DEFINITIONS = [
    ("ed", "Emergency visit", "An emergency encounter begins.", "encounter", ["ENCOUNTER_START//EMERGENCY"]),
    ("inpatient", "Inpatient admission", "An inpatient encounter begins.", "encounter", ["ENCOUNTER_START//INPATIENT"]),
    ("ambulatory", "Ambulatory visit", "An ambulatory, outpatient or wellness encounter begins.",
     "encounter", ["ENCOUNTER_START//AMBULATORY", "ENCOUNTER_START//OUTPATIENT", "ENCOUNTER_START//WELLNESS"]),
    ("urgent", "Urgent care visit", "An urgent care encounter begins.", "encounter", ["ENCOUNTER_START//URGENT_CARE"]),
    ("hemoglobin", "Hemoglobin measurement", "A blood hemoglobin measurement is recorded (LOINC 718-7).",
     "measurement", ["LOINC//718-7"]),
    ("a1c", "Hemoglobin A1c measurement", "A hemoglobin A1c measurement is recorded (LOINC 4548-4).",
     "measurement", ["LOINC//4548-4"]),
    ("medication", "Medication record", "An ATC-coded medication is recorded. This measures documentation, not administration.",
     "medication", ["ATC//"]),
    ("sinusitis", "Chronic sinusitis recorded", "An encounter documents unspecified chronic sinusitis (ICD-10-CM J32.9). Prior diagnoses can recur.",
     "diagnosis", ["ICD10CM//J32.9"]),
]
CODE_TO_ID = {code: key for key, _, _, _, codes in DEFINITIONS for code in codes if key != "medication"}
ATC = re.compile(r"ATC//[A-Z][0-9]{2}[A-Z]{2}[0-9]{2}$")


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected release digest for {path}")


def experiment_inputs(args):
    files = checked_files(args.model, MODEL_MANIFEST, ["checkpoint/config.json", "checkpoint/model.safetensors", "vocabulary.parquet"])
    cohort_path = args.benchmark / PANEL / "future_cohort.parquet"
    labels_path = args.benchmark / PANEL / "future_outcomes.parquet"
    meds_path = args.dataset / "data/held_out/0.parquet"
    for path, sha in ((cohort_path, COHORT_DIGEST), (labels_path, OUTCOMES_DIGEST), (meds_path, MEDS_DIGEST)):
        check(path, sha)
    cohort = sorted(pq.read_table(cohort_path).to_pylist(), key=lambda r: r["selection_order"])[:COUNT]
    if len({r["subject_id"] for r in cohort}) != COUNT or [r["selection_order"] for r in cohort] != list(range(COUNT)):
        raise ValueError("Unexpected benchmark order or duplicate patient")
    subjects = [r["subject_id"] for r in cohort]
    records = ds.dataset(meds_path).to_table(columns=["subject_id", "time", "code"],
                                             filter=ds.field("subject_id").isin(subjects))
    by_subject = defaultdict(list)
    for row in records.to_pylist():
        by_subject[row["subject_id"]].append(row)
    gold = {(e["evaluation_case_id"], e["outcome_name"], e["horizon_days"]): e["label"]
            for e in pq.read_table(labels_path).to_pylist()}
    vocabulary = sorted(pq.read_table(args.model / "vocabulary.parquet").to_pylist(), key=lambda r: r["token_id"])
    if [r["token_id"] for r in vocabulary] != list(range(len(vocabulary))):
        raise ValueError("Vocabulary rows do not match token IDs")
    return cohort, by_subject, gold, vocabulary, files


def outcome(code):
    if ATC.fullmatch(code):
        return "medication"
    return CODE_TO_ID.get(code)


def observed_path(patient, rows, gold):
    index, death = patient["index_time"], patient["death_time"]
    end = index + timedelta(days=max(HORIZONS))
    died = death is not None and index < death <= end
    if not died and patient["timeline_end_time"] < end:
        raise ValueError("Missing full observed follow-up")
    until = death if died else end
    events = []
    for row in rows:
        event = outcome(row["code"])
        if event and row["time"] is not None and index < row["time"] <= until:
            day = (row["time"] - index).total_seconds() / 86400
            events.append([round(day, 9), event])
    events.sort()
    for key, label in (("ed", "ed_revisit"), ("inpatient", "post_ed_hospitalization")):
        for h in (30, 60, 90):
            found = any(day <= h and kind == key for day, kind in events)
            if gold[patient["evaluation_case_id"], label, h] != int(found):
                raise ValueError(f"Observed {key}@{h} differs from frozen benchmark")
    return {"events": events, "coverageDays": max(HORIZONS), "clockDays": (until - index).total_seconds() / 86400,
            "status": "death" if died else "ascertained"}


def make_clock(vocabulary):
    lookup = {row["token"]: row["token_id"] for row in vocabulary}
    # Token bucket midpoints use whole seconds. Stop strictly beyond day 90
    # so events with exactly 90 days of elapsed time are still inspected.
    return IncrementalFutureSemanticMatcher(
        task="short_horizon", vocabulary_entries=vocabulary, horizon_days=max(HORIZONS) + 0.5 / 86400,
        terminal_token_ids={k: lookup[t] for k, t in (("timeline_end", "[TIMELINE_END]"), ("death", "[DEATH]"),
                                                        ("patient_separator", "[PATIENT_SEPARATOR]"))},
        time_buckets=[{"token_id": lookup[b.token], "lower_seconds": b.lower_seconds, "upper_seconds": b.upper_seconds}
                      for b in SEEK_TIME_BUCKETS],
    )


def generated_event_spans(ids, days, vocabulary):
    tokens = [vocabulary[i]["token"] for i in ids]
    events = []
    for i, (tok, day) in enumerate(zip(tokens, days)):
        if day <= 0 or day > max(HORIZONS):
            continue
        code, end = tok, i
        if tok.startswith("ATC//1-3//") and i + 2 < len(tokens):
            if tokens[i + 1].startswith("ATC//4-5//") and tokens[i + 2].startswith("ATC//6-7//"):
                code = "ATC//" + "".join(t.rsplit("//", 1)[-1] for t in tokens[i:i + 3])
                end = i + 2
        if tok == "ICD10CM//1-3//J32" and tokens[i + 1:i + 2] == ["ICD10CM//4-5//9"]:
            if i + 2 >= len(tokens) or not tokens[i + 2].startswith("ICD10CM//6-7//"):
                code, end = "ICD10CM//J32.9", i + 1
        name = outcome(code)
        if name:
            events.append([i, end, name])
    return events


def token_trace(ids, days, spans):
    # A token inherits the previous clock until a time bucket changes it. The
    # stored seconds are the release matcher's value after consuming each token.
    changes = []
    previous = 0
    for i, day in enumerate(days):
        seconds = round(day * 86400)
        if abs(seconds - day * 86400) > 1e-7:
            raise ValueError("Clock does not fit the integer-second trace format")
        if seconds != previous:
            changes.append([i, seconds])
            previous = seconds
    return {"ids": ids, "clock": changes, "events": spans}


@torch.inference_mode()
def sample_patient(model, prompt, order, vocabulary, clock):
    # Compute the shared prefix once. Each continuation has its own RNG and KV cache.
    first = model(torch.tensor([prompt]), use_cache=True, logits_to_keep=1)
    cache = first.past_key_values
    cache.batch_repeat_interleave(DRAWS)
    logits = first.logits[:, -1].expand(DRAWS, -1)
    active = list(range(DRAWS))
    paths = [[] for _ in active]
    days = [[] for _ in active]
    states = [clock.new_state() for _ in active]
    rng = [random.Random(SEED + order * DRAWS + j) for j in active]
    status = ["token_cap"] * DRAWS
    for step in range(MAX_NEW):
        # Full-vocabulary, temperature 1. Each uniform draw belongs to one path,
        # independent of which other paths have already finished.
        cdf = logits.double().softmax(-1).cumsum(-1)
        uniforms = torch.tensor([[rng[j].random()] for j in active], dtype=torch.float64)
        samples = torch.searchsorted(cdf, uniforms, right=True).clamp_max(cdf.shape[1] - 1).flatten()
        keep = []
        for batch_id, (j, token_id) in enumerate(zip(active, samples.tolist())):
            paths[j].append(token_id)
            stopped = clock.match(paths[j], states[j])
            days[j].append(clock.covered_seconds(states[j]) / 86400)
            if stopped:
                status[j] = STOP[stopped[1]]
            else:
                keep.append(batch_id)
        if not keep or step + 1 == MAX_NEW:
            break
        if len(keep) != len(active):
            keep_tensor = torch.tensor(keep)
            cache.batch_select_indices(keep_tensor)
            samples = samples[keep_tensor]
            active = [active[k] for k in keep]
        result = model(samples[:, None], past_key_values=cache, use_cache=True, logits_to_keep=1)
        logits = result.logits[:, -1]
        cache = result.past_key_values
    draws, traces = [], []
    for j in range(DRAWS):
        elapsed = days[j][-1]
        coverage = max(HORIZONS) if status[j] in ("death", "horizon") else min(max(HORIZONS), elapsed)
        spans = generated_event_spans(paths[j], days[j], vocabulary)
        draws.append({"events": [[round(days[j][i], 9), key] for i, _, key in spans], "coverageDays": round(coverage, 9),
                      "clockDays": round(elapsed, 9), "status": status[j], "tokens": len(paths[j])})
        traces.append(token_trace(paths[j], days[j], spans))
    return draws, traces


def save_json(path, document, verify):
    content = (json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if verify:
        if path.read_bytes() != content:
            raise ValueError(f"Rebuilt data differ from {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "benchmark", "dataset"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--output", type=Path, default=ROOT / "docs/lab/forecast-samples.json")
    cli.add_argument("--token-dir", type=Path, help="Token trace directory (default: forecast-tokens beside --output)")
    cli.add_argument("--verify", action="store_true", help="Regenerate and compare both summary and token traces")
    args = cli.parse_args()
    cohort, records, gold, vocab, files = experiment_inputs(args)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = Qwen2ForCausalLM.from_pretrained(args.model / "checkpoint", use_safetensors=True, local_files_only=True,
                                             torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    clock = make_clock(vocab)
    patients, trace_files = [], {}
    for row in cohort:
        order = row["selection_order"]
        history = row["prompt_token_ids"]
        if len(history) != row["prompt_token_count"] or vocab[history[-1]]["token"] != "ENCOUNTER_END//EMERGENCY":
            raise ValueError("Invalid ED discharge boundary")
        starts = Counter(vocab[token]["token"] for token in history)
        ed, ip = starts["ENCOUNTER_START//EMERGENCY"], starts["ENCOUNTER_START//INPATIENT"]
        context = (f"History through this discharge includes {ed} emergency visit{'s' if ed != 1 else ''} "
                   f"and {ip} inpatient admission{'s' if ip != 1 else ''}.")
        prompt = history[-MAX_PROMPT:]
        patient_id = f"ED-{order + 1:02d}"
        draws, traces = sample_patient(model, prompt, order, vocab, clock)
        patients.append({"id": patient_id, "label": f"Patient {order + 1:02d}", "context": context,
                         "sourceCaseId": row["evaluation_case_id"], "indexTime": row["index_time"].isoformat(),
                         "promptTokens": len(history), "inputTokens": len(prompt),
                         "observed": observed_path(row, records[row["subject_id"]], gold),
                         "draws": draws})
        trace_files[patient_id] = {"version": 1, "patientId": patient_id, "draws": traces}
        print(f"Sampled {len(patients)}/{len(cohort)} patients", flush=True)
    origins = {"checkpointRevision": MODEL_REVISION, "checkpointSha256": files["checkpoint/model.safetensors"]["sha256"],
               "vocabularySha256": files["vocabulary.parquet"]["sha256"],
               "benchmarkRevision": BENCHMARK_REVISION, "dataRevision": DATASET_REVISION, "panel": PANEL,
               "cohortSha256": COHORT_DIGEST, "labelSha256": OUTCOMES_DIGEST, "heldOutMedsSha256": MEDS_DIGEST,
               "selection": "First 32 by frozen ED discharge panel selection_order (one discharge per held-out patient).",
               "sampling": "SEEK-T FP32 on CPU. Full-vocabulary sampling at temperature 1 from the final 1,024 prompt tokens, with a 512-token continuation cap.",
               "referenceSoftware": REFERENCE_SOFTWARE,
               "seed": SEED, "seedFormula": "20261205 + 32 * selection_order + zero-based draw index",
               "sourceClock": "Exact MEDS timestamps strictly after ED discharge and through each horizon.",
               "generatedClock": "Representative durations from the released incremental future matcher, with generation through the inclusive day-90 endpoint. Death is absorbing. Timeline end, patient separator or token cap censors follow-up.",
               "attribution": "SEEK v0.0.0, Erkin Ötleş and the SEEK contributors. Derived from released CC BY 4.0 benchmark and synthetic cohort, with newly generated model forecasts."}
    exported = {"version": 1, "release": "v0.0.0", "model": "SEEK-T", "horizons": HORIZONS,
                "drawsPerPatient": DRAWS, "outcomes": [
                    {"id": key, "label": label, "definition": definition, "kind": kind, "codes": codes}
                    for key, label, definition, kind, codes in DEFINITIONS],
                "patients": patients, "provenance": origins}
    save_json(args.output, exported, args.verify)
    trace_dir = args.token_dir or args.output.parent / "forecast-tokens"
    for patient_id, document in trace_files.items():
        save_json(trace_dir / f"{patient_id}.json", document, args.verify)


if __name__ == "__main__":
    main()
