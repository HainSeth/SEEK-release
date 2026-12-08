# SEEK for coding agents

**People:** paste this page's URL into Claude Code, Codex or another coding agent and say what you want to try:

```
https://eotles.com/SEEK-release/agents.md
```

**Agents:** this page is all you need to start. Follow **Set up** and **First run** in order, then use the recipes. Every command here was run against the v0.0.0 release. The [README](https://github.com/eotles/SEEK-release#readme) quickstart does the same first run with manual `hf download` commands into `downloads/sample`. This page uses `scripts/seek_get.sh`, which also verifies, and its folder names. Those differences are expected. If the two ever truly conflict, the README wins; tell your user.

## What SEEK is

SEEK (Synthetic EHR Event Kit) is an open lab for medical event foundation models (MEFMs). An MEFM is a decoder-only transformer that reads a patient's record as a sequence of event tokens (visits, diagnoses, medications, procedures, lab results, time gaps) and predicts the next token. Sampling many continuations gives possible futures; the fraction of futures in which an outcome appears is a risk estimate.

- Every patient is synthetic, generated with Synthea. There are no real records anywhere in the release.
- v0.0.0 is a feasibility study: seven checkpoints in four sizes, all Qwen2 models in Hugging Face Transformers, with a 1,207-token vocabulary and an 8,192-token context, trained on 91,820 synthetic patients.
- Model outputs show how the models behave. They do not establish clinical validity. Never present them as medical predictions.

## Set up

macOS or Linux, Python 3.12, about five minutes. A CPU is enough for SEEK-T, SEEK-S and SEEK-M.

```bash
git clone https://github.com/eotles/SEEK-release.git && cd SEEK-release
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.53.2 pyarrow==19.0.1 safetensors==0.8.0 huggingface_hub==0.36.0 polars==1.44.1 PyYAML
```

No `python3.12`, or does `which python3.12` point inside another project's `.venv`? Use [uv](https://docs.astral.sh/uv/) for the last three lines instead:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install transformers==4.53.2 pyarrow==19.0.1 safetensors==0.8.0 huggingface_hub==0.36.0 polars==1.44.1 PyYAML
```

- Every new shell needs `source .venv/bin/activate` first. If your shell state does not persist between commands, start each command with it. The environment provides `python` and the `hf` command.
- The CPU wheel index also serves macOS on Apple silicon. There, `--device mps` works too. For NVIDIA GPUs, install a CUDA build of torch 2.6.0 and use `--device cuda`.
- Polars and PyYAML are needed only by the `seek.inference` library (recipe 2).

Each release component is pinned to an exact Hugging Face revision and manifest digest in `release/hosting.json`. `scripts/seek_get.sh` downloads components at their pinned revisions into `downloads/<component>` and verifies each one with the release's own checker. Running it again on a component you already have only re-verifies it.

```bash
scripts/seek_get.sh SEEK-T sample-dataset      # any component names from the table below
```

## First run

Give SEEK-T 32 tokens of a synthetic patient's history and generate eight more, greedily. This takes about 15 seconds.

```bash
scripts/seek_get.sh SEEK-T sample-dataset
python -B consumer-source/scripts/try_seek_release.py \
  --model downloads/SEEK-T --sample downloads/sample-dataset --device cpu \
  --prompt-tokens 32 --new-tokens 8
```

The output is JSON. `prompt` is the history the model read, `observed_next_token` is what really came next, and `generated` is the model's continuation. Expect a first `generated` token of `ATC//4-5//AC`, which matches the observed one.

## Components

Use these names with `scripts/seek_get.sh`. They are the keys of `release/hosting.json`, which differ from the Hugging Face repo names: `sample-dataset` is `eotles/SEEK-sample`.

| Component | Contents | Size |
| --- | --- | ---: |
| `SEEK-T` | Tiny checkpoint, 6.6M parameters | 26 MB |
| `SEEK-S` | Small, 57.6M | 230 MB |
| `SEEK-M`, `SEEK-M-2x`, `SEEK-M-4x` | Medium, 114.2M; trained for one, two or four passes over the same patients, each from initialization | 457 MB each |
| `SEEK-L`, `SEEK-L-2x` | Large, 975.7M; one or two passes | 3.9 GB each |
| `sample-dataset` | 32 tokenized training patients and the tokenizer | 0.1 MB |
| `benchmark` | Frozen held-out evaluation cases, outcomes and protocols | 8 MB |
| `results` | `metrics.csv`: 11,757 published metric rows for every checkpoint and training milestone | 4 MB |
| `figure-results` | Numbers behind manuscript Figures 7 and 8 | 7 MB |
| `dataset` | Full cohort: 114,775 synthetic patients in MEDS format, with splits and the fitted tokenizer | 566 MB |

Each checkpoint folder holds `checkpoint/` (Transformers `config.json` and `model.safetensors`), `vocabulary.parquet` (`token_id`, `token`, `category`), the training config and the run manifest. All seven checkpoints share one 1,207-token vocabulary, and its rows are in `token_id` order, so row *i* is token id *i*. Load a checkpoint with `Qwen2ForCausalLM.from_pretrained("downloads/SEEK-M/checkpoint")`.

## Reading tokens

A token is `CATEGORY//VALUE`. A record starts with a header (`SEX//F`, `RACE//WHITE`, and `AGEBIN_STARTYEARBIN//18-23,2010-2015`, which gives age and calendar years at the first visit), then `[TIMELINE_START]`, then encounters. An encounter opens with `ENCOUNTER_START//<type>` and `DEPARTMENT_SPECIALTY//<specialty>`, holds clinical events and `TIME//<gap>` tokens, and closes with `ENCOUNTER_END//<type>`. `[DEATH]` marks a death, which can fall inside an encounter. Every record ends with `[TIMELINE_END]`.

| Category | Example | Meaning |
| --- | --- | --- |
| diagnosis | `ICD10CM//1-3//K05` `ICD10CM//4-5//10` | ICD-10-CM split by character position: K05.10. Later fragments can be absent. |
| medication | `ATC//1-3//G03` `ATC//4-5//AC` `ATC//6-7//01` | ATC split the same way: G03AC01 |
| procedure | `CPT//96160` | CPT code |
| numeric_lab | `LOINC//2093-3` `Q4` | A LOINC measurement followed by its result bin: training-set deciles for that code and unit, `Q1` lowest to `Q10` highest (`tokenizer/lab_quantiles.parquet` in the sample or dataset), or `[UNK]` |
| chief_complaint | `CHIEF_COMPLAINT//389095005` | Visit reason, SNOMED CT |
| chief_complaint_body_location | `CHIEF_COMPLAINT_BODY_LOCATION//PELVIS` | Where the complaint is |
| time | `TIME//15m-1h` | Gap between events, 13 buckets. Repeated `TIME//3mo-6mo` tokens stand for longer gaps, about 6 months each. |

`docs/lab/decode.js` turns token ids into named clinical events (recipe 4). Generated sequences are not always well formed. A sampled future can contain a code fragment without its first part, which the decoder labels "code fragment". That is model behavior worth reporting, not a decoding bug.

The records come from a simulator, so some patterns are artifacts, not medicine. Don't build a clinical story on them. `Q10` means the top training-set decile, not necessarily an abnormal value; in one held-out stay, a top-decile neutrophil count follows a neutropenia diagnosis. CPT 1111F, "Reviewed the medication list after hospital discharge", appears at many wellness visits with no hospital stay before them.

## Recipes

Run these from the repository root with the environment active. Each starts by fetching what it needs. To use another checkpoint, change `MODEL` and fetch it with `scripts/seek_get.sh`.

### 1. Run any checkpoint

```bash
scripts/seek_get.sh SEEK-M sample-dataset
python -B consumer-source/scripts/try_seek_release.py \
  --model downloads/SEEK-M --sample downloads/sample-dataset --device cpu
```

### 2. Sample possible futures for a held-out encounter

The release's `seek.inference` library handles loading, seeded sampling and stopping. This picks a held-out encounter, samples four completions with one model, stopping at the first encounter end, and saves the token ids to `downloads/futures-<MODEL>.json` for recipe 4. Run it once per model to compare models on the same case. Four SEEK-M futures take about 10 seconds on a laptop CPU.

```bash
scripts/seek_get.sh SEEK-M benchmark
PYTHONPATH=consumer-source/src python -B - <<'PY'
import json
from pathlib import Path
import pyarrow.parquet as pq
from seek.inference.loading import load_model_bundle
from seek.inference.sampling import generate_rollouts
from seek.inference.schemas import RolloutPrompt, RolloutSamplingConfig, TokenStoppingRule

MODEL = "SEEK-M"          # any downloaded checkpoint
ENCOUNTER = "INPATIENT"   # WELLNESS, OUTPATIENT, AMBULATORY, URGENT_CARE, EMERGENCY or INPATIENT
CASE = 0                  # index among matching cases, or an evaluation_case_id string
FUTURES = 4

model = Path("downloads", MODEL).resolve()
bundle = load_model_bundle(model_root=model.parent, run=model, artifact=model / "checkpoint", device="cpu")
vocab = bundle.vocabulary
cases = [c for c in pq.read_table("downloads/benchmark/panels/core/history_sample/case_contexts.parquet").to_pylist()
         if c["condition"] == "true_history" and c["encounter_type"] == ENCOUNTER]
case = next(c for c in cases if c["evaluation_case_id"] == CASE) if isinstance(CASE, str) else cases[CASE]
stop = TokenStoppingRule(name="encounter_end",
                         token_ids=frozenset(vocab.token_id(t) for t in vocab.tokens_for_category("encounter_end")))
rollouts = generate_rollouts(bundle=bundle, case=RolloutPrompt(case["evaluation_case_id"], tuple(case["prompt_token_ids"])),
                             stopping_rule=stop, config=RolloutSamplingConfig(num_rollouts=FUTURES, max_new_tokens=256))
out = Path(f"downloads/futures-{MODEL}.json")
out.write_text(json.dumps({
    "model": MODEL, "case": case["evaluation_case_id"], "encounter_type": ENCOUNTER,
    "history": case["prompt_token_ids"], "observed": case["target_token_ids"],
    "futures": [list(r.generated_token_ids) for r in rollouts],
    "stop_reasons": [r.stop_reason for r in rollouts]}))
print(f"{MODEL}: {len(rollouts)} futures for {case['evaluation_case_id']} "
      f"({len(cases)} {ENCOUNTER} cases available) -> {out}")
PY
```

- The defaults are plain ancestral sampling: temperature 1, `top_p` 1, no `top_k`. `RolloutSamplingConfig` takes `temperature`, `top_p`, `top_k` and `base_seed`.
- Every model uses the same default `base_seed` (1729), so futures from two models are paired draws. Similar first tokens across models do not mean the models agree.
- Sampled futures are often messy, and that is model behavior to report, not a bug. A future can close with a different encounter type than it opened, run into a new patient header, or stop at `max_new_tokens` (see `stop_reasons`). Count these when you compare models.
- Four futures show variety. To estimate how often an event occurs, sample many more.
- `seek.inference.parsing.parse_timeline` turns ids into structured events with elapsed time.

### 3. Compare models on held-out encounters

Surprise is −log₂ p of each actual token; averaged, that is cross-entropy in bits per token. Published losses are in nats, so multiply bits by ln 2 to compare. This scores each model on the held-out encounters of one type, given each patient's full history, and counts the cases where the second model is less surprised.

```bash
scripts/seek_get.sh SEEK-T SEEK-M benchmark
python -B - <<'PY'
import math, pyarrow.parquet as pq, torch
from transformers import Qwen2ForCausalLM

MODELS = ["SEEK-T", "SEEK-M"]   # downloaded checkpoints to compare
ENCOUNTER = "INPATIENT"         # an encounter type, or None for all 195 cases
DEVICE = "cpu"                  # "mps" on Apple silicon, "cuda" on NVIDIA

cases = [c for c in pq.read_table("downloads/benchmark/panels/core/history_sample/case_contexts.parquet").to_pylist()
         if c["condition"] == "true_history" and ENCOUNTER in (None, c["encounter_type"])]
per_case = {}
for name in MODELS:
    model = Qwen2ForCausalLM.from_pretrained(f"downloads/{name}/checkpoint", torch_dtype=torch.float32).to(DEVICE).eval()
    per_case[name] = []
    for c in cases:
        ids = torch.tensor([c["prompt_token_ids"] + c["target_token_ids"]], device=DEVICE)
        with torch.inference_mode():
            logp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
        nll = -logp.gather(1, ids[0, 1:, None])[:, 0]
        target = nll[len(c["prompt_token_ids"]) - 1:]       # surprise on the held-out encounter only
        per_case[name].append((target.sum().item() / math.log(2), len(target)))
    bits = sum(b for b, _ in per_case[name]); n = sum(k for _, k in per_case[name])
    print(f"{name}: {bits / n:.3f} bits/token over {len(cases)} {ENCOUNTER or 'held-out'} encounters ({n} tokens)")
a, b = MODELS[0], MODELS[-1]
wins = sum(pb / k < pa / k for (pa, k), (pb, _) in zip(per_case[a], per_case[b]))
print(f"{b} less surprised than {a} on {wins} of {len(cases)} encounters")
PY
```

On a laptop CPU, the 29 inpatient encounters take about a minute for SEEK-T and SEEK-M together. All 195 encounters take about 7 minutes; use `DEVICE = "mps"` or `"cuda"`, or run it in the background. Per-type samples are small (see the benchmark map), so report how many cases a comparison rests on.

### 4. Name the events

The project site's decoder groups tokens into events and names the codes. This prints the end of the patient's history, what actually happened, and every future in `downloads/futures-*.json` from recipe 2. It needs Node 18 or later. Run it from the repository root, because the import path is relative to it. Any checkpoint's vocabulary works, since they are identical.

```bash
python -B -c "import json, pyarrow.parquet as pq; json.dump(pq.read_table('downloads/SEEK-T/vocabulary.parquet', columns=['token', 'category']).to_pylist(), open('downloads/vocab.json', 'w'))"
node --input-type=module -e "
import { readFileSync, readdirSync } from 'node:fs';
import { decodeEvents } from './docs/lab/decode.js';
const vocab = JSON.parse(readFileSync('downloads/vocab.json'));
const show = (title, ids) => {
  console.log('\n' + title);
  for (const e of decodeEvents(ids, vocab)) console.log('  ' + e.label + (e.detail ? '  (' + e.detail + ')' : ''));
};
const runs = readdirSync('downloads').filter(f => /^futures-.*\.json$/.test(f)).map(f => JSON.parse(readFileSync('downloads/' + f)));
show('Recent history of ' + runs[0].case, runs[0].history.slice(-40));
show('What happened', runs[0].observed);
for (const run of runs) run.futures.forEach((ids, i) => show(run.model + ' future ' + (i + 1) + ' (' + run.stop_reasons[i] + ')', ids));
"
```

### 5. Compare with the published results

```bash
scripts/seek_get.sh results
python -B - <<'PY'
import pyarrow.csv as pc
rows = pc.read_csv("downloads/results/metrics.csv").to_pylist()
final = [r for r in rows if r["milestone_index"] == r["milestone_count"]]     # final checkpoints only
for r in final:
    if r["metric"] == "overall_nll":
        print(r["model_component"], round(r["estimate"], 4), "nats/token")
for r in final:
    if (r["panel"], r["outcome_name"], r["horizon_days"], r["probability_mode"], r["metric"]) == \
       ("inpatient_discharge", "inpatient_readmission", 30, "end_to_end", "auroc"):
        print(r["model_component"], "30-day readmission AUROC", round(r["estimate"], 3))
PY
```

Each row of `metrics.csv` is one model, training milestone, task and metric: token loss (overall and by token role), encounter completion, history utilization, next-encounter forecasts, calibration and the four forecast panels. Filter on `panel` (`inpatient_discharge`, `ed_discharge`, `ambulatory`, `long_term_shared`), `outcome_name`, `horizon_days` and `probability_mode` (`end_to_end` or `conditional_usable`). Only `brier_score` rows carry a confidence interval (`ci_lower`, `ci_upper`); the rest are point estimates.

## Benchmark map

Under `downloads/benchmark/` (`scripts/seek_get.sh benchmark`). Start with `protocols/core.yaml` and `protocols/shared_future.yaml`.

- `panels/core/history_sample/case_contexts.parquet`: 195 held-out encounters (39 urgent care, 36 wellness, 36 outpatient, 33 emergency, 29 inpatient, 22 ambulatory), each under nine history conditions (`true_history`, `no_prior_history`, `recent_history`, `history_depth_1`, `_5`, `_10`, and three `wrong_patient_history` donors). Columns include `encounter_type`, `prompt_token_ids` and `target_token_ids`.
- `panels/core/{next_encounter,short_horizon,disease_risk}/`: future cohorts (`prompt_token_ids` up to an index time) and observed outcomes.
- `panels/shared_future/{ambulatory,ed_discharge,inpatient_discharge,long_term_shared}/`: the forecast panels used in the manuscript.

## Repository map

| Path | What it is |
| --- | --- |
| `README.md` | Overview, quickstart, release tables, citation |
| `consumer-source/` | Inference code: `scripts/try_seek_release.py` (quickstart), `scripts/release_assets.py` (verifier), `src/seek/inference/` (loading, sampling, parsing) |
| `source/` | Full scientific pipeline: ingestion, tokenization, training, benchmarks, evaluation, figures |
| `docs/` | Project website. `docs/lab/` holds the browser lab's code and data, including `decode.js` |
| `scripts/` | `seek_get.sh` (download and verify components); `pages/` builds the website's lab data |
| `docs/v0.0.0-pipeline.md` | Fit a tokenizer, train and evaluate a model from the released cohort |
| `release/` | `hosting.json` (pinned revisions and digests), `distribution.lock.json`, provenance records |
| `manuscript/` | The v0.0.0 manuscript, supplement and BibTeX |

## Ground rules

- Download only pinned revisions and verify them; `scripts/seek_get.sh` does both. Never fetch `main` from Hugging Face for a result you will report.
- `downloads/` and `.venv/` stay out of commits.
- Say "synthetic patients" and "model output" in anything you write for a person. No clinical claims.
- Cite the release (`CITATION.cff`). Code and weights are Apache 2.0; documentation and data are CC BY 4.0. Details are in `source/docs/release/LICENSING.md`.
