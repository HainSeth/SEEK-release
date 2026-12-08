# SEEK for coding agents

**People:** paste this page's URL into Claude Code, Codex or another coding agent and say what you want to try:

```
https://eotles.com/SEEK-release/agents.md
```

**Agents:** this page is all you need to start. Follow **Set up** and **First run** in order, then use the recipes. Every command here was run against the v0.0.0 release. When this page and the [README](https://github.com/eotles/SEEK-release#readme) disagree, the README wins; please say so to your user.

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

No `python3.12`, or unsure which one is on `PATH`? Use [uv](https://docs.astral.sh/uv/) for the last three lines instead:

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

## Recipes

Run these from the repository root with the environment active. Each starts by fetching what it needs. To use another checkpoint, change `MODEL` and fetch it with `scripts/seek_get.sh`.

### 1. Run any checkpoint

```bash
scripts/seek_get.sh SEEK-M sample-dataset
python -B consumer-source/scripts/try_seek_release.py \
  --model downloads/SEEK-M --sample downloads/sample-dataset --device cpu
```

### 2. Sample possible futures for a held-out encounter

The release's `seek.inference` library handles loading, seeded sampling and stopping. This picks a held-out encounter of one type, samples four completions with SEEK-M, stopping at the first encounter end, and saves the token ids to `downloads/futures.json` for recipe 4. Four SEEK-M futures take about 10 seconds on a laptop CPU.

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
ENCOUNTER = "EMERGENCY"   # WELLNESS, OUTPATIENT, AMBULATORY, URGENT_CARE, EMERGENCY or INPATIENT
CASE = 0                  # which matching case

model = Path("downloads", MODEL).resolve()
bundle = load_model_bundle(model_root=model.parent, run=model, artifact=model / "checkpoint", device="cpu")
vocab = bundle.vocabulary
cases = [c for c in pq.read_table("downloads/benchmark/panels/core/history_sample/case_contexts.parquet").to_pylist()
         if c["condition"] == "true_history" and c["encounter_type"] == ENCOUNTER]
case = cases[CASE]
stop = TokenStoppingRule(name="encounter_end",
                         token_ids=frozenset(vocab.token_id(t) for t in vocab.tokens_for_category("encounter_end")))
rollouts = generate_rollouts(bundle=bundle, case=RolloutPrompt(case["evaluation_case_id"], tuple(case["prompt_token_ids"])),
                             stopping_rule=stop, config=RolloutSamplingConfig(num_rollouts=4, max_new_tokens=256))
Path("downloads/futures.json").write_text(json.dumps({
    "model": MODEL, "case": case["evaluation_case_id"], "encounter_type": ENCOUNTER,
    "history": case["prompt_token_ids"], "observed": case["target_token_ids"],
    "futures": [list(r.generated_token_ids) for r in rollouts]}))
print(f"{MODEL}: {len(rollouts)} futures for {case['evaluation_case_id']} "
      f"({len(cases)} {ENCOUNTER} cases available) -> downloads/futures.json")
PY
```

`RolloutSamplingConfig` also takes `temperature`, `top_p`, `top_k` and `base_seed`. `seek.inference.parsing.parse_timeline` turns ids into structured events with elapsed time. Four futures show variety; to estimate how often an event occurs, sample many more.

### 3. Measure surprise on held-out cases

Bits per token is the mean of −log₂ p over the actual tokens, which is cross-entropy in bits. Published losses are in nats, so multiply bits by ln 2 to compare.

```bash
scripts/seek_get.sh SEEK-T benchmark
python -B - <<'PY'
import math, pyarrow.parquet as pq, torch
from transformers import Qwen2ForCausalLM

MODEL = "SEEK-T"
model = Qwen2ForCausalLM.from_pretrained(f"downloads/{MODEL}/checkpoint", torch_dtype=torch.float32).eval()
cases = [c for c in pq.read_table("downloads/benchmark/panels/core/history_sample/case_contexts.parquet").to_pylist()
         if c["condition"] == "true_history"][:20]
bits = n = 0
for c in cases:
    ids = torch.tensor([c["prompt_token_ids"] + c["target_token_ids"]])
    with torch.inference_mode():
        logp = torch.log_softmax(model(ids).logits[0, :-1], -1)
    nll = -logp.gather(1, ids[0, 1:, None])[:, 0]
    target = nll[len(c["prompt_token_ids"]) - 1:]          # surprise on the held-out encounter only
    bits += target.sum().item() / math.log(2); n += len(target)
print(f"{MODEL}, {len(cases)} held-out encounters: {bits / n:.3f} bits/token")
PY
```

### 4. Name the events

The project site's decoder groups tokens into events and names the codes. This prints the end of the patient's history, what actually happened, and each future from recipe 2. It needs Node 18 or later. Run it from the repository root, because the import path is relative to it. Any checkpoint's vocabulary works, since they are identical.

```bash
python -B -c "import json, pyarrow.parquet as pq; json.dump(pq.read_table('downloads/SEEK-T/vocabulary.parquet', columns=['token', 'category']).to_pylist(), open('downloads/vocab.json', 'w'))"
node --input-type=module -e "
import { readFileSync } from 'node:fs';
import { decodeEvents } from './docs/lab/decode.js';
const vocab = JSON.parse(readFileSync('downloads/vocab.json'));
const run = JSON.parse(readFileSync('downloads/futures.json'));
const show = (title, ids) => {
  console.log('\n' + title);
  for (const e of decodeEvents(ids, vocab)) console.log('  ' + e.label + (e.detail ? '  (' + e.detail + ')' : ''));
};
show('Recent history', run.history.slice(-40));
show('What happened', run.observed);
run.futures.forEach((ids, i) => show(run.model + ' future ' + (i + 1), ids));
"
```

### 5. Compare with the published results

```bash
scripts/seek_get.sh results
python -B -c "
import pyarrow.csv as pc
for r in pc.read_csv('downloads/results/metrics.csv').to_pylist():
    if r['metric'] == 'overall_nll' and r['milestone_index'] == r['milestone_count']:
        print(r['model_component'], round(r['estimate'], 4), 'nats/token')
"
```

Rows cover token loss (overall and by token role), encounter completion, history utilization, next-encounter forecasts, calibration and the shared-future panels. Each row has a training milestone, an estimate and a confidence interval.

## Benchmark map

Under `downloads/benchmark/` (`scripts/seek_get.sh benchmark`). Start with `protocols/core.yaml` and `protocols/shared_future.yaml`.

- `panels/core/history_sample/case_contexts.parquet`: 195 held-out encounters, each under nine history conditions (`true_history`, `no_prior_history`, `recent_history`, `history_depth_1`, `_5`, `_10`, and three `wrong_patient_history` donors). Columns include `encounter_type`, `prompt_token_ids` and `target_token_ids`.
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
