# <img src="docs/assets/seek-mark.svg" width="36" height="36" alt=""> SEEK · Synthetic EHR Event Kit

**[Explore the SEEK project website](https://eotles.com/SEEK-release/)**

**Working with a coding agent?** Paste this URL into Claude Code, Codex, or another agent. It has everything an agent needs to set up SEEK and run the released models.

```
https://eotles.com/SEEK-release/agents.md
```

**An open lab for understanding medical event foundation models.** These models learn from sequences of events in electronic health records (EHRs). Given a patient's history, they can generate possible continuations of that record. SEEK brings together the synthetic patient histories, fitted tokenizer, training code, model weights, benchmarks, and results so researchers can reproduce a published experiment and test an idea of their own.

For example, does changing how a model samples future events improve its estimates of disease risk? For each patient, researchers can generate many possible continuations and estimate risk as the fraction in which the disease appears within a chosen time horizon. Two teams can compare their estimates with the same held-out outcomes while holding the checkpoint, patient histories, and computational budget fixed. Other experiments can vary how events are encoded or how a model is trained.

SEEK takes inspiration from [Epic's Curiosity model](https://www.epic.com/epic/post/curiosity-a-new-medical-intelligence-for-clinical-and-operational-insights/), trained on longitudinal health records contributed by organizations participating in [Cosmos](https://cosmos.epic.com). Access to Curiosity and its underlying clinical records is limited. With SEEK, independent teams can develop methods on a common synthetic cohort, then take the code and evaluation protocol back to their own health systems to test whether a finding carries over to clinical data.

[How medical event foundation models work](https://eotles.github.io/SEEK-release/overview.html) · [FAQ](https://eotles.github.io/SEEK-release/faq.html) · [Use and contribute](https://eotles.github.io/SEEK-release/contribute.html)

[Interactive guides](https://eotles.github.io/SEEK-release/#guides) · [Forecast experiments](https://eotles.github.io/SEEK-release/experiments.html) · [Run SEEK-T on a CPU](#run-seek-t-on-a-synthetic-patient) · [Explore the release](#v000-release-components) · [Read the study](#cite-the-v000-study)

## Run SEEK-T on a synthetic patient

From the root of this repository on Linux, create a Python 3.12 environment and install the CPU dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.53.2 pyarrow==19.0.1 safetensors==0.8.0 huggingface_hub==0.36.0
```

Download the pinned SEEK-T checkpoint and the matching 32-patient sample.

```bash
hf download eotles/SEEK-T \
  --revision d5e67b579b183d9dfe422e2ab265de6890014d84 \
  --local-dir downloads/SEEK-T --exclude .gitattributes
hf download eotles/SEEK-sample --repo-type dataset \
  --revision 4f34eed95a209ff69e13813a205e4fb46c98c21e \
  --local-dir downloads/sample --exclude .gitattributes
```

Give SEEK-T 32 tokens from one synthetic patient's history and generate up to eight more. The output is one possible continuation of the record.

```bash
python -B consumer-source/scripts/try_seek_release.py \
  --model downloads/SEEK-T --sample downloads/sample --device cpu \
  --model-sha256 d97bf0021b05f729bcfbf5da6eb61d816045ff87a600d7b915b7c393af6ade61 \
  --sample-sha256 65339dd9764dcb2abf0b16ef4106467519bb9cdbd17ca7d88ea048439a7d6c65 \
  --prompt-tokens 32 --new-tokens 8
```

## Release versions

| SEEK version | Status | Model inspiration | Research question |
| --- | --- | --- | --- |
| [`v0.0.0`](https://github.com/eotles/SEEK-release/releases/tag/v0.0.0) | Released | [Curiosity, November 2025 revision](https://arxiv.org/abs/2508.12104v3) | How do model size and repeated exposure to the same training data affect event prediction? The feasibility study compares seven checkpoints using a cohort of 114,775 synthetic patients. |
| `v0.1.0` | Planned | [Curiosity, November 2025 revision](https://arxiv.org/abs/2508.12104v3) | How does the approach scale? The target is 118 million eligible synthetic patients, a newly fitted tokenizer, and at least one full training pass for each of the four model sizes. |
| `v1.0.0` | Planned | [Curiosity-0826-4B, November 2026](https://arxiv.org/abs/2611.15710) | How does a richer representation of clinical events change what the model can learn and predict from a patient's history? |

For a published release, use the same SEEK version tag on GitHub and Hugging Face. Suffixes such as `2x` and `4x` identify training experiments within that release.

For a broader perspective on models that follow patients across time and data types, see NVIDIA's discussion of [*patient world models*](https://events.nvidia.com/medtech-days-2026).

## v0.0.0 release components

The release contains 14 components, including seven checkpoints across four model sizes. The tables link to pinned revisions or versioned archives.

### Model checkpoints

All seven checkpoints use an 8,192-token context and the same 91,820 training patients. One pass corresponds to 115,990,528 prediction targets in complete windows of the packed training stream. The two-pass and four-pass runs each started from initialization and received two or four passes' worth of exposure to that same population.

| Model size | Parameters | One pass | Two passes | Four passes |
| --- | ---: | --- | --- | --- |
| Tiny | 6.6 million | [SEEK-T](https://huggingface.co/eotles/SEEK-T/tree/d5e67b579b183d9dfe422e2ab265de6890014d84) | | |
| Small | 57.6 million | [SEEK-S](https://huggingface.co/eotles/SEEK-S/tree/a6d56e6433ce4ba42c0934155d92b2ccc93841fd) | | |
| Medium | 114.2 million | [SEEK-M](https://huggingface.co/eotles/SEEK-M/tree/3c3b40729f10ce19eef5f8962fe3c19aa137aaf9) | [SEEK-M-2x](https://huggingface.co/eotles/SEEK-M-2x/tree/fc854690a6024b199db552869b816369a0660436) | [SEEK-M-4x](https://huggingface.co/eotles/SEEK-M-4x/tree/57a025d498632107d053f278eff728cd9a712493) |
| Large | 975.7 million | [SEEK-L](https://huggingface.co/eotles/SEEK-L/tree/cbd94b1c2248bb7566939aa96b6027d7d97ee1f2) | [SEEK-L-2x](https://huggingface.co/eotles/SEEK-L-2x/tree/55793f3da33d7c95a011f4e9561bad8f14055bb8) | |

### Data, benchmarks, results, and code

| Component | Contents and use |
| --- | --- |
| [Full synthetic cohort](https://huggingface.co/datasets/eotles/SEEK-dataset/tree/e70707c4d36dce21dd1c780c650ff627972010de) | Aligned records in Medical Event Data Standard (MEDS) format, the fitted tokenizer, and split assignments for all 114,775 patients (91,820 training, 11,478 tuning, and 11,477 held out). |
| [Patient sample](https://huggingface.co/datasets/eotles/SEEK-sample/tree/4f34eed95a209ff69e13813a205e4fb46c98c21e) | Tokenized histories for 32 training patients and the matching tokenizer. Start here for the CPU quickstart. |
| [Evaluation protocols and cases](https://huggingface.co/datasets/eotles/SEEK-benchmark/tree/c35602bae8b157ebc80a72067b80d502ff0927be) | Frozen held-out cases, patient histories, observed outcomes, and token-loss windows. Future-event panels cover inpatient discharge, emergency department discharge, ambulatory care, and long-term disease. |
| [Checkpoint metrics](https://huggingface.co/datasets/eotles/SEEK-results/tree/b5334e97258e9b9acf3cf4fa5a2781b209c0493d) | 11,757 metric rows across training milestones, including 4,137 rows for the seven final checkpoints. Select by model and training step to compare runs. |
| [Figure data](https://huggingface.co/datasets/eotles/SEEK-figure-results/tree/f15a003f47eba1876dea7c1d9d8aa6e159541eae) | Numerical inputs for the rollout-count analysis (manuscript Figure 7, files `figure-08-*`) and paired comparisons with task-specific XGBoost models (manuscript Figure 8, files `figure-09-*`). |
| [Scientific source](https://github.com/eotles/SEEK-release/releases/download/v0.0.0/SEEK-v0.0.0-source.zip) | Code for ingestion, terminology alignment, MEDS conversion, tokenizer fitting, stream packing, training, benchmark construction, evaluation, and figure generation. |
| [Consumer source](https://github.com/eotles/SEEK-release/releases/download/v0.0.0/SEEK-v0.0.0-consumer-source.zip) | A smaller bundle for inspecting checkpoints and generating continuations from a patient history. |

## Reproduce the pipeline and analyses

To fit a tokenizer, train a model, or run the benchmark, start with the released MEDS cohort. It contains the synthetic records after terminology alignment. To rebuild the upstream alignment stage, you will also need the simulator inputs and separately licensed terminology resources, including the historical mapping rules. The [pipeline guide](docs/v0.0.0-pipeline.md) lists inputs and commands for each stage and identifies what to regenerate or supply separately.

The repository includes the historical reporting modules and task-specific XGBoost comparator code used in the study. Use the [source manifest](release/manifests/source.json) to inspect the original scientific ZIP, the [reporting inventory](release/reporting-source-provenance.json) to locate the additional reporting modules, and the [comparator provenance record](release/comparator-source-provenance.json) to trace the XGBoost code.

For component sizes, dependencies, and manifest hashes, see the [distribution index](release/distribution.lock.json). For exact Hugging Face revisions and archive checksums, see the [hosting record](release/hosting.json). Terms for reuse are listed in the [license and attribution details](source/docs/release/LICENSING.md).

## Cite the v0.0.0 study

Ötleş E. *SEEK: Open Medical-Event Foundation Models and a Development and Evaluation Platform for Longitudinal Clinical Forecasting*. SEEK v0.0.0, December 3, 2026.

[Manuscript (PDF)](https://github.com/eotles/SEEK-release/blob/be8568eec25955a95c06384465218880280324ad/manuscript/v0.0.0/SEEK-manuscript.pdf) · [Supplementary appendix (PDF)](https://github.com/eotles/SEEK-release/blob/4f029b199c9fee1426a1f12407962459010ea429/manuscript/v0.0.0/SEEK-supplement.pdf) · [BibTeX](manuscript/v0.0.0/citation.bib) · [Citation metadata](CITATION.cff)
