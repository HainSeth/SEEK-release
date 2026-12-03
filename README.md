# SEEK · Synthetic EHR Event Kit

**An open lab for medical event foundation models.** These models read a patient's history as a sequence of events and generate possible futures. SEEK releases synthetic patient histories, a fitted tokenizer, training code, model weights, benchmarks, and results together so that independent teams can reproduce an experiment and test a different approach.

Access to the records or weights behind a clinical model is often restricted. That makes it hard for outside researchers to tell why one method works better than another. With SEEK, two teams can hold the checkpoint and patient histories fixed, change how they sample future events, and compare how accurately the two methods estimate disease risk at the same computational cost. They can also vary how events are encoded or how a model is trained. Teams working with clinical models can then take a promising method, its implementation, and its evaluation protocol back to their own data to test whether the improvement carries over.

Curiosity is a scientific reference for SEEK's first studies. Our broader aim is to understand how to develop, evaluate, and use medical event foundation models across systems. NVIDIA describes a related direction, modeling patient histories across time and data types, as *patient world models*. [NVIDIA research program](https://events.nvidia.com/medtech-days-2026)

## Release versions

| SEEK version | Status | Model inspiration | What the version studies |
| --- | --- | --- | --- |
| [`v0.0.0`](https://github.com/eotles/SEEK-release/releases/tag/v0.0.0) | Released | [Curiosity, November 2025 revision](https://arxiv.org/abs/2508.12104v3) | How model size and repeated exposure to training data affect event prediction. The feasibility study uses 114,775 synthetic patients and seven checkpoints. |
| `v0.1.0` | Planned | [Curiosity, November 2025 revision](https://arxiv.org/abs/2508.12104v3) | How the same approach scales to a target of 118 million eligible synthetic patients. The plan includes a newly fitted tokenizer and at least one full training pass for each of the four model sizes. |
| `v1.0.0` | Planned | [Curiosity-0826-4B, November 2026](https://arxiv.org/abs/2611.15710) | How a richer representation of clinical events changes what SEEK can learn and predict from a patient's history. |

For a published version, use the same SEEK tag on GitHub and on its Hugging Face model and dataset repositories. Suffixes such as `2x` and `4x` identify repeat-training experiments within a release.

## Cite the v0.0.0 study

Ötleş E. *SEEK: Open Medical-Event Foundation Models and a Development and Evaluation Platform for Longitudinal Clinical Forecasting*. SEEK v0.0.0, December 3, 2026.

[Manuscript (PDF)](https://github.com/eotles/SEEK-release/blob/4f029b199c9fee1426a1f12407962459010ea429/manuscript/v0.0.0/SEEK-manuscript.pdf) · [Supplementary appendix (PDF)](https://github.com/eotles/SEEK-release/blob/4f029b199c9fee1426a1f12407962459010ea429/manuscript/v0.0.0/SEEK-supplement.pdf) · [BibTeX](manuscript/v0.0.0/citation.bib)

## Run SEEK-T on a synthetic patient

From the root of this checkout, the following commands install the Linux CPU environment, download the exact SEEK-T checkpoint and 32-patient sample, and generate up to eight event tokens from one patient's history.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.53.2 pyarrow==19.0.1 safetensors==0.8.0 huggingface_hub==0.36.0
hf download eotles/SEEK-T --revision d5e67b579b183d9dfe422e2ab265de6890014d84 --local-dir downloads/SEEK-T --exclude .gitattributes
hf download eotles/SEEK-sample --repo-type dataset --revision 4f34eed95a209ff69e13813a205e4fb46c98c21e --local-dir downloads/sample --exclude .gitattributes
python -B consumer-source/scripts/try_seek_release.py --model downloads/SEEK-T --sample downloads/sample --device cpu \
  --model-sha256 d97bf0021b05f729bcfbf5da6eb61d816045ff87a600d7b915b7c393af6ade61 --sample-sha256 65339dd9764dcb2abf0b16ef4106467519bb9cdbd17ca7d88ea048439a7d6c65 --prompt-tokens 32 --new-tokens 8
```

## Release components

The 14 components include seven model checkpoints, two patient datasets, a benchmark, two sets of results, and two source bundles. All seven checkpoints use an 8,192-token context and the same 91,820 training patients. One pass corresponds to 115,990,528 prediction targets in complete windows of the packed training stream. The `2x` and `4x` models were trained from initialization for two or four passes’ worth of exposure to that same population.

| Type | Component (pinned files) | Details |
| --- | --- | --- |
| Model | [SEEK-T](https://huggingface.co/eotles/SEEK-T/tree/d5e67b579b183d9dfe422e2ab265de6890014d84) | 6.6 million parameters, one pass. Used in the CPU quickstart above. |
| Model | [SEEK-S](https://huggingface.co/eotles/SEEK-S/tree/a6d56e6433ce4ba42c0934155d92b2ccc93841fd) | 57.6 million parameters, one pass. |
| Model | [SEEK-M](https://huggingface.co/eotles/SEEK-M/tree/3c3b40729f10ce19eef5f8962fe3c19aa137aaf9) <br> [SEEK-M-2x](https://huggingface.co/eotles/SEEK-M-2x/tree/fc854690a6024b199db552869b816369a0660436) <br> [SEEK-M-4x](https://huggingface.co/eotles/SEEK-M-4x/tree/57a025d498632107d053f278eff728cd9a712493) | 114.2 million parameters. Compare one, two, and four passes at the same model size. |
| Model | [SEEK-L](https://huggingface.co/eotles/SEEK-L/tree/cbd94b1c2248bb7566939aa96b6027d7d97ee1f2) <br> [SEEK-L-2x](https://huggingface.co/eotles/SEEK-L-2x/tree/55793f3da33d7c95a011f4e9561bad8f14055bb8) | 975.7 million parameters. Compare one and two passes at the largest model size. |
| Data | [Full synthetic cohort](https://huggingface.co/datasets/eotles/SEEK-dataset/tree/e70707c4d36dce21dd1c780c650ff627972010de) | Aligned MEDS event records for 114,775 patients, the split assignments (91,820 training, 11,478 tuning, 11,477 held out), and the fitted tokenizer. |
| Data | [Patient sample](https://huggingface.co/datasets/eotles/SEEK-sample/tree/4f34eed95a209ff69e13813a205e4fb46c98c21e) | Tokenized histories of 32 training patients and the matching tokenizer, ready for the CPU quickstart. |
| Benchmark | [Evaluation protocols and cases](https://huggingface.co/datasets/eotles/SEEK-benchmark/tree/c35602bae8b157ebc80a72067b80d502ff0927be) | Frozen held-out cases, observed outcomes, history contexts, and token-loss windows. The future-event panels cover inpatient discharge, emergency department discharge, ambulatory care, and long-term disease. |
| Results | [Checkpoint metrics](https://huggingface.co/datasets/eotles/SEEK-results/tree/b5334e97258e9b9acf3cf4fa5a2781b209c0493d) | 11,757 metric rows across training milestones, including 4,137 at the seven final checkpoints. Use the model and training step to select a comparison. |
| Results | [Figure data](https://huggingface.co/datasets/eotles/SEEK-figure-results/tree/f15a003f47eba1876dea7c1d9d8aa6e159541eae) | Numerical inputs for the rollout-count analysis (manuscript Figure 7, files `figure-08-*`) and paired comparisons with task-specific XGBoost models (Figure 8, files `figure-09-*`). |
| Code | [Scientific source](https://github.com/eotles/SEEK-release/releases/download/v0.0.0/SEEK-v0.0.0-source.zip) | Ingestion, terminology alignment, MEDS conversion, tokenizer fitting, stream packing, training, benchmark construction, evaluation, and figure generation. |
| Code | [Consumer source](https://github.com/eotles/SEEK-release/releases/download/v0.0.0/SEEK-v0.0.0-consumer-source.zip) | A smaller bundle for inspecting released models and generating continuations from a patient history. |

## Running SEEK

For inference, start with the [CPU quickstart](#run-seek-t-on-a-synthetic-patient). For tokenization, training, and evaluation, see the [pipeline guide](docs/v0.0.0-pipeline.md). It identifies the public inputs for each stage, the relevant commands, and what must be regenerated or supplied separately. The released MEDS cohort provides a starting point after terminology alignment. Rebuilding that upstream stage requires the simulator inputs and separately licensed terminology resources, including the historical mapping rules.

The scientific tree in this repository also includes the historical reporting modules and the [task-specific comparator code](release/comparator-source-provenance.json) used for the XGBoost analysis. The [source manifest](release/manifests/source.json) records the original scientific ZIP contents, and the [reporting inventory](release/reporting-source-provenance.json) records the additional reporting modules. The [distribution index](release/distribution.lock.json) gives component sizes, dependencies, and manifest hashes. The [hosting record](release/hosting.json) gives the Hugging Face revisions and archive checksums. See the [license and attribution details](source/docs/release/LICENSING.md) and [citation](CITATION.cff).
