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

The `v0.0.0` release spans 14 components and includes 11,757 evaluation metric rows.

The [consumer guide](consumer-source/README.md) covers inference. The [scientific source guide](source/README.md) covers data preparation, training and evaluation, including the externally supplied inputs for terminology alignment. The [release assets](https://github.com/eotles/SEEK-release/releases/tag/v0.0.0) include both source ZIPs and their SHA-256 checksums.

| Component | Hugging Face revision |
| --- | --- |
| SEEK-L | [Pinned files](https://huggingface.co/eotles/SEEK-L/tree/cbd94b1c2248bb7566939aa96b6027d7d97ee1f2) |
| SEEK-L-2x | [Pinned files](https://huggingface.co/eotles/SEEK-L-2x/tree/55793f3da33d7c95a011f4e9561bad8f14055bb8) |
| SEEK-M | [Pinned files](https://huggingface.co/eotles/SEEK-M/tree/3c3b40729f10ce19eef5f8962fe3c19aa137aaf9) |
| SEEK-M-2x | [Pinned files](https://huggingface.co/eotles/SEEK-M-2x/tree/fc854690a6024b199db552869b816369a0660436) |
| SEEK-M-4x | [Pinned files](https://huggingface.co/eotles/SEEK-M-4x/tree/57a025d498632107d053f278eff728cd9a712493) |
| SEEK-S | [Pinned files](https://huggingface.co/eotles/SEEK-S/tree/a6d56e6433ce4ba42c0934155d92b2ccc93841fd) |
| SEEK-T | [Pinned files](https://huggingface.co/eotles/SEEK-T/tree/d5e67b579b183d9dfe422e2ab265de6890014d84) |
| benchmark | [Pinned files](https://huggingface.co/datasets/eotles/SEEK-benchmark/tree/c35602bae8b157ebc80a72067b80d502ff0927be) |
| dataset | [Pinned files](https://huggingface.co/datasets/eotles/SEEK-dataset/tree/e70707c4d36dce21dd1c780c650ff627972010de) |
| figure-results | [Pinned files](https://huggingface.co/datasets/eotles/SEEK-figure-results/tree/f15a003f47eba1876dea7c1d9d8aa6e159541eae) |
| results | [Pinned files](https://huggingface.co/datasets/eotles/SEEK-results/tree/b5334e97258e9b9acf3cf4fa5a2781b209c0493d) |
| sample-dataset | [Pinned files](https://huggingface.co/datasets/eotles/SEEK-sample/tree/4f34eed95a209ff69e13813a205e4fb46c98c21e) |

The source ZIP preserves the original verified source selection. The repository adds the reporting modules needed by the historical figure commands to the scientific source tree. The [original source manifest](release/manifests/source.json) identifies the ZIP payload. The [reporting source inventory](release/reporting-source-provenance.json) identifies each added file.

The [distribution index](release/distribution.lock.json) records each component's size, parent identities and manifest hash. The [hosting record](release/hosting.json) identifies the verified Hub revisions and source archive hashes. See the [license and attribution details](source/docs/release/LICENSING.md) and [citation](CITATION.cff).
