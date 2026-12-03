# SEEK · Synthetic EHR Event Kit

SEEK models forecast longitudinal medical events from synthetic patient histories. The initial study includes 114,775 synthetic patients, seven checkpoints and 11,757 evaluation metric rows. The full v0.0.0 distribution spans 14 components.

## Release versions

SEEK is an independent study inspired by the Curiosity models. The August 16, 2025 preprint *Generative Medical Event Models Improve with Scale* introduced the model family as **CoMET**. Later revisions use the name **Curiosity**. [August manuscript](https://arxiv.org/abs/2508.12104v1) · [Revised preprint](https://arxiv.org/abs/2508.12104)

| SEEK version | Status | What the version covers |
| --- | --- | --- |
| [`v0.0.0`](https://github.com/eotles/SEEK-release/releases/tag/v0.0.0) | Released | A feasibility study of the August 2025 approach using Synthea patient histories. The experiments vary model size and how often each model sees the training data. |
| `v0.1.0` | Planned | A population-scale study of the same approach. The target is 118 million eligible synthetic patients, matching the patient count reported in the original paper. The plan includes a newly fitted tokenizer and at least one full pass through the training set for each of the four model sizes. |
| `v1.0.0` | Planned | An update to how SEEK represents clinical events, following the richer event representation described in the [November 2026 Curiosity-0826-4B preprint](https://arxiv.org/abs/2611.15710). |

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
