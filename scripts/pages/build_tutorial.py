"""Export tutorial histories and reference rollouts from the pinned v0.0.0 bundles.

Use the Python CPU quickstart environment from README.md. After downloading its two bundles:
    python scripts/pages/build_tutorial.py --model downloads/SEEK-T --sample downloads/sample
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import Qwen2ForCausalLM

MODEL_REVISION = "d5e67b579b183d9dfe422e2ab265de6890014d84"
SAMPLE_REVISION = "4f34eed95a209ff69e13813a205e4fb46c98c21e"
MODEL_MANIFEST = "d97bf0021b05f729bcfbf5da6eb61d816045ff87a600d7b915b7c393af6ade61"
SAMPLE_MANIFEST = "65339dd9764dcb2abf0b16ef4106467519bb9cdbd17ca7d88ea048439a7d6c65"
SEEDS = (42, 43, 44)
CASES = (
    (27, 13, "emergency", "Emergency visit",
     "An emergency visit includes a migraine diagnosis. The history ends when the visit closes."),
    (6, 12, "wellness", "Wellness labs",
     "A wellness visit opens with a blood count. Three measurements and their quantile bins are already recorded."),
    (29, 15, "ambulatory", "Ambulatory visit",
     "An ambulatory visit includes acute bronchitis and a medication. The history ends at discharge."),
    (29, 30, "three-visits", "Three visits over time",
     "The patient first visits for bronchitis, comes back for a wellness visit, and later returns with a sore throat. "
     "The forecast starts at the end of the third visit."),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_files(folder, manifest_digest, names):
    manifest = folder / "seek-release-manifest.json"
    if digest(manifest) != manifest_digest:
        raise ValueError(f"Unexpected release manifest in {folder}")
    files = {f["path"]: f for f in json.loads(manifest.read_text())["files"]}
    for name in names:
        if digest(folder / name) != files[name]["sha256"]:
            raise ValueError(f"Release digest mismatch for {name}")
    return files


def uniform_draws(seed):
    """Mulberry32, shared with the Pages client. All operations wrap at 32 bits."""
    mask = 0xFFFFFFFF
    while True:
        seed = (seed + 0x6D2B79F5) & mask
        x = ((seed ^ (seed >> 15)) * (seed | 1)) & mask
        x ^= (x + ((x ^ (x >> 7)) * (x | 61))) & mask
        yield ((x ^ (x >> 14)) & mask) / 2**32


@torch.inference_mode()
def rollout(model, prompt, seed, temperature, limit):
    tokens = list(prompt)
    draws = uniform_draws(seed)
    for _ in range(limit):
        # Full-prefix eager inference is independent of the browser's custom KV cache.
        logits = model(torch.tensor([tokens]), use_cache=False).logits[0, -1].double()
        weights = ((logits - logits.max()) / temperature).exp()
        threshold = next(draws) * weights.sum().item()
        token_id = torch.searchsorted(weights.cumsum(0), threshold, right=True).item()
        tokens.append(token_id)
        if token_id == model.config.eos_token_id:
            break
    return tokens[len(prompt):]


@torch.inference_mode()
def next_token_distribution(model, prompt, temperature):
    logits = model(torch.tensor([prompt]), use_cache=False).logits[0, -1].double()
    probabilities = torch.softmax(logits / temperature, dim=0)
    values, indices = torch.topk(probabilities, 3)
    return {
        "temperature": temperature,
        "top": [{"id": i, "probability": p} for i, p in zip(indices.tolist(), values.tolist())],
        "remainingProbability": 1 - values.sum().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "docs/lab/cases.json")
    args = parser.parse_args()
    weights = "checkpoint/model.safetensors"
    shard = "examples/train/0.parquet"
    model_files = checked_files(args.model, MODEL_MANIFEST,
                                [weights, "checkpoint/config.json", "vocabulary.parquet"])
    sample_files = checked_files(args.sample, SAMPLE_MANIFEST, [shard])
    if sample_files["tokenizer/vocabulary.parquet"]["sha256"] != model_files["vocabulary.parquet"]["sha256"]:
        raise ValueError("Model and sample use different token IDs")
    if sample_files["tokenizer/tokenizer_manifest.json"]["sha256"] != model_files["tokenizer_manifest.json"]["sha256"]:
        raise ValueError("Model and sample use different tokenizer configurations")

    torch.set_num_threads(1)
    model = Qwen2ForCausalLM.from_pretrained(args.model / "checkpoint", local_files_only=True,
                                             use_safetensors=True, torch_dtype=torch.float32,
                                             attn_implementation="eager").eval()
    vocabulary = sorted(pq.read_table(args.model / "vocabulary.parquet").to_pylist(), key=lambda x: x["token_id"])
    if [row["token_id"] for row in vocabulary] != list(range(model.config.vocab_size)):
        raise ValueError("Vocabulary dimensions differ from the checkpoint")
    histories = pq.read_table(args.sample / shard).to_pylist()
    cases = []
    for row, prefix, key, title, description in CASES:
        history = histories[row]["token_ids"]
        if histories[row]["split"] != "train" or len(history) <= prefix:
            raise ValueError("Unexpected patient sample")
        prompt = history[:prefix]
        cases.append({
            "id": key, "title": title, "description": description,
            "sampleRow": row, "prompt": prompt, "observed": history[prefix:prefix + 32],
            "nextToken": next_token_distribution(model, prompt, 0.8),
            "replays": [{"seed": seed, "temperature": 0.8,
                         "ids": rollout(model, prompt, seed, 0.8, 32)} for seed in SEEDS],
        })
    result = {
        "release": "v0.0.0",
        "model": {"name": "SEEK-T", "revision": MODEL_REVISION, "manifestSha256": MODEL_MANIFEST,
                  "url": f"https://huggingface.co/eotles/SEEK-T/tree/{MODEL_REVISION}",
                  "bytes": model_files[weights]["bytes"], "sha256": model_files[weights]["sha256"]},
        "sample": {"revision": SAMPLE_REVISION, "manifestSha256": SAMPLE_MANIFEST,
                   "url": f"https://huggingface.co/datasets/eotles/SEEK-sample/tree/{SAMPLE_REVISION}",
                   "shard": shard, "split": "train"},
        "attribution": "SEEK (Synthetic EHR Event Kit), Erkin Ötleş and the SEEK contributors, v0.0.0. "
                       "Four starting histories from three synthetic patients were excerpted from the CC BY 4.0 sample and converted to JSON. "
                       "The model and fitted tokenizer are licensed under Apache 2.0.",
        "vocabulary": [{"token": row["token"], "category": row["category"]} for row in vocabulary],
        "cases": cases,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
