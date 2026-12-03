#!/usr/bin/env python3
"""Generate a short continuation from a verified SEEK sample and an exported model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from release_assets import verify


def continue_example(model: Path, sample: Path, prompt_tokens: int, new_tokens: int,
                     model_digest: str | None, sample_digest: str | None, device: str) -> dict:
    import pyarrow.parquet as pq
    import torch
    from transformers import Qwen2ForCausalLM

    model_info, model_hash = verify(model, model_digest, allow_hub_cache=True)
    sample_info, sample_hash = verify(sample, sample_digest, allow_hub_cache=True)
    if model_info["release"] != sample_info["release"]:
        raise ValueError("Select the model and example from the same release.")
    model_files = {x["path"]: x["sha256"] for x in model_info["files"]}
    sample_files = {x["path"]: x["sha256"] for x in sample_info["files"]}
    for name in ("vocabulary.parquet", "tokenizer_manifest.json"):
        if model_files.get(name) is None or model_files[name] != sample_files.get("tokenizer/" + name):
            raise ValueError(f"Model and sample differ in {name}.")
    if "checkpoint/config.json" not in model_files:
        raise ValueError("Select a portable final checkpoint with a Hugging Face config.json.")
    shards = sorted(name for name in sample_files if name.startswith("examples/train/") and name.endswith(".parquet"))
    if not shards:
        raise ValueError("Example bundle has no tokenized training histories.")
    if prompt_tokens < 1 or new_tokens < 1:
        raise ValueError("Prompt length and generation length must be positive.")
    vocabulary = pq.read_table(model / "vocabulary.parquet", columns=["token_id", "token"]).to_pylist()
    names = {row["token_id"]: row["token"] for row in vocabulary}
    if sorted(names) != list(range(len(vocabulary))) or len(set(names.values())) != len(names):
        raise ValueError("Vocabulary must contain distinct tokens and contiguous unique IDs.")
    history = None
    for shard in shards:
        for batch in pq.ParquetFile(sample / shard).iter_batches(batch_size=1, columns=["split", "token_ids"]):
            row = batch.to_pylist()[0]
            if row["split"] != "train":
                raise ValueError("The quickstart example must come from the training partition.")
            if len(row["token_ids"]) >= 2:
                history = row["token_ids"]
                break
        if history is not None:
            break
    if history is None:
        raise ValueError("Example bundle contains no usable patient history.")
    network = Qwen2ForCausalLM.from_pretrained(model / "checkpoint", local_files_only=True,
                                               use_safetensors=True, torch_dtype=torch.float32)
    if network.config.vocab_size != len(names) or any(token not in names for token in history):
        raise ValueError("Checkpoint and patient token dimensions differ.")
    limit = network.config.max_position_embeddings
    if new_tokens >= limit:
        raise ValueError(f"Generation must leave space for at least one input token (context {limit}).")
    prefix = history[:min(prompt_tokens, len(history) - 1, limit - new_tokens)]
    tensor = torch.tensor([prefix], dtype=torch.long, device=device)
    network.to(device).eval()
    with torch.inference_mode():
        sequence = network.generate(tensor, attention_mask=torch.ones_like(tensor),
                                    max_new_tokens=new_tokens, do_sample=False, use_cache=True)
    output = sequence[0, len(prefix):].tolist()
    return {"release": model_info["release"], "model_manifest_sha256": model_hash,
            "sample_manifest_sha256": sample_hash, "method": "greedy",
            "prompt": [names[t] for t in prefix], "observed_next_token": names[history[len(prefix)]],
            "generated": [names[t] for t in output]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--model-sha256")
    parser.add_argument("--sample-sha256")
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    try:
        result = continue_example(args.model, args.sample, args.prompt_tokens, args.new_tokens,
                                  args.model_sha256, args.sample_sha256, args.device)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"try_seek_release: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
