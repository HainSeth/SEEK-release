"""Precompute the top three next-token choices for five steps of each SEEK-T tutorial.

Use the release CPU quickstart environment and downloaded model and sample bundles:
    python scripts/pages/build_generation_paths.py --model downloads/SEEK-T --sample downloads/sample
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import Qwen2ForCausalLM

from build_tutorial import CASES, MODEL_MANIFEST, MODEL_REVISION, SAMPLE_MANIFEST, SAMPLE_REVISION, checked_files

DEPTH = 5
TOP_K = 3
TEMPERATURE = 0.8


@torch.inference_mode()
def expand(model, prompt, terminal):
    # Every key is the literal sequence appended to the patient prompt. Re-evaluate
    # each full prefix independently so an alternative always has its own logits.
    nodes = {}

    def visit(path):
        logits = model(torch.tensor([prompt + path]), use_cache=False).logits[0, -1].double()
        probabilities = torch.softmax(logits / TEMPERATURE, dim=0)
        values, ids = torch.topk(probabilities, TOP_K)
        choices = [[token, float(f"{value:.11g}")] for token, value in zip(ids.tolist(), values.tolist())]
        nodes[".".join(map(str, path))] = choices
        if len(path) + 1 < DEPTH:
            for token, _ in choices:
                if token not in terminal:
                    visit(path + [token])

    visit([])
    return nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "docs/lab/generation-paths.json")
    args = parser.parse_args()
    weights = "checkpoint/model.safetensors"
    shard = "examples/train/0.parquet"
    files = checked_files(args.model, MODEL_MANIFEST, [weights, "checkpoint/config.json", "vocabulary.parquet"])
    sample = checked_files(args.sample, SAMPLE_MANIFEST, [shard])
    if sample["tokenizer/vocabulary.parquet"]["sha256"] != files["vocabulary.parquet"]["sha256"]:
        raise ValueError("Sample token IDs differ from model token IDs")
    torch.set_num_threads(1)
    model = Qwen2ForCausalLM.from_pretrained(args.model / "checkpoint", local_files_only=True, use_safetensors=True,
                                             torch_dtype=torch.float32, attn_implementation="eager").eval()
    vocab = pq.read_table(args.model / "vocabulary.parquet").to_pylist()
    terminal = sorted(row["token_id"] for row in vocab if row["token"] in {"[TIMELINE_END]", "[DEATH]", "[PATIENT_SEPARATOR]"})
    histories = pq.read_table(args.sample / shard).to_pylist()
    result = dict(modelRevision=MODEL_REVISION, sampleRevision=SAMPLE_REVISION, weightSha256=files[weights]["sha256"],
                  depth=DEPTH, topK=TOP_K, temperature=TEMPERATURE, terminal=terminal, cases={})
    for row, length, case_id, _, _ in CASES:
        if histories[row]["split"] != "train":
            raise ValueError("Unexpected sample split")
        prompt = histories[row]["token_ids"][:length]
        result["cases"][case_id] = dict(prompt=prompt, nodes=expand(model, prompt, set(terminal)))
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
