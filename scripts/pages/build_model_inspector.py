"""Save small, reproducible forward-pass traces for the SEEK-T model explorer.

In the CPU quickstart environment, run from the repository root:
    python scripts/pages/build_model_inspector.py --model downloads/SEEK-T
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen2ForCausalLM

from build_tutorial import MODEL_MANIFEST, MODEL_REVISION, checked_files

ROOT = Path(__file__).resolve().parents[2]
# Keep the attention matrices readable at individual-token resolution.
TRACE_IDS = ("emergency", "wellness", "ambulatory")


def rounded(tensor, decimals):
    factor = 10**decimals
    return (tensor.double().mul(factor).round() / factor).tolist()


@torch.inference_mode()
def trace_case(model, case):
    ids = torch.tensor([case["prompt"]])
    embeddings = model.get_input_embeddings()(ids)[0]
    states = [embeddings]

    # In Transformers' output_hidden_states the last entry includes final
    # RMSNorm. Capture each block's actual residual output before that norm.
    def capture(_block, _inputs, outputs):
        states.append(outputs[0][0].detach())

    hooks = [block.register_forward_hook(capture) for block in model.model.layers]
    try:
        result = model(ids, output_attentions=True, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    if len(states) != model.config.num_hidden_layers + 1:
        raise ValueError("Missing residual state")
    tied_logits = model.lm_head(model.model.norm(states[-1]))
    torch.testing.assert_close(tied_logits, result.logits[0], rtol=1e-5, atol=1e-4)
    attention = []
    for layer in result.attentions:
        heads = layer[0]
        if torch.triu(heads, diagonal=1).count_nonzero():
            raise ValueError("Causal attention assigned weight to a future token")
        torch.testing.assert_close(heads.sum(dim=-1), torch.ones_like(heads[:, :, 0]), rtol=0, atol=2e-6)
        attention.append([[rounded(row[:i + 1], 7) for i, row in enumerate(head)] for head in heads])
    probabilities = torch.softmax(result.logits[0].double(), dim=-1)
    values, indices = probabilities.topk(3, dim=-1)
    # Independently compare the final distribution to the existing tutorial,
    # which reports the first draw at temperature 0.8.
    adjusted = torch.softmax(result.logits[0, -1].double() / case["nextToken"]["temperature"], dim=-1)
    for item in case["nextToken"]["top"]:
        if abs(adjusted[item["id"]].item() - item["probability"]) > 1e-5:
            raise ValueError(f"Existing reference distribution disagrees for {case['id']}: {item}, got {adjusted[item['id']].item()}")
    return {
        "id": case["id"], "tokens": case["prompt"], "attention": attention,
        "states": [rounded(state, 6) for state in states],
        "topNext": [[[token, round(chance, 9)] for token, chance in zip(row, weights)]
                    for row, weights in zip(indices.tolist(), values.tolist())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cases", default=ROOT / "docs/lab/cases.json", type=Path)
    parser.add_argument("--output", default=ROOT / "docs/lab/model-inspector.json", type=Path)
    args = parser.parse_args()
    weights = "checkpoint/model.safetensors"
    files = checked_files(args.model, MODEL_MANIFEST, [weights, "checkpoint/config.json", "vocabulary.parquet"])
    cases = json.loads(args.cases.read_text())
    if cases["model"]["revision"] != MODEL_REVISION or cases["model"]["sha256"] != files[weights]["sha256"]:
        raise ValueError("Tutorial prefixes use a different checkpoint")
    torch.set_num_threads(1)
    model = Qwen2ForCausalLM.from_pretrained(args.model / "checkpoint", local_files_only=True, use_safetensors=True,
                                             torch_dtype=torch.float32, attn_implementation="eager").eval()
    config = model.config
    if len(cases["vocabulary"]) != config.vocab_size:
        raise ValueError("Vocabulary size mismatch")
    histories = {case["id"]: case for case in cases["cases"]}
    output = {
        "format": "seek-model-inspector/1", "release": "v0.0.0", "model": "SEEK-T", "revision": MODEL_REVISION,
        "weightsSha256": files[weights]["sha256"], "datasetRevision": cases["sample"]["revision"],
        "architecture": {"name": config.architectures[0], "parameters": sum(p.numel() for p in model.parameters()),
                         "blocks": config.num_hidden_layers, "heads": config.num_attention_heads,
                         "kvHeads": config.num_key_value_heads, "hidden": config.hidden_size,
                         "mlp": config.intermediate_size, "vocabulary": config.vocab_size,
                         "context": config.max_position_embeddings, "tiedOutput": config.tie_word_embeddings},
        "forward": {"torch": "2.6.0+cpu", "transformers": "4.53.2", "precision": "float32",
                    "attention": "eager causal softmax, evaluation mode, dropout off",
                    "stateOrder": "Raw token embedding, then residual output of blocks 1–6 before final RMSNorm.",
                    "nextToken": "Top three final-layer next-token softmax probabilities at temperature 1."},
        "cases": [trace_case(model, histories[key]) for key in TRACE_IDS],
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Exported {len(output['cases'])} cases across {config.num_hidden_layers} blocks and "
          f"{config.num_attention_heads} heads, {args.output.stat().st_size:,} bytes.")


if __name__ == "__main__":
    main()
