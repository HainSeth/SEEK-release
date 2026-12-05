"""Export an ID-aligned, model-derived token atlas for the trajectory tutorial.

From the repository root, in the CPU quickstart environment:
    python scripts/pages/build_token_atlas.py --model downloads/SEEK-T
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
REVISION = "d5e67b579b183d9dfe422e2ab265de6890014d84"
MANIFEST_SHA = "d97bf0021b05f729bcfbf5da6eb61d816045ff87a600d7b915b7c393af6ade61"
TENSOR = "model.embed_tokens.weight"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs(model_dir, cases_path):
    manifest_bytes = (model_dir / "seek-release-manifest.json").read_bytes()
    if sha256(manifest_bytes) != MANIFEST_SHA:
        raise ValueError("Select the v0.0.0 SEEK-T checkpoint from the release quickstart.")
    manifest = json.loads(manifest_bytes)
    files = {item["path"]: item["sha256"] for item in manifest["files"]}
    checkpoint = "checkpoint/model.safetensors"
    vocab_file = "vocabulary.parquet"
    for name in (checkpoint, vocab_file):
        if sha256((model_dir / name).read_bytes()) != files[name]:
            raise ValueError(f"Release checksum mismatch for {name}")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if cases["model"]["revision"] != REVISION or cases["model"]["sha256"] != files[checkpoint]:
        raise ValueError("Tutorial and atlas identify different checkpoints.")
    vocabulary = sorted(pq.read_table(model_dir / vocab_file).to_pylist(), key=lambda row: row["token_id"])
    if len(vocabulary) != len(cases["vocabulary"]):
        raise ValueError("Vocabulary length differs from the tutorial.")
    for i, (row, tutorial_row) in enumerate(zip(vocabulary, cases["vocabulary"])):
        if row["token_id"] != i or row["token"] != tutorial_row["token"] or row["category"] != tutorial_row["category"]:
            raise ValueError(f"Vocabulary differs at token ID {i}.")
    with safe_open(model_dir / checkpoint, framework="np") as weights:
        matrix = weights.get_tensor(TENSOR)
    if matrix.dtype != np.float32 or matrix.shape != (len(vocabulary), 256):
        raise ValueError(f"Unexpected SEEK-T embedding tensor {matrix.shape} {matrix.dtype}")
    return matrix, files[checkpoint], files[vocab_file]


def calculate(matrix):
    # Normalize each checkpoint row once in float64, before both outputs are derived.
    vectors = matrix.astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Expected finite, nonzero norms for every token.")
    vectors /= norms[:, None]
    centered = vectors - vectors.mean(axis=0)
    # Eigenvalues of the centered scatter matrix yield the usual PCA ratios.
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered)
    axis = axes[:, -1]
    anchor = int(np.argmax(np.abs(axis)))
    if axis[anchor] < 0:
        axis = -axis
    scores = centered @ axis
    # Nine decimal places keep axis coordinates independent of harmless last-bit
    # BLAS differences. The binary keeps all float32 components for cosine.
    scores = [round(float(value), 9) for value in scores]
    projection = {
        "scores": scores,
        "min": min(scores),
        "max": max(scores),
        "explainedVarianceRatio": round(float(eigenvalues[-1] / eigenvalues.sum()), 12),
        "signConvention": "Largest absolute loading positive; ties use the lowest dimension index.",
        "signAnchorDimension": anchor,
        "fit": "Mean-centered L2-normalized input embeddings, equally weighted across all token IDs.",
    }
    return vectors.astype("<f4").tobytes(order="C"), projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=ROOT / "docs/lab/cases.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/lab")
    args = parser.parse_args()
    matrix, weight_sha, vocabulary_sha = load_inputs(args.model, args.cases)
    data, pc1 = calculate(matrix)
    metadata = {
        "format": "seek-token-embeddings/1",
        "release": "v0.0.0",
        "model": {"name": "SEEK-T", "revision": REVISION, "sha256": weight_sha,
                  "manifestSha256": MANIFEST_SHA, "vocabularySha256": vocabulary_sha,
                  "tensor": TENSOR, "url": f"https://huggingface.co/eotles/SEEK-T/tree/{REVISION}"},
        "rowCount": matrix.shape[0], "dimensions": matrix.shape[1],
        "vectors": {"file": "token-vectors.bin", "dtype": "float32-le", "shape": list(matrix.shape),
                    "bytes": len(data), "sha256": sha256(data), "normalization": "L2 per token",
                    "layout": "C row-major. Row offset = token ID × dimensions × 4 bytes."},
        "pc1": pc1,
        "attribution": "SEEK v0.0.0, Erkin Ötleş and the SEEK contributors. Input embeddings extracted "
                       "from the released model, L2-normalized and projected for display.",
        "license": "Apache-2.0",
        "licenseUrl": f"https://huggingface.co/eotles/SEEK-T/blob/{REVISION}/LICENSE",
        "noticeUrl": f"https://huggingface.co/eotles/SEEK-T/blob/{REVISION}/NOTICE",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / metadata["vectors"]["file"]).write_bytes(data)
    (args.output_dir / "token-embeddings.json").write_text(
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print(f"{matrix.shape[0]} tokens × {matrix.shape[1]} dimensions. PC1 explains "
          f"{100 * pc1['explainedVarianceRatio']:.4f}% of variance. Vector SHA-256 {sha256(data)}.")


if __name__ == "__main__":
    main()
