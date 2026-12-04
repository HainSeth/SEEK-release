"""Create the Pages reverse lookup from the v0.0.0 release tokenizer.

The CPU quickstart environment provides pyarrow. Download just the fitted files:
    hf download eotles/SEEK-dataset --repo-type dataset \
        --revision e70707c4d36dce21dd1c780c650ff627972010de \
        --include 'tokenizer/*' metadata/codes.parquet seek-release-manifest.json --local-dir downloads/fitted
    python scripts/pages/build_token_lookup.py --dataset downloads/fitted
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "consumer-source/src"))
from seek.tokenization.core import UNKNOWN_TOKEN, factorize_atc, factorize_icd10cm

TABLES = ("vocabulary", "lab_quantiles", "retained_codes", "age_start_coverage")


def read_fitted_files(directory):
    hosting = json.loads((ROOT / "release/hosting.json").read_text())
    pin = hosting["hub_pins"]["dataset"]
    manifest = (directory / "seek-release-manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != pin["manifest_sha256"]:
        raise ValueError("Dataset manifest differs from release/hosting.json")

    records = {entry["path"]: entry for entry in json.loads(manifest)["files"]}
    names = ["metadata/codes.parquet", "tokenizer/tokenizer_manifest.json", *(f"tokenizer/{t}.parquet" for t in TABLES)]
    digests = {}
    for name in names:
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if digest != records[name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        digests[name] = digest
    fitted = directory / "tokenizer"
    tables = {table: pq.read_table(fitted / f"{table}.parquet").to_pylist() for table in TABLES}
    tables["code_index"] = pq.read_table(directory / "metadata/codes.parquet")["code"].to_pylist()
    source = {
        "release": pin["release"],
        "url": f'https://huggingface.co/datasets/{pin["repo_id"]}/tree/{pin["revision"]}/tokenizer',
        "revision": pin["revision"],
        "manifestSha256": pin["manifest_sha256"],
        "files": digests,
    }
    return tables, json.loads((fitted / "tokenizer_manifest.json").read_text()), source


def export(directory, cases_path):
    tables, manifest, source = read_fitted_files(directory)
    vocabulary = sorted(tables["vocabulary"], key=lambda row: row["token_id"])
    cases = json.loads(cases_path.read_text())
    expected = [{"token": r["token"], "category": r["category"]} for r in vocabulary]
    if cases["vocabulary"] != expected or cases["release"] != source["release"]:
        raise ValueError("Tutorial vocabulary differs from the pinned dataset tokenizer")
    if [r["token_id"] for r in vocabulary] != list(range(manifest["vocabulary_size"])):
        raise ValueError("Expected contiguous token IDs covering the fitted vocabulary")
    token_ids = {r["token"]: r["token_id"] for r in vocabulary}
    if len(token_ids) != len(vocabulary):
        raise ValueError("Duplicate fitted token string")

    lab_groups = {}
    for row in tables["lab_quantiles"]:
        count = row["effective_bins"]
        breaks = [row[f"break_{i}"] for i in range(1, count)]
        labels = [row[f"bin_token_{i}"] for i in range(1, count + 1)]
        if not all(math.isfinite(x) for x in breaks) or breaks != sorted(set(breaks)):
            raise ValueError(f'Invalid fitted boundaries for {row["quantile_group_key"]}')
        if len(set(labels)) != count or not all(q in token_ids for q in labels):
            raise ValueError(f'Invalid fitted bin tokens for {row["quantile_group_key"]}')
        lab_groups.setdefault(row["code"], []).append({
            "key": row["quantile_group_key"], "unit": row["unit"],
            "trainCount": row["train_count"], "trainUniqueValues": row["train_unique_values"],
            "boundaries": breaks, "tokens": labels,
        })
    expected_labs = {r["token"] for r in vocabulary if r["category"] == "numeric_lab"}
    if set(lab_groups) != expected_labs or sum(map(len, lab_groups.values())) != manifest["lab_quantile_groups"]:
        raise ValueError("Fitted groups disagree with released lab vocabulary or manifest")

    # IDs are implicit array positions, as in the checkpoint's embedding matrix.
    rows = [[r["token"], r["category"], r["train_count"], r["is_predefined"]] for r in vocabulary]
    retained = {
        token_ids[r["code"]]: [r["rank"], r["train_count"]] for r in tables["retained_codes"]
    }
    coverage = {
        token_ids[r["token"]]: {
            "trainSubjects": r["train_subjects"],
            "tuningSubjectsBeforePolicy": r["tuning_subjects_before_policy"],
            "heldOutSubjectsBeforePolicy": r["held_out_subjects_before_policy"],
            "statusBeforePolicy": r["status_before_policy"], "mappedTo": r["mapped_to"],
        }
        for r in tables["age_start_coverage"]
    }
    # The public cohort-wide MEDS index contains complete, aligned codes. The
    # released tokenizer factorizes these, mapping absent pieces to [UNK].
    cohort_codes = []
    factorizer = {"ATC": factorize_atc, "ICD10CM": factorize_icd10cm}
    for token in sorted(tables["code_index"]):
        family, _, code = token.partition("//")
        if family in factorizer:
            parts = factorizer[family](code)
            ids = [token_ids.get(part, token_ids[UNKNOWN_TOKEN]) for part in parts]
            cohort_codes.append([family, code, ids])
    return {
        "cohortCodes": cohort_codes,
        "schemaVersion": 1, "source": source, "tokenizerVersion": manifest["tokenizer_version"],
        "rowFields": ["token", "category", "trainCount", "isPredefined"],
        "rows": rows, "retained": retained, "ageCoverage": coverage, "labGroups": lab_groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=ROOT / "docs/lab/cases.json")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/lab/tokenizer-lookup.json")
    args = parser.parse_args()
    artifact = export(args.dataset, args.cases)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
