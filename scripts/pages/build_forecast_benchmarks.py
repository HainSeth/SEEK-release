"""Extract SEEK-T comparisons from the pinned figure-09-paired-comparisons.csv."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "9a7930b655c0dc1ae27d8e3ca1f92f8a860ba69b5e4bfc4994829a1b7cce8f43"
OUTPUT = Path(__file__).resolve().parents[2] / "docs/lab/forecast-benchmarks.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if hashlib.sha256(args.csv.read_bytes()).hexdigest() != SOURCE_SHA256:
        parser.error("Expected the Figure 8 paired-comparison table from the pinned v0.0.0 release.")
    rows = []
    with args.csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model_component"] != "SEEK-T" or row["baseline_model"] != "xgboost":
                continue
            entry = {"outcome": row["outcome_name"], "days": int(row["horizon_days"]), "cases": int(row["cases"])}
            for metric in ("auroc", "auprc"):
                entry[metric] = {key: float(row[column]) for key, column in (
                    ("seek", f"seek_{metric}"), ("xgb", f"baseline_{metric}"), ("delta", f"{metric}_delta"),
                    ("low", f"{metric}_ci_lower"), ("high", f"{metric}_ci_upper"),
                )}
            rows.append(entry)
    args.output.write_text(json.dumps({"sourceSha256": SOURCE_SHA256, "rows": rows}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
