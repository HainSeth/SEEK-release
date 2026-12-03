#!/usr/bin/env python3
"""Build the frozen-design SEEK Evaluation v1.1 shared future panels locally.

This is intentionally a no-model-forward operation. It consumes held-out MEDS
and tokenized data and writes compact benchmark panel artifacts that can later be
committed and pulled into EFabric for GPU rollout generation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.shared_future_panel import (
    DEFAULT_LONG_PANEL_SIZE,
    DEFAULT_ROLLOUTS_PER_CASE,
    DEFAULT_SHORT_PANEL_SIZE,
    build_shared_future_panel,
    write_shared_future_panel,
)
from seek.inference.vocabulary import SeekVocabulary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZED_ROOT = PROJECT_ROOT / "data" / "processed" / "tokenized" / "full"
DEFAULT_MEDS_ROOT = PROJECT_ROOT / "data" / "interim" / "meds" / "full"
DEFAULT_VOCAB = DEFAULT_TOKENIZED_ROOT / "metadata" / "vocabulary.parquet"
DEFAULT_TOKENIZER_MANIFEST = DEFAULT_TOKENIZED_ROOT / "metadata" / "tokenizer_manifest.json"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "benchmarks" / "seek-foundation-v1.1.0" / "cohorts"
PANEL_ORDER = ("inpatient_discharge", "ed_discharge", "ambulatory", "long_term_shared")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenized-root", type=Path, default=DEFAULT_TOKENIZED_ROOT)
    p.add_argument("--meds-root", type=Path, default=DEFAULT_MEDS_ROOT)
    p.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCAB)
    p.add_argument("--tokenizer-manifest", type=Path, default=DEFAULT_TOKENIZER_MANIFEST)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument(
        "--panel",
        action="append",
        choices=PANEL_ORDER,
        help="Repeat to build selected panels only; default builds all four.",
    )
    p.add_argument("--short-size", type=int, default=DEFAULT_SHORT_PANEL_SIZE)
    p.add_argument("--long-size", type=int, default=DEFAULT_LONG_PANEL_SIZE)
    p.add_argument("--candidate-subjects", type=int, default=20000)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--minimum-prior-encounters", type=int, default=3)
    p.add_argument("--transition-grace-hours", type=float, default=24.0)
    p.add_argument("--rollouts-per-case", type=int, default=DEFAULT_ROLLOUTS_PER_CASE)
    return p


def main() -> None:
    args = _parser().parse_args()
    panels = tuple(dict.fromkeys(args.panel or PANEL_ORDER))
    vocabulary_path = args.vocabulary.resolve()
    tokenizer_manifest = args.tokenizer_manifest.resolve()
    if not tokenizer_manifest.exists():
        tokenizer_manifest = None
    vocabulary = SeekVocabulary.from_parquet(vocabulary_path)

    print("=== SEEK Evaluation v1.1 shared-panel build ===")
    print(f"Tokenized: {args.tokenized_root.resolve()}")
    print(f"MEDS:      {args.meds_root.resolve()}")
    print(f"Output:    {args.output_root.resolve()}")
    print(f"Panels:    {', '.join(panels)}")
    print()

    for panel in panels:
        target_size = args.long_size if panel == "long_term_shared" else args.short_size
        print(f"Building {panel}: target_size={target_size:,} ...", flush=True)
        result = build_shared_future_panel(
            panel=panel,
            tokenized_root=args.tokenized_root.resolve(),
            meds_root=args.meds_root.resolve(),
            split="held_out",
            vocabulary=vocabulary,
            vocabulary_path=vocabulary_path,
            tokenizer_manifest_path=tokenizer_manifest,
            target_size=int(target_size),
            candidate_subjects=int(args.candidate_subjects),
            seed=int(args.seed),
            minimum_prior_encounters=int(args.minimum_prior_encounters),
            transition_grace_hours=float(args.transition_grace_hours),
            rollouts_per_case=int(args.rollouts_per_case),
        )
        output = args.output_root.resolve() / panel
        paths = write_shared_future_panel(result, output)
        print(f"  identity: {result['panel_identity']}")
        print(f"  cases:    {result['case_count']:,}")
        for key, counts in result["outcome_label_counts"].items():
            print(f"  {key}: {counts}")
        print(f"  manifest: {paths['manifest']}")
        print()


if __name__ == "__main__":
    main()
