#!/usr/bin/env python3
"""Finalize a completed SEEK v1.1 shared-panel run into compact retained artifacts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.shared_future_retention import finalize_shared_panel_workspace


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path)
    p.add_argument(
        "--prune-raw",
        action="store_true",
        help="After successful compact finalization, delete workspace-local tasks/model data.",
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Permit finalization of a limited qualification run instead of the full locked workload.",
    )
    return p


def main() -> None:
    args = _parser().parse_args()
    result = finalize_shared_panel_workspace(
        args.workspace_root,
        output_root=args.output_root,
        prune_raw=bool(args.prune_raw),
        allow_partial=bool(args.allow_partial),
    )
    before = int(result["workspace_bytes_before_finalization"])
    compact = int(result["compact_bytes"])
    print("=== SEEK v1.1 SHARED-PANEL FINALIZATION ===")
    print(f"Benchmark:                {result['benchmark']}")
    print(f"Requests:                 {int(result['request_count']):,}")
    print(f"Source workspace:         {result['source_workspace']}")
    print(f"Source size:              {before / 1024 / 1024:.2f} MiB")
    print(f"Compact retained size:    {compact / 1024 / 1024:.2f} MiB")
    print(f"Compression ratio:        {(before / compact) if compact else 0.0:.1f}x")
    coherence = result["end_to_end_temporal_coherence"]
    print(f"Hard coherence violations:{int(coherence['violating_case_groups']):6,d}")
    print(f"Raw workspace pruned:     {bool(result['raw_pruned'])}")
    if result.get("removed_paths"):
        for path in result["removed_paths"]:
            print(f"  removed: {path}")
    if result.get("workspace_bytes_after_pruning") is not None:
        after = int(result["workspace_bytes_after_pruning"])
        print(f"Workspace after pruning:  {after / 1024 / 1024:.2f} MiB")
    print("Finalization:             PASS")


if __name__ == "__main__":
    main()
