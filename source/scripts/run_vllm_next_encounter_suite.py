#!/usr/bin/env python3
"""Run only the frozen v1.0.2 next-encounter future-generation lane.

The v1.0.2 preparation/materialization implementation remains the scientific
owner. This runner filters the prepared transport manifest before inference so
scaling experiments can retain the inherited next-encounter endpoint without
regenerating the legacy short-horizon and disease-risk futures that are
superseded by the v1.1 shared-panel evaluation lane.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.benchmark import load_benchmark_spec
from seek.evaluation.future_rollout import generated_elapsed_seconds
from seek.inference.artifacts import load_run_metadata, resolve_artifact, resolve_run_root
from seek.inference.vllm_future_pipeline import (
    materialize_vllm_future_lane,
    prepare_vllm_future_lane,
)
from seek.inference.vllm_runtime import resolve_vllm_python
from seek.inference.vocabulary import SeekVocabulary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = Path("config/evaluation/seek_foundation_v1_0_2.yaml")
TASK = "next_encounter"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    p.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    p.add_argument("--model-run", required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--workspace-root", type=Path)
    p.add_argument("--vllm-python", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--request-window-size", type=int, default=4096)
    p.add_argument("--block-tokens", type=int, default=256)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--restart", action="store_true")
    p.add_argument("--skip-hash-verification", action="store_true")
    return p


def _resolve(project_root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (project_root / value).resolve()


def _artifact_label(value: str) -> str:
    return f"step_{int(value):08d}" if str(value).isdigit() else str(value)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _canonicalize_elapsed_metadata(*, marker: Path, run_root: Path, verify_hashes: bool) -> None:
    import polars as pl

    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
    vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
    root = Path(marker).resolve().parent
    paths = [root / "future_rollouts.parquet"]
    paths.extend(sorted(root.glob("parts/window-*/future_rollouts.parquet")))
    for path in paths:
        if not path.exists():
            continue
        frame = pl.read_parquet(path)
        elapsed = [
            float(generated_elapsed_seconds(token_ids, vocabulary=vocabulary))
            for token_ids in frame["generated_token_ids"].to_list()
        ]
        frame = frame.with_columns(
            pl.Series("covered_representative_seconds", elapsed, dtype=pl.Float64),
            pl.Series(
                "covered_representative_days",
                [value / 86400.0 for value in elapsed],
                dtype=pl.Float64,
            ),
        )
        frame.write_parquet(path, compression="zstd", statistics=True)


def main() -> None:
    args = _parser().parse_args()
    if args.limit is not None and int(args.limit) < 1:
        raise ValueError("--limit must be positive")
    if args.limit is not None and (
        args.output_root is None or args.workspace_root is None
    ):
        raise ValueError(
            "--limit requires both --output-root and --workspace-root so a "
            "qualification run cannot overwrite canonical production artifacts"
        )
    if min(int(args.request_window_size), int(args.block_tokens), int(args.max_num_seqs)) < 1:
        raise ValueError("request window, block tokens, and max sequences must be positive")

    project_root = args.project_root.resolve()
    spec_path = _resolve(project_root, args.spec)
    model_root = _resolve(project_root, args.model_root)
    spec = load_benchmark_spec(spec_path)
    benchmark = str(spec["benchmark"]["name"])
    artifact_label = _artifact_label(str(args.artifact))

    canonical_future_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else project_root
        / "reports/inference"
        / benchmark
        / str(args.model_run)
        / artifact_label
        / "future"
    )
    workspace_root = (
        args.workspace_root.resolve()
        if args.workspace_root is not None
        else project_root
        / "reports/inference"
        / benchmark
        / str(args.model_run)
        / artifact_label
        / "vllm_next_encounter_lane"
    )
    vllm_python = resolve_vllm_python(
        project_root=project_root,
        explicit=args.vllm_python,
    )

    manifest_path = prepare_vllm_future_lane(
        project_root=project_root,
        spec_path=spec_path,
        model_root=model_root,
        model_run=str(args.model_run),
        artifact=str(args.artifact),
        workspace_root=workspace_root,
        canonical_future_root=canonical_future_root,
        limit=None if args.limit is None else int(args.limit),
        request_window_size=int(args.request_window_size),
        verify_hashes=not bool(args.skip_hash_verification),
        restart=bool(args.restart),
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = [row for row in manifest["tasks"] if str(row["task"]) == TASK]
    if len(selected) != 1:
        raise ValueError(
            f"Frozen v1.0.2 manifest must contain exactly one {TASK!r} task; "
            f"found {len(selected)}"
        )
    manifest["tasks"] = selected
    manifest["execution_filter"] = {
        "tasks": [TASK],
        "reason": "scaling inherited-core lane; v1.1 owns shared future endpoints",
    }

    run_root = resolve_run_root(model_root, str(args.model_run))
    artifact_ref = resolve_artifact(run_root, str(args.artifact))
    manifest["model"]["artifact_step"] = int(artifact_ref.step)
    manifest["model"]["model_root"] = str(model_root)
    _write_json(manifest_path, manifest)

    print("=== SEEK v1.0.2 NEXT-ENCOUNTER VLLM SUITE ===")
    print(f"Run/artifact:             {args.model_run} / {args.artifact}")
    print(f"Benchmark:                {benchmark}")
    print(f"Workspace:                {workspace_root}")
    print(f"vLLM Python:              {vllm_python}")
    print("Execution tasks:          next_encounter only")
    print(
        f"Requests:                 {int(selected[0]['workload']['request_count']):,}"
    )

    command = [
        str(vllm_python),
        str(project_root / "scripts/run_vllm_future_lane.py"),
        "--manifest",
        str(manifest_path),
        "--block-tokens",
        str(int(args.block_tokens)),
        "--gpu-memory-utilization",
        str(float(args.gpu_memory_utilization)),
        "--max-num-seqs",
        str(int(args.max_num_seqs)),
    ]
    if args.no_prefix_caching:
        command.append("--no-prefix-caching")
    if args.restart:
        command.append("--restart")
    subprocess.run(command, cwd=project_root, check=True)

    markers = materialize_vllm_future_lane(
        manifest_path=manifest_path,
        verify_hashes=not bool(args.skip_hash_verification),
        restart=bool(args.restart),
    )
    if set(markers) != {TASK}:
        raise ValueError(f"Unexpected materialized tasks: {sorted(markers)}")
    _canonicalize_elapsed_metadata(
        marker=markers[TASK],
        run_root=run_root,
        verify_hashes=not bool(args.skip_hash_verification),
    )

    suite_marker = workspace_root / "vllm_next_encounter_suite_complete.json"
    _write_json(
        suite_marker,
        {
            "format_version": "seek-vllm-next-encounter-suite-complete-v1",
            "benchmark": benchmark,
            "model_run": str(args.model_run),
            "artifact": str(args.artifact),
            "artifact_step": int(artifact_ref.step),
            "manifest": str(manifest_path),
            "lane_result": str(manifest["lane_result"]),
            "canonical_marker": str(markers[TASK]),
        },
    )
    print(f"Canonical marker:         {markers[TASK]}")
    print(f"Suite marker:             {suite_marker}")


if __name__ == "__main__":
    main()
