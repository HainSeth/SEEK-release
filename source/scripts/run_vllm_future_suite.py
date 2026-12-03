#!/usr/bin/env python3
"""Prepare, run, and materialize the persistent vLLM future-generation lane."""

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
from seek.evaluation.runtime_telemetry import PhaseMeasurement, measure_phase
from seek.inference.artifacts import load_run_metadata, resolve_artifact, resolve_run_root
from seek.inference.vllm_future_pipeline import (
    materialize_vllm_future_lane,
    prepare_vllm_future_lane,
)
from seek.inference.vllm_runtime import resolve_vllm_python
from seek.inference.vocabulary import SeekVocabulary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = Path("config/evaluation/seek_foundation_v1_0_2.yaml")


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


def _canonicalize_elapsed_metadata(
    *,
    markers: dict[str, Path],
    run_root: Path,
    verify_hashes: bool,
) -> None:
    """Recompute canonical generated elapsed time for parsed future artifacts.

    The incremental vLLM matcher only tracks elapsed time for horizon-based tasks;
    next-encounter stopping is structural. The frozen rollout contract, however,
    records generated elapsed time for every future task. Recompute it here with
    the canonical SEEK helper after generation, outside the GPU-critical path.
    """

    import polars as pl

    metadata = load_run_metadata(run_root, verify_hashes=verify_hashes)
    vocabulary = SeekVocabulary.from_parquet(metadata.vocabulary_path)
    for task, marker in markers.items():
        if task == "disease_risk":
            # Disease was independently qualified against the incremental
            # semantic clock and uses compact sufficient-statistic storage.
            continue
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
    if int(args.request_window_size) < 1 or int(args.block_tokens) < 1:
        raise ValueError("window/block sizes must be positive")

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
        / "vllm_future_lane"
    )
    vllm_python = resolve_vllm_python(
        project_root=project_root,
        explicit=args.vllm_python,
    )

    print("=== SEEK VLLM FUTURE SUITE ===")
    print(f"Benchmark:                {benchmark}")
    print(f"Run/artifact:             {args.model_run} / {args.artifact}")
    print(f"Canonical future root:    {canonical_future_root}")
    print(f"vLLM workspace:           {workspace_root}")
    print(f"vLLM Python:              {vllm_python}")

    prepare_measurement = PhaseMeasurement(
        name="vllm_future_workload_preparation",
        scope="subphase",
        category="preparation",
        backend="vllm-future-pipeline",
    )
    with measure_phase(prepare_measurement):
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

        # Record the exact artifact step in the transport manifest. The lightweight
        # model-view helper intentionally exposes only the artifact label/path.
        lane_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_root = resolve_run_root(model_root, str(args.model_run))
        artifact_ref = resolve_artifact(run_root, str(args.artifact))
        lane_manifest["model"]["artifact_step"] = int(artifact_ref.step)
        lane_manifest["model"]["model_root"] = str(model_root)
        manifest_path.write_text(
            json.dumps(lane_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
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

    print("\n=== LAUNCHING VLLM LANE ===", flush=True)
    subprocess.run(command, cwd=project_root, check=True)

    print("\n=== MATERIALIZING CANONICAL SEEK ARTIFACTS ===", flush=True)
    materialize_measurement = PhaseMeasurement(
        name="vllm_future_artifact_materialization",
        scope="subphase",
        category="materialization",
        backend="vllm-future-pipeline",
    )
    with measure_phase(materialize_measurement):
        markers = materialize_vllm_future_lane(
            manifest_path=manifest_path,
            verify_hashes=not bool(args.skip_hash_verification),
            restart=bool(args.restart),
        )
        _canonicalize_elapsed_metadata(
            markers=markers,
            run_root=run_root,
            verify_hashes=not bool(args.skip_hash_verification),
        )
    for task, marker in markers.items():
        print(f"{task:16s} {marker}")

    suite_marker = workspace_root / "vllm_future_suite_complete.json"
    suite_marker.write_text(
        json.dumps(
            {
                "format_version": "seek-vllm-future-suite-complete-v1",
                "manifest": str(manifest_path),
                "lane_result": str(lane_manifest["lane_result"]),
                "canonical_markers": {
                    task: str(path) for task, path in markers.items()
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Suite marker:             {suite_marker}")


if __name__ == "__main__":
    main()
