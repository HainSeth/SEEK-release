#!/usr/bin/env python3
"""Run/resume production SEEK scaling checkpoint evaluation workers."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator

os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.experiments.checkpoint_state import CHECKPOINT_STAGES, utc_now
from seek.experiments.evaluation_job import (
    DEFAULT_CORE_SPEC,
    DEFAULT_FUTURE_COHORT_ROOT,
    EVALUATION_TIERS,
    build_job_context,
    checkpoint_paths,
    run_evaluation_job,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--model-root", type=Path, default=Path("models/foundation"))
    p.add_argument("--model-run", required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--artifact")
    selection.add_argument(
        "--next-ready",
        action="store_true",
        help=(
            "Atomically claim and evaluate the next READY scientific scaling "
            "milestone for this run. Exit 0 when no eligible work exists."
        ),
    )
    selection.add_argument(
        "--watch",
        action="store_true",
        help=(
            "Run as a long-lived queue worker. Poll for READY milestones, claim "
            "and evaluate them, and exit only when training has passed, all "
            "planned milestones are published, and every evaluation is COMPLETE."
        ),
    )
    p.add_argument(
        "--poll-seconds",
        type=float,
        default=30.0,
        help="Polling interval for --watch when no claimable milestone is ready.",
    )
    p.add_argument(
        "--evaluation-tier",
        choices=EVALUATION_TIERS,
        help=(
            "Override the evaluation tier for an explicit --artifact. For queue "
            "workers, the tier is read from immutable milestone metadata."
        ),
    )
    p.add_argument("--core-spec", type=Path, default=DEFAULT_CORE_SPEC)
    p.add_argument(
        "--future-cohort-root",
        type=Path,
        default=DEFAULT_FUTURE_COHORT_ROOT,
    )
    p.add_argument("--state-root", type=Path)
    p.add_argument(
        "--retain-raw",
        action="store_true",
        help="Keep regenerable v1.1 raw trajectories after compact finalization.",
    )
    p.add_argument(
        "--stop-after-stage",
        choices=CHECKPOINT_STAGES,
        help="Stop cleanly after completing the named durable stage.",
    )
    p.add_argument("--skip-hash-verification", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _git_provenance(project_root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(project_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
    )
    return commit, dirty


def _model_run_root(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
) -> Path:
    root = model_root if model_root.is_absolute() else project_root / model_root
    return root / model_run


def _milestone_metadata(path: Path) -> dict | None:
    marker = path / "scaling_checkpoint.json"
    if not marker.exists():
        return None
    value = _read_json(marker)
    if value.get("format_version") != "seek-scaling-checkpoint-v1":
        return None
    if value.get("status") != "READY":
        return None
    if str(value.get("artifact")) != path.name:
        raise ValueError(f"Milestone metadata artifact mismatch: {marker}")
    tier = str(value.get("evaluation_tier") or "").lower()
    if tier not in EVALUATION_TIERS:
        raise ValueError(f"Invalid evaluation tier in {marker}: {tier!r}")
    return value


def _state_is_complete(
    *,
    project_root: Path,
    model_run: str,
    artifact_name: str,
) -> bool:
    state = checkpoint_paths(
        project_root=project_root,
        model_run=model_run,
        artifact_label=artifact_name,
    )["state"]
    if not state.exists():
        return False
    value = _read_json(state)
    return str(value.get("status")) == "COMPLETE"


def _ready_candidates(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
) -> list[tuple[Path, dict]]:
    milestones = _model_run_root(
        project_root=project_root,
        model_root=model_root,
        model_run=model_run,
    ) / "milestones"
    if not milestones.is_dir():
        return []
    candidates: list[tuple[Path, dict]] = []
    for path in milestones.glob("step_*"):
        if not path.is_dir():
            continue
        metadata = _milestone_metadata(path)
        if metadata is None:
            continue
        if str(metadata.get("run_name")) != model_run:
            raise ValueError(f"Milestone run-name mismatch: {path}")
        if _state_is_complete(
            project_root=project_root,
            model_run=model_run,
            artifact_name=path.name,
        ):
            continue
        candidates.append((path, metadata))
    candidates.sort(
        key=lambda row: (
            int(row[1].get("target_index", 10**9)),
            int(row[1].get("optimizer_step", 10**9)),
        )
    )
    return candidates


def _training_complete_and_queue_drained(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
) -> bool:
    """Return true only after the entire planned scaling run is evaluated."""

    run_root = _model_run_root(
        project_root=project_root,
        model_root=model_root,
        model_run=model_run,
    )
    manifest_path = run_root / "run_manifest.json"
    plan_path = run_root / "scaling_plan.json"
    if not manifest_path.exists() or not plan_path.exists():
        return False

    manifest = _read_json(manifest_path)
    if str(manifest.get("status")) != "passed":
        return False

    plan = _read_json(plan_path)
    target_count = int(plan.get("target_count") or 0)
    targets = list(plan.get("targets") or [])
    if target_count <= 0 or len(targets) < target_count:
        return False
    indices = {int(row.get("target_index", -1)) for row in targets}
    if indices != set(range(1, target_count + 1)):
        return False

    for row in targets:
        artifact = str(row.get("artifact") or "")
        if not artifact:
            return False
        if not _state_is_complete(
            project_root=project_root,
            model_run=model_run,
            artifact_name=artifact,
        ):
            return False
    return True


@contextmanager
def _try_claim(
    *,
    project_root: Path,
    model_run: str,
    artifact_name: str,
) -> Iterator[IO[str] | None]:
    """Try a non-blocking crash-safe POSIX claim for one checkpoint.

    The lock file is durable for observability, but the advisory lock itself is
    attached to the open descriptor and is automatically released if the worker
    exits or is killed. This avoids stale directory claims after EFabric job
    interruption while preventing two live workers from evaluating one artifact.
    """

    claim_root = project_root / "reports/scaling" / model_run / ".claims"
    claim_root.mkdir(parents=True, exist_ok=True)
    path = claim_root / f"{artifact_name}.lock"
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            yield None
            return
        handle.seek(0)
        handle.truncate()
        handle.write(
            json.dumps(
                {
                    "claimed_at_utc": utc_now(),
                    "hostname": socket.gethostname(),
                    "pid": os.getpid(),
                    "model_run": model_run,
                    "artifact": artifact_name,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())
        yield handle
    finally:
        if not handle.closed:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def _select_next_ready(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
) -> tuple[str, str, IO[str]] | None:
    for milestone, metadata in _ready_candidates(
        project_root=project_root,
        model_root=model_root,
        model_run=model_run,
    ):
        manager = _try_claim(
            project_root=project_root,
            model_run=model_run,
            artifact_name=milestone.name,
        )
        handle = manager.__enter__()
        if handle is None:
            manager.__exit__(None, None, None)
            continue
        # Keep the context manager alive on the file object until the evaluation
        # finishes, then release it explicitly.
        setattr(handle, "_seek_claim_manager", manager)
        if _state_is_complete(
            project_root=project_root,
            model_run=model_run,
            artifact_name=milestone.name,
        ):
            manager.__exit__(None, None, None)
            continue
        return milestone.name, str(metadata["evaluation_tier"]), handle
    return None


def _release_claim(handle: IO[str] | None) -> None:
    if handle is None:
        return
    manager = getattr(handle, "_seek_claim_manager", None)
    if manager is not None:
        manager.__exit__(None, None, None)


def _tier_for_explicit_artifact(
    *,
    project_root: Path,
    model_root: Path,
    model_run: str,
    artifact: str,
    requested_tier: str | None,
) -> str:
    if requested_tier is not None:
        return requested_tier
    candidate = _model_run_root(
        project_root=project_root,
        model_root=model_root,
        model_run=model_run,
    ) / "milestones" / artifact
    if candidate.is_dir():
        metadata = _milestone_metadata(candidate)
        if metadata is not None:
            return str(metadata["evaluation_tier"])
    return "full"


def _evaluate_selected(
    *,
    args: argparse.Namespace,
    project_root: Path,
    artifact: str,
    evaluation_tier: str,
    claim_handle: IO[str] | None,
) -> None:
    try:
        context = build_job_context(
            project_root=project_root,
            model_root=args.model_root,
            model_run=str(args.model_run),
            artifact=artifact,
            core_spec=args.core_spec,
            future_cohort_root=args.future_cohort_root,
            state_root=args.state_root,
            verify_hashes=not bool(args.skip_hash_verification),
            evaluation_tier=evaluation_tier,
        )
        seek_git_commit, seek_git_dirty = _git_provenance(project_root)
        context["identity"]["seek_git_commit"] = seek_git_commit
        context["identity"]["seek_git_dirty"] = seek_git_dirty

        print("=== SEEK SCALING CHECKPOINT EVALUATION JOB ===")
        print(f"Run:                    {context['model_run']}")
        print(f"Artifact:               {context['artifact'].name}")
        print(f"Artifact step:          {context['artifact'].step}")
        print(f"Evaluation tier:        {evaluation_tier.upper()}")
        print(f"Checkpoint:             {context['artifact'].path}")
        print(f"State:                  {context['paths']['state']}")
        print(f"SEEK git commit:        {seek_git_commit}")
        print(f"SEEK git dirty:         {seek_git_dirty}")
        print(f"vLLM Python:            {context['vllm_python']}")
        print(f"vLLM version:           {context['identity']['vllm_version']}")
        print(f"vLLM PyTorch:           {context['identity']['vllm_torch_version']}")
        print(f"Retain raw v1.1:        {bool(args.retain_raw)}")

        state = run_evaluation_job(
            context=context,
            retain_raw=bool(args.retain_raw),
            stop_after_stage=args.stop_after_stage,
            dry_run=bool(args.dry_run),
            evaluation_tier=evaluation_tier,
        )
        print("\n=== CHECKPOINT EVALUATION STATE ===")
        print(f"Status:                 {state.get('status')}")
        print(f"Completed stages:       {state.get('completed_stages')}")
        print(f"State:                  {context['paths']['state']}")
        if args.dry_run:
            print("Dry run only: no evaluation commands were executed.")
    finally:
        _release_claim(claim_handle)


def main() -> None:
    args = _parser().parse_args()
    project_root = args.project_root.resolve()
    if args.poll_seconds <= 0:
        raise SystemExit("--poll-seconds must be positive")

    queue_mode = bool(args.next_ready or args.watch)
    if queue_mode and args.evaluation_tier is not None:
        raise SystemExit("--evaluation-tier cannot be used with queue workers")
    if queue_mode and args.state_root is not None:
        raise SystemExit("--state-root cannot be used with queue workers")
    if args.watch and args.dry_run:
        raise SystemExit("--dry-run cannot be used with --watch")
    if args.watch and args.stop_after_stage is not None:
        raise SystemExit("--stop-after-stage cannot be used with --watch")

    if args.artifact is not None:
        artifact = str(args.artifact)
        evaluation_tier = _tier_for_explicit_artifact(
            project_root=project_root,
            model_root=args.model_root,
            model_run=str(args.model_run),
            artifact=artifact,
            requested_tier=args.evaluation_tier,
        )
        _evaluate_selected(
            args=args,
            project_root=project_root,
            artifact=artifact,
            evaluation_tier=evaluation_tier,
            claim_handle=None,
        )
        return

    while True:
        selection = _select_next_ready(
            project_root=project_root,
            model_root=args.model_root,
            model_run=str(args.model_run),
        )
        if selection is not None:
            artifact, evaluation_tier, claim_handle = selection
            print(
                f"Claimed next READY checkpoint: {artifact} ({evaluation_tier.upper()})",
                flush=True,
            )
            _evaluate_selected(
                args=args,
                project_root=project_root,
                artifact=artifact,
                evaluation_tier=evaluation_tier,
                claim_handle=claim_handle,
            )
            if args.next_ready:
                return
            continue

        if args.next_ready:
            print(f"No READY scaling checkpoints available for {args.model_run}.")
            return

        if _training_complete_and_queue_drained(
            project_root=project_root,
            model_root=args.model_root,
            model_run=str(args.model_run),
        ):
            print(
                f"Scaling evaluation queue drained for {args.model_run}; "
                "training passed and all planned checkpoints are COMPLETE.",
                flush=True,
            )
            return

        print(
            f"No claimable READY checkpoint for {args.model_run}; "
            f"polling again in {args.poll_seconds:g}s.",
            flush=True,
        )
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
