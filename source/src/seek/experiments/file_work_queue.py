"""Crash-safe filesystem claims for elastic SEEK experiment workers.

The queue deliberately separates logical work units from physical workers. A
producer can define many deterministic work IDs, then any number of workers can
join later and attempt to claim unfinished IDs. Claims use POSIX advisory file
locks, so a live worker excludes other live workers and the claim is released
automatically if the process exits or is killed.

All workers must see the same filesystem and that filesystem must propagate
``flock`` semantics across hosts. EFabric deployments should qualify that
property before relying on cross-workspace claims.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import socket
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, IO, Iterator, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def claim_filename(work_id: str) -> str:
    """Return a bounded, collision-resistant lock filename for one work ID."""
    value = str(work_id)
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]
    readable = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in value)
    readable = readable.strip("-.")[:80] or "work"
    return f"{readable}-{digest}.lock"


@dataclass(frozen=True)
class WorkClaim:
    """Metadata for one currently held work claim."""

    work_id: str
    lock_path: Path
    claimed_at_utc: str
    hostname: str
    pid: int


@contextmanager
def try_claim_work(
    *,
    claim_root: Path,
    work_id: str,
    metadata: Mapping[str, Any] | None = None,
) -> Iterator[WorkClaim | None]:
    """Attempt a non-blocking claim and release it when the context exits.

    The lock file itself is intentionally durable for observability. Ownership
    is attached to the open descriptor, not to file existence, so an abandoned
    file does not create a stale claim after worker failure.
    """

    root = Path(claim_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / claim_filename(str(work_id))
    handle: IO[str] = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            yield None
            return

        claimed_at = utc_now()
        claim = WorkClaim(
            work_id=str(work_id),
            lock_path=path,
            claimed_at_utc=claimed_at,
            hostname=socket.gethostname(),
            pid=os.getpid(),
        )
        payload: dict[str, Any] = {
            "work_id": claim.work_id,
            "claimed_at_utc": claim.claimed_at_utc,
            "hostname": claim.hostname,
            "pid": claim.pid,
        }
        if metadata:
            payload["metadata"] = dict(metadata)
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        yield claim
    finally:
        if not handle.closed:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
