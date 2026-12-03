"""Progress and heartbeat reporting for long-running SEEK evaluations."""

from __future__ import annotations

import contextlib
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import IO, Iterator


def _duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "NA"
    value = int(round(seconds))
    hours, remainder = divmod(value, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


@dataclass(slots=True)
class ProgressReporter:
    """Human-readable status reporter with elapsed time, rate, ETA, and heartbeats.

    Heartbeats are emitted from a daemon thread so a single blocking I/O phase can
    still reassure the operator that the process is alive. Counted progress calls
    additionally report percentage, throughput, and an ETA based on average rate.
    """

    label: str
    heartbeat_seconds: float = 30.0
    stream: IO[str] = sys.stderr
    _started: float = field(default_factory=time.monotonic, init=False)
    _last_print: float = field(default_factory=lambda: 0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._started

    def reset(self, *, label: str | None = None) -> None:
        """Start a fresh counted-progress stage so rate/ETA are stage-local."""

        if label is not None:
            self.label = str(label)
        self._started = time.monotonic()
        self._last_print = 0.0

    def _emit(self, text: str) -> None:
        with self._lock:
            print(text, file=self.stream, flush=True)
            self._last_print = time.monotonic()

    def message(self, message: str, *, force: bool = True) -> None:
        if force:
            self._emit(f"{self.label}: {message}")

    def heartbeat(self, message: str, *, force: bool = False) -> None:
        """Emit a rate-limited liveness message for non-counted work.

        ``force=True`` is useful at phase boundaries where the caller wants an
        immediate status line.  Otherwise the reporter respects
        ``heartbeat_seconds`` so tight loops cannot flood the terminal.
        """

        now = time.monotonic()
        if not force and now - self._last_print < max(1.0, float(self.heartbeat_seconds)):
            return
        self._emit(f"{self.label}: {message}")

    def progress(
        self,
        completed: int,
        total: int,
        *,
        message: str | None = None,
        force: bool = False,
        work_completed: float | None = None,
        work_total: float | None = None,
        work_label: str = "weighted work",
    ) -> None:
        completed = int(completed)
        total = int(total)
        now = time.monotonic()
        if total <= 0:
            self.message(message or f"completed={completed}")
            return
        if not force and completed not in {0, total}:
            if now - self._last_print < max(1.0, float(self.heartbeat_seconds)):
                return
        elapsed = max(now - self._started, 1e-9)
        rate = completed / elapsed if completed > 0 else 0.0
        remaining = max(0, total - completed)
        eta = remaining / rate if rate > 0 else None
        eta_suffix = ""
        work_text = ""
        if work_completed is not None or work_total is not None:
            if work_completed is None or work_total is None:
                raise ValueError("work_completed and work_total must be supplied together")
            work_completed = float(work_completed)
            work_total = float(work_total)
            if work_total <= 0 or work_completed < 0:
                raise ValueError("weighted progress requires positive total and non-negative completed work")
            work_completed = min(work_completed, work_total)
            work_fraction = work_completed / work_total
            if work_fraction > 0:
                eta = elapsed * (1.0 - work_fraction) / work_fraction
            else:
                eta = None
            work_text = f", {work_label}={100.0 * work_fraction:.1f}%"
            eta_suffix = " (weighted)"
        percent = 100.0 * completed / total
        suffix = "" if message is None else f", {message}"
        self._emit(
            f"{self.label}: {completed:,}/{total:,} ({percent:.1f}%), "
            f"elapsed={_duration(elapsed)}, rate={rate:.2f}/s{work_text}, "
            f"ETA={_duration(eta)}{eta_suffix}{suffix}"
        )

    @contextlib.contextmanager
    def phase(self, message: str) -> Iterator[None]:
        """Report a blocking phase and emit periodic heartbeats until it returns."""

        phase_started = time.monotonic()
        stop = threading.Event()
        interval = max(1.0, float(self.heartbeat_seconds))

        def _heartbeat() -> None:
            # Do not print immediately; fast phases remain uncluttered.
            while not stop.wait(interval):
                elapsed = time.monotonic() - phase_started
                self._emit(
                    f"{self.label}: {message}... elapsed={_duration(elapsed)}"
                )

        thread = threading.Thread(target=_heartbeat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=min(1.0, interval))
        phase_elapsed = time.monotonic() - phase_started
        if phase_elapsed >= interval:
            self._emit(
                f"{self.label}: {message} complete, elapsed={_duration(phase_elapsed)}"
            )
