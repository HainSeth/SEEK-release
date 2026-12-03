"""Low-overhead wall-time and hardware-energy telemetry for SEEK evaluation.

The measurement layer is intentionally orthogonal to benchmark science. It
prefers cumulative hardware energy counters at phase boundaries. When an NVIDIA
GPU exposes power draw but not cumulative energy, SEEK integrates measured NVML
power samples in a low-frequency background thread. Missing CPU/GPU sources stay
unavailable; values are never inferred from TDP.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import platform
import re
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

FORMAT_VERSION = "seek-evaluation-runtime-telemetry-v1"
TELEMETRY_ROOT_ENV = "SEEK_EVAL_TELEMETRY_ROOT"
PARENT_STAGE_ENV = "SEEK_EVAL_TELEMETRY_PARENT_STAGE"
DEFAULT_GPU_POWER_SAMPLE_INTERVAL_SECONDS = 0.25

_NVML_SUCCESS = 0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-.")
    return value or "phase"


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _read_text(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


class _NvmlSession:
    """Tiny ctypes NVML binding that does not initialize CUDA."""

    def __init__(self) -> None:
        candidates = [
            ctypes.util.find_library("nvidia-ml"),
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
        ]
        library = None
        last_error: Exception | None = None
        for candidate in candidates:
            if not candidate:
                continue
            try:
                library = ctypes.CDLL(candidate)
                break
            except OSError as exc:
                last_error = exc
        if library is None:
            raise RuntimeError(
                "NVML library unavailable"
                + ("" if last_error is None else f": {last_error}")
            )
        self.lib = library
        self._closed = False

        init = getattr(self.lib, "nvmlInit_v2", None) or getattr(self.lib, "nvmlInit")
        init.restype = ctypes.c_int
        if int(init()) != _NVML_SUCCESS:
            raise RuntimeError("nvmlInit failed")

        count_fn = getattr(self.lib, "nvmlDeviceGetCount_v2", None) or getattr(
            self.lib, "nvmlDeviceGetCount"
        )
        count_fn.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        count_fn.restype = ctypes.c_int
        count = ctypes.c_uint()
        if int(count_fn(ctypes.byref(count))) != _NVML_SUCCESS:
            self.close()
            raise RuntimeError("nvmlDeviceGetCount failed")

        handle_fn = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
            self.lib, "nvmlDeviceGetHandleByIndex"
        )
        handle_fn.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        handle_fn.restype = ctypes.c_int
        self.handles: list[ctypes.c_void_p] = []
        for index in range(int(count.value)):
            handle = ctypes.c_void_p()
            if int(handle_fn(index, ctypes.byref(handle))) == _NVML_SUCCESS:
                self.handles.append(handle)

        self.energy_fn = getattr(self.lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if self.energy_fn is not None:
            self.energy_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
            self.energy_fn.restype = ctypes.c_int
        self.power_fn = getattr(self.lib, "nvmlDeviceGetPowerUsage", None)
        if self.power_fn is not None:
            self.power_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            self.power_fn.restype = ctypes.c_int

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        shutdown = getattr(self.lib, "nvmlShutdown", None)
        if shutdown is not None:
            try:
                shutdown()
            except Exception:
                pass

    def __enter__(self) -> "_NvmlSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def energy_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index, handle in enumerate(self.handles):
            energy_mj: float | None = None
            return_code: int | None = None
            if self.energy_fn is not None:
                value = ctypes.c_ulonglong()
                return_code = int(self.energy_fn(handle, ctypes.byref(value)))
                if return_code == _NVML_SUCCESS:
                    energy_mj = float(value.value)
            rows.append(
                {
                    "index": index,
                    "device_key": f"gpu-{index}",
                    "energy_millijoules": energy_mj,
                    "nvml_return_code": return_code,
                }
            )
        return rows

    def power_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index, handle in enumerate(self.handles):
            watts: float | None = None
            return_code: int | None = None
            if self.power_fn is not None:
                value = ctypes.c_uint()
                return_code = int(self.power_fn(handle, ctypes.byref(value)))
                if return_code == _NVML_SUCCESS:
                    watts = float(value.value) / 1000.0
            rows.append(
                {
                    "index": index,
                    "device_key": f"gpu-{index}",
                    "power_watts": watts,
                    "nvml_return_code": return_code,
                }
            )
        return rows


def gpu_energy_snapshot() -> dict[str, Any]:
    """Read cumulative NVIDIA energy directly through NVML when supported."""

    try:
        with _NvmlSession() as session:
            devices = session.energy_rows()
    except Exception as exc:
        return {
            "available": False,
            "method": "nvml-total-energy-counter",
            "error": f"{type(exc).__name__}: {exc}",
            "devices": [],
        }
    available = bool(devices) and any(
        row.get("energy_millijoules") is not None for row in devices
    )
    return {
        "available": available,
        "method": "nvml-total-energy-counter",
        "devices": devices,
    }


def gpu_power_snapshot() -> dict[str, Any]:
    """Read instantaneous NVIDIA device power through NVML."""

    try:
        with _NvmlSession() as session:
            devices = session.power_rows()
    except Exception as exc:
        return {
            "available": False,
            "method": "nvml-power-usage",
            "error": f"{type(exc).__name__}: {exc}",
            "devices": [],
        }
    available = bool(devices) and any(row.get("power_watts") is not None for row in devices)
    return {
        "available": available,
        "method": "nvml-power-usage",
        "devices": devices,
    }


def _powercap_domains() -> list[Path]:
    """Return non-overlapping Linux powercap domains with cumulative energy."""

    roots = [Path("/sys/class/powercap"), Path("/sys/devices/virtual/powercap")]
    candidates: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        try:
            energy_files = root.rglob("energy_uj")
        except OSError:
            continue
        for energy_path in energy_files:
            domain = energy_path.parent
            try:
                key = str(domain.resolve())
            except OSError:
                key = str(domain)
            candidates[key] = domain

    keys = set(candidates)
    selected: list[Path] = []
    for key, domain in sorted(candidates.items()):
        try:
            parent = domain.resolve().parent
        except OSError:
            parent = domain.parent
        nested = False
        while str(parent) not in {"/", "."}:
            if str(parent) in keys:
                nested = True
                break
            if parent.parent == parent:
                break
            parent = parent.parent
        if not nested:
            selected.append(domain)
    return selected


def cpu_energy_snapshot() -> dict[str, Any]:
    """Read cumulative Linux powercap package/domain counters when exposed."""

    domains: list[dict[str, Any]] = []
    for path in _powercap_domains():
        energy_text = _read_text(path / "energy_uj")
        if energy_text is None:
            continue
        try:
            energy_uj = float(energy_text)
        except ValueError:
            continue
        max_text = _read_text(path / "max_energy_range_uj")
        try:
            max_uj = None if max_text is None else float(max_text)
        except ValueError:
            max_uj = None
        try:
            domain_key = str(path.resolve())
        except OSError:
            domain_key = str(path)
        domains.append(
            {
                "domain": domain_key,
                "name": _read_text(path / "name") or path.name,
                "energy_microjoules": energy_uj,
                "max_energy_range_microjoules": max_uj,
            }
        )
    return {
        "available": bool(domains),
        "method": "linux-powercap-energy-counter",
        "domains": domains,
    }


def hardware_snapshot() -> dict[str, Any]:
    return {
        "captured_at_utc": utc_now(),
        "gpu": gpu_energy_snapshot(),
        "cpu": cpu_energy_snapshot(),
    }


def _gpu_delta(start: Mapping[str, Any], end: Mapping[str, Any]) -> dict[str, Any]:
    start_rows = {
        str(row.get("device_key") or row.get("uuid") or row.get("index")): row
        for row in start.get("devices", []) or []
    }
    rows: list[dict[str, Any]] = []
    total_j = 0.0
    measured = 0
    for row in end.get("devices", []) or []:
        key = str(row.get("device_key") or row.get("uuid") or row.get("index"))
        before = start_rows.get(key)
        start_mj = None if before is None else before.get("energy_millijoules")
        end_mj = row.get("energy_millijoules")
        delta_j: float | None = None
        if start_mj is not None and end_mj is not None:
            delta_mj = float(end_mj) - float(start_mj)
            if delta_mj >= 0:
                delta_j = delta_mj / 1000.0
                total_j += delta_j
                measured += 1
        rows.append(
            {
                "index": row.get("index"),
                "device_key": key,
                "energy_joules": delta_j,
            }
        )
    return {
        "available": measured > 0,
        "method": str(end.get("method") or start.get("method") or "unknown"),
        "measurement_kind": "cumulative_counter",
        "energy_joules": total_j if measured > 0 else None,
        "energy_kwh": total_j / 3_600_000.0 if measured > 0 else None,
        "devices": rows,
    }


def _counter_delta(start: float, end: float, maximum: float | None) -> float | None:
    delta = float(end) - float(start)
    if delta >= 0:
        return delta
    if maximum is not None and maximum > 0:
        return float(maximum) - float(start) + float(end)
    return None


def _cpu_delta(start: Mapping[str, Any], end: Mapping[str, Any]) -> dict[str, Any]:
    start_rows = {
        str(row.get("domain")): row
        for row in start.get("domains", []) or []
        if row.get("domain")
    }
    rows: list[dict[str, Any]] = []
    total_j = 0.0
    measured = 0
    for row in end.get("domains", []) or []:
        domain = str(row.get("domain") or "")
        before = start_rows.get(domain)
        delta_j: float | None = None
        if before is not None:
            delta_uj = _counter_delta(
                float(before["energy_microjoules"]),
                float(row["energy_microjoules"]),
                row.get("max_energy_range_microjoules")
                or before.get("max_energy_range_microjoules"),
            )
            if delta_uj is not None:
                delta_j = delta_uj / 1_000_000.0
                total_j += delta_j
                measured += 1
        rows.append(
            {
                "domain": domain,
                "name": row.get("name"),
                "energy_joules": delta_j,
            }
        )
    return {
        "available": measured > 0,
        "method": str(end.get("method") or start.get("method") or "unknown"),
        "measurement_kind": "cumulative_counter",
        "energy_joules": total_j if measured > 0 else None,
        "energy_kwh": total_j / 3_600_000.0 if measured > 0 else None,
        "domains": rows,
    }


def _interpolate_power(samples: Sequence[tuple[float, float]], when: float) -> float:
    if not samples:
        raise ValueError("samples must be non-empty")
    if when <= samples[0][0]:
        return float(samples[0][1])
    if when >= samples[-1][0]:
        return float(samples[-1][1])
    for left, right in zip(samples, samples[1:]):
        if left[0] <= when <= right[0]:
            width = right[0] - left[0]
            if width <= 0:
                return float(right[1])
            fraction = (when - left[0]) / width
            return float(left[1]) + fraction * (float(right[1]) - float(left[1]))
    return float(samples[-1][1])


def _integrate_power_samples(
    samples: Sequence[tuple[float, float]], *, start_time: float, end_time: float
) -> float | None:
    """Trapezoid-integrate measured watts over a monotonic time window."""

    if end_time <= start_time or not samples:
        return None
    ordered = sorted((float(t), float(w)) for t, w in samples)
    points: list[tuple[float, float]] = [
        (float(start_time), _interpolate_power(ordered, float(start_time)))
    ]
    points.extend((t, w) for t, w in ordered if start_time < t < end_time)
    points.append((float(end_time), _interpolate_power(ordered, float(end_time))))
    joules = 0.0
    for left, right in zip(points, points[1:]):
        dt = right[0] - left[0]
        if dt > 0:
            joules += dt * (left[1] + right[1]) / 2.0
    return joules


class _NvmlPowerSampler:
    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = float(interval_seconds)
        self.session = _NvmlSession()
        initial = self.session.power_rows()
        if not initial or not any(row.get("power_watts") is not None for row in initial):
            self.session.close()
            raise RuntimeError("NVML power usage unavailable")
        self.samples: dict[str, list[tuple[float, float]]] = {}
        self.metadata: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._append_rows(initial, time.perf_counter())

    def _append_rows(self, rows: Sequence[Mapping[str, Any]], captured: float) -> None:
        with self._lock:
            for row in rows:
                watts = row.get("power_watts")
                if watts is None:
                    continue
                key = str(row.get("device_key") or row.get("index"))
                self.samples.setdefault(key, []).append((float(captured), float(watts)))
                self.metadata[key] = {
                    "index": row.get("index"),
                    "device_key": key,
                }

    def _sample(self) -> None:
        self._append_rows(self.session.power_rows(), time.perf_counter())

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.interval_seconds):
                try:
                    self._sample()
                except Exception:
                    return

        self._thread = threading.Thread(
            target=loop,
            name="seek-nvml-power-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, start_time: float, end_time: float) -> dict[str, Any]:
        try:
            self._sample()
        except Exception:
            pass
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4.0))
        self.session.close()

        devices: list[dict[str, Any]] = []
        total_j = 0.0
        measured = 0
        with self._lock:
            snapshot = {key: list(values) for key, values in self.samples.items()}
        for key, samples in sorted(snapshot.items()):
            energy_j = _integrate_power_samples(
                samples, start_time=float(start_time), end_time=float(end_time)
            )
            powers = [value for _, value in samples]
            if energy_j is not None:
                total_j += float(energy_j)
                measured += 1
            row = {
                **self.metadata.get(key, {}),
                "energy_joules": energy_j,
                "sample_count": len(samples),
                "mean_sampled_power_watts": (
                    None if not powers else sum(powers) / len(powers)
                ),
                "minimum_sampled_power_watts": None if not powers else min(powers),
                "maximum_sampled_power_watts": None if not powers else max(powers),
            }
            devices.append(row)
        return {
            "available": measured > 0,
            "method": "nvml-power-trapezoid-integration",
            "measurement_kind": "sampled_power_integration",
            "sample_interval_seconds": float(self.interval_seconds),
            "energy_joules": total_j if measured > 0 else None,
            "energy_kwh": total_j / 3_600_000.0 if measured > 0 else None,
            "devices": devices,
        }


def energy_delta(
    start: Mapping[str, Any],
    end: Mapping[str, Any],
    *,
    sampled_gpu_energy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    gpu = _gpu_delta(start.get("gpu") or {}, end.get("gpu") or {})
    if gpu.get("energy_joules") is None and sampled_gpu_energy is not None:
        if sampled_gpu_energy.get("energy_joules") is not None:
            gpu = dict(sampled_gpu_energy)
    cpu = _cpu_delta(start.get("cpu") or {}, end.get("cpu") or {})
    measured = [
        float(value)
        for value in (gpu.get("energy_joules"), cpu.get("energy_joules"))
        if value is not None
    ]
    total_j = sum(measured) if measured else None
    return {
        "gpu": gpu,
        "cpu": cpu,
        "measured_energy_joules": total_j,
        "measured_energy_kwh": None if total_j is None else total_j / 3_600_000.0,
    }


def telemetry_root_from_env() -> Path | None:
    value = os.environ.get(TELEMETRY_ROOT_ENV)
    return None if not value else Path(value).resolve()


def record_path(
    *, telemetry_root: Path, scope: str, name: str, parent_stage: str | None = None
) -> Path:
    root = Path(telemetry_root).resolve() / "records"
    if scope == "subphase" and parent_stage:
        root = root / _safe_slug(parent_stage)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return root / f"{_safe_slug(scope)}__{_safe_slug(name)}__{stamp}.json"


def make_record(
    *,
    name: str,
    scope: str,
    started_at_utc: str,
    completed_at_utc: str,
    wall_seconds: float,
    start_snapshot: Mapping[str, Any],
    end_snapshot: Mapping[str, Any],
    status: str,
    parent_stage: str | None = None,
    category: str | None = None,
    backend: str | None = None,
    work: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    sampled_gpu_energy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    energy = energy_delta(
        start_snapshot,
        end_snapshot,
        sampled_gpu_energy=sampled_gpu_energy,
    )
    total_j = energy.get("measured_energy_joules")
    return {
        "format_version": FORMAT_VERSION,
        "scope": str(scope),
        "name": str(name),
        "parent_stage": parent_stage,
        "category": category,
        "backend": backend,
        "status": str(status),
        "started_at_utc": started_at_utc,
        "completed_at_utc": completed_at_utc,
        "wall_seconds": float(wall_seconds),
        "energy": energy,
        "average_measured_power_watts": (
            None
            if total_j is None or wall_seconds <= 0
            else float(total_j) / float(wall_seconds)
        ),
        "work": dict(work or {}),
        "extra": dict(extra or {}),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
    }


@dataclass
class PhaseMeasurement:
    name: str
    scope: str = "subphase"
    category: str | None = None
    backend: str | None = None
    parent_stage: str | None = None
    telemetry_root: Path | None = None
    work: Mapping[str, Any] | None = None
    extra: Mapping[str, Any] | None = None
    gpu_power_sample_interval_seconds: float = DEFAULT_GPU_POWER_SAMPLE_INTERVAL_SECONDS
    record: dict[str, Any] | None = None


@contextmanager
def measure_phase(measurement: PhaseMeasurement) -> Iterator[PhaseMeasurement]:
    root = measurement.telemetry_root or telemetry_root_from_env()
    parent = measurement.parent_stage or os.environ.get(PARENT_STAGE_ENV)
    start_snapshot = hardware_snapshot()

    sampler: _NvmlPowerSampler | None = None
    if not bool((start_snapshot.get("gpu") or {}).get("available")):
        try:
            sampler = _NvmlPowerSampler(
                float(measurement.gpu_power_sample_interval_seconds)
            )
            sampler.start()
        except Exception:
            sampler = None

    started_at = utc_now()
    started = time.perf_counter()
    status = "passed"
    ended = started
    try:
        yield measurement
    except BaseException:
        status = "failed"
        raise
    finally:
        ended = time.perf_counter()
        sampled_gpu_energy = None
        if sampler is not None:
            sampled_gpu_energy = sampler.stop(start_time=started, end_time=ended)
        end_snapshot = hardware_snapshot()
        record = make_record(
            name=measurement.name,
            scope=measurement.scope,
            parent_stage=parent,
            category=measurement.category,
            backend=measurement.backend,
            started_at_utc=started_at,
            completed_at_utc=utc_now(),
            wall_seconds=ended - started,
            start_snapshot=start_snapshot,
            end_snapshot=end_snapshot,
            status=status,
            work=measurement.work,
            extra=measurement.extra,
            sampled_gpu_energy=sampled_gpu_energy,
        )
        measurement.record = record
        if root is not None:
            _atomic_json(
                record_path(
                    telemetry_root=root,
                    scope=measurement.scope,
                    name=measurement.name,
                    parent_stage=parent,
                ),
                record,
            )


def probe_hardware_energy() -> dict[str, Any]:
    """Return direct-counter and power-sampling capability on the current host."""

    snap = hardware_snapshot()
    power = gpu_power_snapshot()
    return {
        "format_version": FORMAT_VERSION,
        "captured_at_utc": snap["captured_at_utc"],
        "gpu": snap["gpu"],
        "gpu_power": power,
        "cpu": snap["cpu"],
        "gpu_measurement_policy": (
            "Prefer NVML cumulative energy; if unavailable and NVML power usage is "
            "available, integrate measured power at phase boundaries/background samples."
        ),
    }
