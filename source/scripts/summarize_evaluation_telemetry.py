#!/usr/bin/env python3
"""Aggregate SEEK evaluation telemetry records into scientific/runtime summaries."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.evaluation.runtime_telemetry import FORMAT_VERSION

SUMMARY_FORMAT_VERSION = "seek-evaluation-runtime-telemetry-summary-v1"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--telemetry-root", type=Path, required=True)
    p.add_argument("--output-json", type=Path)
    p.add_argument("--output-csv", type=Path)
    return p


def _load_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((root / "records").rglob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            continue
        if value.get("format_version") != FORMAT_VERSION:
            continue
        value = dict(value)
        value["record_path"] = str(path.resolve())
        records.append(value)
    return records


def _energy_value(row: dict[str, Any], device: str) -> float | None:
    energy = row.get("energy") or {}
    value = (energy.get(device) or {}).get("energy_joules")
    return None if value is None else float(value)


def _total_measured(row: dict[str, Any]) -> float | None:
    value = (row.get("energy") or {}).get("measured_energy_joules")
    return None if value is None else float(value)


def _latest_passed_suite_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in records:
        if row.get("scope") != "suite_stage" or row.get("status") != "passed":
            continue
        name = str(row.get("name"))
        if name not in latest or str(row.get("completed_at_utc")) > str(
            latest[name].get("completed_at_utc")
        ):
            latest[name] = row
    return sorted(latest.values(), key=lambda row: str(row.get("started_at_utc")))


def _sum_optional(values: Iterable[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) if present else None


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gpu_j = _sum_optional(_energy_value(row, "gpu") for row in rows)
    cpu_j = _sum_optional(_energy_value(row, "cpu") for row in rows)
    total_j = _sum_optional(_total_measured(row) for row in rows)
    wall = sum(float(row.get("wall_seconds") or 0.0) for row in rows)
    gpu_methods = sorted(
        {
            str(((row.get("energy") or {}).get("gpu") or {}).get("method"))
            for row in rows
            if ((row.get("energy") or {}).get("gpu") or {}).get("energy_joules")
            is not None
        }
    )
    gpu_kinds = sorted(
        {
            str(((row.get("energy") or {}).get("gpu") or {}).get("measurement_kind"))
            for row in rows
            if ((row.get("energy") or {}).get("gpu") or {}).get("energy_joules")
            is not None
        }
    )
    return {
        "records": len(rows),
        "wall_seconds": wall,
        "gpu_energy_joules": gpu_j,
        "cpu_energy_joules": cpu_j,
        "measured_energy_joules": total_j,
        "measured_energy_kwh": None if total_j is None else total_j / 3_600_000.0,
        "average_measured_power_watts": (
            None if total_j is None or wall <= 0 else total_j / wall
        ),
        "gpu_energy_methods": gpu_methods,
        "gpu_measurement_kinds": gpu_kinds,
    }


def _row_for_csv(row: dict[str, Any]) -> dict[str, Any]:
    energy = row.get("energy") or {}
    gpu = energy.get("gpu") or {}
    gpu_devices = gpu.get("devices") or []
    sample_counts = [
        int(device.get("sample_count") or 0)
        for device in gpu_devices
        if device.get("sample_count") is not None
    ]
    return {
        "scope": row.get("scope"),
        "parent_stage": row.get("parent_stage"),
        "name": row.get("name"),
        "category": row.get("category"),
        "backend": row.get("backend"),
        "status": row.get("status"),
        "started_at_utc": row.get("started_at_utc"),
        "completed_at_utc": row.get("completed_at_utc"),
        "wall_seconds": row.get("wall_seconds"),
        "gpu_energy_joules": gpu.get("energy_joules"),
        "gpu_energy_method": gpu.get("method"),
        "gpu_measurement_kind": gpu.get("measurement_kind"),
        "gpu_power_sample_interval_seconds": gpu.get("sample_interval_seconds"),
        "gpu_power_sample_count_total": sum(sample_counts) if sample_counts else None,
        "cpu_energy_joules": (energy.get("cpu") or {}).get("energy_joules"),
        "cpu_energy_method": (energy.get("cpu") or {}).get("method"),
        "measured_energy_joules": energy.get("measured_energy_joules"),
        "measured_energy_kwh": energy.get("measured_energy_kwh"),
        "average_measured_power_watts": row.get("average_measured_power_watts"),
        "record_path": row.get("record_path"),
    }


def summarize(root: Path) -> dict[str, Any]:
    records = _load_records(root)
    suite = _latest_passed_suite_records(records)
    subphases = [
        row
        for row in records
        if row.get("scope") == "subphase" and row.get("status") == "passed"
    ]

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in suite:
        by_category[str(row.get("category") or "uncategorized")].append(row)

    return {
        "format_version": SUMMARY_FORMAT_VERSION,
        "telemetry_record_format_version": FORMAT_VERSION,
        "telemetry_root": str(root.resolve()),
        "accounting_note": (
            "Checkpoint totals sum latest passed suite_stage records only. "
            "Subphase records overlap their parent suite stages and are reported "
            "for decomposition, not added to checkpoint totals."
        ),
        "checkpoint_total": _aggregate_group(suite),
        "suite_stage_count": len(suite),
        "suite_stages": [_row_for_csv(row) for row in suite],
        "category_totals": {
            key: _aggregate_group(value) for key, value in sorted(by_category.items())
        },
        "subphase_count": len(subphases),
        "subphases": [_row_for_csv(row) for row in subphases],
        "measurement_availability": {
            "gpu_energy_records": sum(
                _energy_value(row, "gpu") is not None for row in suite
            ),
            "cpu_energy_records": sum(
                _energy_value(row, "cpu") is not None for row in suite
            ),
        },
    }


def main() -> None:
    args = _parser().parse_args()
    root = args.telemetry_root.resolve()
    summary = summarize(root)
    output_json = (
        args.output_json.resolve()
        if args.output_json is not None
        else root / "runtime_telemetry_summary.json"
    )
    output_csv = (
        args.output_csv.resolve()
        if args.output_csv is not None
        else root / "runtime_telemetry_records.csv"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    rows = [*summary["suite_stages"], *summary["subphases"]]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = list(_row_for_csv({}).keys())
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    total = summary["checkpoint_total"]
    print("=== SEEK EVALUATION RUNTIME TELEMETRY ===")
    print(f"Suite stages:       {summary['suite_stage_count']}")
    print(f"Subphases:          {summary['subphase_count']}")
    print(f"Wall time:          {float(total['wall_seconds']):.3f}s")
    print(
        "GPU energy:         "
        + (
            "N/A"
            if total["gpu_energy_joules"] is None
            else f"{float(total['gpu_energy_joules']):,.1f} J"
        )
    )
    if total.get("gpu_energy_methods"):
        print(f"GPU method:         {', '.join(total['gpu_energy_methods'])}")
    print(
        "CPU energy:         "
        + (
            "N/A"
            if total["cpu_energy_joules"] is None
            else f"{float(total['cpu_energy_joules']):,.1f} J"
        )
    )
    print(f"JSON:               {output_json}")
    print(f"CSV:                {output_csv}")


if __name__ == "__main__":
    main()
