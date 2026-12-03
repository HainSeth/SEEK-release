#!/usr/bin/env python3
"""Build complete SEEK MEDS datasets from aligned Parquet tables.

A successful invocation performs the entire MEDS step:

1. prepare aligned event inputs;
2. run MEDS-Extract;
3. validate exact row and subject accounting;
4. publish a clean MEDS root containing only ``data/`` and ``metadata/``;
5. write preparation, validation, and build reports.

No separate validation command is required after a normal build.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    src_root = Path(__file__).resolve().parents[2]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

from seek.meds import DEFAULT_DATASET_VERSION
from seek.meds.prepare_inputs import PROJECT_ROOT, _prepare_size
from seek.meds.validate_meds import validate_dataset

LOGGER = logging.getLogger(__name__)


def _staging_root(project_root: Path, size: str) -> Path:
    return project_root / "data" / "interim" / "meds_staging" / size


def _extract_work_root(project_root: Path, size: str) -> Path:
    return _staging_root(project_root, size) / "extract"


def _meds_output_root(project_root: Path, size: str) -> Path:
    return project_root / "data" / "interim" / "meds" / size


def _canonical_sort_columns(columns: set[str]) -> list[str]:
    ordered = ["subject_id", "time"]
    for column in ("event_priority", "source_table", "source_row_id", "code"):
        if column in columns:
            ordered.append(column)
    return ordered


def _build_extract_command(
    *,
    executable: str,
    input_dir: Path,
    output_dir: Path,
    event_config: Path,
    dataset_name: str,
    dataset_version: str,
) -> list[str]:
    return [
        executable,
        "pkg://MEDS_extract.configs._extract.yaml",
        "--overrides",
        f"input_dir={input_dir}",
        f"output_dir={output_dir}",
        f"event_conversion_config_fp={event_config}",
        f"dataset.name={dataset_name}",
        f"dataset.version={dataset_version}",
    ]


def _run_extract(
    *,
    input_dir: Path,
    output_dir: Path,
    event_config: Path,
    dataset_name: str,
    dataset_version: str,
) -> None:
    executable = shutil.which("MEDS_transform-pipeline")
    if executable is None:
        raise RuntimeError(
            "MEDS_transform-pipeline was not found on PATH. Install MEDS-Extract "
            "and MEDS-Transforms in the active environment."
        )
    command = _build_extract_command(
        executable=executable,
        input_dir=input_dir,
        output_dir=output_dir,
        event_config=event_config,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
    )
    LOGGER.info("Running MEDS-Extract for %s", dataset_name)
    LOGGER.debug("Command: %s", " ".join(command))
    subprocess.run(command, check=True)


def _publish_clean_meds_root(work_root: Path, final_root: Path) -> None:
    """Publish only the canonical MEDS ``data`` and ``metadata`` directories."""
    source_data = work_root / "data"
    source_metadata = work_root / "metadata"
    if not source_data.exists() or not source_metadata.exists():
        raise FileNotFoundError(
            f"MEDS-Extract did not produce canonical data/metadata under {work_root}"
        )

    temporary_root = final_root.with_name(f".{final_root.name}.publishing")
    if temporary_root.exists():
        shutil.rmtree(temporary_root)
    temporary_root.mkdir(parents=True)
    shutil.copytree(source_data, temporary_root / "data")
    shutil.copytree(source_metadata, temporary_root / "metadata")

    if final_root.exists():
        shutil.rmtree(final_root)
    os.replace(temporary_root, final_root)


def _build_size(
    size: str,
    *,
    project_root: Path,
    force: bool,
    skip_prepare: bool,
    dataset_version: str,
) -> dict[str, Any]:
    project_root = project_root.resolve()
    staging_root = _staging_root(project_root, size)
    input_dir = staging_root / "input"
    work_root = _extract_work_root(project_root, size)
    final_root = _meds_output_root(project_root, size)
    event_config = project_root / "config" / "meds" / "event_config.yaml"
    report_dir = project_root / "reports" / "meds" / size

    if not skip_prepare:
        _prepare_size(size, force=force, project_root=project_root)
    elif not input_dir.exists():
        raise FileNotFoundError(f"Prepared MEDS inputs do not exist: {input_dir}")

    if not event_config.exists():
        raise FileNotFoundError(f"Missing MEDS event configuration: {event_config}")

    if final_root.exists():
        if not force:
            raise FileExistsError(
                f"MEDS output already exists: {final_root}. Use --force to replace it."
            )
        shutil.rmtree(final_root)
    if work_root.exists():
        if not force:
            raise FileExistsError(
                f"MEDS-Extract work directory already exists: {work_root}. Use --force to replace it."
            )
        shutil.rmtree(work_root)

    _run_extract(
        input_dir=input_dir,
        output_dir=work_root,
        event_config=event_config,
        dataset_name=f"SEEK-Synthea-{size}",
        dataset_version=dataset_version,
    )

    # Validate the complete MEDS-Extract output before publishing anything to the
    # canonical MEDS location. A failed validation leaves the extract cache in
    # place for diagnosis and guarantees that no incomplete canonical dataset exists.
    try:
        validation = validate_dataset(
            work_root,
            staging_root=staging_root,
            report_dir=None,
        )
        _publish_clean_meds_root(work_root, final_root)
    except Exception:
        shutil.rmtree(final_root, ignore_errors=True)
        raise

    # Record the canonical published location only after publication succeeds.
    validation["meds_root"] = str(final_root.resolve())
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "validation.json").write_text(
        json.dumps(validation, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    # The MEDS-Extract stage cache is disposable. Keep input/support maps but remove
    # internal pipeline stages after a successful, validated publication.
    shutil.rmtree(work_root)

    result = {
        "status": "passed",
        "size": size,
        "dataset_version": dataset_version,
        "dataset_root": str(final_root.relative_to(project_root)),
        "subject_count": validation["subject_count"],
        "event_count": validation["event_count"],
        "shard_count": validation["shard_count"],
        "observed_code_count": validation["observed_code_count"],
        "code_metadata_count": validation["metadata_code_count"],
        "code_metadata_coverage": validation["metadata_code_coverage"],
        "split_subject_counts": validation["split_subject_counts"],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "build.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    LOGGER.info(
        "Built and validated %s: %s subjects, %s events, %s shards",
        size,
        f"{result['subject_count']:,}",
        f"{result['event_count']:,}",
        result["shard_count"],
    )
    LOGGER.info("Output: %s", final_root)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SEEK MEDS datasets from aligned Parquet tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run",
        help="Prepare, extract, validate, and publish one or more MEDS datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_parser.add_argument(
        "--sizes",
        nargs="+",
        required=True,
        choices=("small", "full"),
    )
    run_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    run_parser.add_argument(
        "--dataset-version",
        default=DEFAULT_DATASET_VERSION,
        help="Version recorded in MEDS metadata/dataset.json.",
    )
    run_parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Reuse existing data/interim/meds_staging/<size>/input files.",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing staging, work, and MEDS outputs.",
    )
    run_parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    for size in args.sizes:
        _build_size(
            size,
            project_root=args.project_root,
            force=args.force,
            skip_prepare=args.skip_prepare,
            dataset_version=args.dataset_version,
        )


if __name__ == "__main__":
    main()
