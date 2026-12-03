#!/usr/bin/env python3
"""Inventory a SEEK checkout, package reviewed individual files, and verify bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile

MANIFEST = "seek-release-manifest.json"
VERSION = re.compile(r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
REVISION = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
CHUNK = 8 * 1024 * 1024
MEDS_COLUMNS = {
    "meds-events": (
        "subject_id", "time", "code", "numeric_value", "unit", "quantile_group_key",
        "event_priority", "encounter_id", "source_row_id", "event_family", "source_table",
        "timestamp_basis",
    ),
    "meds-codes": ("code",),
    "meds-splits": ("subject_id", "split"),
}
INVENTORY_ROOTS = ("data", "models", "reports", "benchmarks", "synthea")
TOKENIZER_FILES = (
    "tokenizer_manifest.json", "vocabulary.parquet", "lab_quantiles.parquet",
    "retained_codes.parquet", "age_start_coverage.parquet",
)


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(path, *, copy_to=None, git_blob=False):
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        hasher = hashlib.sha1() if git_blob else hashlib.sha256()
        if git_blob:
            hasher.update(f"blob {before.st_size}\0".encode())
        while chunk := source.read(CHUNK):
            hasher.update(chunk)
            if copy_to is not None:
                copy_to.write(chunk)
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed while reading: {path}")
    return hasher.hexdigest()


def new_file(path, data):
    """Publish an entire new small file atomically, without replacing an existing file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            temporary.write(data)
            temporary.flush()
            os.link(temporary.name, path)
        finally:
            os.unlink(temporary.name)


def package_path(value):
    if not isinstance(value, str) or not value or value != PurePosixPath(value).as_posix():
        raise ValueError(f"Expected a normalized relative file path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part.startswith(".") for part in path.parts) or not path.parts:
        raise ValueError(f"Disallowed path: {value}")
    if any(c in value for c in "*?[]\\") or any(ord(c) < 32 for c in value):
        raise ValueError(f"Expected a literal file path: {value!r}")
    for part in path.parts:
        lower = part.lower()
        if lower in {"resources", "crosswalks", "mappings", "athena", "meds_staging", "emr_aligned", "private-reference",
                     "synthea", "synthea_parquet", "raw", "emr", "id_maps"} or any(
            term in lower for term in ("snomedct_", "refset_extendedmap", "crosswalk", "concept_relationship", "_overrides.", ".rrf")
        ):
            raise ValueError(f"Mapping or staging input cannot be packaged: {value}")
    return path


def source_file(root, value):
    path = root / package_path(value)
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a regular file with no symlink components: {path}")
    return path


def fail_walk(error):
    raise error


def inventory(args):
    root = args.checkout.resolve(strict=True)
    output = args.output.absolute()
    directories = [root / name for name in INVENTORY_ROOTS]
    directories.extend(path.absolute() for path in args.extra_root)
    if any(output.resolve().is_relative_to(p.resolve()) for p in directories):
        raise ValueError("Put the private inventory outside the trees being inventoried")

    def git(*arguments):
        result = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True)
        return result.stdout.rstrip() if result.returncode == 0 else None

    with tempfile.NamedTemporaryFile(dir=output.parent, mode="w", delete=False) as handle:
        def record(**fields):
            handle.write(json.dumps(fields, ensure_ascii=False) + "\n")

        try:
            record(kind="checkout", checkout=str(root), head=git("rev-parse", "HEAD"),
                   branch=git("branch", "--show-current"), status=git("status", "--short", "--untracked-files=normal"))
            for folder in directories:
                # An explicitly mounted tree may be a symlink at its root. Identify the
                # real location privately and never follow arbitrary nested links.
                record(kind="tree", path=str(folder), present=folder.is_dir(), resolved=str(folder.resolve()))
                if not folder.is_dir():
                    continue
                for current, dirs, files in os.walk(folder.resolve(), onerror=fail_walk):
                    dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                    for name in sorted(files + [d for d in dirs if (Path(current) / d).is_symlink()]):
                        if name.startswith("."):
                            continue
                        path = Path(current) / name
                        info = path.lstat()
                        record(kind="file" if stat.S_ISREG(info.st_mode) else "skipped",
                               tree=str(folder), path=str(path.relative_to(folder.resolve())),
                               bytes=info.st_size, mtime_ns=info.st_mtime_ns)
            handle.flush()
            os.link(handle.name, output)
        finally:
            os.unlink(handle.name)
    print(output)


def validate_metadata(plan):
    if not VERSION.fullmatch(str(plan["release"])) or not COMPONENT.fullmatch(str(plan["component"])):
        raise ValueError("Expected a release such as v0.0.0 and a component identifier")
    producer = plan["producer_commit"]
    if producer is not None and not REVISION.fullmatch(str(producer)):
        raise ValueError("Use an exact producer commit, or null when unknown")
    if not isinstance(plan["parents"], dict) or any(
        not COMPONENT.fullmatch(k) or not DIGEST.fullmatch(str(v)) for k, v in plan["parents"].items()
    ):
        raise ValueError("Parent bundle identities must be named SHA-256 digests")
    if not isinstance(plan["files"], list) or not plan["files"]:
        raise ValueError("Empty file selection")
    targets = set()
    for entry in plan["files"]:
        name = str(package_path(entry["path"]))
        if name in targets or name == MANIFEST:
            raise ValueError(f"Duplicate or reserved public path: {name}")
        targets.add(name)


def selected_files(args):
    """Pin a reviewed source, benchmark or results file list to the exact selected bytes."""
    root = args.source_root.resolve(strict=True)
    files = []
    for number, line in enumerate(args.selection.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) not in {1, 2}:
            raise ValueError(f"Expected SOURCE or SOURCE<TAB>DESTINATION on selection line {number}")
        path = source_file(root, fields[0])
        files.append({"source": fields[0], "path": fields[-1], "sha256": digest(path)})
    plan = {"release": args.release, "component": args.component, "producer_commit": args.producer_commit,
            "parents": {}, "files": files}
    validate_metadata(plan)
    new_file(args.output, encode(plan))
    print(args.output)


def batch_entries(root, args, entries, add):
    """Read the finalized 90/10 population, MEDS receipts and fitted tokenizer in place."""
    import pyarrow.parquet as pq

    lock_file = source_file(root, "population/cohort.lock.json")
    lock = json.loads(lock_file.read_text())
    counts = lock["split_counts"]
    if (lock["release"] != "v0.1.0" or set(counts) != {"train", "held_out"} or
            sum(counts.values()) != lock["selected"] or counts["held_out"] != (lock["selected"] + 5) // 10 or
            lock["selected"] != lock["target_eligible"]):
        raise ValueError("Expected a completed v0.1.0 90/10 population lock")
    tokenized = "data/processed/tokenized/full/metadata"
    token_file = source_file(root, f"{tokenized}/tokenizer_manifest.json")
    token_hash = digest(token_file)
    manifest = json.loads(token_file.read_text())
    if (manifest["release"] != args.release or manifest["fit_split"] != "train" or
            manifest["fit_subjects"] != counts["train"] or manifest["population_sha256"] != digest(lock_file)):
        raise ValueError("Fitted tokenizer does not match the selected training population")
    for name in TOKENIZER_FILES:
        add(f"{tokenized}/{name}", f"tokenizer/{name}")
        entries[-1]["sha256"] = token_hash if name == token_file.name else manifest["artifacts"][name]

    sample = args.command == "plan-sample"
    if not sample and args.size != "full":
        raise ValueError("The scaled dataset uses --size full. Use plan-sample for a training excerpt.")
    remaining = args.patients if sample else 0
    if sample and not 1 <= remaining <= 1000:
        raise ValueError("The example supports 1 to 1000 training patients")
    subjects = []
    codes = []
    for desc in lock["batches"]:
        batch_name = f"{desc['batch_id']:06d}"
        batch = f"meds-batches/{batch_name}"
        receipt_path = source_file(root, f"{batch}/build.json")
        receipt = json.loads(receipt_path.read_text())
        if (receipt["parents"]["batch_sha256"] != desc["manifest_sha256"] or
                receipt["parents"]["split_sha256"] != desc["split_sha256"] or
                receipt["subjects"] != desc["selected"]):
            raise ValueError(f"MEDS batch differs from locked population: {batch_name}")
        if sample:
            encoded = f"encoded-batches/{batch_name}"
            receipt_encoded = json.loads(source_file(root, f"{encoded}/receipt.json").read_text())
            if (receipt_encoded["parents"]["meds"] != digest(receipt_path) or
                    receipt_encoded["parents"]["tokenizer"] != token_hash):
                raise ValueError(f"Encoded sample batch differs from fitted tokenizer: {batch_name}")
            for name, sha in sorted(receipt_encoded["files"].items()):
                if not name.startswith("data/train/") or not name.endswith(".parquet"):
                    continue
                path = source_file(root, f"{encoded}/{name}")
                row_count = pq.ParquetFile(path).metadata.num_rows
                if row_count:
                    add(f"{encoded}/{name}", f"examples/train/{batch_name}-{path.name}", "tokenized-excerpt")
                    entries[-1].update(rows=min(remaining, row_count), sha256=sha)
                    remaining -= entries[-1]["rows"]
                    if not remaining:
                        break
            if not remaining:
                break
        else:
            for name, sha in sorted(receipt["files"].items()):
                source = f"{batch}/meds/{name}"
                if name.startswith("data/"):
                    parts = PurePosixPath(name).parts
                    if len(parts) != 3 or parts[1] not in counts or not name.endswith(".parquet"):
                        raise ValueError(f"Unexpected scaled MEDS data shard: {name}")
                    add(source, f"data/{parts[1]}/{batch_name}-{parts[2]}", "meds-events")
                    entries[-1]["sha256"] = sha
            def metadata(name):
                path = f"metadata/{name}"
                source = f"{batch}/meds/{path}"
                source_file(root, source)
                return {"source": source, "sha256": receipt["files"][path]}
            codes.append(metadata("codes.parquet"))
            subjects.append(metadata("subject_splits.parquet"))
            if len(codes) == 1:
                descriptor = metadata("dataset.json")
                add(descriptor["source"], "metadata/dataset.json")
                entries[-1]["sha256"] = descriptor["sha256"]
    if remaining:
        raise ValueError("Insufficient encoded training patients in locked batches")
    if not sample:
        if not codes:
            raise ValueError("No MEDS batches selected")
        entries.extend([
            {"path": "metadata/codes.parquet", "projection": "union-codes", "sources": codes},
            {"path": "metadata/subject_splits.parquet", "projection": "join-splits", "sources": subjects,
             "split_counts": counts},
        ])
    return "sample-dataset" if sample else "dataset"


def combined_source_digest(root, entry):
    hashes = []
    for item in entry["sources"]:
        observed = digest(source_file(root, item["source"]))
        if observed != item["sha256"]:
            raise ValueError(f"Changed MEDS batch metadata: {item['source']}")
        hashes.append(observed)
    return hashlib.sha256(encode(hashes)).hexdigest()


def combine_metadata(root, entry, target):
    from collections import Counter
    import pyarrow as pa
    import pyarrow.parquet as pq
    name = entry["projection"]
    allowed = {"union-codes": "metadata/codes.parquet", "join-splits": "metadata/subject_splits.parquet"}
    if (allowed.get(name) != entry["path"] or not entry["sources"] or
            len({item["source"] for item in entry["sources"]}) != len(entry["sources"])):
        raise ValueError("Malformed multi-batch metadata selection")
    source_digest = combined_source_digest(root, entry)
    if name == "union-codes":
        values = set()
        for item in entry["sources"]:
            path = source_file(root, item["source"])
            for b in pq.ParquetFile(path).iter_batches(columns=["code"]):
                values.update(b.column("code").to_pylist())
        if not values or not all(isinstance(v, str) for v in values):
            raise ValueError("Invalid model-facing MEDS code metadata")
        pq.write_table(pa.table({"code": sorted(values)}), target, compression="zstd")
        rows = len(values)
    else:
        counts = Counter()
        schema = pa.schema([("subject_id", pa.int64()), ("split", pa.string())])
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            for item in entry["sources"]:
                path = source_file(root, item["source"])
                for b in pq.ParquetFile(path).iter_batches(columns=schema.names):
                    clean = pa.RecordBatch.from_arrays([b.column(n).cast(schema.field(n).type) for n in schema.names],
                                                       schema=schema)
                    if any(col.null_count for col in clean.columns):
                        raise ValueError("Null subject ID or split in scaled partition table")
                    counts.update(dict((row["values"], row["counts"]) for row in clean.column("split").value_counts().to_pylist()))
                    writer.write_batch(clean)
        if dict(counts) != {key: val for key, val in entry["split_counts"].items() if val}:
            raise ValueError("Combined split counts differ from the locked cohort")
        rows = sum(counts.values())
    return {"path": entry["path"], "sha256": digest(target), "bytes": target.stat().st_size,
            "projection": name, "source_sha256": source_digest, "source_files": len(entry["sources"]), "rows": rows}


def draft(args):
    root = args.source_root.resolve(strict=True)
    entries = []
    metadata_root = (getattr(args, "metadata_root", None) or root).resolve(strict=True)
    def add(name, target=None, projection=None, *, metadata=False):
        source_file(metadata_root if metadata else root, name)
        entry = {"source": name, "path": target or name}
        if metadata and metadata_root != root:
            entry["origin"] = "metadata"
        if projection:
            entry["projection"] = projection
        entries.append(entry)

    if args.release == "v0.1.0" and args.command in {"plan-sample", "plan-data"}:
        if getattr(args, "meds_root", None) or getattr(args, "tokenized_root", None):
            raise ValueError("Point --source-root at the v0.1.0 release run root containing population/cohort.lock.json")
        component = batch_entries(root, args, entries, add)
    elif args.command == "plan-sample":
        import pyarrow.parquet as pq
        if not 1 <= args.patients <= 1000:
            raise ValueError("The example supports 1 to 1000 training patients")
        component = "sample-dataset"
        tokenized = str(package_path(getattr(args, "tokenized_root", None) or "data/processed/tokenized/full"))
        remaining = args.patients
        for shard in sorted((root / tokenized / "data/train").glob("*.parquet")):
            relative = shard.relative_to(root).as_posix()
            source_file(root, relative)
            count = pq.ParquetFile(shard).metadata.num_rows
            if not count:
                continue
            add(relative, f"examples/train/{shard.name}", "tokenized-excerpt")
            entries[-1]["rows"] = min(remaining, count)
            remaining -= entries[-1]["rows"]
            if remaining == 0:
                break
        if remaining:
            raise ValueError("Too few patients in the full tokenized training split")
        for filename in TOKENIZER_FILES:
            add(f"{tokenized}/metadata/{filename}", f"tokenizer/{filename}")
    elif args.command == "plan-data":
        component = "dataset" if args.size == "full" else "sample-dataset"
        meds = str(package_path(getattr(args, "meds_root", None) or f"data/interim/meds/{args.size}"))
        tokenized = str(package_path(getattr(args, "tokenized_root", None) or f"data/processed/tokenized/{args.size}"))
        splits = ("train", "tuning", "held_out") if args.release == "v0.0.0" else ("train", "held_out")
        # MEDS-Extract can leave its run logs alongside the patient partitions.
        actual_splits = {
            path.name for path in (root / meds / "data").iterdir()
            if path.name != ".logs" and path.is_dir()
        }
        if actual_splits != set(splits):
            raise ValueError(f"Unexpected MEDS partition directories: {sorted(actual_splits)}")
        for split in splits:
            shards = sorted((root / meds / "data" / split).rglob("*.parquet"))
            if not shards:
                raise ValueError(f"No MEDS shards for {split}: {meds}")
            for shard in shards:
                add(shard.relative_to(root).as_posix(), shard.relative_to(root / meds).as_posix(), "meds-events")
        for filename, projection in (("dataset.json", None), ("codes.parquet", "meds-codes"),
                                     ("subject_splits.parquet", "meds-splits")):
            add(f"{meds}/metadata/{filename}", f"metadata/{filename}", projection)
        for filename in TOKENIZER_FILES:
            add(f"{tokenized}/metadata/{filename}", f"tokenizer/{filename}")
    else:
        component = args.model
        run = str(package_path(args.run))
        artifact = str(package_path(args.artifact))
        if not re.fullmatch(r"(final|best|(milestones|checkpoints)/step_[0-9]+)", artifact):
            raise ValueError("Choose an explicit final, best, or numbered checkpoint/milestone")
        for filename in ("run_manifest.json", "resolved_training_config.yaml", "tokenizer_manifest.json",
                         "vocabulary.parquet"):
            add(f"{run}/{filename}", filename)
        run_info = json.loads((root / run / "run_manifest.json").read_text())
        if str(run_info.get("model_name", "")).lower() != component.lower():
            raise ValueError(f"Run model_name and selected model differ: {run_info.get('model_name')}")
        recorded_commit = run_info.get("git_commit")
        if recorded_commit and REVISION.fullmatch(str(recorded_commit)):
            if args.producer_commit and args.producer_commit != recorded_commit:
                raise ValueError("Requested producer commit differs from the run manifest")
            args.producer_commit = recorded_commit
        for filename, key in (("vocabulary.parquet", "vocabulary_sha256"),
                              ("tokenizer_manifest.json", "tokenizer_manifest_sha256")):
            if run_info.get(key) and digest(root / run / filename) != run_info[key]:
                raise ValueError(f"{filename} disagrees with run manifest")
        folder = root / run / artifact
        index = folder / "model.safetensors.index.json"
        weights = ["model.safetensors"]
        if index.exists():
            source_file(root, index.relative_to(root).as_posix())
            if not (folder / "config.json").is_file():
                raise ValueError("A sharded checkpoint requires a save_pretrained config.json for the SEEK loader")
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards or any(not re.fullmatch(r"[\w.-]+\.safetensors", s) for s in shards):
                raise ValueError("Invalid safetensors shard index")
            weights = [index.name, *sorted(shards)]
        for filename in weights:
            add(f"{run}/{artifact}/{filename}", f"checkpoint/{filename}")
        for filename in ("config.json", "generation_config.json", "artifact_manifest.json", "trainer_state.json"):
            if (folder / filename).exists():
                add(f"{run}/{artifact}/{filename}", f"checkpoint/{filename}")
                if filename in ("artifact_manifest.json", "trainer_state.json"):
                    observed = json.loads((folder / filename).read_text()).get("run_identity")
                    if observed and run_info.get("run_identity") and observed != run_info["run_identity"]:
                        raise ValueError("Checkpoint identity disagrees with selected run")
    # Include the applicable license texts and attribution when staged on this root.
    default_card = "MODEL_CARD.md" if args.command == "plan-model" else "DATASET_CARD.md"
    card = args.card or f"docs/release/{default_card}"
    if args.card or (metadata_root / card).is_file():
        add(card, "README.md", metadata=True)
    for filename in ("CITATION.cff", "LICENSE", "NOTICE", "licenses/CC-BY-4.0.txt", "docs/release/LICENSING.md"):
        if (metadata_root / filename).is_file():
            add(filename, metadata=True)

    parents = {}
    for value in getattr(args, "parent", ()):
        key, separator, identity = value.partition("=")
        if not separator or key in parents:
            raise ValueError("Use one --parent name=manifest-sha256 per parent")
        parents[key] = identity
    plan = dict(release=args.release, component=component, producer_commit=args.producer_commit,
                parents=parents, files=entries)
    if metadata_root != root:
        plan["metadata_root"] = str(metadata_root)
    validate_metadata(plan)
    new_file(args.output, encode(plan))
    print(args.output)


def local_event_order(batches):
    """Preserve within-patient ties and ordering without publishing original CSV row numbers.

    Historical MEDS shards contain all events for each subject contiguously. Retain the
    trailing subject across Arrow batch boundaries before computing its dense ranks.
    """
    import numpy as np
    import pyarrow as pa

    tail = []
    last_id = None

    def ranked(chunks):
        table = pa.Table.from_batches(chunks).combine_chunks()
        subjects = table.column("subject_id").to_numpy()
        order = table.column("source_row_id")
        if order.null_count or not pa.types.is_integer(order.type):
            raise ValueError("Expected non-null integer source row IDs")
        original = order.to_numpy()
        result = np.empty_like(original)
        boundaries = np.flatnonzero(subjects[1:] != subjects[:-1]) + 1
        start = 0
        for stop in np.append(boundaries, len(subjects)):
            _, ranks = np.unique(original[start:stop], return_inverse=True)
            result[start:stop] = ranks
            start = stop
        index = table.schema.get_field_index("source_row_id")
        return table.set_column(index, "source_row_id", pa.array(result, type=order.type)).to_batches()

    for batch in batches:
        if not batch.num_rows:
            continue
        subject_ids = batch.column("subject_id")
        if subject_ids.null_count or not pa.types.is_integer(subject_ids.type):
            raise ValueError("Expected non-null integer MEDS subject IDs")
        ids = subject_ids.to_numpy()
        if (last_id is not None and ids[0] < last_id) or np.any(ids[1:] < ids[:-1]):
            raise ValueError("MEDS event projection requires shards ordered by subject_id")
        if tail and ids[0] != last_id:
            yield from ranked(tail)
            tail = []
        offset = int(np.searchsorted(ids, ids[-1], side="left"))
        if offset:
            tail.append(batch.slice(0, offset))
            yield from ranked(tail)
            tail = []
        tail.append(batch.slice(offset))
        last_id = ids[-1]
    if tail:
        yield from ranked(tail)


def project_parquet(source, target, name, limit=None):
    # The historical MEDS schema records source/target code pairs together. Read only
    # model-facing columns, including the tie breakers for same-time event ordering.
    import pyarrow as pa
    import pyarrow.parquet as pq
    if name == "tokenized-excerpt":
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Invalid example row count")
        columns = ("subject_id", "split", "timeline_start_time", "timeline_end_time", "sequence_length", "token_ids")
    else:
        columns = MEDS_COLUMNS[name]
    reader = pq.ParquetFile(source)
    schema = reader.schema_arrow
    missing = set(columns) - set(schema.names)
    if missing:
        raise ValueError(f"Missing {name} release columns in {source}: {sorted(missing)}")
    fields = [schema.field(col) for col in columns]
    if any(pa.types.is_nested(field.type) for field in fields if field.name != "token_ids"):
        raise ValueError(f"Unexpected nested column in {source}")
    if name == "tokenized-excerpt":
        dtype = schema.field("token_ids").type
        if not (pa.types.is_list(dtype) or pa.types.is_large_list(dtype)) or not pa.types.is_integer(dtype.value_type):
            raise ValueError("Expected a list of integer event token IDs")
    clean_schema = pa.schema([pa.field(f.name, f.type, nullable=f.nullable) for f in fields])
    rows = 0
    with pq.ParquetWriter(target, clean_schema, compression="zstd") as writer:
        batches = reader.iter_batches(columns=list(columns), batch_size=min(limit or 65536, 65536))
        if name == "meds-events":
            batches = local_event_order(batches)
        for batch in batches:
            if limit is not None:
                batch = batch.slice(0, min(limit - rows, batch.num_rows))
                if set(batch.column("split").to_pylist()) != {"train"}:
                    raise ValueError("Example includes a non-training subject")
            clean = pa.RecordBatch.from_arrays(batch.columns, schema=clean_schema)
            writer.write_batch(clean)
            rows += clean.num_rows
            if limit is not None and rows == limit:
                break
    if rows != (limit if limit is not None else reader.metadata.num_rows):
        raise ValueError(f"Projected row count differs from input: {source}")
    return dict(projection=name, columns=list(columns), rows=rows)


def required_projection(source, destination, component):
    # Preserve the boundary even if someone edits a generated file plan by hand.
    path = source.as_posix().lower()
    canonical = destination.lower() if component in {"dataset", "sample-dataset"} else ""
    if not path.endswith(".parquet"):
        return None
    if ("/meds/" in path and "/data/" in path.split("/meds/", 1)[1]) or canonical.startswith("data/"):
        return "meds-events"
    if ("/meds/" in path or canonical) and source.name in {"codes.parquet", "subject_splits.parquet"}:
        return "meds-codes" if source.name == "codes.parquet" else "meds-splits"
    return None


TOKENIZER_COLUMNS = {
    "vocabulary.parquet": {"token_id", "token", "category", "train_count", "is_predefined"},
    "lab_quantiles.parquet": {
        "quantile_group_key", "code", "unit", "train_count", "train_unique_values",
        "maximum_value", "effective_bins", *(f"raw_q{i * 10}" for i in range(1, 10)),
        *(f"break_{i}" for i in range(1, 10)), *(f"bin_token_{i}" for i in range(1, 11)),
    },
    "retained_codes.parquet": {"family", "code", "train_count", "rank"},
    "age_start_coverage.parquet": {
        "token", "train_subjects", "tuning_subjects_before_policy",
        "held_out_subjects_before_policy", "status_before_policy", "mapped_to",
    },
}


def check_selected_file(source, destination, component):
    """Reject common paths for reconstructing restricted mappings, even after renaming."""
    import csv

    def check_keys(names):
        forbidden = {"source_code", "source_system", "source_subject_id", "source_encounter_id",
                     "code_components", "crosswalk", "crosswalks", "concept_id_1", "concept_id_2",
                     "rxcui", "snomed_code", "snomed_id"}
        names = {str(name).lower() for name in names}
        if "patient" in names and names & {"code", "reasoncode", "encounterclass"}:
            raise ValueError("Raw Synthea event rows can reconstruct restricted mappings")
        source_names = {key for key in names if "snomed" in key or "rxnorm" in key}
        if source_names and any(key.startswith(("icd", "cpt", "atc")) for key in names):
            raise ValueError(f"Paired source/target terminology fields in {source.name}")
        bad = names & forbidden
        if bad:
            raise ValueError(f"Restricted source columns/keys in {source.name}: {sorted(bad)}")

    def check_json(value):
        if isinstance(value, dict):
            check_keys(value)
            for child in value.values():
                check_json(child)
        elif isinstance(value, list):
            for child in value:
                check_json(child)

    if source.suffix.lower() in {".tar", ".zip", ".gz", ".zst", ".xz", ".ckpt", ".pkl", ".pickle", ".pt", ".bin"}:
        raise ValueError(f"Select reviewed individual files instead of archived payloads: {source.name}")
    if source.suffix.lower() == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema = pq.ParquetFile(source).schema_arrow
        check_keys(schema.names)
        named_schema = TOKENIZER_COLUMNS.get(source.name)
        if named_schema is None:
            named_schema = TOKENIZER_COLUMNS.get(PurePosixPath(destination).name)
        if named_schema is not None:
            if set(schema.names) - named_schema or any(pa.types.is_nested(field.type) for field in schema):
                raise ValueError(f"Unreviewed tokenizer schema: {source.name}")
            if schema.metadata or any(field.metadata for field in schema):
                raise ValueError(f"Unexpected tokenizer schema metadata: {source.name}")
        elif component in {"dataset", "sample-dataset"}:
            raise ValueError(f"Dataset table needs an explicit public projection: {source.name}")
        else:
            check_keys(pq.ParquetFile(source).schema.names)
    elif source.suffix.lower() in {".csv", ".tsv"}:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            delimiter = "\t" if source.suffix.lower() == ".tsv" else ","
            check_keys(next(csv.reader(handle, delimiter=delimiter), []))
    elif source.suffix.lower() == ".jsonl":
        with source.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    check_json(json.loads(line))
    elif source.suffix.lower() in {".json", ".yaml", ".yml"}:
        with source.open(encoding="utf-8") as handle:
            if source.suffix.lower() == ".json":
                check_json(json.load(handle))
            else:
                import yaml
                check_json(yaml.safe_load(handle))


def roots_for_entry(root, plan, entry):
    if entry.get("origin") == "metadata":
        if entry["path"] not in {"README.md", "CITATION.cff", "LICENSE", "NOTICE", "licenses/CC-BY-4.0.txt", "docs/release/LICENSING.md"}:
            raise ValueError("Unexpected documentation destination")
        return Path(plan["metadata_root"]).resolve(strict=True)
    return root


def export_file(root, plan, entry, target):
    if "sources" in entry:
        return combine_metadata(root, entry, target)
    root = roots_for_entry(root, plan, entry)
    name = entry["path"]
    source = source_file(root, entry["source"])
    projection = entry.get("projection")
    required = required_projection(source, name, plan["component"])
    if required and required != projection:
        raise ValueError(f"{entry['source']} requires the {required} public projection")
    record = {"path": name}
    if projection is None:
        check_selected_file(source, name, plan["component"])
        with target.open("xb") as handle:
            source_digest = digest(source, copy_to=handle)
        record["sha256"] = source_digest
    else:
        if projection not in MEDS_COLUMNS and projection != "tokenized-excerpt":
            raise ValueError(f"Unknown public projection: {projection}")
        before = source.stat()
        source_digest = digest(source)
        limit = entry.get("rows") if projection == "tokenized-excerpt" else None
        record.update(project_parquet(source, target, projection, limit))
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed during projection: {source}")
        record.update(sha256=digest(target), source_sha256=source_digest)
    if entry.get("sha256") and source_digest != entry["sha256"]:
        raise ValueError(f"Reviewed source digest changed: {entry['source']}")
    record["bytes"] = target.stat().st_size
    return record


def build_export(root, plan, work, output, resume):
    stage = work / "payload"
    stage.mkdir(exist_ok=True)
    receipts = work / "receipts"
    receipts.mkdir(exist_ok=True)
    records = []
    for entry in sorted(plan["files"], key=lambda e: e["path"]):
        target = stage / entry["path"]
        receipt = receipts / hashlib.sha256(entry["path"].encode()).hexdigest()
        if resume and receipt.is_file():
            record = json.loads(receipt.read_text())
            if "sources" in entry:
                observed = combined_source_digest(root, entry)
            else:
                observed = digest(source_file(roots_for_entry(root, plan, entry), entry["source"]))
            if (record["path"] != entry["path"] or observed != record.get("source_sha256", record["sha256"])
                    or digest(source_file(stage, entry["path"])) != record["sha256"]):
                raise ValueError(f"Resume files or inputs changed: {entry['path']}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = work / "current-partial"
            partial.unlink(missing_ok=True)
            record = export_file(root, plan, entry, partial)
            partial.replace(target)
            if resume:
                new_file(receipt, encode(record))
        records.append(record)
    manifest = {key: plan[key] for key in ("release", "component", "producer_commit", "parents")}
    manifest.update(format="seek-release-bundle/1", files=records)
    (stage / MANIFEST).write_bytes(encode(manifest))
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    stage.rename(output)


def export(args):
    root = args.source_root.resolve(strict=True)
    plan = json.loads(args.plan.read_text())
    validate_metadata(plan)
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if getattr(args, "resume", False):
        import fcntl
        import shutil

        work = output.with_name(f".{output.name}.seek-partial")
        work.mkdir(mode=0o700, exist_ok=True)
        if work.is_symlink():
            raise ValueError("Refusing a symlinked resume folder")
        with (work / "export.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fingerprint = {"root": str(root), "plan": hashlib.sha256(encode(plan)).hexdigest(),
                           "exporter": digest(Path(__file__))}
            state = work / "resume.json"
            if state.exists() and json.loads(state.read_text()) != fingerprint:
                raise ValueError("Source root, plan or exporter changed. Choose a new output directory.")
            if not state.exists():
                new_file(state, encode(fingerprint))
            build_export(root, plan, work, output, resume=True)
            shutil.rmtree(work)
    else:
        with tempfile.TemporaryDirectory(prefix=".seek-export-", dir=output.parent) as temp:
            build_export(root, plan, Path(temp), output, resume=False)
    print(f"{digest(output / MANIFEST)}  {output / MANIFEST}")


def verify(bundle, expected_hash=None, allow_hub_cache=False):
    root = bundle.resolve(strict=True)
    manifest_path = source_file(root, MANIFEST)
    manifest_hash = digest(manifest_path)
    if expected_hash and manifest_hash != expected_hash:
        raise ValueError("Manifest digest differs from the pinned release digest")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != "seek-release-bundle/1":
        raise ValueError("Unknown bundle format")
    validate_metadata(manifest)
    expected = {entry["path"] for entry in manifest["files"]} | {MANIFEST}
    observed = set()
    for folder, dirs, files in os.walk(root, onerror=fail_walk):
        if allow_hub_cache and Path(folder) == root and ".cache" in dirs:
            cache = root / ".cache"
            if cache.is_symlink() or {p.name for p in cache.iterdir()} - {"huggingface"}:
                raise ValueError("Unexpected .cache contents")
            if (cache / "huggingface").is_symlink():
                raise ValueError("Unexpected symlink in .cache")
            dirs.remove(".cache")
        if any((Path(folder) / name).is_symlink() for name in dirs):
            raise ValueError("Unexpected symlink in bundle")
        observed.update((Path(folder) / name).relative_to(root).as_posix() for name in files)
    if expected != observed:
        raise ValueError(f"Bundle file set differs: {sorted(expected ^ observed)[:10]}")
    for entry in manifest["files"]:
        path = source_file(root, entry["path"])
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Size/hash mismatch: {entry['path']}")
    return manifest, manifest_hash


def hub_check(args):
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile
    manifest, identity = verify(args.bundle, args.manifest_sha256, allow_hub_cache=True)
    api = HfApi()
    info = api.repo_info(args.repo, repo_type=args.repo_type, revision=args.revision)
    if not REVISION.fullmatch(info.sha):
        raise ValueError("Hub did not resolve to an immutable commit")
    expected = {e["path"]: e for e in manifest["files"]}
    expected[MANIFEST] = dict(sha256=identity, bytes=(args.bundle / MANIFEST).stat().st_size)
    tree = api.list_repo_tree(args.repo, repo_type=args.repo_type, revision=info.sha, recursive=True)
    observed = {file.path: file for file in tree if isinstance(file, RepoFile) and file.path != ".gitattributes"}
    if set(observed) != set(expected):
        raise ValueError(f"Hub file set differs: {sorted(set(observed) ^ set(expected))[:10]}")
    for name, entry in expected.items():
        remote = observed[name]
        if remote.size != entry["bytes"]:
            raise ValueError(f"Hub size mismatch: {name}")
        if remote.lfs is not None:
            if remote.lfs.sha256 != entry["sha256"]:
                raise ValueError(f"Hub SHA-256 mismatch: {name}")
        elif remote.blob_id != digest(args.bundle / name, git_blob=True):
            raise ValueError(f"Hub Git blob mismatch: {name}")
    lock = dict(release=manifest["release"], component=manifest["component"], repo_id=args.repo,
                repo_type=args.repo_type, revision=info.sha, manifest_sha256=identity)
    new_file(args.output, encode(lock))
    print(args.output)


def check_trained_evidence(evidence, release, manifests, tokenizer_hashes):
    """Bind the four production exports to the same bytes that passed held-out evaluation."""
    required_models = {f"SEEK-{size}" for size in ("T", "S", "M", "L")}
    if (release != "v0.1.0" or evidence["release"] != release or evidence["status"] != "passed"
            or evidence["subjects"] != {"train": 106_200_000, "held_out": 11_800_000}
            or evidence["fit_split"] != "train"):
        raise ValueError("The production study requires the verified 118M patient cohort and 90/10 split")
    if "dataset" not in manifests or not required_models.issubset(manifests):
        raise ValueError("Production evidence requires the dataset and all four model bundles")
    if set(evidence["models"]) != {name.lower() + "-v0.1.0" for name in required_models}:
        raise ValueError("Expected verified T/S/M/L training and evaluation evidence")
    if tokenizer_hashes["dataset"][1] != evidence["tokenizer_manifest_sha256"]:
        raise ValueError("Exported dataset uses a different fitted tokenizer than the verified training run")
    for name in sorted(required_models):
        trained = evidence["models"][name.lower() + "-v0.1.0"]
        weights = {path.removeprefix("checkpoint/"): sha for path, sha in manifests[name].items()
                   if path.startswith("checkpoint/") and path.endswith(".safetensors")}
        if not weights or weights != trained["weight_files"]:
            raise ValueError(f"{name} exported weights differ from the evaluated terminal checkpoint")
        if (trained["coverage"]["completed_passes"] < 1 or trained["coverage"]["unique_stream_targets"] <= 0
                or trained["evaluated_targets"] <= 0):
            raise ValueError(f"{name} lacks full-pass training and held-out evaluation evidence")


def release_lock(args):
    """Bind exact files, parent relationships, optional Hub revisions and tokenizer identity."""
    components = {}
    tokenizers = {}
    model_and_data_files = {}
    for folder in args.bundle:
        manifest, identity = verify(folder, allow_hub_cache=True)
        name = manifest["component"]
        if name in components or manifest["release"] != args.release:
            raise ValueError(f"Duplicate component or release mismatch: {name}")
        components[name] = {
            "manifest_sha256": identity,
            "producer_commit": manifest["producer_commit"],
            "parents": manifest["parents"],
            "bytes": sum(entry["bytes"] for entry in manifest["files"]),
        }
        indexed = {e["path"]: e["sha256"] for e in manifest["files"]}
        if name.startswith("SEEK-") or name in {"sample-dataset", "dataset"}:
            model_and_data_files[name] = {k: v for k, v in indexed.items() if k.startswith("checkpoint/")}
            prefix = "" if name.startswith("SEEK-") else "tokenizer/"
            tokenizers[name] = tuple(indexed[prefix + f] for f in ("vocabulary.parquet", "tokenizer_manifest.json"))
    if "sample-dataset" in tokenizers:
        for name, identity in tokenizers.items():
            if identity != tokenizers["sample-dataset"]:
                raise ValueError(f"Public training sample and {name} have different vocabulary/tokenizer identities")
    for name, component in components.items():
        for parent, expected in component["parents"].items():
            if parent == name or parent not in components or components[parent]["manifest_sha256"] != expected:
                raise ValueError(f"{name} has an unresolved parent: {parent}")
            if parent in tokenizers and name in tokenizers and tokenizers[name] != tokenizers[parent]:
                raise ValueError(f"{name} and {parent} have different vocabulary/tokenizer identities")
        if name.startswith("SEEK-") and "dataset" in components and "dataset" not in component["parents"]:
            raise ValueError(f"Specify --parent dataset=SHA256 when planning {name} with its training dataset")
    for path in args.hub_pin:
        pin = json.loads(path.read_text())
        component = components.get(pin["component"])
        if (component is None or pin["release"] != args.release or component.get("hub")
                or pin["manifest_sha256"] != component["manifest_sha256"]
                or not REVISION.fullmatch(pin["revision"]) or pin["repo_type"] not in {"model", "dataset"}):
            raise ValueError(f"Hub verification receipt does not match selected component: {path}")
        component["hub"] = {field: pin[field] for field in ("repo_id", "repo_type", "revision")}
    lock = {"format": "seek-release-index/1", "release": args.release, "components": components}
    if evidence_file := getattr(args, "trained_evidence", None):
        evidence_bytes = evidence_file.read_bytes()
        evidence = json.loads(evidence_bytes)
        check_trained_evidence(evidence, args.release, model_and_data_files, tokenizers)
        lock["training_evidence"] = {
            "sha256": hashlib.sha256(evidence_bytes).hexdigest(),
            "population_lock_sha256": evidence["population_lock_sha256"],
            "stream_fingerprint": evidence["stream_fingerprint"],
            "subjects": evidence["subjects"],
        }
    new_file(args.output, encode(lock))
    print(f"{digest(args.output)}  {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    files = commands.add_parser("plan-files", help="Pin exact reviewed files for code, benchmark or aggregate results")
    files.add_argument("--source-root", type=Path, default=Path.cwd())
    files.add_argument("--release", default="v0.0.0")
    files.add_argument("--component", required=True, choices=("source", "consumer-source", "benchmark", "results"))
    files.add_argument("--producer-commit")
    files.add_argument("--selection", type=Path, required=True,
                       help="One explicit SOURCE or SOURCE<TAB>PUBLIC_PATH per line")
    files.add_argument("--output", type=Path, required=True)
    inv = commands.add_parser("inventory", help="Read sizes, paths and Git state, without hashing payloads")
    inv.add_argument("--checkout", type=Path, default=Path.cwd())
    inv.add_argument("--extra-root", type=Path, action="append", default=[])
    inv.add_argument("--output", type=Path, required=True)
    for command in ("plan-data", "plan-model", "plan-sample"):
        cmd = commands.add_parser(command, help="Write a private editable list of exact source/public paths")
        cmd.add_argument("--source-root", type=Path, default=Path.cwd())
        cmd.add_argument("--release", default="v0.0.0")
        cmd.add_argument("--producer-commit")
        cmd.add_argument("--parent", action="append", default=[], metavar="COMPONENT=SHA256",
                         help="Digest of a selected parent bundle manifest")
        cmd.add_argument("--metadata-root", type=Path, help="Current checkout containing public cards and attribution files")
        cmd.add_argument("--card", help="Reviewed dataset or model card path relative to source root")
        cmd.add_argument("--output", type=Path, required=True)
        if command == "plan-sample":
            cmd.add_argument("--patients", type=int, default=32)
            cmd.add_argument("--tokenized-root", help="Tokenized dataset relative to source root")
        elif command == "plan-data":
            cmd.add_argument("--size", choices=("small", "full"), required=True)
            cmd.add_argument("--meds-root", help="Canonical MEDS dataset relative to source root")
            cmd.add_argument("--tokenized-root", help="Tokenized dataset relative to source root")
        else:
            cmd.add_argument("--model", choices=("SEEK-T", "SEEK-S", "SEEK-M", "SEEK-L"), required=True)
            cmd.add_argument("--run", required=True, help="Run path relative to source root")
            cmd.add_argument("--artifact", required=True, help="Run-relative historical checkpoint path")
    cmd = commands.add_parser("export", help="Copy and hash the exact files selected in an edited plan")
    cmd.add_argument("--source-root", type=Path, default=Path.cwd())
    cmd.add_argument("--plan", type=Path, required=True)
    cmd.add_argument("--resume", action="store_true", help="Keep and verify completed files across interrupted exports (POSIX)")
    cmd.add_argument("--output", type=Path, required=True)
    for command in ("verify", "hub-check"):
        cmd = commands.add_parser(command)
        cmd.add_argument("--bundle", type=Path, required=True)
        cmd.add_argument("--manifest-sha256", help="Check against a trusted external release lock")
        if command == "verify":
            cmd.add_argument("--hub-download", action="store_true",
                             help="Permit the Hub client metadata folder in a downloaded copy")
        if command == "hub-check":
            cmd.add_argument("--repo", required=True)
            cmd.add_argument("--repo-type", choices=("model", "dataset"), required=True)
            cmd.add_argument("--revision", default="main")
            cmd.add_argument("--output", type=Path, required=True)
    cmd = commands.add_parser("lock", help="Verify local bundles together and pin their relationships")
    cmd.add_argument("--release", required=True)
    cmd.add_argument("--bundle", action="append", type=Path, required=True)
    cmd.add_argument("--trained-evidence", type=Path, help="Bind four v0.1.0 weight exports to the verified production study")
    cmd.add_argument("--hub-pin", action="append", type=Path, default=[],
                     help="Optional receipt produced by hub-check for one component")
    cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "verify":
            _, identity = verify(args.bundle, args.manifest_sha256, args.hub_download)
            print(identity)
        elif args.command == "plan-files":
            selected_files(args)
        elif args.command == "inventory":
            inventory(args)
        elif args.command == "export":
            export(args)
        elif args.command == "hub-check":
            hub_check(args)
        elif args.command == "lock":
            release_lock(args)
        else:
            draft(args)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"release_assets: {error}\n")


if __name__ == "__main__":
    main()
