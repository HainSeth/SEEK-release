"""Robust population and token-example discovery for manuscript tables."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from seek.reporting.scaling_tables_v6 import SPLITS, _decode_demographic_token


def _candidate_split_paths(token_root: Path, split: str) -> list[Path]:
    candidates: list[Path] = []
    for base in (token_root / "data" / split, token_root / split):
        if base.exists():
            candidates.extend(sorted(base.rglob("*.parquet")))
    return list(dict.fromkeys(path.resolve() for path in candidates if path.is_file()))


def population_counts(project_root: Path) -> tuple[dict[str, int], dict[tuple[str, str, str], int], str | None]:
    import polars as pl

    token_root = Path(project_root) / "data/processed/tokenized/full"
    vocab_path = token_root / "metadata/vocabulary.parquet"
    if not vocab_path.exists():
        return {}, {}, None
    vocab = pl.read_parquet(vocab_path, columns=["token_id", "token"])
    mapping = {int(token_id): str(token) for token_id, token in vocab.iter_rows()}
    split_counts: dict[str, int] = {}
    counts: dict[tuple[str, str, str], int] = {}

    all_data_paths = sorted((token_root / "data").rglob("*.parquet")) if (token_root / "data").exists() else []
    for split in SPLITS:
        paths = _candidate_split_paths(token_root, split)
        filter_split = False
        if not paths:
            paths = all_data_paths
            filter_split = True
        if not paths:
            continue
        try:
            scan = pl.scan_parquet([str(path) for path in paths])
            schema = set(scan.collect_schema().names())
        except Exception:
            continue
        if "token_ids" not in schema:
            continue
        if filter_split:
            if "split" not in schema:
                continue
            scan = scan.filter(pl.col("split") == split)
        select = [
            pl.col("token_ids").list.get(0).alias("t0"),
            pl.col("token_ids").list.get(1).alias("t1"),
            pl.col("token_ids").list.get(2).alias("t2"),
        ]
        if "subject_id" in schema:
            select.insert(0, pl.col("subject_id"))
        try:
            frame = scan.select(select).collect()
        except Exception:
            continue
        if frame.height == 0:
            continue
        if "subject_id" in frame.columns:
            frame = frame.unique(subset=["subject_id"], keep="first")
        split_counts[split] = int(frame.height)
        for row in frame.iter_rows(named=True):
            for field in ("t0", "t1", "t2"):
                value = row.get(field)
                token = mapping.get(int(value)) if value is not None else None
                decoded = _decode_demographic_token(token) if token else None
                if decoded is None:
                    continue
                group, category = decoded
                key = (split, group, category)
                counts[key] = counts.get(key, 0) + 1
    return split_counts, counts, str(token_root)


def hierarchical_group_examples(project_root: Path, token_by_id: Mapping[int, str]) -> dict[str, str]:
    """Find real adjacent ICD/ATC factor groups in frozen train sequences."""
    import polars as pl

    token_root = Path(project_root) / "data/processed/tokenized/full"
    paths = _candidate_split_paths(token_root, "train")
    if not paths and (token_root / "data").exists():
        paths = sorted((token_root / "data").rglob("*.parquet"))
    examples: dict[str, str] = {}
    rows_seen = 0
    for path in paths:
        try:
            frame = pl.read_parquet(path, columns=["token_ids"])
        except Exception:
            continue
        for (ids,) in frame.iter_rows():
            rows_seen += 1
            values = [int(value) for value in ids]
            index = 0
            while index < len(values) and len(examples) < 2:
                first = token_by_id.get(values[index], "")
                if first.startswith("ICD10CM//1-3//"):
                    system, category = "ICD10CM", "diagnosis"
                elif first.startswith("ATC//1-3//"):
                    system, category = "ATC", "medication"
                else:
                    index += 1
                    continue
                group = [first]
                for part in ("4-5", "6-7"):
                    next_index = index + len(group)
                    if next_index >= len(values):
                        break
                    token = token_by_id.get(values[next_index], "")
                    if token.startswith(f"{system}//{part}//"):
                        group.append(token)
                    else:
                        break
                if len(group) >= 2 and category not in examples:
                    code = "".join(token.split("//", 2)[2] for token in group)
                    examples[category] = f"{system} {code}\n" + "\n".join(f"• {token}" for token in group)
                index += max(1, len(group))
            if len(examples) >= 2 or rows_seen >= 10_000:
                return examples
    return examples
