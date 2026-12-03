from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import polars as pl


LOGGER = logging.getLogger(__name__)
PIPELINE_VERSION = "2026-07-28-dataset-scoped-v1"

ATC_LEVEL_5_PATTERN = re.compile(r"^[A-Z]\d{2}[A-Z]{2}\d{2}$")
RXNREL_ACTIVE_SUPPRESS_VALUES = {"", "N"}
INGREDIENT_TTYS = {"IN", "PIN", "MIN"}

RELATIONSHIP_NAMES = {
    "has_ingredient",
    "ingredient_of",
    "has_ingredients",
    "ingredients_of",
    "has_precise_ingredient",
    "precise_ingredient_of",
    "consists_of",
    "constitutes",
    "contains",
    "contained_in",
    "has_part",
    "part_of",
    "has_tradename",
    "tradename_of",
    "has_quantified_form",
    "quantified_form_of",
    "isa",
    "inverse_isa",
}

MAPPING_BASIS_PRIORITY = {
    "OVERRIDE": -1,
    "same_rxcui": 0,
    "RXN_AI": 1,
    "RXN_AM": 2,
    "RXNREL": 3,
}

if __package__:
    from ._local_rules import load_rule as _load_private_rule
else:
    from _local_rules import load_rule as _load_private_rule

SPECIAL_ROUTE_PREFIXES = _load_private_rule("medication_alignment", "SPECIAL_ROUTE_PREFIXES")

ROUTE_RULES: list[tuple[tuple[str, ...], tuple[str, ...]]] = _load_private_rule("medication_alignment", "ROUTE_RULES")

THERAPEUTIC_RULES: list[tuple[tuple[str, ...], tuple[str, ...]]] = _load_private_rule("medication_alignment", "THERAPEUTIC_RULES")


def normalize_code(value: Any) -> str:
    return re.sub(r"\.0$", "", str(value).strip())


def load_overrides(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Medication override file not found: {path}")

    result: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"rxnorm_code", "atc_code", "atc_name"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Override file missing columns: {sorted(missing)}")

        for row_number, row in enumerate(reader, start=2):
            rxcui = normalize_code(row.get("rxnorm_code", ""))
            atc_code = str(row.get("atc_code", "")).strip().upper()
            atc_name = str(row.get("atc_name", "")).strip()
            note = str(row.get("note", "")).strip()

            if not rxcui:
                raise ValueError(f"Missing rxnorm_code at row {row_number}")
            if not ATC_LEVEL_5_PATTERN.fullmatch(atc_code):
                raise ValueError(
                    f"Invalid ATC level-5 code {atc_code!r} at row {row_number}"
                )
            if not atc_name:
                raise ValueError(f"Missing atc_name at row {row_number}")
            if rxcui in result:
                raise ValueError(f"Duplicate override for RxCUI {rxcui}")

            result[rxcui] = {
                "atc_code": atc_code,
                "atc_name": atc_name,
                "note": note,
            }

    return result


def validate_overrides_against_atc(
    overrides: dict[str, dict[str, str]],
    atc_names_by_code: dict[str, str],
) -> None:
    missing_codes = sorted(
        {
            override["atc_code"]
            for override in overrides.values()
            if override["atc_code"] not in atc_names_by_code
        }
    )

    if missing_codes:
        raise ValueError(
            "Override ATC codes are absent from the selected RxNorm "
            f"release: {missing_codes}"
        )



def read_medications(path: Path) -> pl.DataFrame:
    """Read one Synthea medication table without deriving cohort context."""
    medications = pl.read_parquet(path)
    required = {"CODE", "DESCRIPTION"}
    missing = required - set(medications.columns)
    if missing:
        raise ValueError(f"Medication file missing columns: {sorted(missing)}")

    return medications.with_columns(
        pl.col("CODE")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace(r"\.0$", "")
        .alias("CODE")
    )



def read_rxnorm_concepts(
    conso_path: Path,
) -> tuple[
    dict[str, set[str]],
    dict[str, dict[str, str]],
    dict[str, str],
    dict[str, str],
]:
    """Read RxNorm structure, ATC atoms, and one canonical RxNorm name.

    Canonical names are selected only from the terminology release. They do
    not depend on which dataset sizes were requested or on medication reasons.
    """
    rxnorm_ttys: dict[str, set[str]] = defaultdict(set)
    atc_codes_by_rxcui: dict[str, dict[str, str]] = defaultdict(dict)
    atc_names_by_code: dict[str, str] = {}
    best_name: dict[str, tuple[tuple[int, int, int, str], str]] = {}

    tty_rank = {
        "SCD": 0,
        "SBD": 1,
        "GPCK": 2,
        "BPCK": 3,
        "SCDF": 4,
        "SBDF": 5,
        "SCDC": 6,
        "SBDC": 7,
        "IN": 8,
        "PIN": 9,
        "MIN": 10,
    }

    with conso_path.open(
        "r", encoding="utf-8", errors="replace", newline=""
    ) as handle:
        reader = csv.reader(handle, delimiter="|")
        for row in reader:
            if len(row) < 17:
                continue

            rxcui = row[0]
            is_preferred = row[6] == "Y"
            sab = row[11]
            tty = row[12]
            code = row[13].strip().upper()
            name = row[14].strip()
            suppress = row[16]

            if sab == "RXNORM" and suppress in {"N", "O"}:
                rxnorm_ttys[rxcui].add(tty)
                if name:
                    rank = (
                        0 if suppress == "N" else 1,
                        0 if is_preferred else 1,
                        tty_rank.get(tty, 99),
                        name.casefold(),
                    )
                    current = best_name.get(rxcui)
                    if current is None or rank < current[0]:
                        best_name[rxcui] = (rank, name)
            elif (
                sab == "ATC"
                and suppress == "N"
                and ATC_LEVEL_5_PATTERN.fullmatch(code)
            ):
                atc_codes_by_rxcui[rxcui][code] = name
                atc_names_by_code.setdefault(code, name)

    canonical_names = {
        rxcui: value[1]
        for rxcui, value in best_name.items()
    }
    return (
        dict(rxnorm_ttys),
        dict(atc_codes_by_rxcui),
        atc_names_by_code,
        canonical_names,
    )


def extract_target_rxcui(value: str) -> str | None:
    match = re.search(r"(\d+)\s*$", value)
    return match.group(1) if match else None


def read_active_ingredient_attributes(
    sat_path: Path,
    source_rxcuis: set[str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    active_ingredients: dict[str, set[str]] = defaultdict(set)
    active_moieties: dict[str, set[str]] = defaultdict(set)

    with sat_path.open(
        "r", encoding="utf-8", errors="replace", newline=""
    ) as handle:
        reader = csv.reader(handle, delimiter="|")
        for row in reader:
            if len(row) < 12:
                continue

            source_rxcui = row[0]
            attribute_name = row[8]
            sab = row[9]
            value = row[10]
            suppress = row[11]

            if (
                source_rxcui not in source_rxcuis
                or sab != "RXNORM"
                or suppress != "N"
                or attribute_name not in {"RXN_AI", "RXN_AM"}
            ):
                continue

            target = extract_target_rxcui(value)
            if target is None:
                continue

            if attribute_name == "RXN_AI":
                active_ingredients[source_rxcui].add(target)
            else:
                active_moieties[source_rxcui].add(target)

    return dict(active_ingredients), dict(active_moieties)


def scan_relationship_frontier(
    rel_path: Path,
    frontier: set[str],
    adjacency: dict[str, set[str]],
) -> set[str]:
    discovered: set[str] = set()

    with rel_path.open(
        "r", encoding="utf-8", errors="replace", newline=""
    ) as handle:
        reader = csv.reader(handle, delimiter="|")
        for row in reader:
            if len(row) < 15:
                continue

            rxcui_1 = row[0]
            rxcui_2 = row[4]
            rela = row[7]
            sab = row[10]
            suppress = row[14]

            if (
                sab != "RXNORM"
                or suppress not in RXNREL_ACTIVE_SUPPRESS_VALUES
                or rela not in RELATIONSHIP_NAMES
                or not rxcui_1
                or not rxcui_2
            ):
                continue

            touches_1 = rxcui_1 in frontier
            touches_2 = rxcui_2 in frontier
            if not touches_1 and not touches_2:
                continue

            adjacency[rxcui_1].add(rxcui_2)
            adjacency[rxcui_2].add(rxcui_1)

            if touches_1:
                discovered.add(rxcui_2)
            if touches_2:
                discovered.add(rxcui_1)

    return discovered


def build_relationship_graph(
    rel_path: Path,
    source_rxcuis: Iterable[str],
    max_depth: int,
) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    visited = set(source_rxcuis)
    frontier = set(source_rxcuis)

    for depth in range(1, max_depth + 1):
        LOGGER.debug(
            "Scanning RXNREL for relationship depth %d", depth
        )
        discovered = scan_relationship_frontier(rel_path, frontier, adjacency)
        frontier = discovered - visited
        visited.update(frontier)
        LOGGER.debug(
            "Discovered %s new RxCUIs at depth %d",
            f"{len(frontier):,}",
            depth,
        )
        if not frontier:
            break

    return dict(adjacency)


def relationship_distances(
    source_rxcui: str,
    adjacency: dict[str, set[str]],
    max_depth: int,
) -> dict[str, int]:
    distances = {source_rxcui: 0}
    queue: deque[str] = deque([source_rxcui])

    while queue:
        current = queue.popleft()
        depth = distances[current]
        if depth >= max_depth:
            continue

        for neighbor in adjacency.get(current, set()):
            if neighbor in distances:
                continue
            distances[neighbor] = depth + 1
            queue.append(neighbor)

    return distances


def add_candidate(
    candidates: dict[str, dict[str, Any]],
    source_rxcui: str,
    target_rxcui: str,
    atc_code: str,
    atc_name: str,
    basis: str,
    depth: int,
    rxnorm_ttys: dict[str, set[str]],
) -> None:
    target_ttys = sorted(rxnorm_ttys.get(target_rxcui, set()))
    candidate = {
        "rxnorm_code": source_rxcui,
        "candidate_atc_code": atc_code,
        "candidate_atc_name": atc_name,
        "target_rxcui": target_rxcui,
        "target_ttys": target_ttys,
        "mapping_basis": basis,
        "relation_depth": depth,
        "target_is_combination": "MIN" in target_ttys,
    }

    existing = candidates.get(atc_code)
    candidate_rank = (MAPPING_BASIS_PRIORITY.get(basis, 100), depth)
    if existing is None:
        candidates[atc_code] = candidate
        return

    existing_rank = (
        MAPPING_BASIS_PRIORITY.get(str(existing["mapping_basis"]), 100),
        int(existing["relation_depth"]),
    )
    if candidate_rank < existing_rank:
        candidates[atc_code] = candidate


def collect_candidates(
    source_rxcui: str,
    active_ingredients: dict[str, set[str]],
    active_moieties: dict[str, set[str]],
    adjacency: dict[str, set[str]],
    rxnorm_ttys: dict[str, set[str]],
    atc_codes_by_rxcui: dict[str, dict[str, str]],
    max_relationship_depth: int,
) -> list[dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}

    for code, name in atc_codes_by_rxcui.get(source_rxcui, {}).items():
        add_candidate(
            candidates, source_rxcui, source_rxcui, code, name,
            "same_rxcui", 0, rxnorm_ttys
        )

    for target in active_ingredients.get(source_rxcui, set()):
        for code, name in atc_codes_by_rxcui.get(target, {}).items():
            add_candidate(
                candidates, source_rxcui, target, code, name,
                "RXN_AI", 1, rxnorm_ttys
            )

    for target in active_moieties.get(source_rxcui, set()):
        for code, name in atc_codes_by_rxcui.get(target, {}).items():
            add_candidate(
                candidates, source_rxcui, target, code, name,
                "RXN_AM", 1, rxnorm_ttys
            )

    for target, depth in relationship_distances(
        source_rxcui, adjacency, max_relationship_depth
    ).items():
        if target == source_rxcui:
            continue
        for code, name in atc_codes_by_rxcui.get(target, {}).items():
            add_candidate(
                candidates, source_rxcui, target, code, name,
                "RXNREL", depth, rxnorm_ttys
            )

    return sorted(
        candidates.values(),
        key=lambda row: str(row["candidate_atc_code"]),
    )


def matching_prefixes(
    context: str,
    rules: list[tuple[tuple[str, ...], tuple[str, ...]]],
) -> set[str]:
    prefixes: set[str] = set()
    for cues, rule_prefixes in rules:
        if any(cue in context for cue in cues):
            prefixes.update(rule_prefixes)
    return prefixes


def candidate_score(
    candidate: dict[str, Any],
    context: str,
    ingredient_count: int,
) -> tuple[int, int, int, int, int]:
    code = str(candidate["candidate_atc_code"])

    route_prefixes = matching_prefixes(context, ROUTE_RULES)
    if route_prefixes:
        route_penalty = (
            0 if any(code.startswith(x) for x in route_prefixes) else 40
        )
    else:
        route_penalty = 3 if code.startswith(SPECIAL_ROUTE_PREFIXES) else 0

    therapeutic_prefixes = matching_prefixes(context, THERAPEUTIC_RULES)
    therapeutic_penalty = (
        0
        if not therapeutic_prefixes
        or any(code.startswith(x) for x in therapeutic_prefixes)
        else 15
    )

    combination_penalty = (
        0
        if ingredient_count <= 1
        or bool(candidate["target_is_combination"])
        else 2
    )

    return (
        route_penalty,
        therapeutic_penalty,
        combination_penalty,
        MAPPING_BASIS_PRIORITY.get(str(candidate["mapping_basis"]), 100),
        int(candidate["relation_depth"]),
    )


def automatic_mapping(
    rxcui: str,
    description: str,
    context: str,
    candidates: list[dict[str, Any]],
    active_ingredients: dict[str, set[str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not candidates:
        return {
            "rxnorm_code": rxcui,
            "rxnorm_description": description,
            "atc_code": None,
            "atc_name": None,
            "mapping_status": "unmapped",
            "mapping_basis": None,
            "mapping_target_rxcui": None,
            "mapping_relation_depth": None,
            "candidate_count": 0,
            "candidate_atc_codes": [],
            "selection_score": None,
            "override_note": None,
        }, []

    ingredient_count = len(active_ingredients.get(rxcui, set()))
    scored: list[dict[str, Any]] = []

    for candidate in candidates:
        score = candidate_score(candidate, context, ingredient_count)
        scored.append(
            {
                **candidate,
                "route_penalty": score[0],
                "therapeutic_penalty": score[1],
                "combination_penalty": score[2],
                "basis_penalty": score[3],
                "selection_score": list(score),
            }
        )

    scored.sort(
        key=lambda row: (
            tuple(row["selection_score"]),
            str(row["candidate_atc_code"]),
        )
    )
    selected = scored[0]
    best_score = tuple(selected["selection_score"])
    tied = [x for x in scored if tuple(x["selection_score"]) == best_score]

    if len(scored) == 1:
        status = "mapped_unique"
    elif len(tied) == 1:
        status = "mapped_heuristic"
    else:
        status = "mapped_fallback"

    return {
        "rxnorm_code": rxcui,
        "rxnorm_description": description,
        "atc_code": selected["candidate_atc_code"],
        "atc_name": selected["candidate_atc_name"],
        "mapping_status": status,
        "mapping_basis": selected["mapping_basis"],
        "mapping_target_rxcui": selected["target_rxcui"],
        "mapping_relation_depth": selected["relation_depth"],
        "candidate_count": len(scored),
        "candidate_atc_codes": [
            x["candidate_atc_code"] for x in scored
        ],
        "selection_score": selected["selection_score"],
        "override_note": None,
    }, scored


def override_mapping(
    rxcui: str,
    description: str,
    override: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    mapping = {
        "rxnorm_code": rxcui,
        "rxnorm_description": description,
        "atc_code": override["atc_code"],
        "atc_name": override["atc_name"],
        "mapping_status": "mapped_override",
        "mapping_basis": "OVERRIDE",
        "mapping_target_rxcui": rxcui,
        "mapping_relation_depth": 0,
        "candidate_count": 1,
        "candidate_atc_codes": [override["atc_code"]],
        "selection_score": [-1, 0, 0, -1, 0],
        "override_note": override.get("note") or None,
    }
    candidate = {
        "rxnorm_code": rxcui,
        "candidate_atc_code": override["atc_code"],
        "candidate_atc_name": override["atc_name"],
        "target_rxcui": rxcui,
        "target_ttys": [],
        "mapping_basis": "OVERRIDE",
        "relation_depth": 0,
        "target_is_combination": False,
        "route_penalty": -1,
        "therapeutic_penalty": 0,
        "combination_penalty": 0,
        "basis_penalty": -1,
        "selection_score": [-1, 0, 0, -1, 0],
    }
    return mapping, candidate



def build_mapping_tables(
    source_rxcuis: set[str],
    canonical_names: dict[str, str],
    overrides: dict[str, dict[str, str]],
    active_ingredients: dict[str, set[str]],
    active_moieties: dict[str, set[str]],
    adjacency: dict[str, set[str]],
    rxnorm_ttys: dict[str, set[str]],
    atc_codes_by_rxcui: dict[str, dict[str, str]],
    max_relationship_depth: int,
) -> tuple[pl.DataFrame, pl.DataFrame, set[str]]:
    """Build one deterministic mapping for one dataset's RxCUI universe."""
    mappings: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    used_overrides: set[str] = set()

    source_codes = sorted(source_rxcuis)
    for index, rxcui in enumerate(source_codes, start=1):
        description = canonical_names.get(rxcui, f"RxNorm {rxcui}")
        intrinsic_context = description.casefold()

        if rxcui in overrides:
            mapping, candidate = override_mapping(
                rxcui, description, overrides[rxcui]
            )
            mappings.append(mapping)
            candidate_rows.append(candidate)
            used_overrides.add(rxcui)
        else:
            candidates = collect_candidates(
                rxcui,
                active_ingredients,
                active_moieties,
                adjacency,
                rxnorm_ttys,
                atc_codes_by_rxcui,
                max_relationship_depth,
            )
            mapping, scored = automatic_mapping(
                rxcui,
                description,
                intrinsic_context,
                candidates,
                active_ingredients,
            )
            mappings.append(mapping)
            candidate_rows.extend(scored)

        if index % 100 == 0:
            LOGGER.debug(
                "Mapped %s/%s unique medication codes",
                f"{index:,}",
                f"{len(source_codes):,}",
            )

    mapping_df = pl.DataFrame(mappings).sort("rxnorm_code")
    if mapping_df.get_column("rxnorm_code").n_unique() != mapping_df.height:
        raise RuntimeError("Medication map contains duplicate RxCUIs")

    candidate_df = (
        pl.DataFrame(candidate_rows).sort(
            ["rxnorm_code", "candidate_atc_code"]
        )
        if candidate_rows
        else pl.DataFrame(
            schema={
                "rxnorm_code": pl.String,
                "candidate_atc_code": pl.String,
                "candidate_atc_name": pl.String,
                "target_rxcui": pl.String,
                "mapping_basis": pl.String,
                "relation_depth": pl.Int64,
            }
        )
    )
    return mapping_df, candidate_df, used_overrides



def align_events(
    medications: pl.DataFrame,
    mapping: pl.DataFrame,
) -> pl.DataFrame:
    """Apply one dataset-scoped map while preserving every source row."""
    source_rows = medications.height

    mapping_for_join = mapping.select(
        pl.col("rxnorm_code").alias("SOURCE_CODE"),
        pl.col("rxnorm_description").alias("RXNORM_CANONICAL_NAME"),
        "atc_code",
        "atc_name",
        "mapping_status",
        "mapping_basis",
        "mapping_target_rxcui",
        "mapping_relation_depth",
        "candidate_count",
        "override_note",
    )

    aligned = (
        medications
        .with_row_index("_source_row_id")
        .with_columns(
            pl.col("CODE").alias("SOURCE_CODE"),
            (
                pl.col("SYSTEM").cast(pl.String)
                if "SYSTEM" in medications.columns
                else pl.lit("RxNorm")
            ).alias("SOURCE_SYSTEM"),
            pl.col("DESCRIPTION")
            .cast(pl.String)
            .alias("SOURCE_DESCRIPTION"),
        )
        .join(mapping_for_join, on="SOURCE_CODE", how="left")
        .with_columns(
            pl.col("atc_code").is_not_null().alias("INCLUDE_IN_MODEL"),
            pl.lit("medication_order").alias("EVENT_FAMILY"),
        )
        .with_columns(
            pl.when(pl.col("INCLUDE_IN_MODEL"))
            .then(pl.lit("ATC"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_SYSTEM"),
            pl.when(pl.col("INCLUDE_IN_MODEL"))
            .then(pl.col("atc_code"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_CODE"),
            pl.when(pl.col("INCLUDE_IN_MODEL"))
            .then(pl.col("atc_name"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("NORMALIZED_DESCRIPTION"),
            pl.col("mapping_status")
            .fill_null("unmapped")
            .alias("ALIGNMENT_STATUS"),
            pl.col("mapping_basis").alias("ALIGNMENT_METHOD"),
            pl.col("override_note").alias("ALIGNMENT_NOTE"),
        )
        .with_columns(
            pl.col("NORMALIZED_SYSTEM").alias("SYSTEM"),
            pl.col("NORMALIZED_CODE").alias("CODE"),
            pl.col("NORMALIZED_DESCRIPTION").alias("DESCRIPTION"),
            pl.col("ALIGNMENT_STATUS").alias("ATC_MAPPING_STATUS"),
            pl.col("ALIGNMENT_METHOD").alias("ATC_MAPPING_BASIS"),
            pl.col("mapping_target_rxcui").alias(
                "ATC_MAPPING_TARGET_RXCUI"
            ),
            pl.col("mapping_relation_depth").alias(
                "ATC_MAPPING_RELATION_DEPTH"
            ),
            pl.col("candidate_count")
            .fill_null(0)
            .alias("ATC_CANDIDATE_COUNT"),
            pl.col("override_note").alias("ATC_OVERRIDE_NOTE"),
        )
        .drop(
            "atc_code",
            "atc_name",
            "mapping_status",
            "mapping_basis",
            "mapping_target_rxcui",
            "mapping_relation_depth",
            "candidate_count",
            "override_note",
        )
        .sort("_source_row_id")
        .drop("_source_row_id")
    )

    if aligned.height != source_rows:
        raise RuntimeError(
            "Medication alignment changed the source row count: "
            f"{source_rows:,} -> {aligned.height:,}"
        )
    return aligned


def summarize_by(
    mapping_with_counts: pl.DataFrame,
    column: str,
) -> list[dict[str, Any]]:
    return (
        mapping_with_counts
        .filter(pl.col(column).is_not_null())
        .group_by(column)
        .agg(
            pl.len().alias("unique_rxnorm_codes"),
            pl.col("event_count").sum().alias("medication_events"),
        )
        .sort("medication_events", descending=True)
        .to_dicts()
    )



def build_report(
    dataset: str,
    medications: pl.DataFrame,
    aligned: pl.DataFrame,
    mapping: pl.DataFrame,
    rxnorm_dir: Path,
    override_path: Path | None,
    loaded_overrides: dict[str, dict[str, str]],
    used_overrides: set[str],
    input_path: Path,
    output_path: Path,
    mapping_path: Path,
    candidates_path: Path,
    report_path: Path,
    max_relationship_depth: int,
) -> dict[str, Any]:
    event_counts = (
        medications.group_by("CODE")
        .len(name="event_count")
        .rename({"CODE": "rxnorm_code"})
    )
    dataset_mapping = (
        mapping.join(event_counts, on="rxnorm_code", how="inner")
        .with_columns(pl.col("event_count").fill_null(0))
    )

    included_events = aligned.filter(pl.col("INCLUDE_IN_MODEL")).height
    mapped_codes = dataset_mapping.filter(
        pl.col("atc_code").is_not_null()
    ).height

    return {
        "pipeline": "medication_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "dataset": dataset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rxnorm_release": rxnorm_dir.parent.name,
        "max_relationship_depth": max_relationship_depth,
        "override_file": str(override_path) if override_path else None,
        "loaded_override_count": len(loaded_overrides),
        "used_override_count": len(used_overrides),
        "unused_override_codes": sorted(
            set(loaded_overrides) - used_overrides
        ),
        "input": str(input_path),
        "output": str(output_path),
        "mapping_output": str(mapping_path),
        "candidates_output": str(candidates_path),
        "report_output": str(report_path),
        "total_events": medications.height,
        "aligned_rows": aligned.height,
        "included_events": included_events,
        "event_coverage": (
            included_events / medications.height
            if medications.height else None
        ),
        "unique_rxnorm_codes": dataset_mapping.height,
        "mapped_rxnorm_codes": mapped_codes,
        "unique_code_coverage": (
            mapped_codes / dataset_mapping.height
            if dataset_mapping.height else None
        ),
        "mapping_status_summary": summarize_by(
            dataset_mapping, "mapping_status"
        ),
        "mapping_basis_summary": summarize_by(
            dataset_mapping.filter(pl.col("atc_code").is_not_null()),
            "mapping_basis",
        ),
        "unmapped_sample": (
            dataset_mapping
            .filter(pl.col("atc_code").is_null())
            .sort("event_count", descending=True)
            .select(
                "rxnorm_code",
                "rxnorm_description",
                "event_count",
            )
            .head(50)
            .to_dicts()
        ),
    }


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sizes",
        nargs="+",
        required=True,
        choices=("small", "full"),
        help=(
            "One or more dataset sizes to align. Each requested dataset receives "
            "its own mapping artifacts, built only from that dataset's RxCUIs."
        ),
    )
    parser.add_argument(
        "--rxnorm-dir",
        type=Path,
        default=Path(
            "resources/rxnorm/RxNorm_full_07062026/rrf"
        ),
        help=(
            "Directory containing RXNCONSO.RRF, RXNREL.RRF, "
            "and RXNSAT.RRF."
        ),
    )
    parser.add_argument(
        "--override-file",
        type=Path,
        default=Path(
            "config/alignment/medication_atc_overrides.csv"
        ),
        help=(
            "Explicit RxNorm-to-ATC mappings applied before "
            "automatic mapping."
        ),
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/interim/synthea_parquet"),
        help=(
            "Root directory containing source medication Parquet files."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/interim/EMR_aligned"),
        help="Root directory for aligned medication events.",
    )
    parser.add_argument(
        "--vocab-output-root",
        type=Path,
        default=Path("data/interim/vocab/medications"),
        help="Root directory containing one mapping subdirectory per dataset.",
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/alignment"),
        help="Root directory for JSON alignment reports.",
    )
    parser.add_argument(
        "--max-relationship-depth",
        type=int,
        default=2,
        help="Maximum RXNREL fallback traversal depth.",
    )
    parser.add_argument(
        "--unmapped-display-limit",
        type=int,
        default=25,
        help=(
            "Maximum number of unmapped medications shown in each "
            "human-readable completion summary."
        ),
    )

    logging_group = parser.add_mutually_exclusive_group()
    logging_group.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Show relationship traversal, terminology counts, "
            "and mapping progress details."
        ),
    )
    logging_group.add_argument(
        "--quiet",
        action="store_true",
        help=(
            "Suppress informational logging and human-readable summaries."
        ),
    )
    parser.add_argument(
        "--print-report",
        action="store_true",
        help=(
            "Print the complete JSON report to stdout. Multiple sizes "
            "are emitted as a JSON array."
        ),
    )



def parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build dataset-scoped RxNorm-to-ATC vocabularies and apply each "
            "one to its corresponding Synthea dataset."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run",
        help="Build dataset-scoped vocabularies and align requested datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_run_arguments(run_parser)
    return parser.parse_args(argv)


def configure_logging(*, verbose: bool, quiet: bool) -> None:
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )



def print_human_summary(
    report: dict[str, Any],
    *,
    unmapped_display_limit: int,
) -> None:
    total_events = int(report["total_events"])
    aligned_rows = int(report["aligned_rows"])
    included_events = int(report["included_events"])
    total_codes = int(report["unique_rxnorm_codes"])
    mapped_codes = int(report["mapped_rxnorm_codes"])

    event_coverage = float(report["event_coverage"] or 0.0)
    code_coverage = float(report["unique_code_coverage"] or 0.0)
    unmapped_event_count = total_events - included_events
    unmapped_code_count = total_codes - mapped_codes

    print(f"\nMedication alignment complete: {report['dataset']}")
    print(f"  Rows retained: {aligned_rows:,} / {total_events:,}")
    print(
        f"  ATC events:   {included_events:,} / "
        f"{total_events:,} ({event_coverage:.3%})"
    )
    print(
        f"  RxNorm codes: {mapped_codes:,} / "
        f"{total_codes:,} ({code_coverage:.3%})"
    )
    print(f"  Output:       {report['output']}")
    print(f"  Dataset map:  {report['mapping_output']}")
    print(f"  Report:       {report['report_output']}")

    if not unmapped_code_count:
        return

    print(
        f"  Unmapped:     {unmapped_code_count:,} RxNorm codes, "
        f"{unmapped_event_count:,} events retained but excluded"
    )
    if unmapped_display_limit == 0:
        return

    displayed_rows = list(report.get("unmapped_sample", []))[
        :unmapped_display_limit
    ]
    if not displayed_rows:
        return

    print("\nUnmapped medications")
    for row in displayed_rows:
        print(
            f"  {str(row['rxnorm_code']):>10}  "
            f"{int(row['event_count']):>10,} events  "
            f"{row['rxnorm_description']}"
        )



def get_dataset_paths(
    args: argparse.Namespace,
    size: str,
) -> dict[str, Path]:
    vocab_dir = args.vocab_output_root / size
    return {
        "input": args.input_root / size / "medications.parquet",
        "output": args.output_root / size / "medications.parquet",
        "report": args.report_root / f"medications_{size}.json",
        "vocab_dir": vocab_dir,
        "mapping": vocab_dir / "rxnorm_to_atc_map.parquet",
        "candidates": vocab_dir / "rxnorm_to_atc_candidates.parquet",
        "universe": vocab_dir / "rxnorm_code_universe.parquet",
        "manifest": vocab_dir / "manifest.json",
    }


def load_requested_datasets(
    args: argparse.Namespace,
    sizes: list[str],
) -> dict[str, pl.DataFrame]:
    medications_by_size: dict[str, pl.DataFrame] = {}
    for size in sizes:
        input_path = get_dataset_paths(args, size)["input"]
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        medications = read_medications(input_path)
        medications_by_size[size] = medications
        LOGGER.info(
            "Loaded %s medication events across %s RxCUIs (%s)",
            f"{medications.height:,}",
            f"{medications.get_column('CODE').n_unique():,}",
            size,
        )
    return medications_by_size


def align_dataset_size(
    *,
    args: argparse.Namespace,
    size: str,
    medications: pl.DataFrame,
    overrides: dict[str, dict[str, str]],
    rxnorm_ttys: dict[str, set[str]],
    atc_codes_by_rxcui: dict[str, dict[str, str]],
    canonical_names: dict[str, str],
    sat_path: Path,
    rel_path: Path,
) -> dict[str, Any]:
    """Build and apply one mapping whose scope is exactly one dataset."""
    paths = get_dataset_paths(args, size)

    universe = (
        medications
        .filter(pl.col("CODE").is_not_null() & (pl.col("CODE") != ""))
        .group_by("CODE")
        .agg(
            pl.len().alias("event_count"),
            pl.col("DESCRIPTION")
            .cast(pl.String)
            .drop_nulls()
            .first()
            .alias("source_description"),
        )
        .rename({"CODE": "rxnorm_code"})
        .sort("rxnorm_code")
        .with_columns(pl.lit(size).alias("source_dataset"))
    )
    source_rxcuis = set(universe.get_column("rxnorm_code").to_list())

    LOGGER.info(
        "Building dataset-scoped RxNorm-to-ATC map for %s RxCUIs (%s)",
        f"{len(source_rxcuis):,}",
        size,
    )

    active_ingredients, active_moieties = read_active_ingredient_attributes(
        sat_path, source_rxcuis
    )
    adjacency = (
        build_relationship_graph(
            rel_path, source_rxcuis, args.max_relationship_depth
        )
        if args.max_relationship_depth > 0
        else {}
    )

    mapping, candidates, used_overrides = build_mapping_tables(
        source_rxcuis,
        canonical_names,
        overrides,
        active_ingredients,
        active_moieties,
        adjacency,
        rxnorm_ttys,
        atc_codes_by_rxcui,
        args.max_relationship_depth,
    )
    mapping = mapping.with_columns(pl.lit(size).alias("source_dataset"))
    candidates = candidates.with_columns(
        pl.lit(size).alias("source_dataset")
    )

    paths["vocab_dir"].mkdir(parents=True, exist_ok=True)
    paths["output"].parent.mkdir(parents=True, exist_ok=True)
    paths["report"].parent.mkdir(parents=True, exist_ok=True)

    mapping.write_parquet(paths["mapping"], compression="zstd")
    candidates.write_parquet(paths["candidates"], compression="zstd")
    universe.write_parquet(paths["universe"], compression="zstd")

    manifest = {
        "pipeline": "medication_alignment",
        "pipeline_version": PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mapping_scope": "single_synthea_dataset",
        "dataset": size,
        "source_input": str(paths["input"]),
        "source_input_sha256": _sha256_file(paths["input"]),
        "source_input_size_bytes": paths["input"].stat().st_size,
        "source_event_count": medications.height,
        "source_code_count": len(source_rxcuis),
        "source_code_universe_sha256": _sha256_text(
            "\n".join(sorted(source_rxcuis))
        ),
        "rxnorm_release": args.rxnorm_dir.parent.name,
        "rxnorm_dir": str(args.rxnorm_dir),
        "override_file": str(args.override_file),
        "override_sha256": _sha256_file(args.override_file),
        "used_override_count": len(used_overrides),
        "unused_override_codes": sorted(set(overrides) - used_overrides),
        "mapping_output": str(paths["mapping"]),
        "candidates_output": str(paths["candidates"]),
        "universe_output": str(paths["universe"]),
        "mapped_code_count": mapping.filter(
            pl.col("atc_code").is_not_null()
        ).height,
        "max_relationship_depth": args.max_relationship_depth,
        "selection_context": "canonical_rxnorm_name_only",
        "other_dataset_partitions_scanned": False,
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    aligned = align_events(medications, mapping)
    aligned.write_parquet(paths["output"], compression="zstd")

    report = build_report(
        size,
        medications,
        aligned,
        mapping,
        args.rxnorm_dir,
        args.override_file,
        overrides,
        used_overrides,
        paths["input"],
        paths["output"],
        paths["mapping"],
        paths["candidates"],
        paths["report"],
        args.max_relationship_depth,
    )
    report["mapping_scope"] = "single_synthea_dataset"
    report["manifest_output"] = str(paths["manifest"])
    paths["report"].write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_alignment(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.max_relationship_depth < 0:
        raise ValueError("--max-relationship-depth must be nonnegative")
    if args.unmapped_display_limit < 0:
        raise ValueError("--unmapped-display-limit must be nonnegative")

    sizes = list(dict.fromkeys(args.sizes))
    conso_path = args.rxnorm_dir / "RXNCONSO.RRF"
    rel_path = args.rxnorm_dir / "RXNREL.RRF"
    sat_path = args.rxnorm_dir / "RXNSAT.RRF"
    for path in (conso_path, rel_path, sat_path):
        if not path.exists():
            raise FileNotFoundError(path)

    overrides = load_overrides(args.override_file)
    medications_by_size = load_requested_datasets(args, sizes)

    (
        rxnorm_ttys,
        atc_codes_by_rxcui,
        atc_names_by_code,
        canonical_names,
    ) = read_rxnorm_concepts(conso_path)
    validate_overrides_against_atc(overrides, atc_names_by_code)

    reports: list[dict[str, Any]] = []
    for size in sizes:
        report = align_dataset_size(
            args=args,
            size=size,
            medications=medications_by_size[size],
            overrides=overrides,
            rxnorm_ttys=rxnorm_ttys,
            atc_codes_by_rxcui=atc_codes_by_rxcui,
            canonical_names=canonical_names,
            sat_path=sat_path,
            rel_path=rel_path,
        )
        reports.append(report)
        if not args.quiet:
            print_human_summary(
                report,
                unmapped_display_limit=args.unmapped_display_limit,
            )

    if args.print_report:
        print(
            json.dumps(
                reports[0] if len(reports) == 1 else reports,
                indent=2,
            )
        )
    return reports


def main() -> None:
    args = parse_args()
    configure_logging(
        verbose=args.verbose,
        quiet=args.quiet,
    )

    if args.command == "run":
        run_alignment(args)
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
