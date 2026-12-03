"""Autoregressive future-trajectory rollouts for frozen SEEK forecasting cohorts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

from seek.evaluation.future_cohort import code_matches_outcome, load_future_forecast_cohort, normalize_clinical_code
from seek.evaluation.progress import ProgressReporter
from seek.inference.loading import SeekModelBundle
from seek.inference.parsing import parse_timeline
from seek.inference.schemas import RolloutSamplingConfig
from seek.tokenization.core import SEEK_TIME_BUCKETS

FUTURE_ROLLOUT_FORMAT_VERSION = "seek-future-rollout-v1"
FUTURE_ROLLOUT_SHARD_FORMAT_VERSION = "seek-future-rollout-shard-v1"
FUTURE_ROLLOUT_MERGE_COMPATIBILITY_FIELDS = (
    "format_version",
    "task",
    "run_name",
    "run_identity",
    "artifact_name",
    "artifact_step",
    "sampling",
    "execution",
)
_TIME_BUCKETS = {bucket.token: bucket for bucket in SEEK_TIME_BUCKETS}
_LARGEST_BUCKET = SEEK_TIME_BUCKETS[-1]


def _time_run_representative_seconds(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    largest = _LARGEST_BUCKET.token
    if all(token == largest for token in tokens):
        count = len(tokens)
        width = float(_LARGEST_BUCKET.upper_seconds)
        return 0.75 * width if count == 1 else count * width
    lower = sum(float(_TIME_BUCKETS[token].lower_seconds) for token in tokens)
    upper = sum(float(_TIME_BUCKETS[token].upper_seconds) for token in tokens)
    return (lower + upper) / 2.0


def generated_elapsed_seconds(token_ids: Sequence[int], *, vocabulary: Any) -> float:
    """Representative elapsed time encoded by generated TIME token runs."""

    elapsed = 0.0
    index = 0
    ids = tuple(int(value) for value in token_ids)
    while index < len(ids):
        if vocabulary.category(ids[index]) != "time":
            index += 1
            continue
        run: list[str] = []
        while index < len(ids) and vocabulary.category(ids[index]) == "time":
            token = vocabulary.token(ids[index])
            if token not in _TIME_BUCKETS:
                break
            run.append(token)
            index += 1
        elapsed += _time_run_representative_seconds(run)
    return elapsed


def _horizon_match(
    token_ids: Sequence[int],
    *,
    vocabulary: Any,
    horizon_seconds: float,
) -> tuple[int, str, bool] | None:
    """Find the first horizon/terminal boundary in generated tokens."""

    elapsed = 0.0
    index = 0
    ids = tuple(int(value) for value in token_ids)
    death_id = None
    timeline_end_id = None
    patient_separator_id = None
    for token, name in (("[DEATH]", "death"), ("[TIMELINE_END]", "timeline"), ("[PATIENT_SEPARATOR]", "separator")):
        try:
            token_id = vocabulary.token_id(token)
        except KeyError:
            token_id = None
        if name == "death":
            death_id = token_id
        elif name == "timeline":
            timeline_end_id = token_id
        else:
            patient_separator_id = token_id

    while index < len(ids):
        token_id = ids[index]
        if death_id is not None and token_id == death_id:
            return index, "death_before_horizon", True
        if timeline_end_id is not None and token_id == timeline_end_id:
            return index, "timeline_end_before_horizon", False
        if patient_separator_id is not None and token_id == patient_separator_id:
            return index, "patient_boundary_before_horizon", False
        if vocabulary.category(token_id) != "time":
            index += 1
            continue
        run_start = index
        run: list[str] = []
        while index < len(ids) and vocabulary.category(ids[index]) == "time":
            token = vocabulary.token(ids[index])
            if token not in _TIME_BUCKETS:
                break
            run.append(token)
            index += 1
            # Check each prefix of a long run.  If the representative elapsed
            # crosses the fixed horizon, no subsequent clinical event can be
            # assigned before that horizon under the frozen representative-time
            # convention.
            candidate = elapsed + _time_run_representative_seconds(run)
            if candidate >= horizon_seconds:
                return index - 1, "horizon_reached", True
        elapsed += _time_run_representative_seconds(run)
        if index == run_start:
            index += 1
    return None


def _next_encounter_match(
    token_ids: Sequence[int],
    *,
    vocabulary: Any,
) -> tuple[int, str, bool] | None:
    """Stop at the first structurally complete next encounter."""

    ids = tuple(int(value) for value in token_ids)
    open_type: str | None = None
    for index, token_id in enumerate(ids):
        token = vocabulary.token(token_id)
        category = vocabulary.category(token_id)
        if token == "[DEATH]":
            return index, "death_before_next_encounter", False
        if token == "[TIMELINE_END]":
            return index, "timeline_end_before_next_encounter", False
        if token == "[PATIENT_SEPARATOR]":
            return index, "patient_boundary_before_next_encounter", False
        if category == "encounter_start":
            encounter_type = token.removeprefix("ENCOUNTER_START//")
            if open_type is not None:
                return index, "nested_encounter_start", False
            open_type = encounter_type
            continue
        if category == "encounter_end":
            encounter_type = token.removeprefix("ENCOUNTER_END//")
            if open_type is None:
                return index, "orphan_encounter_end", False
            if encounter_type != open_type:
                return index, "mismatched_encounter_end", False
            return index, "next_encounter_complete", True
    return None


def _disease_outcome_match(
    *,
    generated_token_ids: Sequence[int],
    vocabulary: Any,
    outcome_prefixes: Sequence[str],
    outcome_exact_codes: Sequence[str],
    horizon_seconds: float,
) -> tuple[int, str, bool] | None:
    """Return the generated token boundary of the first incident target outcome.

    Disease-risk trajectories can stop as soon as the outcome occurs because all
    cumulative-risk labels at or beyond that event time are then determined.
    """

    if not (outcome_prefixes or outcome_exact_codes):
        return None
    generated = tuple(int(value) for value in generated_token_ids)
    parsed = parse_timeline(generated, vocabulary=vocabulary, mode="prompt")
    for event in parsed.events:
        if not event.is_valid:
            continue
        if event.elapsed_representative_seconds > horizon_seconds:
            continue
        normalized = normalize_clinical_code(event.code)
        canonical = event.code if normalized is None else normalized[1]
        if code_matches_outcome(
            canonical,
            prefixes=outcome_prefixes,
            exact_codes=outcome_exact_codes,
        ):
            return max(0, int(event.token_end_exclusive) - 1), "outcome_reached", True
    return None


@contextmanager
def _seeded_rng(seed: int, *, device: Any):
    import torch

    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[index]):
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
            yield
        return
    if device.type == "cpu":
        with torch.random.fork_rng():
            torch.manual_seed(int(seed))
            yield
        return
    torch.manual_seed(int(seed))
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.manual_seed(int(seed))
    yield


def _generation_arguments(
    *,
    bundle: SeekModelBundle,
    input_ids: Any,
    attention_mask: Any,
    new_tokens: int,
    config: RolloutSamplingConfig,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(new_tokens),
        "do_sample": bool(config.do_sample),
        "repetition_penalty": float(config.repetition_penalty),
        "pad_token_id": bundle.vocabulary.token_id("[PAD]"),
        "eos_token_id": bundle.vocabulary.token_id("[TIMELINE_END]"),
        "use_cache": True,
        "return_dict_in_generate": True,
        "output_scores": False,
    }
    if config.do_sample:
        arguments.update(
            {
                "temperature": float(config.temperature),
                "top_p": float(config.top_p),
                "top_k": int(config.top_k),
            }
        )
    return arguments


def _generate_one(
    *,
    bundle: SeekModelBundle,
    prompt_token_ids: Sequence[int],
    task: str,
    horizon_days: int | None,
    config: RolloutSamplingConfig,
    chunk_new_tokens: int,
    rollout_id: int,
    outcome_prefixes: Sequence[str] = (),
    outcome_exact_codes: Sequence[str] = (),
) -> dict[str, Any]:
    import torch

    if chunk_new_tokens < 1:
        raise ValueError("chunk_new_tokens must be positive")
    total_budget = int(config.max_new_tokens)
    if total_budget < 1:
        raise ValueError("max_new_tokens must be positive")
    prompt = tuple(int(value) for value in prompt_token_ids)
    generated: list[int] = []
    prompt_tokens_removed_max = 0
    stop_reason = "max_new_tokens"
    reached_requested_stop = False
    horizon_seconds = None if horizon_days is None else float(horizon_days) * 86400.0
    seed = int(config.base_seed) + int(rollout_id)
    started = time.perf_counter()

    with _seeded_rng(seed, device=bundle.device), torch.inference_mode():
        while len(generated) < total_budget:
            remaining = total_budget - len(generated)
            budget = min(int(chunk_new_tokens), remaining, bundle.context_length - 1)
            logical = (*prompt, *generated)
            maximum_input = bundle.context_length - budget
            if maximum_input < 1:
                raise ValueError("future rollout chunk leaves no room for model input")
            input_start = max(0, len(logical) - maximum_input)
            prompt_tokens_removed_max = max(prompt_tokens_removed_max, input_start)
            effective = logical[input_start:]
            input_ids = torch.tensor([effective], dtype=torch.long, device=bundle.device)
            attention_mask = torch.ones_like(input_ids)
            output = bundle.model.generate(
                **_generation_arguments(
                    bundle=bundle,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    new_tokens=budget,
                    config=config,
                )
            )
            new_ids = [int(value) for value in output.sequences[0][len(effective) :].tolist()]
            if not new_ids:
                stop_reason = "empty_generation"
                break
            generated.extend(new_ids)

            if task == "next_encounter":
                match = _next_encounter_match(generated, vocabulary=bundle.vocabulary)
            else:
                if horizon_seconds is None:
                    raise ValueError(f"{task} requires a horizon")
                horizon_match = _horizon_match(
                    generated,
                    vocabulary=bundle.vocabulary,
                    horizon_seconds=horizon_seconds,
                )
                outcome_match = (
                    _disease_outcome_match(
                        generated_token_ids=generated,
                        vocabulary=bundle.vocabulary,
                        outcome_prefixes=outcome_prefixes,
                        outcome_exact_codes=outcome_exact_codes,
                        horizon_seconds=horizon_seconds,
                    )
                    if task == "disease_risk"
                    else None
                )
                candidates = [value for value in (horizon_match, outcome_match) if value is not None]
                match = min(candidates, key=lambda value: value[0]) if candidates else None
            if match is not None:
                terminal_index, stop_reason, reached_requested_stop = match
                generated = generated[: terminal_index + 1]
                break
            # HF stops automatically at timeline end because it is EOS.  If no
            # explicit matcher saw it (e.g. backend-specific empty score behavior),
            # do not repeatedly feed the terminal token into another chunk.
            try:
                eos_id = bundle.vocabulary.token_id("[TIMELINE_END]")
            except KeyError:
                eos_id = None
            if eos_id is not None and eos_id in new_ids:
                stop_reason = "timeline_end_before_requested_boundary"
                break

    elapsed_wall = time.perf_counter() - started
    generated_tuple = tuple(generated)
    covered_seconds = generated_elapsed_seconds(generated_tuple, vocabulary=bundle.vocabulary)

    # The forecast prompt ends at a completed encounter boundary, so generated
    # structure and elapsed future time can be parsed independently of the
    # potentially very long historical prompt.  This keeps long-horizon parsing
    # linear in generated trajectory length rather than prompt+trajectory length.
    parsed = parse_timeline(generated_tuple, vocabulary=bundle.vocabulary, mode="prompt")
    event_rows: list[dict[str, Any]] = []
    for event in parsed.events:
        normalized = normalize_clinical_code(event.code)
        canonical_code = event.code if normalized is None else normalized[1]
        event_rows.append(
            {
                "event_index": event.event_index,
                "event_type": event.event_type,
                "code": canonical_code,
                "value": None if event.value is None else str(event.value),
                "relative_elapsed_seconds": max(0.0, event.elapsed_representative_seconds),
                "is_valid": event.is_valid,
                "validation_errors": list(event.validation_errors),
            }
        )

    next_start = next((row for row in event_rows if row["event_type"] == "encounter_start" and row["is_valid"]), None)
    death = next((row for row in event_rows if row["event_type"] == "death" and row["is_valid"]), None)
    return {
        "rollout_id": int(rollout_id),
        "seed": seed,
        "generated_token_ids": list(generated_tuple),
        "generated_token_count": len(generated_tuple),
        "stop_reason": stop_reason,
        "reached_requested_stop": bool(reached_requested_stop),
        "covered_representative_seconds": covered_seconds,
        "covered_representative_days": covered_seconds / 86400.0,
        "logical_prompt_token_count": len(prompt),
        "prompt_tokens_removed_max": prompt_tokens_removed_max,
        "used_sliding_window": prompt_tokens_removed_max > 0 or len(prompt) + len(generated_tuple) > bundle.context_length,
        "wall_seconds": elapsed_wall,
        "predicted_next_encounter_type": None if next_start is None else str(next_start["code"]).removeprefix("ENCOUNTER_START//"),
        "predicted_next_delay_days": None if next_start is None else float(next_start["relative_elapsed_seconds"]) / 86400.0,
        "death_before_requested_boundary": death is not None,
        "events": event_rows,
    }


def _sampling_manifest(
    sampling: RolloutSamplingConfig,
    *,
    chunk_new_tokens: int,
    task: str,
) -> dict[str, Any]:
    return {
        "num_rollouts": int(sampling.num_rollouts),
        "max_new_tokens": int(sampling.max_new_tokens),
        "do_sample": bool(sampling.do_sample),
        "temperature": float(sampling.temperature),
        "top_p": float(sampling.top_p),
        "top_k": int(sampling.top_k),
        "repetition_penalty": float(sampling.repetition_penalty),
        "base_seed": int(sampling.base_seed),
        "context_policy": str(sampling.context_policy),
        "chunk_new_tokens": int(chunk_new_tokens),
        "time_horizon_convention": "SEEK time-bucket representative seconds",
        "sliding_context": True,
        "disease_outcome_early_stop": task == "disease_risk",
    }


def rollout_shard_index(
    evaluation_case_id: str,
    rollout_id: int,
    *,
    shard_count: int,
) -> int:
    """Deterministically assign one (case, rollout) unit to a worker shard."""

    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    payload = f"{evaluation_case_id}\0{int(rollout_id)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % int(shard_count)


def future_rollout_shard_root(output_root: Path, *, shard_count: int, shard_index: int) -> Path:
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"shard_index must be in [0, {shard_count}); observed={shard_index}")
    return Path(output_root).resolve() / "shards" / f"shard-{shard_index:05d}-of-{shard_count:05d}"


def _work_key(evaluation_case_id: str, rollout_id: int) -> tuple[str, int]:
    return str(evaluation_case_id), int(rollout_id)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_rollout_journal(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Read completed rollout records from an append-only shard journal.

    A partially written final line is ignored. Any malformed interior line is an
    error because silently skipping it could hide corruption of completed work.
    """

    result: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return result
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    valid_bytes = 0
    repair_trailing_newline = False
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        is_last = index == len(lines) - 1
        try:
            payload = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if is_last and not line.endswith(b"\n"):
                # Abrupt termination may leave one incomplete append. Remove
                # only that trailing fragment so the next append starts cleanly.
                path.write_bytes(raw[:valid_bytes])
                break
            raise ValueError(f"Malformed future-rollout journal line {index + 1}: {path}")
        rollout = payload.get("rollout") or {}
        key = _work_key(rollout.get("evaluation_case_id"), rollout.get("rollout_id"))
        if key in result:
            raise ValueError(f"Duplicate future-rollout journal work unit {key}: {path}")
        result[key] = payload
        valid_bytes += len(line)
        if is_last and not line.endswith(b"\n"):
            repair_trailing_newline = True
    if repair_trailing_newline:
        with path.open("ab") as handle:
            handle.write(b"\n")
    return result


def _append_rollout_journal(path: Path, payload: Mapping[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(dict(payload), separators=(",", ":"), sort_keys=True, default=str) + "\n").encode("utf-8")
    with path.open("ab") as handle:
        handle.write(data)
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


def _shard_state(
    *,
    bundle: SeekModelBundle,
    cohort_manifest: Mapping[str, Any],
    task: str,
    sampling_manifest: Mapping[str, Any],
    shard_count: int,
    shard_index: int,
    limit: int | None,
) -> dict[str, Any]:
    return {
        "format_version": FUTURE_ROLLOUT_SHARD_FORMAT_VERSION,
        "task": task,
        "cohort_name": cohort_manifest["name"],
        "cohort_identity": cohort_manifest["cohort_identity"],
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "sampling": dict(sampling_manifest),
        "execution": bundle.execution_metadata,
        "shard_count": int(shard_count),
        "shard_index": int(shard_index),
        "shard_unit": "case_rollout_pair_sha256_v1",
        "limit": None if limit is None else int(limit),
    }


def _validate_shard_state(observed: Mapping[str, Any], expected: Mapping[str, Any], *, path: Path) -> None:
    keys = (
        "format_version", "task", "cohort_name", "cohort_identity", "run_name", "run_identity",
        "artifact_name", "artifact_step", "sampling", "execution", "shard_count", "shard_index", "shard_unit", "limit",
    )
    mismatches = [
        f"{key}: observed={observed.get(key)!r}, expected={expected.get(key)!r}"
        for key in keys
        if observed.get(key) != expected.get(key)
    ]
    if mismatches:
        raise ValueError(
            f"Future-rollout shard state is incompatible with this invocation: {path}\n  - "
            + "\n  - ".join(mismatches)
        )


def run_future_forecast_rollouts(
    *,
    bundle: SeekModelBundle,
    cohort_root: Path,
    sampling: RolloutSamplingConfig,
    chunk_new_tokens: int,
    limit: int | None = None,
    progress: ProgressReporter | None = None,
    output_root: Path | None = None,
    shard_count: int = 1,
    shard_index: int = 0,
    resume_partials: bool = True,
    restart_shard: bool = False,
    journal_fsync: bool = False,
) -> dict[str, Any]:
    """Generate one deterministic, resumable shard of future trajectories.

    Work is assigned at the (evaluation_case_id, rollout_id) level, so shards are
    balanced even when patient trajectories have very different lengths. Each
    completed rollout is appended to a per-shard journal before generation
    continues. Re-running the same shard with ``resume_partials=True`` therefore
    regenerates only missing units.
    """

    manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:limit]
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"shard_index must be in [0, {shard_count}); observed={shard_index}")

    task = str(manifest["task"])
    cohort_parameters = manifest.get("parameters") or {}
    horizons = [int(value) for value in cohort_parameters.get("horizons_days", [])]
    max_horizon = max(horizons) if horizons else None
    outcome_prefixes = tuple(str(value) for value in cohort_parameters.get("outcome_code_prefixes", []) or [])
    outcome_exact_codes = tuple(str(value) for value in cohort_parameters.get("outcome_exact_codes", []) or [])
    sampling_manifest = _sampling_manifest(sampling, chunk_new_tokens=chunk_new_tokens, task=task)

    units: list[tuple[dict[str, Any], int]] = []
    for case in cases:
        case_id = str(case["evaluation_case_id"])
        for rollout_id in range(int(sampling.num_rollouts)):
            if rollout_shard_index(case_id, rollout_id, shard_count=shard_count) == shard_index:
                units.append((case, rollout_id))

    journal_records: dict[tuple[str, int], dict[str, Any]] = {}
    shard_root: Path | None = None
    state_path: Path | None = None
    journal_path: Path | None = None
    if output_root is not None:
        shard_root = future_rollout_shard_root(output_root, shard_count=shard_count, shard_index=shard_index)
        if restart_shard and shard_root.exists():
            shutil.rmtree(shard_root)
        shard_root.mkdir(parents=True, exist_ok=True)
        state_path = shard_root / "shard_state.json"
        journal_path = shard_root / "rollout_journal.jsonl"
        expected_state = _shard_state(
            bundle=bundle,
            cohort_manifest=manifest,
            task=task,
            sampling_manifest=sampling_manifest,
            shard_count=shard_count,
            shard_index=shard_index,
            limit=limit,
        )
        if state_path.exists():
            observed_state = json.loads(state_path.read_text(encoding="utf-8"))
            _validate_shard_state(observed_state, expected_state, path=state_path)
            if not resume_partials and journal_path.exists() and journal_path.stat().st_size:
                raise FileExistsError(
                    f"Partial shard output already exists: {shard_root}. Use --resume-partials or --restart-shard."
                )
        else:
            _atomic_write_json(state_path, expected_state)
        if resume_partials:
            journal_records = _load_rollout_journal(journal_path)

    expected_keys = {_work_key(case["evaluation_case_id"], rid) for case, rid in units}
    extra = sorted(set(journal_records) - expected_keys)
    if extra:
        raise ValueError(f"Shard journal contains {len(extra)} work units not assigned to this shard; first={extra[0]}")

    total = len(units)
    reused_initial = len(journal_records)
    completed = reused_initial
    if progress is not None:
        progress.reset(label=f"future-rollout/{task}/shard-{shard_index + 1}-of-{shard_count}")
        if completed:
            progress.progress(completed, total, message=f"reused={completed:,} persisted rollout(s)")
    started = time.perf_counter()

    for case, rollout_id in units:
        key = _work_key(case["evaluation_case_id"], rollout_id)
        if key in journal_records:
            continue
        row = _generate_one(
            bundle=bundle,
            prompt_token_ids=case["prompt_token_ids"],
            task=task,
            horizon_days=max_horizon,
            config=sampling,
            chunk_new_tokens=chunk_new_tokens,
            rollout_id=rollout_id,
            outcome_prefixes=outcome_prefixes,
            outcome_exact_codes=outcome_exact_codes,
        )
        base = {
            "evaluation_case_id": case["evaluation_case_id"],
            "subject_id": int(case["subject_id"]),
            "selection_order": int(case["selection_order"]),
            "task": task,
            **{key_name: value for key_name, value in row.items() if key_name not in {"events", "generated_token_ids"}},
            "generated_token_ids": row["generated_token_ids"],
        }
        event_rows = [
            {
                "evaluation_case_id": case["evaluation_case_id"],
                "rollout_id": int(rollout_id),
                "task": task,
                **event,
            }
            for event in row["events"]
        ]
        payload = {"rollout": base, "events": event_rows}
        if journal_path is not None:
            _append_rollout_journal(journal_path, payload, fsync=journal_fsync)
        journal_records[key] = payload
        completed += 1
        if progress is not None:
            progress.progress(
                completed,
                total,
                message=f"case={case['evaluation_case_id']}; rollout={rollout_id + 1}/{sampling.num_rollouts}",
            )

    missing = sorted(expected_keys - set(journal_records))
    if missing:
        raise RuntimeError(f"Shard completed generation loop with {len(missing)} missing rollout(s); first={missing[0]}")

    ordered_payloads = [journal_records[key] for key in sorted(journal_records)]
    records = [dict(payload["rollout"]) for payload in ordered_payloads]
    events = [dict(event) for payload in ordered_payloads for event in payload.get("events", [])]
    runtime = time.perf_counter() - started
    result = {
        "format_version": FUTURE_ROLLOUT_FORMAT_VERSION,
        "task": task,
        "cohort": {
            "name": manifest["name"],
            "identity": manifest["cohort_identity"],
            "case_count": len({str(row["evaluation_case_id"]) for row in records}),
            "source_case_count": len(cases),
        },
        "run_name": bundle.run_name,
        "run_identity": bundle.metadata.run_identity,
        "artifact_name": bundle.artifact.name,
        "artifact_step": bundle.artifact.step,
        "sampling": sampling_manifest,
        "execution": bundle.execution_metadata,
        "runtime_seconds": float(sum(float(row.get("wall_seconds") or 0.0) for row in records)),
        "invocation_runtime_seconds": runtime,
        "rollouts": records,
        "events": events,
        "cohort_outcome_rows": len(outcomes),
        "work": {
            "shard_count": int(shard_count),
            "shard_index": int(shard_index),
            "shard_unit": "case_rollout_pair_sha256_v1",
            "assigned_rollouts": int(total),
            "reused_rollouts": int(reused_initial),
            "completed_rollouts": len(records),
            "journal": None if journal_path is None else str(journal_path),
        },
    }
    if state_path is not None:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state.update({
            "status": "complete",
            "assigned_rollouts": int(total),
            "completed_rollouts": len(records),
            "runtime_seconds_last_invocation": runtime,
        })
        _atomic_write_json(state_path, state)
    return result


def write_future_forecast_rollouts(result: Mapping[str, Any], output_root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rollout_path = root / "future_rollouts.parquet"
    event_path = root / "future_events.parquet"
    pl.DataFrame(result["rollouts"], infer_schema_length=None).write_parquet(rollout_path, compression="zstd", statistics=True)
    events = list(result["events"])
    if events:
        pl.DataFrame(events, infer_schema_length=None).write_parquet(event_path, compression="zstd", statistics=True)
    else:
        pl.DataFrame({"evaluation_case_id": [], "rollout_id": []}).write_parquet(event_path, compression="zstd")
    manifest = {key: value for key, value in result.items() if key not in {"rollouts", "events"}}
    manifest["rollout_count"] = len(result["rollouts"])
    manifest["event_count"] = len(events)
    manifest["files"] = {"rollouts": rollout_path.name, "events": event_path.name}
    path = root / "future_rollout_manifest.json"
    _atomic_write_json(path, manifest)
    return {"manifest": path, "rollouts": rollout_path, "events": event_path}


def load_future_forecast_rollouts(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import polars as pl

    root = Path(path).resolve()
    if root.is_file():
        root = root.parent
    manifest = json.loads((root / "future_rollout_manifest.json").read_text(encoding="utf-8"))
    rollouts = pl.read_parquet(root / manifest["files"]["rollouts"]).to_dicts()
    events = pl.read_parquet(root / manifest["files"]["events"]).to_dicts()
    return manifest, rollouts, events


def future_rollout_manifest_compatibility_errors(
    reference: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> list[str]:
    """Return fields that make two completed rollout shards incompatible."""

    return [
        field
        for field in FUTURE_ROLLOUT_MERGE_COMPATIBILITY_FIELDS
        if observed.get(field) != reference.get(field)
    ]


def merge_future_forecast_rollout_shards(
    *,
    cohort_root: Path,
    input_root: Path,
    expected_num_rollouts: int,
    expected_shards: int,
    limit: int | None = None,
) -> dict[str, Any]:
    """Validate and merge independently generated rollout shards.

    Validation is performed using only the small case/rollout key columns. The
    heavy token/event payloads are then concatenated lazily into canonical
    Parquet files, making the merge suitable for long-horizon runs.
    """

    import polars as pl

    if expected_num_rollouts < 1 or expected_shards < 1:
        raise ValueError("expected_num_rollouts and expected_shards must be positive")
    cohort_manifest, cases, outcomes = load_future_forecast_cohort(cohort_root)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:limit]
    root = Path(input_root).resolve()
    shard_dirs = [future_rollout_shard_root(root, shard_count=expected_shards, shard_index=i) for i in range(expected_shards)]
    missing_dirs = [str(path) for path in shard_dirs if not (path / "future_rollout_manifest.json").exists()]
    if missing_dirs:
        raise FileNotFoundError(f"Missing {len(missing_dirs)} completed rollout shard(s); first={missing_dirs[0]}")

    manifests: list[dict[str, Any]] = []
    rollout_paths: list[Path] = []
    event_paths: list[Path] = []
    observed_keys: set[tuple[str, int]] = set()
    duplicate_keys: list[tuple[str, int]] = []
    for shard_index, shard_dir in enumerate(shard_dirs):
        manifest_path = shard_dir / "future_rollout_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifests.append(manifest)
        work = manifest.get("work") or {}
        if int(work.get("shard_count", -1)) != expected_shards or int(work.get("shard_index", -1)) != shard_index:
            raise ValueError(f"Shard metadata mismatch: {manifest_path}")
        if str((manifest.get("cohort") or {}).get("identity")) != str(cohort_manifest["cohort_identity"]):
            raise ValueError(f"Shard cohort identity mismatch: {manifest_path}")
        rollout_path = shard_dir / manifest["files"]["rollouts"]
        event_path = shard_dir / manifest["files"]["events"]
        rollout_paths.append(rollout_path)
        event_paths.append(event_path)
        key_rows = pl.read_parquet(rollout_path, columns=["evaluation_case_id", "rollout_id"]).iter_rows()
        for case_id, rollout_id in key_rows:
            key = _work_key(case_id, rollout_id)
            if rollout_shard_index(key[0], key[1], shard_count=expected_shards) != shard_index:
                raise ValueError(f"Rollout {key} is stored in the wrong shard {shard_index}")
            if key in observed_keys:
                duplicate_keys.append(key)
            observed_keys.add(key)

    reference = manifests[0]
    if not isinstance(reference.get("execution"), dict) or not reference.get("execution"):
        raise ValueError("Completed rollout shards are missing execution metadata; regenerate them with the current runtime contract")
    if int((reference.get("sampling") or {}).get("num_rollouts", -1)) != int(expected_num_rollouts):
        raise ValueError(
            "Merged shard sampling num_rollouts differs from --num-rollouts: "
            f"observed={(reference.get('sampling') or {}).get('num_rollouts')}, expected={expected_num_rollouts}"
        )
    for manifest in manifests[1:]:
        mismatches = future_rollout_manifest_compatibility_errors(reference, manifest)
        if mismatches:
            raise ValueError(f"Incompatible shard manifests differ in {mismatches}")
    if duplicate_keys:
        raise ValueError(f"Duplicate rollout keys across shards: count={len(duplicate_keys)}, first={duplicate_keys[0]}")

    expected_keys = {
        _work_key(case["evaluation_case_id"], rollout_id)
        for case in cases
        for rollout_id in range(int(expected_num_rollouts))
    }
    missing = sorted(expected_keys - observed_keys)
    extra = sorted(observed_keys - expected_keys)
    if missing or extra:
        raise ValueError(
            f"Rollout shard completeness failure: missing={len(missing)}, extra={len(extra)}"
            + (f", first_missing={missing[0]}" if missing else "")
            + (f", first_extra={extra[0]}" if extra else "")
        )

    root.mkdir(parents=True, exist_ok=True)
    rollout_output = root / "future_rollouts.parquet"
    event_output = root / "future_events.parquet"
    rollout_scan = pl.scan_parquet([str(path) for path in rollout_paths])
    if hasattr(rollout_scan, "sink_parquet"):
        rollout_scan.sink_parquet(rollout_output, compression="zstd", statistics=True)
    else:
        rollout_scan.collect().write_parquet(rollout_output, compression="zstd", statistics=True)

    nonempty_event_paths: list[str] = []
    for path, manifest in zip(event_paths, manifests, strict=True):
        if int(manifest.get("event_count", 0)) > 0:
            nonempty_event_paths.append(str(path))
    if nonempty_event_paths:
        event_scan = pl.scan_parquet(nonempty_event_paths)
        if hasattr(event_scan, "sink_parquet"):
            event_scan.sink_parquet(event_output, compression="zstd", statistics=True)
        else:
            event_scan.collect().write_parquet(event_output, compression="zstd", statistics=True)
    else:
        pl.DataFrame({"evaluation_case_id": [], "rollout_id": []}).write_parquet(event_output, compression="zstd")

    merged_manifest = {key: value for key, value in reference.items() if key not in {"files", "work", "rollout_count", "event_count", "runtime_seconds"}}
    merged_manifest["cohort"] = {
        "name": cohort_manifest["name"],
        "identity": cohort_manifest["cohort_identity"],
        "case_count": len(cases),
    }
    merged_manifest["runtime_seconds"] = float(sum(float(row.get("runtime_seconds") or 0.0) for row in manifests))
    merged_manifest["rollout_count"] = len(observed_keys)
    merged_manifest["event_count"] = int(sum(int(row.get("event_count") or 0) for row in manifests))
    merged_manifest["cohort_outcome_rows"] = len(outcomes)
    merged_manifest["distributed_execution"] = {
        "format_version": FUTURE_ROLLOUT_SHARD_FORMAT_VERSION,
        "shard_count": int(expected_shards),
        "shard_unit": "case_rollout_pair_sha256_v1",
        "validated_complete": True,
    }
    merged_manifest["files"] = {"rollouts": rollout_output.name, "events": event_output.name}
    manifest_output = root / "future_rollout_manifest.json"
    _atomic_write_json(manifest_output, merged_manifest)
    return {
        "manifest": manifest_output,
        "rollouts": rollout_output,
        "events": event_output,
        "rollout_count": len(observed_keys),
        "event_count": merged_manifest["event_count"],
        "shard_count": int(expected_shards),
    }
