"""Task-specific supervised risk baselines for SEEK future forecasting.

This experiment mirrors the key comparison in the Curiosity paper while using
SEEK's frozen v1.1 task semantics.  Training/tuning prediction boundaries are
constructed with the same eligibility, censoring, grace-period, prevalent-
disease, and outcome-label logic as the frozen held-out panels.  Patient prompts
are encoded as bag-of-token-count vectors over the full frozen SEEK vocabulary.

The module performs no SEEK model inference.  It trains task-specific supervised
models and predicts on the exact frozen held-out evaluation_case_ids so reporting
can make paired comparisons with retained SEEK Monte Carlo probabilities.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seek.evaluation.future_cohort import (
    _attach_case_times,
    _candidate_subject_ids,
    _load_meds_events,
)
from seek.evaluation.shared_future_panel import (
    LONG_HORIZONS_DAYS,
    LONG_OUTCOMES,
    SHORT_HORIZONS_DAYS,
    SHORT_PANEL_TYPES,
    _death_time_v1_1,
    _encounter_start_times,
    _first_disease_time,
    _first_short_event_time,
    _has_ascertainment,
    _label_event_outcome,
    _panel_short_outcomes,
    _prevalent_disease,
    _prior_completed_count,
    _select_one_index_per_subject_unbiased,
)
from seek.inference.cases import find_encounter_cases, load_subject_sequences
from seek.inference.vocabulary import SeekVocabulary

BASELINE_FORMAT_VERSION = "seek-supervised-risk-baselines-v1"
PANEL_ORDER = ("inpatient_discharge", "ed_discharge", "ambulatory", "long_term_shared")
DEFAULT_SEED = 1729
DEFAULT_TRAIN_MAX_CASES = 20_000
DEFAULT_TUNING_MAX_CASES = 5_000
DEFAULT_CANDIDATE_SUBJECTS = 100_000
DEFAULT_LOGISTIC_ALPHAS = (1e-6, 1e-5, 1e-4)


def _select_split_cases(
    *,
    panel: str,
    split: str,
    tokenized_root: Path,
    meds_root: Path,
    vocabulary: SeekVocabulary,
    max_cases: int,
    candidate_subjects: int,
    seed: int,
    minimum_prior_encounters: int,
    transition_grace_hours: float,
) -> tuple[list[dict[str, Any]], dict[int, Any], dict[int, list[dict[str, Any]]], Counter[str], int]:
    """Select one deterministic eligible index per subject on train/tuning.

    This intentionally mirrors ``shared_future_panel._select_panel_cases`` but
    does not require a fixed target size: a supervised baseline should use all
    eligible examples up to ``max_cases`` rather than fail if a split contains
    fewer examples than a held-out panel target.
    """
    if split not in {"train", "tuning"}:
        raise ValueError(f"Supervised baseline construction supports train/tuning, got {split!r}")
    is_long = panel == "long_term_shared"
    if panel not in {*SHORT_PANEL_TYPES, "long_term_shared"}:
        raise ValueError(f"Unsupported panel: {panel}")
    allowed = SHORT_PANEL_TYPES["ambulatory"] if is_long else SHORT_PANEL_TYPES[panel]
    max_horizon = max(LONG_HORIZONS_DAYS if is_long else SHORT_HORIZONS_DAYS)

    subject_ids = _candidate_subject_ids(
        tokenized_root,
        split=split,
        candidate_subjects=int(candidate_subjects),
        seed=int(seed),
    )
    sequences = load_subject_sequences(tokenized_root, subject_ids=subject_ids, split=split)
    meds = _load_meds_events(meds_root, split=split, subject_ids=subject_ids)
    eligible: dict[int, list[dict[str, Any]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()

    for sequence in sequences:
        subject_id = int(sequence.subject_id)
        rows = meds.get(subject_id, ())
        if not rows:
            exclusions["missing_meds"] += 1
            continue
        try:
            encounters = _attach_case_times(
                find_encounter_cases(sequence, vocabulary=vocabulary),
                meds_rows=rows,
            )
        except ValueError:
            exclusions["encounter_alignment"] += 1
            continue
        death_time = _death_time_v1_1(rows)
        for index_case in encounters:
            if str(index_case.encounter_type).upper() not in allowed:
                continue
            if _prior_completed_count(encounters, index_case=index_case) < int(minimum_prior_encounters):
                exclusions["candidate_insufficient_prior_encounters"] += 1
                continue
            if index_case.target_end_time is None:
                exclusions["candidate_missing_index_end"] += 1
                continue
            index_time = index_case.target_end_time
            if death_time is not None and death_time <= index_time:
                exclusions["candidate_at_or_after_death"] += 1
                continue
            if not _has_ascertainment(
                index_time=index_time,
                timeline_end_time=sequence.timeline_end_time,
                death_time=death_time,
                horizon_days=max_horizon,
            ):
                exclusions["candidate_insufficient_future_ascertainment"] += 1
                continue
            if panel == "ed_discharge":
                transition_end = index_time + timedelta(hours=float(transition_grace_hours))
                if _encounter_start_times(
                    rows,
                    encounter_type="INPATIENT",
                    after=index_time,
                    through=transition_end,
                ):
                    exclusions["candidate_ed_to_inpatient_transition"] += 1
                    continue
            case_id = f"{split}:{subject_id}:future:supervised_v1:{panel}:{int(index_case.encounter_index):05d}"
            eligible[subject_id].append(
                {
                    "evaluation_case_id": case_id,
                    "subject_id": subject_id,
                    "split": split,
                    "panel": panel,
                    "index_encounter_index": int(index_case.encounter_index),
                    "index_encounter_id": index_case.encounter_id,
                    "index_encounter_type": str(index_case.encounter_type),
                    "index_time": index_time,
                    "index_end_token_index": int(index_case.target_end_token_index),
                    "timeline_start_time": sequence.timeline_start_time,
                    "timeline_end_time": sequence.timeline_end_time,
                    "death_time": death_time,
                }
            )

    selected = _select_one_index_per_subject_unbiased(
        eligible,
        panel=panel,
        target_size=int(max_cases),
        seed=int(seed),
    )
    sequence_by_subject = {int(row.subject_id): row for row in sequences}
    for selection_order, case in enumerate(selected):
        sequence = sequence_by_subject[int(case["subject_id"])]
        case["selection_order"] = int(selection_order)
        case["prompt_token_ids"] = list(sequence.token_ids[: int(case["index_end_token_index"]) + 1])
        case["prompt_token_count"] = len(case["prompt_token_ids"])
    return selected, sequence_by_subject, meds, exclusions, len(eligible)


def _label_cases(
    *,
    panel: str,
    cases: Sequence[Mapping[str, Any]],
    sequence_by_subject: Mapping[int, Any],
    meds: Mapping[int, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    horizons = LONG_HORIZONS_DAYS if panel == "long_term_shared" else SHORT_HORIZONS_DAYS
    outcomes: list[dict[str, Any]] = []
    for case in cases:
        subject_id = int(case["subject_id"])
        sequence = sequence_by_subject[subject_id]
        rows = meds[subject_id]
        index_time = case["index_time"]
        death_time = case.get("death_time")
        case_id = str(case["evaluation_case_id"])
        if panel != "long_term_shared":
            for definition in _panel_short_outcomes(panel):
                for horizon in horizons:
                    event_time = _first_short_event_time(
                        rows,
                        index_time=index_time,
                        horizon_days=int(horizon),
                        event_types=definition.event_types,
                        grace_hours=definition.grace_hours,
                    )
                    label, status = _label_event_outcome(
                        event_time=event_time,
                        index_time=index_time,
                        horizon_days=int(horizon),
                        death_time=death_time,
                        timeline_end_time=sequence.timeline_end_time,
                    )
                    outcomes.append(
                        {
                            "evaluation_case_id": case_id,
                            "outcome_name": definition.outcome_name,
                            "horizon_days": int(horizon),
                            "at_risk": True,
                            "label": label,
                            "status": status,
                        }
                    )
        else:
            for outcome_name, prefixes in LONG_OUTCOMES.items():
                prevalent = _prevalent_disease(rows, index_time=index_time, prefixes=prefixes)
                incident_time = None if prevalent else _first_disease_time(
                    rows, index_time=index_time, prefixes=prefixes
                )
                for horizon in horizons:
                    if prevalent:
                        label, status = None, "prevalent_excluded"
                    else:
                        label, status = _label_event_outcome(
                            event_time=incident_time,
                            index_time=index_time,
                            horizon_days=int(horizon),
                            death_time=death_time,
                            timeline_end_time=sequence.timeline_end_time,
                        )
                        if status == "observed_event":
                            status = "incident_event"
                    outcomes.append(
                        {
                            "evaluation_case_id": case_id,
                            "outcome_name": outcome_name,
                            "horizon_days": int(horizon),
                            "at_risk": not prevalent,
                            "label": label,
                            "status": status,
                        }
                    )
    return outcomes


def build_supervised_panel_split(
    *,
    panel: str,
    split: str,
    tokenized_root: Path,
    meds_root: Path,
    vocabulary: SeekVocabulary,
    max_cases: int,
    candidate_subjects: int = DEFAULT_CANDIDATE_SUBJECTS,
    seed: int = DEFAULT_SEED,
    minimum_prior_encounters: int = 3,
    transition_grace_hours: float = 24.0,
) -> dict[str, Any]:
    cases, sequences, meds, exclusions, eligible_subjects = _select_split_cases(
        panel=panel,
        split=split,
        tokenized_root=Path(tokenized_root).resolve(),
        meds_root=Path(meds_root).resolve(),
        vocabulary=vocabulary,
        max_cases=int(max_cases),
        candidate_subjects=int(candidate_subjects),
        seed=int(seed),
        minimum_prior_encounters=int(minimum_prior_encounters),
        transition_grace_hours=float(transition_grace_hours),
    )
    outcomes = _label_cases(panel=panel, cases=cases, sequence_by_subject=sequences, meds=meds)
    return {
        "format_version": BASELINE_FORMAT_VERSION,
        "panel": panel,
        "split": split,
        "case_count": len(cases),
        "eligible_subject_count": int(eligible_subjects),
        "candidate_subject_count": min(int(candidate_subjects), len(sequences)),
        "exclusion_counts": dict(sorted(exclusions.items())),
        "cases": cases,
        "outcomes": outcomes,
    }


def load_frozen_heldout_panel(project_root: Path, panel: str) -> dict[str, Any]:
    """Load the exact frozen v1.1 held-out cases/outcomes for supervised testing."""
    import polars as pl

    root = Path(project_root).resolve() / "benchmarks/seek-foundation-v1.1.0/cohorts" / panel
    cases_path = root / "future_cohort.parquet"
    outcomes_path = root / "future_outcomes.parquet"
    if not cases_path.exists() or not outcomes_path.exists():
        raise FileNotFoundError(f"Missing frozen v1.1 panel: {root}")
    return {
        "panel": panel,
        "split": "held_out",
        "cases": pl.read_parquet(cases_path).to_dicts(),
        "outcomes": pl.read_parquet(outcomes_path).to_dicts(),
        "case_source": str(cases_path),
        "outcome_source": str(outcomes_path),
    }


def write_panel_split(result: Mapping[str, Any], root: Path) -> dict[str, Path]:
    import polars as pl

    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    cases_path = root / "cases.parquet"; outcomes_path = root / "outcomes.parquet"
    pl.DataFrame(result["cases"], infer_schema_length=None).write_parquet(cases_path, compression="zstd", statistics=True)
    pl.DataFrame(result["outcomes"], infer_schema_length=None).write_parquet(outcomes_path, compression="zstd", statistics=True)
    manifest_path = root / "manifest.json"
    manifest = {key: value for key, value in result.items() if key not in {"cases", "outcomes"}}
    manifest["files"] = {"cases": cases_path.name, "outcomes": outcomes_path.name}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return {"cases": cases_path, "outcomes": outcomes_path, "manifest": manifest_path}


def bag_of_token_counts(cases: Sequence[Mapping[str, Any]], vocabulary_size: int) -> Any:
    """Sparse bag-of-words/count encoding over the full frozen SEEK vocabulary."""
    from scipy import sparse

    indptr = [0]; indices: list[int] = []; data: list[float] = []
    for case in cases:
        counts = Counter(int(value) for value in case["prompt_token_ids"] if 0 <= int(value) < int(vocabulary_size))
        for token_id, count in sorted(counts.items()):
            indices.append(int(token_id)); data.append(float(count))
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(cases), int(vocabulary_size)),
        dtype=np.float32,
    )


def endpoint_labels(
    cases: Sequence[Mapping[str, Any]],
    outcomes: Sequence[Mapping[str, Any]],
    *,
    outcome_name: str,
    horizon_days: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return matrix row indices and labels for one scored endpoint."""
    case_index = {str(row["evaluation_case_id"]): index for index, row in enumerate(cases)}
    selected = [
        row for row in outcomes
        if str(row.get("outcome_name")) == str(outcome_name)
        and int(row.get("horizon_days") or -1) == int(horizon_days)
        and row.get("label") is not None
        and bool(row.get("at_risk", True))
        and str(row.get("evaluation_case_id")) in case_index
    ]
    selected.sort(key=lambda row: case_index[str(row["evaluation_case_id"])])
    indices = np.asarray([case_index[str(row["evaluation_case_id"])] for row in selected], dtype=np.int64)
    labels = np.asarray([int(row["label"]) for row in selected], dtype=np.int8)
    case_ids = [str(row["evaluation_case_id"]) for row in selected]
    return indices, labels, case_ids


def binary_metrics(labels: Sequence[int], probabilities: Sequence[float], reliability_bins: int = 10) -> dict[str, float | None]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(labels, dtype=np.int8); p = np.asarray(probabilities, dtype=np.float64)
    if y.size == 0:
        return {key: None for key in ("auroc", "auprc", "brier_score", "brier_skill_score", "expected_calibration_error", "prevalence")}
    prevalence = float(np.mean(y)); brier = float(np.mean((p - y) ** 2)); baseline = prevalence * (1.0 - prevalence)
    auroc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None
    auprc = float(average_precision_score(y, p)) if np.any(y == 1) else None
    edges = np.linspace(0.0, 1.0, int(reliability_bins) + 1)
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, int(reliability_bins) - 1)
    ece = 0.0
    for index in range(int(reliability_bins)):
        mask = bins == index
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": brier,
        "brier_skill_score": None if baseline <= 0 else float(1.0 - brier / baseline),
        "expected_calibration_error": float(ece),
        "prevalence": prevalence,
    }


def _fit_logistic(
    x_train: Any,
    y_train: np.ndarray,
    x_tuning: Any,
    y_tuning: np.ndarray,
    *,
    seed: int,
    alphas: Sequence[float],
) -> tuple[Any, Any, dict[str, Any]]:
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import MaxAbsScaler

    scaler = MaxAbsScaler(copy=False)
    train_scaled = scaler.fit_transform(x_train.copy())
    tuning_scaled = scaler.transform(x_tuning.copy())
    candidates: list[tuple[float, float, Any]] = []
    for alpha in alphas:
        model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=float(alpha),
            max_iter=1000,
            tol=1e-4,
            random_state=int(seed),
            class_weight=None,
            average=True,
        )
        model.fit(train_scaled, y_train)
        probabilities = model.predict_proba(tuning_scaled)[:, 1]
        metric = binary_metrics(y_tuning, probabilities)["auprc"]
        candidates.append((-1.0 if metric is None else float(metric), float(alpha), model))
    tuning_score, alpha, model = max(candidates, key=lambda item: (item[0], -item[1]))
    return model, scaler, {"alpha": alpha, "tuning_auprc": tuning_score}


def _fit_xgboost(
    x_train: Any,
    y_train: np.ndarray,
    x_tuning: Any,
    y_tuning: np.ndarray,
    *,
    seed: int,
    jobs: int,
) -> tuple[Any, None, dict[str, Any]]:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost baseline requested but xgboost is not installed in this environment. "
            "Run the logistic baseline now or add xgboost to the canonical research environment."
        ) from exc
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=10_000,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=1.0,
        min_child_weight=1.0,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=int(jobs),
        random_state=int(seed),
        early_stopping_rounds=100,
    )
    model.fit(x_train, y_train, eval_set=[(x_tuning, y_tuning)], verbose=False)
    tuning_p = model.predict_proba(x_tuning)[:, 1]
    best_iteration = getattr(model, "best_iteration", None)
    return model, None, {
        "tuning_auprc": binary_metrics(y_tuning, tuning_p)["auprc"],
        "best_iteration": None if best_iteration is None else int(best_iteration),
    }


def fit_predict_endpoint(
    *,
    model_name: str,
    x_train: Any,
    y_train: np.ndarray,
    x_tuning: Any,
    y_tuning: np.ndarray,
    x_test: Any,
    seed: int = DEFAULT_SEED,
    jobs: int = -1,
    logistic_alphas: Sequence[float] = DEFAULT_LOGISTIC_ALPHAS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit one task-specific model and return held-out probabilities + metadata."""
    if np.unique(y_train).size < 2 or np.unique(y_tuning).size < 2:
        raise ValueError("Training and tuning endpoint labels must each contain both classes")
    name = str(model_name).lower()
    if name == "logistic":
        model, transform, metadata = _fit_logistic(
            x_train, y_train, x_tuning, y_tuning,
            seed=int(seed), alphas=tuple(logistic_alphas),
        )
        probabilities = model.predict_proba(transform.transform(x_test.copy()))[:, 1]
    elif name == "xgboost":
        model, _transform, metadata = _fit_xgboost(
            x_train, y_train, x_tuning, y_tuning,
            seed=int(seed), jobs=int(jobs),
        )
        probabilities = model.predict_proba(x_test)[:, 1]
    else:
        raise ValueError(f"Unsupported supervised baseline: {model_name!r}")
    return np.asarray(probabilities, dtype=np.float64), {"model_name": name, **metadata}


def endpoint_definitions(outcomes: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    return sorted(
        {
            (str(row["outcome_name"]), int(row["horizon_days"]))
            for row in outcomes
            if row.get("label") is not None and bool(row.get("at_risk", True))
        }
    )
