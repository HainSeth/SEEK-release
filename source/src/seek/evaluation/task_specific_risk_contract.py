"""Canonical contract for task-specific risk model benchmarking.

This experiment class compares dedicated endpoint-specific risk stratification
models with general-purpose medical event foundation models on the exact same
frozen prediction tasks and held-out cases.
"""
from __future__ import annotations

EXPERIMENT_CLASS = "Task-Specific Risk Model Benchmark"
EXPERIMENT_ROOT_NAME = "seek-task-specific-risk-model-benchmark-v1"
FORMAT_VERSION = "seek-task-specific-risk-model-benchmark-v1"
PROTOCOL = "task-specific-risk-model-comparison-v1"
PRIMARY_COMPARATOR = "xgboost"
HISTORY_POLICY = "all_eligible"

EXPECTED_PANELS = {
    "inpatient_discharge",
    "ed_discharge",
    "ambulatory",
    "long_term_shared",
}
EXPECTED_MODELS = {"logistic", "xgboost"}

MAX_POOL_CASES = 5_625_000
MAX_FIT_CASES = 5_000_000
MAX_VALIDATION_CASES = 625_000
VALIDATION_FRACTION = 0.10

COMPARISON_SCOPE = (
    "Dedicated risk models are fit separately for each endpoint using SEEK-train "
    "histories and are evaluated on the exact frozen held-out cases used for the "
    "medical event foundation models. Foundation-model pretraining is a shared "
    "upstream cost and is reported separately from marginal task evaluation."
)

MODEL_SELECTION_DESCRIPTION = (
    "XGBoost is the prespecified primary dedicated risk stratification model; "
    "logistic regression is retained as a secondary linear benchmark."
)
