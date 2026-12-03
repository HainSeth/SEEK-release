"""Shared scientific taxonomy used across SEEK post-training evaluations."""

from __future__ import annotations

from seek.inference.vocabulary import VocabularyEntry

TAXONOMY_VERSION = "seek-eval-taxonomy-v1"

ROLE_ORDER = (
    "packing",
    "sequence_structure",
    "temporal_structure",
    "demographics",
    "encounter_context",
    "clinical_content",
    "other",
)

FAMILY_ORDER = (
    "special",
    "time",
    "age_start",
    "sex",
    "race",
    "encounter_start",
    "encounter_end",
    "department_specialty",
    "chief_complaint",
    "chief_complaint_body_location",
    "diagnosis",
    "medication",
    "procedure",
    "numeric_lab",
    "quantile",
    "other",
)

STRUCTURAL_ROLES = frozenset({"packing", "sequence_structure", "temporal_structure"})
CLINICAL_ROLE = "clinical_content"
CLINICAL_FAMILIES = (
    "diagnosis",
    "medication",
    "procedure",
    "numeric_lab",
    "quantile",
)

# Parsed rollout events use numeric_lab as the event family; quantile is the
# factorized value token within that event rather than an independent event.
ROLLOUT_CLINICAL_EVENT_TYPES = frozenset(
    {"diagnosis", "medication", "procedure", "numeric_lab"}
)

CATEGORY_TO_ROLE = {
    "time": "temporal_structure",
    "age_start": "demographics",
    "sex": "demographics",
    "race": "demographics",
    "encounter_start": "sequence_structure",
    "encounter_end": "sequence_structure",
    "department_specialty": "encounter_context",
    "chief_complaint": "encounter_context",
    "chief_complaint_body_location": "encounter_context",
    "diagnosis": "clinical_content",
    "medication": "clinical_content",
    "procedure": "clinical_content",
    "numeric_lab": "clinical_content",
    "quantile": "clinical_content",
}

ROLE_DEFINITION = {
    "packing": "Packed-stream mechanics such as patient separators and padding.",
    "sequence_structure": "Timeline and encounter boundary syntax.",
    "temporal_structure": "Elapsed-time bucket tokens.",
    "demographics": "Sex, race, and joint age/start-year context.",
    "encounter_context": "Department specialty and chief-complaint context.",
    "clinical_content": "Diagnoses, medications, procedures, numeric labs/values, and death.",
    "other": "Unclassified or unknown tokens.",
}


def token_evaluation_role(entry: VocabularyEntry) -> str:
    """Assign the shared high-level evaluation role to one vocabulary entry."""

    token = entry.token
    if token in {"[PATIENT_SEPARATOR]", "[PAD]"}:
        return "packing"
    if token in {"[TIMELINE_START]", "[TIMELINE_END]"}:
        return "sequence_structure"
    if token == "[DEATH]":
        return "clinical_content"
    if token == "[UNK]":
        return "other"
    return CATEGORY_TO_ROLE.get(entry.category, "other")
