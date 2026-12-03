"""SEEK event-vocabulary loading and validation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


SPECIAL_TOKENS = {
    "[PAD]",
    "[UNK]",
    "[PATIENT_SEPARATOR]",
    "[TIMELINE_START]",
    "[TIMELINE_END]",
    "[DEATH]",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_token_category(token: str) -> str:
    if token in SPECIAL_TOKENS:
        return "special"
    if token.startswith("TIME//"):
        return "time"
    if token.startswith("AGEBIN_STARTYEARBIN//"):
        return "age_start"
    if token.startswith("ICD10CM//"):
        return "diagnosis"
    if token.startswith("ATC//"):
        return "medication"
    if token.startswith("LOINC//"):
        return "numeric_lab"
    if token.startswith("CPT//"):
        return "procedure"
    if token.startswith("ENCOUNTER_START//"):
        return "encounter_start"
    if token.startswith("ENCOUNTER_END//"):
        return "encounter_end"
    if token.startswith("DEPARTMENT_SPECIALTY//"):
        return "department_specialty"
    if token.startswith("CHIEF_COMPLAINT_BODY_LOCATION//"):
        return "chief_complaint_body_location"
    if token.startswith("CHIEF_COMPLAINT//"):
        return "chief_complaint"
    if token.startswith("SEX//"):
        return "sex"
    if token.startswith("RACE//"):
        return "race"
    if token in {f"Q{index}" for index in range(1, 11)}:
        return "quantile"
    return "other"


@dataclass(frozen=True, slots=True)
class VocabularyEntry:
    token_id: int
    token: str
    category: str
    train_count: int | None = None
    is_predefined: bool | None = None


class SeekVocabulary:
    """Validated bidirectional mapping for a saved SEEK run vocabulary."""

    def __init__(
        self,
        entries: Iterable[VocabularyEntry],
        *,
        source_path: Path | None = None,
        source_sha256: str | None = None,
    ) -> None:
        ordered = sorted(entries, key=lambda entry: entry.token_id)
        if not ordered:
            raise ValueError("Vocabulary cannot be empty")
        ids = [entry.token_id for entry in ordered]
        if ids != list(range(len(ordered))):
            raise ValueError("Vocabulary IDs must be contiguous and start at zero")
        tokens = [entry.token for entry in ordered]
        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary contains duplicate token strings")

        self._entries = tuple(ordered)
        self._token_to_id = {entry.token: entry.token_id for entry in ordered}
        self._id_to_entry = {entry.token_id: entry for entry in ordered}
        self.source_path = None if source_path is None else Path(source_path)
        self.source_sha256 = source_sha256

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        *,
        source_path: Path | None = None,
        source_sha256: str | None = None,
    ) -> "SeekVocabulary":
        entries: list[VocabularyEntry] = []
        for record in records:
            token = str(record["token"])
            entries.append(
                VocabularyEntry(
                    token_id=int(record["token_id"]),
                    token=token,
                    category=str(record.get("category") or infer_token_category(token)),
                    train_count=(
                        None
                        if record.get("train_count") is None
                        else int(record["train_count"])
                    ),
                    is_predefined=(
                        None
                        if record.get("is_predefined") is None
                        else bool(record["is_predefined"])
                    ),
                )
            )
        return cls(
            entries,
            source_path=source_path,
            source_sha256=source_sha256,
        )

    @classmethod
    def from_parquet(cls, path: Path) -> "SeekVocabulary":
        import polars as pl

        path = Path(path)
        frame = pl.read_parquet(path)
        required = {"token_id", "token"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Vocabulary is missing columns: {sorted(missing)}")
        return cls.from_records(
            frame.to_dicts(),
            source_path=path.resolve(),
            source_sha256=sha256_file(path),
        )

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[VocabularyEntry, ...]:
        return self._entries

    def token_id(self, token: str) -> int:
        try:
            return self._token_to_id[token]
        except KeyError as exc:
            raise KeyError(f"Token is not present in the vocabulary: {token}") from exc

    def token(self, token_id: int) -> str:
        try:
            return self._id_to_entry[int(token_id)].token
        except KeyError as exc:
            raise KeyError(f"Token ID is outside the vocabulary: {token_id}") from exc

    def category(self, token_id: int) -> str:
        try:
            return self._id_to_entry[int(token_id)].category
        except KeyError as exc:
            raise KeyError(f"Token ID is outside the vocabulary: {token_id}") from exc

    def entry(self, token_id: int) -> VocabularyEntry:
        try:
            return self._id_to_entry[int(token_id)]
        except KeyError as exc:
            raise KeyError(f"Token ID is outside the vocabulary: {token_id}") from exc

    def ids_for_category(self, category: str) -> frozenset[int]:
        return frozenset(
            entry.token_id for entry in self._entries if entry.category == category
        )

    def tokens_for_category(self, category: str) -> tuple[str, ...]:
        return tuple(
            entry.token for entry in self._entries if entry.category == category
        )

    def require_tokens(self, tokens: Iterable[str]) -> None:
        missing = sorted(set(tokens) - set(self._token_to_id))
        if missing:
            raise ValueError(f"Vocabulary is missing required tokens: {missing}")

    def validate_model_vocabulary_size(self, vocabulary_size: int) -> None:
        if int(vocabulary_size) != len(self):
            raise ValueError(
                "Model vocabulary size does not match the saved vocabulary: "
                f"{vocabulary_size} != {len(self)}"
            )
