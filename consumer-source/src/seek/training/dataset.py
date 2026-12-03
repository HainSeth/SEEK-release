"""Memory-mapped causal-language-model datasets for SEEK token streams."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class PackedTokenDataset(Dataset[dict[str, torch.Tensor]]):
    """Expose overlapping context-plus-one windows from a uint32 token stream.

    Consecutive examples advance by ``context_length`` tokens and overlap by one
    token. This makes every stream token after the first eligible as a target
    exactly once, except for an intentionally dropped training remainder.
    """

    def __init__(
        self,
        path: Path,
        *,
        token_count: int,
        context_length: int,
        pad_token_id: int,
        evaluation: bool,
    ) -> None:
        self.path = Path(path)
        self.token_count = int(token_count)
        self.context_length = int(context_length)
        self.pad_token_id = int(pad_token_id)
        self.evaluation = bool(evaluation)
        self._stream: np.memmap | None = None

        if not self.path.exists():
            raise FileNotFoundError(f"Missing packed token stream: {self.path}")
        if self.token_count < 2:
            raise ValueError("A packed token stream must contain at least two tokens")
        if self.context_length < 2:
            raise ValueError("context_length must be at least two")
        expected_bytes = self.token_count * np.dtype("<u4").itemsize
        if self.path.stat().st_size != expected_bytes:
            raise ValueError(
                f"Stream byte count does not match manifest: "
                f"{self.path.stat().st_size} != {expected_bytes}"
            )

    @property
    def possible_targets(self) -> int:
        return self.token_count - 1

    @property
    def full_window_count(self) -> int:
        """Number of windows containing exactly ``context_length`` targets."""

        return self.possible_targets // self.context_length

    @property
    def has_partial_final_window(self) -> bool:
        return self.possible_targets % self.context_length != 0

    def _memmap(self) -> np.memmap:
        if self._stream is None:
            self._stream = np.memmap(self.path, dtype="<u4", mode="r")
        return self._stream

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state["_stream"] = None
        return state

    def __len__(self) -> int:
        if self.evaluation:
            return math.ceil(self.possible_targets / self.context_length)
        return self.full_window_count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)

        start = index * self.context_length
        available = min(self.context_length + 1, self.token_count - start)
        values = np.asarray(
            self._memmap()[start : start + available],
            dtype=np.int64,
        )

        input_ids = np.full(
            self.context_length,
            self.pad_token_id,
            dtype=np.int64,
        )
        labels = np.full(self.context_length, -100, dtype=np.int64)
        attention_mask = np.zeros(self.context_length, dtype=np.int64)

        input_count = min(self.context_length, available)
        target_count = max(0, min(self.context_length, available - 1))
        input_ids[:input_count] = values[:input_count]
        attention_mask[:input_count] = 1
        if target_count:
            labels[:target_count] = values[1 : target_count + 1]

        if not self.evaluation and target_count != self.context_length:
            raise AssertionError("Training examples must be full context windows")

        return {
            "input_ids": torch.from_numpy(input_ids),
            "labels": torch.from_numpy(labels),
            "attention_mask": torch.from_numpy(attention_mask),
        }


class EpochRandomSampler(Sampler[int]):
    """Deterministically reshuffle block indices for each epoch."""

    def __init__(self, data_source: Dataset[object], *, seed: int) -> None:
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        permutation = torch.randperm(len(self.data_source), generator=generator)
        for block in permutation.split(8192):
            yield from block.tolist()

    def __len__(self) -> int:
        return len(self.data_source)
