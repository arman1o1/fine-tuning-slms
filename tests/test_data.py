"""Unit tests for dataset preparation and DataLoader helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from fine_tuning_slms.config import TrainConfig
from fine_tuning_slms.data import prepare_tokenized_dataset


class _FakeSplit:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = [dict(r) for r in rows]
        self._torch_cols: list[str] | None = None

    @property
    def column_names(self) -> list[str]:
        return list(self._rows[0].keys()) if self._rows else []

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self._rows[idx]
        if self._torch_cols is None:
            return dict(row)
        return {col: torch.tensor(row[col]) for col in self._torch_cols}

    def shuffle(self, seed: int) -> _FakeSplit:
        return _FakeSplit(list(reversed(self._rows)))

    def select(self, indices: range) -> _FakeSplit:
        return _FakeSplit([self._rows[i] for i in indices])

    def map(self, fn: Any, batched: bool, remove_columns: list[str]) -> _FakeSplit:
        assert batched is True
        cols = {k: [r[k] for r in self._rows] for k in self.column_names}
        mapped = fn(cols)
        new_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(self._rows):
            updated = {k: v for k, v in row.items() if k not in remove_columns}
            for col_name, values in mapped.items():
                updated[col_name] = values[idx]
            new_rows.append(updated)
        return _FakeSplit(new_rows)

    def rename_column(self, old: str, new: str) -> _FakeSplit:
        return _FakeSplit([{(new if k == old else k): v for k, v in r.items()} for r in self._rows])

    def set_format(self, type: str, columns: list[str]) -> None:
        assert type == "torch"
        self._torch_cols = list(columns)


class _FakeDatasetDict(dict[str, _FakeSplit]):
    def map(self, fn: Any, batched: bool, remove_columns: list[str]) -> _FakeDatasetDict:
        return _FakeDatasetDict(
            {
                name: split.map(fn, batched=batched, remove_columns=remove_columns)
                for name, split in self.items()
            }
        )


class _FakeTokenizer:
    def __call__(
        self,
        texts: list[str],
        *,
        truncation: bool,
        max_length: int,
        padding: bool | str,
    ) -> dict[str, list[list[int]]]:
        assert truncation is True
        assert padding == "max_length"
        return {
            "input_ids": [[1] * max_length for _ in texts],
            "attention_mask": [[1] * max_length for _ in texts],
        }


def test_prepare_tokenized_dataset_no_mutation_and_static_padding_collates() -> None:
    raw = _FakeDatasetDict(
        {
            "train": _FakeSplit(
                [
                    {"text": "a", "label": 0, "extra": "drop"},
                    {"text": "b", "label": 1, "extra": "drop"},
                    {"text": "c", "label": 2, "extra": "drop"},
                ]
            ),
            "validation": _FakeSplit([{"text": "v", "label": 3, "extra": "drop"}]),
        }
    )
    cfg = TrainConfig(
        dynamic_padding=False,
        max_length=8,
        max_train_samples=2,
        shuffle_subset=True,
    )
    tokenized = prepare_tokenized_dataset(cfg, _FakeTokenizer(), dataset=raw)

    # Caller's DatasetDict is not mutated
    assert len(raw["train"]) == 3
    assert len(tokenized["train"]) == 2
    assert "labels" in tokenized["train"].column_names
    assert "labels" in tokenized["validation"].column_names

    # Static padding yields tensor dicts directly usable by default_collate
    loader = DataLoader(tokenized["train"], batch_size=2, shuffle=False)
    batch = next(iter(loader))
    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape == (2, 8)
    assert batch["labels"].shape == (2,)
