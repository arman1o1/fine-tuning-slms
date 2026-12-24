"""Tests for batched inference and prediction formatting."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from fine_tuning_slms.inference import (
    format_prediction_summary,
    load_and_predict,
    predict_texts,
)


@dataclass
class _LogitsOnly:
    logits: torch.Tensor


class _StubModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            id2label={0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
        )

    def forward(self, input_ids: torch.Tensor) -> _LogitsOnly:
        # Score class == input_ids[:, 0] % 4 highest
        batch_size = input_ids.shape[0]
        logits = torch.zeros((batch_size, 4), dtype=torch.float32, device=input_ids.device)
        for i in range(batch_size):
            target = int(input_ids[i, 0].item()) % 4
            logits[i, target] = 5.0
        return _LogitsOnly(logits=logits)


class _StubTokenizer:
    def __call__(
        self,
        texts: list[str],
        *,
        return_tensors: str,
        padding: bool,
        truncation: bool,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        mapping = {"world": 0, "sports": 1, "business": 2, "tech": 3}
        ids = []
        for text in texts:
            lower = text.lower()
            token = next((val for key, val in mapping.items() if key in lower), 0)
            ids.append([token, 1])
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


def test_predict_texts_batched_and_normalized() -> None:
    texts = [
        "World leaders sign treaty",
        "Sports team wins final",
        "Business earnings beat estimates",
        "Tech breakthrough in quantum chips",
    ]
    results = predict_texts(
        texts=texts,
        model=_StubModel(),
        tokenizer=_StubTokenizer(),
        device=torch.device("cpu"),
        batch_size=2,
    )
    assert [r.label for r in results] == ["World", "Sports", "Business", "Sci/Tech"]
    for res in results:
        assert res.confidence > 0.9
        assert sum(res.probabilities.values()) == pytest.approx(1.0)


def test_predict_texts_empty_and_formatting() -> None:
    assert predict_texts([], _StubModel(), _StubTokenizer(), device=torch.device("cpu")) == []
    assert format_prediction_summary([]) == "No predictions."

    results = predict_texts(
        ["Tech news " + "x" * 100],
        _StubModel(),
        _StubTokenizer(),
        device=torch.device("cpu"),
    )
    summary = format_prediction_summary(results)
    assert "Sci/Tech" in summary
    assert "..." in summary


def test_predict_texts_rejects_bare_str_and_non_finite_logits() -> None:
    with pytest.raises(TypeError, match="sequence of strings"):
        predict_texts("hello", _StubModel(), _StubTokenizer(), device=torch.device("cpu"))

    class _NaNModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> _LogitsOnly:
            return _LogitsOnly(logits=torch.full((1, 4), float("nan")))

    with pytest.raises(ValueError, match="non-finite"):
        predict_texts(["world"], _NaNModel(), _StubTokenizer(), device=torch.device("cpu"))


def test_predict_texts_handles_1d_logits() -> None:
    class _SqueezedModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> _LogitsOnly:
            return _LogitsOnly(logits=torch.tensor([0.0, 0.0, 5.0, 0.0]))

    results = predict_texts(
        ["business update"],
        _SqueezedModel(),
        _StubTokenizer(),
        device=torch.device("cpu"),
    )
    assert len(results) == 1
    assert results[0].label == "Business"


def test_load_and_predict_validates_before_loading() -> None:
    assert load_and_predict("nonexistent/model", []) == []
    with pytest.raises(ValueError, match="batch_size"):
        load_and_predict("nonexistent/model", ["hello"], batch_size=0)
