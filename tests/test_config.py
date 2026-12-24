"""Unit tests for configuration dataclasses and model presets."""

from __future__ import annotations

import pytest

from fine_tuning_slms.config import (
    AG_NEWS_ID2LABEL,
    MODEL_PRESETS,
    TrainConfig,
    get_preset,
)


def test_presets_all_produce_valid_train_configs() -> None:
    assert set(MODEL_PRESETS.keys()) == {"bert-pytorch", "roberta-pytorch", "roberta-trainer"}
    for name in MODEL_PRESETS:
        preset = get_preset(name)
        cfg = preset.to_train_config(epochs=2, max_train_samples=100)
        assert cfg.model_checkpoint == preset.model_checkpoint
        assert cfg.backend == preset.backend
        assert cfg.epochs == 2
        assert cfg.max_train_samples == 100
        assert cfg.label2id == {"World": 0, "Sports": 1, "Business": 2, "Sci/Tech": 3}


def test_get_preset_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown preset"):
        get_preset("gpt-99")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"model_checkpoint": "   "}, "non-empty"),
        ({"num_labels": 1, "id2label": {0: "Only"}}, "at least 2"),
        ({"num_labels": 4, "id2label": {0: "A", 1: "B"}}, "must match num_labels"),
        ({"num_labels": 2, "id2label": {1: "A", 2: "B"}}, "contiguous"),
        ({"num_labels": 2, "id2label": {0: "A", 1: "A"}}, "unique"),
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"learning_rate": float("inf")}, "learning_rate"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"weight_decay": float("nan")}, "weight_decay"),
        ({"warmup_ratio": 1.0}, "warmup_ratio"),
        ({"warmup_ratio": float("nan")}, "warmup_ratio"),
        ({"max_length": 4}, "max_length"),
        ({"gradient_accumulation_steps": 0}, "gradient_accumulation_steps"),
        ({"max_grad_norm": 0.0}, "max_grad_norm"),
        ({"max_grad_norm": float("inf")}, "max_grad_norm"),
        ({"max_train_samples": 0}, "max_train_samples"),
    ],
)
def test_train_config_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TrainConfig(**kwargs)  # type: ignore[arg-type]


def test_train_config_to_dict_serializes_id2label_keys_as_strings() -> None:
    cfg = TrainConfig(id2label=dict(AG_NEWS_ID2LABEL))
    payload = cfg.to_dict()
    assert payload["id2label"] == {"0": "World", "1": "Sports", "2": "Business", "3": "Sci/Tech"}
