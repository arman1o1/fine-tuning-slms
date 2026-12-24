"""Tests for Transformers v4/v5 compatibility helpers and precision resolution."""

from __future__ import annotations

from typing import Any

from fine_tuning_slms.config import TrainConfig
from fine_tuning_slms.data import resolve_precision
from fine_tuning_slms.trainer import build_trainer_kwargs, build_training_arguments_kwargs


class _MockArgsV4:
    def __init__(
        self,
        output_dir: str = "",
        learning_rate: float = 2e-5,
        num_train_epochs: int = 3,
        per_device_train_batch_size: int = 16,
        per_device_eval_batch_size: int = 32,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        evaluation_strategy: str = "epoch",
        save_strategy: str = "epoch",
        load_best_model_at_end: bool = True,
        metric_for_best_model: str = "accuracy",
        logging_steps: int = 100,
        fp16: bool = False,
        bf16: bool = False,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        seed: int = 42,
        report_to: str = "none",
        use_cpu: bool = False,
    ) -> None:
        pass


class _MockArgsV5:
    def __init__(
        self,
        output_dir: str = "",
        learning_rate: float = 2e-5,
        num_train_epochs: int = 3,
        per_device_train_batch_size: int = 16,
        per_device_eval_batch_size: int = 32,
        weight_decay: float = 0.01,
        warmup_steps: int | float = 0,
        eval_strategy: str = "epoch",
        save_strategy: str = "epoch",
        load_best_model_at_end: bool = True,
        metric_for_best_model: str = "accuracy",
        logging_steps: int = 100,
        fp16: bool = False,
        bf16: bool = False,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        seed: int = 42,
        report_to: str = "none",
    ) -> None:
        pass


class _MockTrainerV4:
    def __init__(
        self,
        model: Any = None,
        args: Any = None,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        tokenizer: Any = None,
        data_collator: Any = None,
        compute_metrics: Any = None,
    ) -> None:
        pass


class _MockTrainerV5:
    def __init__(
        self,
        model: Any = None,
        args: Any = None,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        processing_class: Any = None,
        data_collator: Any = None,
        compute_metrics: Any = None,
    ) -> None:
        pass


def test_training_args_kwargs_v4_vs_v5() -> None:
    cfg = TrainConfig(precision="fp16")
    kwargs_v4 = build_training_arguments_kwargs(
        cfg, device_type="cpu", training_args_cls=_MockArgsV4
    )
    assert kwargs_v4["evaluation_strategy"] == "epoch"
    assert "eval_strategy" not in kwargs_v4
    assert kwargs_v4["warmup_ratio"] == 0.1
    assert "warmup_steps" not in kwargs_v4
    assert kwargs_v4["use_cpu"] is True
    # CPU falls back to fp32
    assert kwargs_v4["fp16"] is False
    assert kwargs_v4["bf16"] is False

    kwargs_v5 = build_training_arguments_kwargs(
        cfg, device_type="cuda", training_args_cls=_MockArgsV5
    )
    assert kwargs_v5["eval_strategy"] == "epoch"
    assert "evaluation_strategy" not in kwargs_v5
    assert kwargs_v5["warmup_steps"] == 0.1
    assert "warmup_ratio" not in kwargs_v5
    assert "use_cpu" not in kwargs_v5
    assert kwargs_v5["fp16"] is True
    assert kwargs_v5["bf16"] is False


def test_trainer_kwargs_prefers_processing_class_on_v5() -> None:
    tok = object()
    kwargs_v5 = build_trainer_kwargs(
        model="m",
        training_args="a",
        train_dataset="tr",
        eval_dataset="ev",
        tokenizer=tok,
        data_collator="dc",
        compute_metrics=lambda x: {"accuracy": 1.0},
        trainer_cls=_MockTrainerV5,
    )
    assert kwargs_v5["processing_class"] is tok
    assert "tokenizer" not in kwargs_v5

    kwargs_v4 = build_trainer_kwargs(
        model="m",
        training_args="a",
        train_dataset="tr",
        eval_dataset="ev",
        tokenizer=tok,
        data_collator="dc",
        compute_metrics=lambda x: {"accuracy": 1.0},
        trainer_cls=_MockTrainerV4,
    )
    assert kwargs_v4["tokenizer"] is tok
    assert "processing_class" not in kwargs_v4


def test_resolve_precision_cpu_always_fp32() -> None:
    assert resolve_precision("auto", "cpu") == "fp32"
    assert resolve_precision("fp16", "cpu") == "fp32"
    assert resolve_precision("bf16", "mps") == "fp32"
    assert resolve_precision("bf16", "cuda") == "bf16"
    assert resolve_precision("fp16", "cuda") == "fp16"
