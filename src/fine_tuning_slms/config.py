"""Configuration dataclasses, model presets, and label mappings for SLM fine-tuning."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

BackendType = Literal["pytorch", "trainer"]
PrecisionType = Literal["auto", "fp32", "fp16", "bf16"]

AG_NEWS_ID2LABEL: dict[int, str] = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}
AG_NEWS_LABEL2ID: dict[str, int] = {label: idx for idx, label in AG_NEWS_ID2LABEL.items()}
DEFAULT_DATASET_NAME = "fancyzhx/ag_news"


@dataclass(frozen=True)
class ModelPreset:
    """Built-in fine-tuning preset derived from the original AG News notebooks."""

    name: str
    model_checkpoint: str
    dataset_name: str
    backend: BackendType
    learning_rate: float
    batch_size: int
    eval_batch_size: int
    epochs: int
    max_length: int
    weight_decay: float
    warmup_ratio: float
    description: str

    def to_train_config(self, **overrides: Any) -> TrainConfig:
        """Create a TrainConfig from this preset with optional field overrides."""
        base: dict[str, Any] = {
            "model_checkpoint": self.model_checkpoint,
            "dataset_name": self.dataset_name,
            "backend": self.backend,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "eval_batch_size": self.eval_batch_size,
            "epochs": self.epochs,
            "max_length": self.max_length,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
        }
        base.update(overrides)
        return TrainConfig(**base)

    def to_dict(self) -> dict[str, Any]:
        """Serialize preset to a JSON-compatible dictionary."""
        return asdict(self)


MODEL_PRESETS: dict[str, ModelPreset] = {
    "bert-pytorch": ModelPreset(
        name="bert-pytorch",
        model_checkpoint="bert-base-cased",
        dataset_name=DEFAULT_DATASET_NAME,
        backend="pytorch",
        learning_rate=5e-5,
        batch_size=8,
        eval_batch_size=16,
        epochs=3,
        max_length=256,
        weight_decay=0.01,
        warmup_ratio=0.1,
        description="BERT-base-cased on AG News with native PyTorch loop.",
    ),
    "roberta-pytorch": ModelPreset(
        name="roberta-pytorch",
        model_checkpoint="FacebookAI/roberta-base",
        dataset_name=DEFAULT_DATASET_NAME,
        backend="pytorch",
        learning_rate=2e-5,
        batch_size=16,
        eval_batch_size=32,
        epochs=3,
        max_length=256,
        weight_decay=0.01,
        warmup_ratio=0.1,
        description="RoBERTa-base on AG News with native PyTorch loop, AMP, and grad clipping.",
    ),
    "roberta-trainer": ModelPreset(
        name="roberta-trainer",
        model_checkpoint="FacebookAI/roberta-base",
        dataset_name=DEFAULT_DATASET_NAME,
        backend="trainer",
        learning_rate=2e-5,
        batch_size=16,
        eval_batch_size=32,
        epochs=3,
        max_length=256,
        weight_decay=0.01,
        warmup_ratio=0.1,
        description="RoBERTa-base on AG News with Hugging Face Trainer API.",
    ),
}


def get_preset(name: str) -> ModelPreset:
    """Return a named built-in preset or raise ValueError with available names."""
    if name not in MODEL_PRESETS:
        available = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}")
    return MODEL_PRESETS[name]


@dataclass
class TrainConfig:
    """Validated configuration for SLM sequence-classification fine-tuning."""

    model_checkpoint: str = "FacebookAI/roberta-base"
    dataset_name: str = DEFAULT_DATASET_NAME
    backend: BackendType = "pytorch"
    num_labels: int = 4
    id2label: dict[int, str] = field(default_factory=lambda: dict(AG_NEWS_ID2LABEL))
    epochs: int = 3
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 256
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    precision: PrecisionType = "auto"
    device: str = "auto"
    seed: int = 42
    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    shuffle_subset: bool = True
    dynamic_padding: bool = True
    output_dir: str = "./outputs/slm_classifier"
    log_steps: int = 100
    save_epoch_checkpoints: bool = False

    def __post_init__(self) -> None:
        if not self.model_checkpoint.strip():
            raise ValueError("model_checkpoint must be a non-empty string.")
        if self.backend not in ("pytorch", "trainer"):
            raise ValueError(f"backend must be 'pytorch' or 'trainer', got {self.backend!r}.")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError(
                f"precision must be one of 'auto', 'fp32', 'fp16', 'bf16', got {self.precision!r}."
            )
        if self.num_labels < 2:
            raise ValueError("num_labels must be at least 2.")
        if len(self.id2label) != self.num_labels:
            raise ValueError(
                f"id2label length ({len(self.id2label)}) must match num_labels ({self.num_labels})."
            )
        expected_keys = set(range(self.num_labels))
        if set(self.id2label.keys()) != expected_keys:
            raise ValueError(
                f"id2label keys must be contiguous integers 0..{self.num_labels - 1}, "
                f"got {sorted(self.id2label.keys())}."
            )
        if len(set(self.id2label.values())) != self.num_labels:
            raise ValueError("id2label values must be unique.")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch_size and eval_batch_size must be >= 1.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and > 0.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and >= 0.")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0.0, 1.0).")
        if self.max_length < 8:
            raise ValueError("max_length must be >= 8.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1.")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and > 0.")
        if self.max_train_samples is not None and self.max_train_samples < 1:
            raise ValueError("max_train_samples must be >= 1 when set.")
        if self.max_eval_samples is not None and self.max_eval_samples < 1:
            raise ValueError("max_eval_samples must be >= 1 when set.")
        if self.log_steps < 1:
            raise ValueError("log_steps must be >= 1.")

    @property
    def label2id(self) -> dict[str, int]:
        """Return inverse label mapping."""
        return {label: idx for idx, label in self.id2label.items()}

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["id2label"] = {str(k): v for k, v in self.id2label.items()}
        return data


@dataclass(frozen=True)
class EvalMetrics:
    """Structured evaluation metrics for a single evaluation pass."""

    loss: float
    accuracy: float
    weighted_f1: float
    macro_f1: float
    num_samples: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class TrainHistory:
    """Per-epoch training and evaluation metrics."""

    train_loss: list[float] = field(default_factory=list)
    eval_loss: list[float] = field(default_factory=list)
    eval_accuracy: list[float] = field(default_factory=list)
    eval_weighted_f1: list[float] = field(default_factory=list)
    eval_macro_f1: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_accuracy: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize training history to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class PredictionResult:
    """Structured single-text classification output."""

    text: str
    label_id: int
    label: str
    confidence: float
    probabilities: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a JSON-compatible dictionary."""
        return asdict(self)
