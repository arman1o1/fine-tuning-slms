"""Typed PyTorch and Hugging Face Trainer toolkit for fine-tuning Small Language Models."""

from fine_tuning_slms.config import (
    AG_NEWS_ID2LABEL,
    AG_NEWS_LABEL2ID,
    MODEL_PRESETS,
    EvalMetrics,
    ModelPreset,
    PredictionResult,
    TrainConfig,
    TrainHistory,
    get_preset,
)
from fine_tuning_slms.metrics import (
    ClassificationReport,
    ClassMetrics,
    compute_classification_metrics,
    confusion_matrix,
    format_classification_report,
)

__version__ = "0.2.0"

__all__ = [
    "AG_NEWS_ID2LABEL",
    "AG_NEWS_LABEL2ID",
    "MODEL_PRESETS",
    "ClassMetrics",
    "ClassificationReport",
    "EvalMetrics",
    "ModelPreset",
    "PredictionResult",
    "TrainConfig",
    "TrainHistory",
    "__version__",
    "compute_classification_metrics",
    "confusion_matrix",
    "format_classification_report",
    "get_preset",
]
