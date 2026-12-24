"""Unit tests for zero-dependency multiclass classification metrics."""

from __future__ import annotations

import pytest

from fine_tuning_slms.config import AG_NEWS_ID2LABEL
from fine_tuning_slms.metrics import (
    compute_classification_metrics,
    confusion_matrix,
    format_classification_report,
)


def test_perfect_predictions() -> None:
    labels = [0, 1, 2, 3, 0, 1, 2, 3]
    report = compute_classification_metrics(labels, labels, id2label=AG_NEWS_ID2LABEL)
    assert report.accuracy == pytest.approx(1.0)
    assert report.macro_f1 == pytest.approx(1.0)
    assert report.weighted_f1 == pytest.approx(1.0)
    assert report.total_samples == 8
    assert report.matrix == (
        (2, 0, 0, 0),
        (0, 2, 0, 0),
        (0, 0, 2, 0),
        (0, 0, 0, 2),
    )


def test_imbalanced_and_zero_prediction_class_safe() -> None:
    # Class 2 never predicted; class 3 absent from both labels and predictions.
    labels = [0, 0, 1, 2]
    preds = [0, 1, 1, 0]
    report = compute_classification_metrics(labels, preds, id2label=AG_NEWS_ID2LABEL)
    assert report.accuracy == pytest.approx(0.5)
    # Class 0: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    # Class 1: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    # Class 2: TP=0, FP=0, FN=1 -> P=0.0, R=0.0, F1=0.0
    assert report.per_class[0].f1 == pytest.approx(0.5)
    assert report.per_class[1].f1 == pytest.approx(2.0 / 3.0)
    assert report.per_class[2].f1 == pytest.approx(0.0)
    assert report.weighted_f1 == pytest.approx((0.5 * 2 + (2.0 / 3.0) * 1 + 0.0 * 1) / 4.0)
    # Active classes = 3 (classes 0, 1, 2; class 3 has 0 support and 0 predictions)
    assert report.macro_f1 == pytest.approx((0.5 + 2.0 / 3.0 + 0.0) / 3.0)


def test_format_classification_report_contains_classes_and_summary() -> None:
    report = compute_classification_metrics(
        [0, 1, 2, 3],
        [0, 1, 2, 1],
        id2label=AG_NEWS_ID2LABEL,
    )
    rendered = format_classification_report(report)
    assert "World" in rendered
    assert "Sci/Tech" in rendered
    assert "Accuracy" in rendered
    assert "Weighted F1" in rendered


def test_metrics_validation_errors() -> None:
    with pytest.raises(ValueError, match="equal length"):
        confusion_matrix([0, 1], [0], num_classes=2)
    with pytest.raises(ValueError, match="out of bounds"):
        confusion_matrix([0, 5], [0, 1], num_classes=4)
    with pytest.raises(ValueError, match="must not be empty"):
        compute_classification_metrics([], [])
