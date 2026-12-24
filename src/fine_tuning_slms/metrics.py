"""Zero-dependency, deterministic multiclass classification metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ClassMetrics:
    """Precision, recall, F1, and support for a single class."""

    label_id: int
    label: str
    precision: float
    recall: float
    f1: float
    support: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize class metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ClassificationReport:
    """Full multiclass evaluation summary."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    total_samples: int
    per_class: tuple[ClassMetrics, ...]
    matrix: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "total_samples": self.total_samples,
            "per_class": [cm.to_dict() for cm in self.per_class],
            "confusion_matrix": [list(row) for row in self.matrix],
        }


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def confusion_matrix(
    labels: Sequence[int],
    predictions: Sequence[int],
    num_classes: int,
) -> list[list[int]]:
    """Compute a dense ``num_classes x num_classes`` confusion matrix (rows=true, cols=pred)."""
    if len(labels) != len(predictions):
        raise ValueError(
            f"labels ({len(labels)}) and predictions ({len(predictions)}) must have equal length."
        )
    if num_classes < 1:
        raise ValueError("num_classes must be >= 1.")

    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for true_id, pred_id in zip(labels, predictions, strict=True):
        if not (0 <= true_id < num_classes):
            raise ValueError(f"Label id {true_id} out of bounds for num_classes={num_classes}.")
        if not (0 <= pred_id < num_classes):
            raise ValueError(
                f"Prediction id {pred_id} out of bounds for num_classes={num_classes}."
            )
        matrix[true_id][pred_id] += 1
    return matrix


def compute_classification_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
    id2label: Mapping[int, str] | None = None,
    num_classes: int | None = None,
) -> ClassificationReport:
    """Compute accuracy, macro/weighted F1, per-class metrics, and confusion matrix."""
    if len(labels) != len(predictions):
        raise ValueError(
            f"labels ({len(labels)}) and predictions ({len(predictions)}) must have equal length."
        )
    if not labels:
        raise ValueError("labels and predictions must not be empty.")

    if num_classes is None:
        if id2label is not None:
            num_classes = len(id2label)
        else:
            num_classes = max(max(labels), max(predictions)) + 1

    matrix = confusion_matrix(labels, predictions, num_classes=num_classes)
    total = len(labels)
    correct = sum(matrix[i][i] for i in range(num_classes))
    accuracy = _safe_div(correct, total)

    per_class: list[ClassMetrics] = []
    macro_f1_sum = 0.0
    weighted_f1_sum = 0.0
    active_classes = 0

    for idx in range(num_classes):
        tp = matrix[idx][idx]
        support = sum(matrix[idx])
        predicted_pos = sum(matrix[row][idx] for row in range(num_classes))

        precision = _safe_div(tp, predicted_pos)
        recall = _safe_div(tp, support)
        f1 = _safe_div(2.0 * precision * recall, precision + recall)

        label_name = id2label[idx] if id2label is not None and idx in id2label else str(idx)
        per_class.append(
            ClassMetrics(
                label_id=idx,
                label=label_name,
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
            )
        )
        if support > 0 or predicted_pos > 0:
            macro_f1_sum += f1
            active_classes += 1
        weighted_f1_sum += f1 * support

    macro_f1 = _safe_div(macro_f1_sum, active_classes)
    weighted_f1 = _safe_div(weighted_f1_sum, total)

    return ClassificationReport(
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        total_samples=total,
        per_class=tuple(per_class),
        matrix=tuple(tuple(row) for row in matrix),
    )


def format_classification_report(report: ClassificationReport) -> str:
    """Render a readable plain-text classification report table."""
    label_width = max((len(cm.label) for cm in report.per_class), default=8)
    label_width = max(label_width, 12)
    header = f"{'Class':<{label_width}}  {'Precision':>9}  {'Recall':>9}  {'F1':>9}  {'Support':>8}"
    divider = "-" * len(header)
    lines = [header, divider]
    for cm in report.per_class:
        lines.append(
            f"{cm.label:<{label_width}}  {cm.precision:>9.4f}  {cm.recall:>9.4f}"
            f"  {cm.f1:>9.4f}  {cm.support:>8d}"
        )
    lines.append(divider)
    lines.append(
        f"{'Accuracy':<{label_width}}  {'':>9}  {'':>9}  {report.accuracy:>9.4f}  {report.total_samples:>8d}"
    )
    lines.append(
        f"{'Macro F1':<{label_width}}  {'':>9}  {'':>9}  {report.macro_f1:>9.4f}  {report.total_samples:>8d}"
    )
    lines.append(
        f"{'Weighted F1':<{label_width}}  {'':>9}  {'':>9}  {report.weighted_f1:>9.4f}  {report.total_samples:>8d}"
    )
    return "\n".join(lines)
