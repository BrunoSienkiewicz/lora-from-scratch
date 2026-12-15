"""Quality metrics: accuracy, macro-F1 and the confusion matrix (B1.3).

Accuracy is the plain share of correct predictions (micro average). Macro-F1 averages the per-class
F1 without weighting, so a weak class (e.g. Gaming) cannot hide behind the large ones.
"""

from __future__ import annotations

import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)


def make_metrics(num_classes: int, prefix: str) -> MetricCollection:
    """Metric objects logged by LitVideoClassifier as ``<prefix>acc`` and ``<prefix>f1``."""
    return MetricCollection(
        {
            "acc": MulticlassAccuracy(num_classes=num_classes, average="micro"),
            "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
        },
        prefix=prefix,
    )


def classification_metrics(
    logits: torch.Tensor, labels: torch.Tensor, num_classes: int | None = None
) -> dict[str, float]:
    """Accuracy and macro-F1 for ``logits [N, C]`` and ``labels [N]``."""
    num_classes = num_classes or logits.size(-1)
    metrics = make_metrics(num_classes, prefix="")
    metrics.update(logits.argmax(dim=-1), labels)
    return {k: float(v) for k, v in metrics.compute().items()}


def confusion_matrix(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """``[C, C]`` counts: rows are true labels, columns are predictions."""
    cm = MulticlassConfusionMatrix(num_classes=num_classes)
    return cm(preds, labels).long()
