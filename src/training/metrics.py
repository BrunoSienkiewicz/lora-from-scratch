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


def plot_confusion_matrix(cm: list[list[int]], class_names: list[str]):
    """Render a ``[C, C]`` confusion matrix as a matplotlib Figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=40, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    peak = max(max(r) for r in cm) or 1
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v > peak / 2 else "black",
                fontsize=9,
            )
    fig.tight_layout()
    return fig
