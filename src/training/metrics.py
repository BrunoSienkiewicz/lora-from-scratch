"""Accuracy (plain, micro), macro-F1 and the confusion-matrix plot (B1.3).

Macro-F1 averages per-class F1 without weighting, so a weak class cannot hide behind large ones.
"""

from __future__ import annotations

from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score


def make_metrics(num_classes: int, prefix: str) -> MetricCollection:
    """Logged by LitVideoClassifier as ``<prefix>acc`` and ``<prefix>f1``."""
    return MetricCollection({
        "acc": MulticlassAccuracy(num_classes=num_classes, average="micro"),
        "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
    }, prefix=prefix)


def plot_confusion_matrix(cm: list[list[int]], class_names: list[str]):
    """``[C, C]`` matrix (rows: true, columns: predicted) as a matplotlib Figure."""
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
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > peak / 2 else "black")
    fig.tight_layout()
    return fig
