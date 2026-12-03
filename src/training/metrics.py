"""Metryki jakości i kosztu - SZKIELET."""
from __future__ import annotations

import torch


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """TODO: accuracy, macro-F1 (do ustalenia z prowadzącym)."""
    raise NotImplementedError
