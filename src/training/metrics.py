"""Quality and cost metrics - SKELETON."""
from __future__ import annotations

import torch


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """TODO: accuracy, macro-F1 (to be agreed with the instructor)."""
    raise NotImplementedError
