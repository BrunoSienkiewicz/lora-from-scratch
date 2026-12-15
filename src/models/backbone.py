"""OPT-125M backbone with a linear classification head (J1.1)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from jaxtyping import Float, Int
from torch import nn
from transformers import AutoModel

from .lora_injector import inject_lora


class OPTClassifier(nn.Module):
    """Pretrained OPT backbone with last non-padding token pooling and a linear head.

    Input:
        input_ids: ``[B, T]`` token indices (right-padded).
        attention_mask: ``[B, T]`` binary mask (1 for real tokens, 0 for padding).
    Output:
        logits: ``[B, num_labels]``.
    """

    def __init__(
        self,
        model_name: str = "facebook/opt-125m",
        num_labels: int = 6,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.backbone = (
            backbone
            if backbone is not None
            else AutoModel.from_pretrained(model_name, dtype=torch.float32)
        )
        hidden_size: int = self.backbone.config.hidden_size
        self.head = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: Int[torch.Tensor, "batch seq"],
        attention_mask: Int[torch.Tensor, "batch seq"],
    ) -> Float[torch.Tensor, "batch num_labels"]:
        hidden: Float[torch.Tensor, "batch seq hidden"] = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        # OPT is a causal decoder with right-padding: the last non-padding token
        # is the only position that has attended to the entire sequence.
        last_idx: Int[torch.Tensor, " batch"] = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        pooled: Float[torch.Tensor, "batch hidden"] = hidden[batch_idx, last_idx].to(
            self.head.weight.dtype
        )
        logits: Float[torch.Tensor, "batch num_labels"] = self.head(pooled)
        return logits


def freeze_backbone(model: OPTClassifier) -> None:
    """Freeze all backbone parameters while keeping the classification head trainable."""
    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_model(cfg: Any, *, backbone: nn.Module | None = None) -> nn.Module:
    """Build an OPTClassifier from a Hydra config (either full config or ``cfg.model``).

    Contract: returns an ``nn.Module`` with
    ``forward(input_ids, attention_mask) -> logits [B, num_classes]``.
    """
    model_cfg = _get(cfg, "model")
    if model_cfg is None:
        model_cfg = cfg

    model_name = _get(model_cfg, "name", "facebook/opt-125m")
    num_classes = _get(model_cfg, "num_classes", _get(model_cfg, "num_labels", 6))
    mode = _get(model_cfg, "mode", "head_only")

    model = OPTClassifier(model_name=model_name, num_labels=num_classes, backbone=backbone)

    if mode == "head_only":
        freeze_backbone(model)
    elif mode == "lora":
        lora_cfg = _get(cfg, "lora") or _get(model_cfg, "lora")
        if lora_cfg is None:
            raise ValueError("Model mode is 'lora', but no 'lora' configuration was provided.")
        targets = tuple(_get(lora_cfg, "targets", ("q_proj", "v_proj")))
        rank = int(_get(lora_cfg, "rank", 4))
        alpha = float(_get(lora_cfg, "alpha", 2 * rank))
        layer_indices = _get(lora_cfg, "layer_indices", None)
        inject_lora(
            model,
            target_modules=targets,
            rank=rank,
            alpha=alpha,
            layer_indices=layer_indices,
        )
    elif mode == "full":
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(
            f"Unsupported model mode: {mode!r}. Expected 'head_only', 'lora', or 'full'."
        )

    return model
