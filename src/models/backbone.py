"""OPT-125M backbone with a linear classification head (J1.1)."""

from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import nn
from transformers import AutoModel

from .lora_injector import inject_lora


class OPTClassifier(nn.Module):
    """Pretrained OPT backbone, pooling of the last non-padding token, linear head."""

    def __init__(self, model_name: str = "facebook/opt-125m", num_labels: int = 6,
                 backbone: nn.Module | None = None) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        if backbone is None:
            backbone = AutoModel.from_pretrained(model_name, dtype=torch.float32)
        self.backbone = backbone
        self.head = nn.Linear(self.backbone.config.hidden_size, num_labels)

    def forward(
        self,
        input_ids: Int[torch.Tensor, "batch seq"],
        attention_mask: Int[torch.Tensor, "batch seq"],
    ) -> Float[torch.Tensor, "batch num_labels"]:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # OPT is a causal decoder with right-padding: the last non-padding token
        # is the only position that has attended to the entire sequence.
        last = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        return self.head(pooled.to(self.head.weight.dtype))


def freeze_backbone(model: OPTClassifier) -> None:
    """Freeze the backbone; the (freshly created) head stays trainable."""
    model.backbone.requires_grad_(False)


def build_model(cfg, *, backbone: nn.Module | None = None) -> nn.Module:
    """OPTClassifier from the full Hydra config or ``cfg.model``.

    Contract: ``forward(input_ids, attention_mask) -> logits [B, num_classes]``.
    """
    model_cfg = cfg.get("model") or cfg
    mode = model_cfg.get("mode", "head_only")
    model = OPTClassifier(model_cfg.get("name", "facebook/opt-125m"),
                          model_cfg.get("num_classes", 6), backbone=backbone)
    if mode == "head_only":
        freeze_backbone(model)
    elif mode == "lora":
        lora = cfg.get("lora") or model_cfg.get("lora")
        if lora is None:
            raise ValueError("Model mode is 'lora', but no 'lora' configuration was provided.")
        rank = int(lora.get("rank", 4))
        inject_lora(model, target_modules=tuple(lora.get("targets", ("q_proj", "v_proj"))),
                    rank=rank, alpha=float(lora.get("alpha", 2 * rank)),
                    layer_indices=lora.get("layer_indices"))
    elif mode == "full":
        model.requires_grad_(True)
    else:
        raise ValueError(f"Unsupported model mode: {mode!r}. Expected 'head_only', 'lora', or 'full'.")
    return model
