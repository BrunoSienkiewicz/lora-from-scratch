"""Wstrzykiwanie i scalanie LoRA w modelu - SZKIELET (właściciel: Janek)."""

from __future__ import annotations

from torch import nn

from .lora_linear import LoRALinear  # noqa: F401


def inject_lora(
    model: nn.Module,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    rank: int = 4,
    alpha: float = 8.0,
    layer_indices: list[int] | None = None,
) -> nn.Module:
    """Podmienia wybrane nn.Linear w modelu na LoRALinear.

    TODO: iteruj po model.model.decoder.layers (OPT), dla warstw z layer_indices
          (None = wszystkie) podmień block.self_attn.<name> dla name w target_modules.
    TODO: zamroź wszystkie pozostałe parametry modelu (głowicę klasyfikacyjną zostaw trenowalną).
    """
    raise NotImplementedError


def merge_lora(model: nn.Module) -> nn.Module:
    """TODO: zamień każdy LoRALinear z powrotem na nn.Linear z W' = W + scale*BA."""
    raise NotImplementedError


def get_param_stats(model: nn.Module) -> dict[str, int | float]:
    """Return total parameters, trainable parameters, and trainable percentage."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = (100.0 * trainable_params / total_params) if total_params > 0 else 0.0
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": trainable_pct,
    }
