"""Unit tests for OPTClassifier, freeze_backbone, build_model, and get_param_stats (J1.1)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from transformers import OPTConfig, OPTModel

from models.backbone import OPTClassifier, build_model, freeze_backbone
from models.lora_injector import get_param_stats

ROOT = Path(__file__).resolve().parents[1]


def _tiny_opt(hidden_size: int = 32, vocab_size: int = 64) -> OPTModel:
    torch.manual_seed(0)
    cfg = OPTConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        ffn_dim=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        word_embed_proj_dim=hidden_size,
        pad_token_id=1,
    )
    return OPTModel(cfg)


def test_forward_output_shape_and_finite():
    model = OPTClassifier(num_labels=6, backbone=_tiny_opt())
    model.eval()
    input_ids = torch.tensor([[2, 5, 8, 1, 1], [2, 9, 10, 11, 1]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.long)

    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (2, 6)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_last_non_padding_token_pooling_is_padding_invariant():
    model = OPTClassifier(num_labels=6, backbone=_tiny_opt())
    model.eval()

    seq_a = [2, 7, 13]
    seq_b = [2, 4, 9, 15, 21]

    with torch.no_grad():
        logits_a = model(
            torch.tensor([seq_a], dtype=torch.long),
            torch.tensor([[1, 1, 1]], dtype=torch.long),
        )
        logits_b = model(
            torch.tensor([seq_b], dtype=torch.long),
            torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long),
        )
        # Right-padded batch with different sequence lengths and arbitrary pad token values.
        batch_ids = torch.tensor(
            [seq_a + [1, 1, 1], seq_b + [1]],
            dtype=torch.long,
        )
        batch_mask = torch.tensor(
            [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]],
            dtype=torch.long,
        )
        logits_batch = model(batch_ids, batch_mask)

        # Changing masked-out padding tokens must not change logits (causal mask + right-padding).
        batch_ids_alt_pad = torch.tensor(
            [seq_a + [42, 43, 44], seq_b + [55]],
            dtype=torch.long,
        )
        logits_alt_pad = model(batch_ids_alt_pad, batch_mask)

        # Changing the last real token must change logits.
        logits_changed = model(
            torch.tensor([[2, 7, 14]], dtype=torch.long),
            torch.tensor([[1, 1, 1]], dtype=torch.long),
        )

    assert torch.allclose(logits_batch[0:1], logits_a, atol=1e-5)
    assert torch.allclose(logits_batch[1:2], logits_b, atol=1e-5)
    assert torch.allclose(logits_batch, logits_alt_pad, atol=1e-5)
    assert not torch.allclose(logits_a, logits_changed, atol=1e-5)


def test_freeze_backbone_and_param_stats():
    backbone = _tiny_opt(hidden_size=32)
    model = OPTClassifier(num_labels=6, backbone=backbone)
    freeze_backbone(model)

    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())

    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    head_params = 32 * 6 + 6
    stats = get_param_stats(model)

    assert stats["total_params"] == backbone_params + head_params
    assert stats["trainable_params"] == head_params
    assert stats["trainable_pct"] == pytest.approx(100.0 * head_params / stats["total_params"])


def test_get_param_stats_empty_module():
    stats = get_param_stats(nn.Identity())
    assert stats == {"total_params": 0, "trainable_params": 0, "trainable_pct": 0.0}


def test_build_model_head_only_from_hydra_yaml():
    model_cfg = OmegaConf.load(ROOT / "configs/model/opt_head_only.yaml")

    # Works both with model sub-config and with top-level config containing `model`.
    for cfg in (model_cfg, OmegaConf.create({"model": model_cfg})):
        model = build_model(cfg, backbone=_tiny_opt(hidden_size=32))
        assert isinstance(model, OPTClassifier)
        assert model.head.out_features == 6
        assert all(not p.requires_grad for p in model.backbone.parameters())
        assert get_param_stats(model)["trainable_params"] == 32 * 6 + 6


def test_build_model_full_and_error_modes():
    full_cfg = OmegaConf.create({"name": "facebook/opt-125m", "mode": "full", "num_classes": 6})
    full_model = build_model(full_cfg, backbone=_tiny_opt(hidden_size=32))
    assert get_param_stats(full_model)["trainable_pct"] == pytest.approx(100.0)

    bad_cfg = OmegaConf.create({"mode": "unknown", "num_classes": 6})
    with pytest.raises(ValueError, match="Unsupported model mode"):
        build_model(bad_cfg, backbone=_tiny_opt(hidden_size=32))

    lora_missing_cfg = OmegaConf.create({"mode": "lora", "num_classes": 6})
    with pytest.raises(ValueError, match="lora"):
        build_model(lora_missing_cfg, backbone=_tiny_opt(hidden_size=32))
