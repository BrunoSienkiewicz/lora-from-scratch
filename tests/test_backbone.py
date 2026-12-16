"""OPTClassifier pooling, freeze_backbone, build_model and get_param_stats (J1.1)."""

from pathlib import Path

import pytest
import torch
from conftest import tiny_opt
from omegaconf import OmegaConf

from models.backbone import OPTClassifier, build_model, freeze_backbone
from models.lora_injector import get_param_stats

ROOT = Path(__file__).resolve().parents[1]
HEAD_PARAMS = 32 * 6 + 6


def test_last_non_padding_token_pooling_is_padding_invariant():
    model = OPTClassifier(num_labels=6, backbone=tiny_opt()).eval()
    seq_a, seq_b = [2, 7, 13], [2, 4, 9, 15, 21]
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]])

    def run(ids, m=None):
        ids = torch.tensor(ids)
        return model(ids, torch.ones_like(ids) if m is None else m)

    with torch.no_grad():
        a, b = run([seq_a]), run([seq_b])
        batch = run([seq_a + [1, 1, 1], seq_b + [1]], mask)
        other_pad = run([seq_a + [42, 43, 44], seq_b + [55]], mask)
        changed_last = run([[2, 7, 14]])

    assert batch.shape == (2, 6)
    assert torch.allclose(batch[0:1], a, atol=1e-5) and torch.allclose(batch[1:2], b, atol=1e-5)
    assert torch.allclose(batch, other_pad, atol=1e-5)  # masked padding does not matter
    assert not torch.allclose(a, changed_last, atol=1e-5)  # the last real token does


def test_freeze_backbone_and_param_stats():
    model = OPTClassifier(num_labels=6, backbone=tiny_opt())
    freeze_backbone(model)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    stats = get_param_stats(model)
    assert stats["total_params"] == sum(p.numel() for p in model.backbone.parameters()) + HEAD_PARAMS
    assert stats["trainable_params"] == HEAD_PARAMS
    assert stats["trainable_pct"] == pytest.approx(100.0 * HEAD_PARAMS / stats["total_params"])


def test_build_model_modes():
    head_only = OmegaConf.load(ROOT / "configs/model/opt_head_only.yaml")
    for cfg in (head_only, OmegaConf.create({"model": head_only})):  # cfg.model or the full cfg
        model = build_model(cfg, backbone=tiny_opt())
        assert model.head.out_features == 6
        assert get_param_stats(model)["trainable_params"] == HEAD_PARAMS

    full = build_model(OmegaConf.create({"mode": "full", "num_classes": 6}), backbone=tiny_opt())
    assert get_param_stats(full)["trainable_pct"] == pytest.approx(100.0)

    with pytest.raises(ValueError, match="Unsupported model mode"):
        build_model(OmegaConf.create({"mode": "unknown"}), backbone=tiny_opt())
    with pytest.raises(ValueError, match="lora"):
        build_model(OmegaConf.create({"mode": "lora"}), backbone=tiny_opt())
