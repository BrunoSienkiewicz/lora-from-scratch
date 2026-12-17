"""Baseline training invariants via torchtest2 and FLOPs sanity checks via fvcore (J1.2)."""

from __future__ import annotations

import pytest
import torch
import torchtest2
from torch import nn
from transformers import OPTConfig, OPTModel

from models.backbone import OPTClassifier, freeze_backbone
from models.flops import count_flops


def _tiny_opt(attn_implementation: str | None = None) -> OPTModel:
    torch.manual_seed(0)
    cfg = OPTConfig(
        vocab_size=64,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        word_embed_proj_dim=32,
        pad_token_id=1,
    )
    if attn_implementation is not None:
        cfg._attn_implementation = attn_implementation
    return OPTModel(cfg)


def _sample_batch() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    inputs = {
        "input_ids": torch.tensor(
            [
                [2, 5, 8, 12, 1, 1],
                [2, 9, 10, 11, 14, 1],
                [2, 3, 4, 1, 1, 1],
                [2, 7, 15, 16, 17, 18],
            ],
            dtype=torch.long,
        ),
        "attention_mask": torch.tensor(
            [
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 0],
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.long,
        ),
    }
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    return inputs, targets


def test_baseline_head_only_torchtest2_assert_model_ok():
    model = OPTClassifier(num_labels=6, backbone=_tiny_opt())
    freeze_backbone(model)
    inputs, targets = _sample_batch()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
    )

    report = torchtest2.assert_model_ok(
        model,
        inputs,
        targets,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        output_shape=(4, 6),
        frozen=("backbone",),
        overfit_steps=25,
    )

    by_name = {r.name: r.status for r in report.results}
    for required in (
        "forward",
        "output_shape",
        "output_finite",
        "gradient_flow",
        "params_change",
        "frozen_params",
        "batch_independence",
    ):
        assert by_name[required] is torchtest2.Status.PASS


def test_baseline_tensor_assertions():
    model = OPTClassifier(num_labels=6, backbone=_tiny_opt())
    freeze_backbone(model)
    model.eval()
    inputs, _ = _sample_batch()

    with torch.no_grad():
        logits = model(**inputs)

    torchtest2.assert_shape(logits, (4, 6))
    torchtest2.assert_never_nan(logits)
    torchtest2.assert_never_inf(logits)


def test_baseline_flops_sdpa_matches_eager_and_scales_with_batch():
    model_sdpa = OPTClassifier(num_labels=6, backbone=_tiny_opt("sdpa"))
    model_eager = OPTClassifier(num_labels=6, backbone=_tiny_opt("eager"))
    freeze_backbone(model_sdpa)
    freeze_backbone(model_eager)

    f_sdpa_b1 = count_flops(model_sdpa, batch_size=1, seq_len=16)
    f_eager_b1 = count_flops(model_eager, batch_size=1, seq_len=16)
    f_sdpa_b4 = count_flops(model_sdpa, batch_size=4, seq_len=16)

    assert f_sdpa_b1["macs"] > 0
    assert f_sdpa_b1["flops"] == 2 * f_sdpa_b1["macs"]
    assert f_sdpa_b1["macs"] == pytest.approx(f_eager_b1["macs"], rel=1e-3)
    assert f_sdpa_b4["macs"] == 4 * f_sdpa_b1["macs"]
