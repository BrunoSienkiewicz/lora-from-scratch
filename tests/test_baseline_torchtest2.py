"""Baseline training invariants via torchtest2 and FLOPs sanity checks via fvcore (J1.2)."""

import pytest
import torch
import torchtest2
from conftest import tiny_opt
from torch import nn

from models.backbone import OPTClassifier, freeze_backbone
from models.flops import count_flops


def _head_only(attn_implementation=None):
    model = OPTClassifier(num_labels=6, backbone=tiny_opt(attn_implementation))
    freeze_backbone(model)
    return model


def test_baseline_head_only_torchtest2_assert_model_ok():
    model = _head_only()
    inputs = {
        "input_ids": torch.tensor([[2, 5, 8, 12, 1, 1], [2, 9, 10, 11, 14, 1],
                                   [2, 3, 4, 1, 1, 1], [2, 7, 15, 16, 17, 18]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0],
                                        [1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]]),
    }
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    report = torchtest2.assert_model_ok(
        model, inputs, torch.tensor([0, 1, 2, 3]), loss_fn=nn.CrossEntropyLoss(),
        optimizer=optimizer, output_shape=(4, 6), frozen=("backbone",), overfit_steps=25,
    )
    status = {r.name: r.status for r in report.results}
    for check in ("forward", "output_shape", "output_finite", "gradient_flow", "params_change",
                  "frozen_params", "batch_independence"):
        assert status[check] is torchtest2.Status.PASS, check


def test_baseline_flops_sdpa_matches_eager_and_scales_with_batch():
    sdpa, eager = _head_only("sdpa"), _head_only("eager")
    b1 = count_flops(sdpa, batch_size=1, seq_len=16)
    assert b1["macs"] > 0 and b1["flops"] == 2 * b1["macs"]
    assert b1["macs"] == pytest.approx(count_flops(eager, batch_size=1, seq_len=16)["macs"], rel=1e-3)
    assert count_flops(sdpa, batch_size=4, seq_len=16)["macs"] == 4 * b1["macs"]
