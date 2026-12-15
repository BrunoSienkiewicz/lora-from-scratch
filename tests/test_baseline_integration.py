"""Integration tests for baseline config, YouTubeDataModule, OPTClassifier, and W&B (J1.3)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import lightning as L
import pandas as pd
import pytest
import torch
import wandb
from hydra import compose, initialize_config_dir
from torch import nn
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from transformers import OPTConfig, OPTModel

from data.datamodule import YouTubeDataModule
from data.preprocessing import CLASS_NAMES
from models.backbone import OPTClassifier, build_model
from models.lora_injector import get_param_stats
from training.lit_module import LitVideoClassifier

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(ROOT / "configs")
CAT_IDS = {
    "Music": 10,
    "Gaming": 20,
    "Entertainment": 24,
    "Science & Technology": 28,
    "Sports": 17,
    "News & Politics": 25,
}


class _StubTokenizer:
    pad_token_id = 0
    bos_token_id = 1

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [self.vocab.setdefault(w, len(self.vocab) + 2) for w in text.split()]
        return {"input_ids": ([self.bos_token_id] if add_special_tokens else []) + ids}


def _tiny_opt(hidden_size: int = 32, vocab_size: int = 2048, max_pos: int = 256) -> OPTModel:
    torch.manual_seed(0)
    cfg = OPTConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        ffn_dim=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=max_pos,
        word_embed_proj_dim=hidden_size,
        pad_token_id=0,
    )
    return OPTModel(cfg)


@pytest.fixture
def synthetic_raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for cls in CLASS_NAMES:
        slug = re.sub(r"\W", "", cls)
        for i in range(12):
            rows.append(
                (
                    f"{slug}{i}",
                    f"{cls} sample title {i}",
                    CAT_IDS[cls],
                    f"Short description {i} for {cls} with https://example.com/{i} and <b>tag</b>.",
                )
            )
    items = [{"id": str(cid), "snippet": {"title": name}} for name, cid in CAT_IDS.items()]
    for cc in ("US", "GB", "CA"):
        df_rows = rows if cc == "US" else []
        pd.DataFrame(df_rows, columns=["video_id", "title", "category_id", "description"]).to_csv(
            raw / f"{cc}videos.csv", index=False
        )
        (raw / f"{cc}_category_id.json").write_text(json.dumps({"items": items}))
    return raw


def _compose(*overrides: str, return_hydra_config: bool = False):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(
            "config",
            overrides=list(overrides),
            return_hydra_config=return_hydra_config,
        )


def test_hydra_composes_e0_baseline_and_overrides():
    cfg = _compose("experiment=e0_baseline")
    assert cfg.seed == 42
    assert cfg.data.seed == 42
    assert cfg.data.max_len == 128
    assert cfg.data.batch_size == 32
    assert cfg.model.name == "facebook/opt-125m"
    assert cfg.model.mode == "head_only"
    assert cfg.model.num_classes == 6
    assert cfg.model.lr == pytest.approx(1e-3)
    assert cfg.model.weight_decay == pytest.approx(0.0)
    assert cfg.model.warmup_ratio == pytest.approx(0.05)
    assert cfg.trainer.max_epochs == 3
    assert cfg.logger.project == "youtube-lora-opt125m"
    assert cfg.logger.group == "baseline-head-only"
    assert set(cfg.logger.tags) == {
        "stage:baseline",
        "rank:none",
        "targets:head_only",
        "seed:42",
    }

    overridden = _compose(
        "experiment=e0_baseline",
        "seed=7",
        "model.lr=3e-4",
        "trainer=debug_cpu",
    )
    assert overridden.data.seed == 7
    assert "seed:7" in overridden.logger.tags
    assert overridden.model.lr == pytest.approx(3e-4)
    assert overridden.trainer.accelerator == "cpu"


def test_hydra_composes_e0_baseline_sweep_preset():
    cfg = _compose("experiment=e0_baseline_sweep", return_hydra_config=True)
    params = cfg.hydra.sweeper.params
    assert params["model.lr"] == "1e-4,3e-4,1e-3"
    assert params["data.batch_size"] == "16,32"
    assert cfg.trainer.precision == "16-mixed"
    assert cfg.trainer.accelerator == "gpu"
    assert cfg.logger.group == "baseline-head-only"
    assert "stage:baseline-sweep" in cfg.logger.tags

    # Verify every grid point composes cleanly.
    for lr in ("1e-4", "3e-4", "1e-3"):
        for bs in ("16", "32"):
            point = _compose(
                "experiment=e0_baseline_sweep",
                f"model.lr={lr}",
                f"data.batch_size={bs}",
            )
            assert point.model.lr == pytest.approx(float(lr))
            assert point.data.batch_size == int(bs)
            assert point.data.seed == 42


def test_hydra_composes_e0_baseline_seeds_preset_keeps_split_seed_fixed():
    cfg = _compose("experiment=e0_baseline_seeds", return_hydra_config=True)
    assert cfg.hydra.sweeper.params["seed"] == "42,43,44"
    assert cfg.logger.group == "baseline-head-only"

    for seed in (42, 43, 44):
        run_cfg = _compose("experiment=e0_baseline_seeds", f"seed={seed}")
        assert run_cfg.seed == seed
        assert f"seed:{seed}" in run_cfg.logger.tags
        # Split seed must stay pinned to 42 so all 3 runs share splits/splits.json.
        assert run_cfg.data.seed == 42


def test_end_to_end_datamodule_to_opt_classifier_loss_and_wandb_offline(
    tmp_path: Path,
    synthetic_raw_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("WANDB_MODE", "offline")
    cfg = _compose(
        "experiment=e0_baseline",
        "trainer=debug_cpu",
        f"data.raw_dir={synthetic_raw_dir}",
        f"data.splits_path={tmp_path / 'splits.json'}",
        "data.num_workers=0",
        "data.batch_size=4",
        "data.val_per_class=2",
        "data.test_per_class=2",
        "data.train_per_class=8",
    )

    dm = YouTubeDataModule(cfg.data, tokenizer=_StubTokenizer())
    dm.prepare_data()
    dm.setup()

    model = build_model(cfg, backbone=_tiny_opt())
    assert isinstance(model, OPTClassifier)

    backbone_before = {n: p.detach().clone() for n, p in model.backbone.named_parameters()}
    head_before = {n: p.detach().clone() for n, p in model.head.named_parameters()}

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.model.lr,
        weight_decay=cfg.model.weight_decay,
    )

    # One real training step on a batch coming from YouTubeDataModule.
    model.train()
    train_batch = next(iter(dm.train_dataloader()))
    assert train_batch["input_ids"].shape == (4, 128)
    assert train_batch["attention_mask"].shape == (4, 128)
    assert train_batch["labels"].shape == (4,)

    optimizer.zero_grad()
    logits = model(
        input_ids=train_batch["input_ids"],
        attention_mask=train_batch["attention_mask"],
    )
    assert logits.shape == (4, 6)
    train_loss = criterion(logits, train_batch["labels"])
    assert torch.isfinite(train_loss)
    train_loss.backward()
    optimizer.step()

    # Backbone stayed strictly frozen; head updated.
    for n, p in model.backbone.named_parameters():
        assert torch.equal(p, backbone_before[n]), f"Backbone parameter {n} changed!"
    assert any(not torch.equal(p, head_before[n]) for n, p in model.head.named_parameters())

    # Validation step with contract metrics (Accuracy + Macro-F1).
    model.eval()
    acc_metric = MulticlassAccuracy(num_classes=cfg.model.num_classes)
    f1_metric = MulticlassF1Score(num_classes=cfg.model.num_classes, average="macro")
    val_losses = []
    with torch.no_grad():
        for val_batch in dm.val_dataloader():
            val_logits = model(
                input_ids=val_batch["input_ids"],
                attention_mask=val_batch["attention_mask"],
            )
            val_losses.append(criterion(val_logits, val_batch["labels"]).item())
            preds = val_logits.argmax(dim=-1)
            acc_metric.update(preds, val_batch["labels"])
            f1_metric.update(preds, val_batch["labels"])

    val_loss = sum(val_losses) / len(val_losses)
    val_acc = acc_metric.compute().item()
    val_f1 = f1_metric.compute().item()
    param_stats = get_param_stats(model)

    run = wandb.init(
        project=cfg.logger.project,
        group=cfg.logger.group,
        tags=list(cfg.logger.tags),
        dir=str(tmp_path),
        mode="offline",
    )
    try:
        dm.log_split_stats(run)
        run.log(
            {
                "train/loss": train_loss.item(),
                "val/loss": val_loss,
                "val/acc": val_acc,
                "val/f1": val_f1,
            }
        )
        for k, v in param_stats.items():
            run.summary[k] = v

        assert run.summary["train/loss"] == pytest.approx(train_loss.item())
        assert run.summary["val/loss"] == pytest.approx(val_loss)
        assert 0.0 <= run.summary["val/acc"] <= 1.0
        assert 0.0 <= run.summary["val/f1"] <= 1.0
        assert run.summary["trainable_params"] == 32 * 6 + 6
    finally:
        run.finish()


@pytest.mark.xfail(
    raises=NotImplementedError,
    reason="Waiting for Bruno's B1.3 LitVideoClassifier implementation",
    strict=False,
)
def test_opt_classifier_with_lit_video_classifier_fast_dev_run(
    tmp_path: Path,
    synthetic_raw_dir: Path,
):
    cfg = _compose(
        "experiment=e0_baseline",
        "trainer=debug_cpu",
        f"data.raw_dir={synthetic_raw_dir}",
        f"data.splits_path={tmp_path / 'splits_lit.json'}",
        "data.num_workers=0",
        "data.batch_size=4",
        "data.val_per_class=2",
        "data.test_per_class=2",
        "data.train_per_class=8",
    )
    dm = YouTubeDataModule(cfg.data, tokenizer=_StubTokenizer())
    model = build_model(cfg, backbone=_tiny_opt())
    lit_module = LitVideoClassifier(model, cfg)

    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        fast_dev_run=True,
        logger=False,
        enable_checkpointing=False,
    )
    trainer.fit(lit_module, datamodule=dm)
