"""Training loop, metrics, cost profiling and the train/eval pipeline (B1.2-B1.5).

Everything runs on CPU with a tiny random OPT and synthetic data: no network, no W&B account.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import lightning as L
import pytest
import torch
from conftest import StubTokenizer, tiny_opt
from hydra import compose, initialize_config_dir

from callbacks.profiling import CostProfilingCallback, CostTracker
from data.datamodule import YouTubeDataModule
from models.backbone import build_model
from training.lit_module import LitVideoClassifier
from training.metrics import classification_metrics, confusion_matrix
from training.pipeline import evaluate, train

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(ROOT / "configs")
COST_KEYS = {
    "total_params",
    "trainable_params",
    "trainable_pct",
    "train_time_s",
    "epoch_time_s",
    "samples_per_sec",
}


def _cfg(tmp_path: Path, raw_dir: Path, *overrides: str):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(
            "config",
            overrides=[
                "experiment=e0_baseline",
                "trainer=debug_cpu",
                "logger.mode=disabled",
                f"data.raw_dir={raw_dir}",
                f"data.splits_path={tmp_path / 'splits.json'}",
                "data.num_workers=0",
                "data.batch_size=4",
                "data.val_per_class=2",
                "data.test_per_class=2",
                "data.train_per_class=8",
                *overrides,
            ],
        )


def _lit(cfg) -> LitVideoClassifier:
    return LitVideoClassifier(build_model(cfg, backbone=tiny_opt()), cfg)


# --- metrics -------------------------------------------------------------------------------


def test_classification_metrics_accuracy_is_plain_and_f1_is_macro():
    # 3 classes; class 2 is never predicted correctly.
    labels = torch.tensor([0, 0, 0, 0, 1, 2])
    preds = torch.tensor([0, 0, 0, 0, 1, 0])
    logits = torch.nn.functional.one_hot(preds, 3).float()
    m = classification_metrics(logits, labels, num_classes=3)
    assert m["acc"] == pytest.approx(5 / 6)  # plain (micro) accuracy, not balanced accuracy
    # per-class F1: class0 = 2*4/(2*4+1) = 8/9, class1 = 1, class2 = 0
    assert m["f1"] == pytest.approx((8 / 9 + 1 + 0) / 3)


def test_confusion_matrix_rows_are_true_labels():
    cm = confusion_matrix(torch.tensor([0, 2, 2]), torch.tensor([0, 1, 2]), num_classes=3)
    assert cm.tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 1]]


# --- LitVideoClassifier ---------------------------------------------------------------------


def test_optimizer_gets_only_trainable_params_and_uses_config(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir, "model.lr=3e-4")
    lit = _lit(cfg)
    lit.trainer = L.Trainer(accelerator="cpu", max_steps=100, logger=False)
    lit.trainer.estimated_stepping_batches  # noqa: B018 - property must not crash
    opt_cfg = lit.configure_optimizers()
    optimizer = opt_cfg["optimizer"]
    assert isinstance(optimizer, torch.optim.AdamW)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    assert {id(p) for p in params} == {id(p) for p in lit.model.head.parameters()}
    assert optimizer.param_groups[0]["weight_decay"] == 0.0
    assert opt_cfg["lr_scheduler"]["interval"] == "step"


def test_lr_schedule_warms_up_linearly_then_decays_to_zero(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir, "model.lr=1e-3", "model.warmup_ratio=0.1")
    lit = _lit(cfg)
    lit.trainer = L.Trainer(accelerator="cpu", max_steps=100, logger=False)
    opt_cfg = lit.configure_optimizers()
    optimizer, sched = opt_cfg["optimizer"], opt_cfg["lr_scheduler"]["scheduler"]
    lrs = []
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        sched.step()
    assert lrs[0] == 0.0
    assert lrs[10] == pytest.approx(1e-3)  # peak after 10 % of 100 steps
    assert lrs[5] == pytest.approx(5e-4)
    assert lrs[-1] < lrs[50] < lrs[10]


def test_fast_dev_run_trains_validates_and_tests(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir)
    dm = YouTubeDataModule(cfg.data, tokenizer=StubTokenizer())
    lit = _lit(cfg)
    head_before = lit.model.head.weight.detach().clone()
    trainer = L.Trainer(
        accelerator="cpu",
        fast_dev_run=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(lit, datamodule=dm)
    assert not torch.equal(head_before, lit.model.head.weight)
    for key in ("train/loss", "val/loss", "val/acc", "val/f1"):
        assert key in trainer.callback_metrics, key
        assert math.isfinite(float(trainer.callback_metrics[key]))

    trainer.test(lit, datamodule=dm)
    for key in ("test/loss", "test/acc", "test/f1"):
        assert key in trainer.callback_metrics, key
    # predictions are kept for the confusion matrix and error analysis
    assert lit.test_logits.shape == (4, 6)
    assert lit.test_labels.shape == (4,)


def test_head_only_checkpoint_keeps_only_trainable_weights(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir)
    lit = _lit(cfg)
    ckpt = {"state_dict": lit.state_dict()}
    lit.on_save_checkpoint(ckpt)
    assert set(ckpt["state_dict"]) == {"model.head.weight", "model.head.bias"}


# --- cost profiling -------------------------------------------------------------------------


def test_cost_tracker_measures_wall_time():
    with CostTracker() as tracker:
        sum(range(10_000))
    res = tracker.result()
    assert res["time_s"] >= 0.0
    assert ("peak_vram_mb" in res) == torch.cuda.is_available()


def test_profiling_callback_reports_cost_columns(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir)
    dm = YouTubeDataModule(cfg.data, tokenizer=StubTokenizer())
    lit = _lit(cfg)
    cb = CostProfilingCallback()
    trainer = L.Trainer(
        accelerator="cpu",
        max_epochs=2,
        logger=False,
        callbacks=[cb],
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(lit, datamodule=dm)
    s = cb.summary
    assert COST_KEYS <= set(s)
    assert s["trainable_params"] == 32 * 6 + 6
    n_train = 6 * 8
    assert s["train_samples"] == 2 * n_train  # two epochs
    assert s["samples_per_sec"] > 0
    assert s["epoch_time_s"] <= s["train_time_s"]
    assert len(cb.epoch_times) == 2


# --- pipeline: scripts/train.py and scripts/eval.py ----------------------------------------


def test_train_pipeline_fit_test_and_outputs(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir, "trainer.fast_dev_run=false", "trainer.max_epochs=2")
    out = tmp_path / "run"
    result = train(cfg, output_dir=out, backbone=tiny_opt(), tokenizer=StubTokenizer())

    for key in ("val/f1", "test/acc", "test/f1", "test/loss"):
        assert key in result["metrics"]
    assert COST_KEYS <= set(result["cost"])
    ckpt = Path(result["best_ckpt"])
    assert ckpt.exists() and ckpt.is_relative_to(out)
    cm = json.loads((out / "confusion_matrix.json").read_text())
    assert len(cm["matrix"]) == 6 and sum(map(sum, cm["matrix"])) == 6 * 2
    assert (out / "confusion_matrix.png").exists()

    # eval.py on the saved checkpoint reproduces the test metrics of the best model
    ev = evaluate(
        cfg,
        ckpt_path=ckpt,
        output_dir=tmp_path / "eval",
        backbone=tiny_opt(),
        tokenizer=StubTokenizer(),
    )
    assert ev["metrics"]["test/f1"] == pytest.approx(result["metrics"]["test/f1"])
    assert ev["metrics"]["test/acc"] == pytest.approx(result["metrics"]["test/acc"])


def test_train_pipeline_logs_to_wandb_offline(tmp_path, synthetic_raw_dir, monkeypatch):
    monkeypatch.setenv("WANDB_SILENT", "true")
    cfg = _cfg(tmp_path, synthetic_raw_dir, "logger.mode=offline")
    result = train(cfg, output_dir=tmp_path / "run", backbone=tiny_opt(), tokenizer=StubTokenizer())
    summary = result["wandb_summary"]
    assert COST_KEYS <= set(summary)
    assert "data/supplement_share" in summary
    assert "test/f1" in summary


def test_missing_kaggle_token_fails_before_wandb_run_is_created(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.kaggle
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(var, raising=False)
    empty = tmp_path / "raw"
    empty.mkdir()
    cfg = _cfg(tmp_path, empty, "logger.mode=offline")
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Kaggle token not found"):
        train(cfg, output_dir=out, backbone=tiny_opt(), tokenizer=StubTokenizer())
    assert not (out / "wandb").exists()
