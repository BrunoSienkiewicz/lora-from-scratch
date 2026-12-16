"""Experiment presets, training loop, metrics, cost profiling and the train/eval pipeline (B1.2-B1.5).

Everything runs on CPU with a tiny random OPT and synthetic data: no network, no W&B account.
"""

import json
import math
from pathlib import Path

import lightning as L
import pytest
import torch
from conftest import StubTokenizer, compose, tiny_opt

from callbacks.profiling import CostProfilingCallback
from data.datamodule import YouTubeDataModule
from models.backbone import build_model
from training.lit_module import LitVideoClassifier
from training.metrics import make_metrics
from training.pipeline import evaluate, train

COST_KEYS = {"total_params", "trainable_params", "trainable_pct", "train_time_s", "epoch_time_s",
             "samples_per_sec"}


def _cfg(tmp_path: Path, raw_dir: Path, *overrides: str):
    return compose("experiment=e0_baseline", "trainer=debug_cpu", "logger.mode=disabled",
                   f"data.raw_dir={raw_dir}", f"data.splits_path={tmp_path / 'splits.json'}",
                   "data.num_workers=0", "data.batch_size=4", "data.val_per_class=2",
                   "data.test_per_class=2", "data.train_per_class=8", *overrides)


def _lit(cfg) -> LitVideoClassifier:
    return LitVideoClassifier(build_model(cfg, backbone=tiny_opt()), cfg)


def _trainer(**kw) -> L.Trainer:
    return L.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False,
                     enable_progress_bar=False, **kw)


def test_experiment_presets():
    cfg = compose("experiment=e0_baseline")
    assert (cfg.seed, cfg.data.seed, cfg.data.max_len, cfg.data.batch_size) == (42, 42, 128, 32)
    assert (cfg.model.mode, cfg.model.num_classes, cfg.model.lr) == ("head_only", 6, 1e-3)
    assert (cfg.trainer.max_epochs, cfg.trainer.precision) == (3, "16-mixed")
    assert cfg.logger.group == "baseline-head-only"
    assert set(cfg.logger.tags) == {"stage:baseline", "rank:none", "targets:head_only", "seed:42"}

    cfg = compose("experiment=e0_baseline", "seed=7", "trainer=debug_cpu")
    assert cfg.data.seed == 7 and "seed:7" in cfg.logger.tags and cfg.trainer.accelerator == "cpu"

    sweep = compose("experiment=e0_baseline_sweep", return_hydra_config=True)
    assert dict(sweep.hydra.sweeper.params) == {"model.lr": "1e-4,3e-4,1e-3",
                                                "data.batch_size": "16,32"}
    assert "stage:baseline-sweep" in sweep.logger.tags

    seeds = compose("experiment=e0_baseline_seeds", return_hydra_config=True)
    assert seeds.hydra.sweeper.params["seed"] == "42,43,44"
    run = compose("experiment=e0_baseline_seeds", "seed=43")
    assert run.data.seed == 42 and "seed:43" in run.logger.tags  # all seeds share one split


def test_metrics_accuracy_is_plain_and_f1_is_macro():
    # 3 classes; class 2 is never predicted correctly.
    metrics = make_metrics(3, prefix="")
    metrics.update(torch.tensor([0, 0, 0, 0, 1, 0]), torch.tensor([0, 0, 0, 0, 1, 2]))
    m = {k: float(v) for k, v in metrics.compute().items()}
    assert m["acc"] == pytest.approx(5 / 6)  # plain (micro) accuracy, not balanced accuracy
    assert m["f1"] == pytest.approx((8 / 9 + 1 + 0) / 3)  # per class: 8/9, 1, 0


def test_optimizer_and_lr_schedule(tmp_path, synthetic_raw_dir):
    lit = _lit(_cfg(tmp_path, synthetic_raw_dir, "model.lr=1e-3", "model.warmup_ratio=0.1"))
    lit.trainer = L.Trainer(accelerator="cpu", max_steps=100, logger=False)
    opt_cfg = lit.configure_optimizers()
    optimizer, sched = opt_cfg["optimizer"], opt_cfg["lr_scheduler"]["scheduler"]
    assert isinstance(optimizer, torch.optim.AdamW)
    params = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert params == {id(p) for p in lit.model.head.parameters()}  # trainable only
    assert optimizer.param_groups[0]["weight_decay"] == 0.0
    assert opt_cfg["lr_scheduler"]["interval"] == "step"
    lrs = []
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        sched.step()
    assert lrs[0] == 0.0 and lrs[5] == pytest.approx(5e-4) and lrs[10] == pytest.approx(1e-3)
    assert lrs[-1] < lrs[50] < lrs[10]  # linear decay after 10 % warmup


def test_fast_dev_run_trains_validates_and_tests(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir)
    dm = YouTubeDataModule(cfg.data, tokenizer=StubTokenizer())
    lit = _lit(cfg)
    head_before = lit.model.head.weight.detach().clone()
    trainer = _trainer(fast_dev_run=True)
    trainer.fit(lit, datamodule=dm)
    assert not torch.equal(head_before, lit.model.head.weight)
    for key in ("train/loss", "val/loss", "val/acc", "val/f1"):
        assert math.isfinite(float(trainer.callback_metrics[key])), key
    trainer.test(lit, datamodule=dm)
    for key in ("test/loss", "test/acc", "test/f1"):
        assert math.isfinite(float(trainer.callback_metrics[key])), key
    assert lit.test_logits.shape == (4, 6) and lit.test_labels.shape == (4,)


def test_head_only_checkpoint_keeps_only_trainable_weights(tmp_path, synthetic_raw_dir):
    lit = _lit(_cfg(tmp_path, synthetic_raw_dir))
    ckpt = {"state_dict": lit.state_dict()}
    lit.on_save_checkpoint(ckpt)
    assert set(ckpt["state_dict"]) == {"model.head.weight", "model.head.bias"}


def test_profiling_callback_reports_cost_columns(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir)
    cb = CostProfilingCallback()
    _trainer(max_epochs=2, callbacks=[cb]).fit(
        _lit(cfg), datamodule=YouTubeDataModule(cfg.data, tokenizer=StubTokenizer()))
    s = cb.summary
    assert COST_KEYS <= set(s)
    assert s["trainable_params"] == 32 * 6 + 6
    assert s["train_samples"] == 2 * 6 * 8 and s["epochs"] == len(cb.epoch_times) == 2
    assert s["samples_per_sec"] > 0 and s["epoch_time_s"] <= s["train_time_s"]
    assert ("peak_vram_mb" in s) == torch.cuda.is_available()


def test_train_and_eval_pipeline(tmp_path, synthetic_raw_dir):
    cfg = _cfg(tmp_path, synthetic_raw_dir, "trainer.fast_dev_run=false", "trainer.max_epochs=2")
    out = tmp_path / "run"
    result = train(cfg, output_dir=out, backbone=tiny_opt(), tokenizer=StubTokenizer())
    assert {"val/f1", "test/acc", "test/f1", "test/loss"} <= set(result["metrics"])
    assert COST_KEYS <= set(result["cost"])
    ckpt = Path(result["best_ckpt"])
    assert ckpt.exists() and ckpt.is_relative_to(out)
    assert json.loads((out / "results.json").read_text())["best_ckpt"] == str(ckpt)
    cm = json.loads((out / "confusion_matrix.json").read_text())
    assert len(cm["matrix"]) == 6 and sum(map(sum, cm["matrix"])) == 6 * 2
    assert (out / "confusion_matrix.png").exists()

    # eval.py on the saved checkpoint reproduces the test metrics of the best model
    ev = evaluate(cfg, ckpt_path=ckpt, output_dir=tmp_path / "eval", backbone=tiny_opt(),
                  tokenizer=StubTokenizer())
    for key in ("test/f1", "test/acc"):
        assert ev["metrics"][key] == pytest.approx(result["metrics"][key])
    assert (tmp_path / "eval/test_predictions.pt").exists()


def test_train_pipeline_logs_to_wandb_offline(tmp_path, synthetic_raw_dir, monkeypatch):
    monkeypatch.setenv("WANDB_SILENT", "true")
    cfg = _cfg(tmp_path, synthetic_raw_dir, "logger.mode=offline")
    summary = train(cfg, output_dir=tmp_path / "run", backbone=tiny_opt(),
                    tokenizer=StubTokenizer())["wandb_summary"]
    assert COST_KEYS | {"data/supplement_share", "test/f1"} <= set(summary)


def test_missing_kaggle_token_fails_before_wandb_run_is_created(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.kaggle
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "raw").mkdir()
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match=r"(?s)Kaggle token not found.*access_token"):
        train(_cfg(tmp_path, tmp_path / "raw", "logger.mode=offline"), output_dir=out,
              backbone=tiny_opt(), tokenizer=StubTokenizer())
    assert not (out / "wandb").exists()
