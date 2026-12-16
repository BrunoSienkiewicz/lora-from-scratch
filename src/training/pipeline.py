"""Train and evaluate one run from a Hydra config (logic behind scripts/train.py and eval.py).

``train``: seed -> data -> model -> fit (best checkpoint by ``val/f1``) -> test the best
checkpoint -> confusion matrix -> W&B. ``evaluate``: rebuild the model, load a checkpoint, test.
``backbone`` and ``tokenizer`` are injectable so tests run without downloading OPT-125M.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf
from torchmetrics.functional.classification import multiclass_confusion_matrix

from callbacks.profiling import CostProfilingCallback
from data.datamodule import YouTubeDataModule
from data.preprocessing import CLASS_NAMES
from models.backbone import build_model
from training.lit_module import LitVideoClassifier
from training.metrics import plot_confusion_matrix

ROOT = Path(__file__).resolve().parents[2]


def _abs(path) -> Path:
    """Relative paths are relative to the repo root, whatever the working directory."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def run_name(cfg: DictConfig, job: str = "train") -> str:
    lr = cfg.model.get("lr")
    lr_part = f"-lr{lr:g}" if lr is not None else ""
    name = f"{cfg.model.mode}{lr_part}-bs{cfg.data.batch_size}-s{cfg.seed}"
    if cfg.get("lora") and cfg.model.mode == "lora":
        name += f"-r{cfg.lora.get('rank')}"
    return name if job == "train" else f"{job}-{name}"


def _prepare(cfg, output_dir, job, backbone, tokenizer):
    """Shared start of train/evaluate: data first, so a missing Kaggle token fails before W&B."""
    cfg = copy.deepcopy(cfg)
    for key in ("raw_dir", "splits_path"):
        cfg.data[key] = str(_abs(cfg.data[key]))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(int(cfg.seed), workers=True)
    dm = YouTubeDataModule(cfg.data, tokenizer=tokenizer)
    dm.prepare_data()
    lit = LitVideoClassifier(build_model(cfg, backbone=backbone), cfg)
    logger = None
    mode = cfg.logger.get("mode", "online")
    if mode != "disabled":
        logger = WandbLogger(
            project=cfg.logger.project, group=cfg.logger.group,
            tags=list(cfg.logger.get("tags", [])), name=run_name(cfg, job), job_type=job,
            mode=mode, save_dir=str(output_dir), log_model=False,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
    return cfg, output_dir, dm, lit, logger


def _trainer(cfg, output_dir, logger, **kwargs) -> L.Trainer:
    trainer_cfg = {"log_every_n_steps": 10, **OmegaConf.to_container(cfg.trainer, resolve=True)}
    return L.Trainer(**{**trainer_cfg, **kwargs}, logger=logger if logger is not None else False,
                     default_root_dir=str(output_dir))


def _metrics(trainer: L.Trainer) -> dict[str, float]:
    return {k: float(v) for k, v in trainer.callback_metrics.items()}


def _write_confusion(lit: LitVideoClassifier, output_dir: Path, run) -> list[list[int]]:
    preds, labels = lit.test_logits.argmax(dim=-1), lit.test_labels
    cm = multiclass_confusion_matrix(preds, labels, num_classes=len(CLASS_NAMES)).long().tolist()
    (output_dir / "confusion_matrix.json").write_text(json.dumps(
        {"classes": CLASS_NAMES, "rows": "true", "cols": "pred", "matrix": cm},
        indent=1, ensure_ascii=False))
    fig = plot_confusion_matrix(cm, CLASS_NAMES)
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    if run is not None:
        import wandb

        run.log({
            "test/confusion_matrix": wandb.plot.confusion_matrix(
                y_true=labels.tolist(), preds=preds.tolist(), class_names=CLASS_NAMES),
            "test/confusion_matrix_img": wandb.Image(fig),
        })
    import matplotlib.pyplot as plt

    plt.close(fig)
    return cm


def train(cfg: DictConfig, output_dir, *, backbone=None, tokenizer=None) -> dict:
    """One training run. Returns metrics, cost columns and the best checkpoint path."""
    cfg, output_dir, dm, lit, logger = _prepare(cfg, output_dir, "train", backbone, tokenizer)
    profiler = CostProfilingCallback()
    checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints", filename="best-epoch{epoch}-f1{val/f1:.4f}",
        auto_insert_metric_name=False, monitor="val/f1", mode="max", save_top_k=1,
    )
    callbacks = [profiler, checkpoint]
    if logger is not None:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    trainer = _trainer(cfg, output_dir, logger, callbacks=callbacks)
    run = logger.experiment if logger is not None else None
    try:
        trainer.fit(lit, datamodule=dm)
        val_metrics = _metrics(trainer)
        best = checkpoint.best_model_path or None  # fast_dev_run saves none: test last weights
        trainer.test(lit, datamodule=dm, ckpt_path=best, weights_only=False)
        metrics = {**val_metrics, **_metrics(trainer)}
        result = {"metrics": metrics, "cost": profiler.summary, "best_ckpt": best,
                  "confusion_matrix": _write_confusion(lit, output_dir, run),
                  "output_dir": str(output_dir)}
        (output_dir / "results.json").write_text(json.dumps(
            {k: v for k, v in result.items() if k != "confusion_matrix"}, indent=1))
        if run is not None:
            dm.log_split_stats(run)
            run.summary.update(profiler.summary)
            run.summary.update({k: v for k, v in metrics.items() if k.startswith(("val/", "test/"))})
            if best:
                run.summary["best_ckpt"] = best
            result["wandb_summary"] = dict(run.summary)
            result["wandb_url"] = getattr(run, "url", None)
        return result
    finally:
        if run is not None:
            run.finish()


def evaluate(cfg: DictConfig, ckpt_path, output_dir, *, backbone=None, tokenizer=None) -> dict:
    """Test a saved checkpoint on the test split; confusion matrix to disk and W&B."""
    ckpt_path = _abs(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    cfg, output_dir, dm, lit, logger = _prepare(cfg, output_dir, "eval", backbone, tokenizer)
    trainer = _trainer(cfg, output_dir, logger, fast_dev_run=False)  # always the full test split
    run = logger.experiment if logger is not None else None
    try:
        trainer.test(lit, datamodule=dm, ckpt_path=str(ckpt_path), weights_only=False)
        metrics = _metrics(trainer)
        result = {"metrics": metrics, "confusion_matrix": _write_confusion(lit, output_dir, run),
                  "ckpt_path": str(ckpt_path), "output_dir": str(output_dir)}
        torch.save({"logits": lit.test_logits, "labels": lit.test_labels},
                   output_dir / "test_predictions.pt")
        if run is not None:
            run.summary.update(metrics)
            run.summary["ckpt_path"] = str(ckpt_path)
            result["wandb_url"] = getattr(run, "url", None)
        return result
    finally:
        if run is not None:
            run.finish()
