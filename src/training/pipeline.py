"""Train and evaluate one run from a Hydra config (logic behind scripts/train.py and eval.py).

``train``: seed -> data -> ``build_model`` -> ``LitVideoClassifier`` -> fit (best checkpoint by
``val/f1``) -> test on the best checkpoint -> confusion matrix -> W&B (metrics, cost columns,
class counts) in the group and with the tags from ``cfg.logger``.

``evaluate``: rebuild the model from the config, load a checkpoint, test, confusion matrix.

``backbone`` and ``tokenizer`` are injectable so tests run without downloading OPT-125M.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf
from torch import nn

from callbacks.profiling import CostProfilingCallback
from data.datamodule import YouTubeDataModule
from data.preprocessing import CLASS_NAMES
from models.backbone import build_model
from training.lit_module import LitVideoClassifier
from training.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[2]


def _resolve_paths(cfg: DictConfig) -> DictConfig:
    """Relative data paths are relative to the repo root, whatever the working directory."""
    cfg = copy.deepcopy(cfg)
    for key in ("raw_dir", "splits_path"):
        p = Path(cfg.data[key])
        if not p.is_absolute():
            cfg.data[key] = str(ROOT / p)
    return cfg


def run_name(cfg: DictConfig, job: str = "train") -> str:
    lr, bs = cfg.model.get("lr"), cfg.data.batch_size
    name = f"{cfg.model.mode}-lr{lr:g}-bs{bs}-s{cfg.seed}"
    if cfg.get("lora") and cfg.model.mode == "lora":
        name += f"-r{cfg.lora.get('rank')}"
    return name if job == "train" else f"{job}-{name}"


def _make_logger(cfg: DictConfig, output_dir: Path, job: str) -> WandbLogger | None:
    mode = cfg.logger.get("mode", "online")
    if mode == "disabled":
        return None
    return WandbLogger(
        project=cfg.logger.project,
        group=cfg.logger.group,
        tags=list(cfg.logger.get("tags", [])),
        name=run_name(cfg, job),
        job_type=job,
        mode=mode,
        save_dir=str(output_dir),
        config=OmegaConf.to_container(cfg, resolve=True),
        log_model=False,
    )


def _trainer_kwargs(cfg: DictConfig) -> dict[str, Any]:
    kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    kwargs.setdefault("log_every_n_steps", 10)
    return kwargs


def _write_confusion(
    lit: LitVideoClassifier, output_dir: Path, run: Any | None, prefix: str = "test"
) -> list[list[int]]:
    preds = lit.test_logits.argmax(dim=-1)
    labels = lit.test_labels
    cm = confusion_matrix(preds, labels, num_classes=len(CLASS_NAMES)).tolist()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {"classes": CLASS_NAMES, "rows": "true", "cols": "pred", "matrix": cm},
            indent=1,
            ensure_ascii=False,
        )
    )
    fig = _plot_confusion(cm)
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    if run is not None:
        import wandb

        run.log(
            {
                f"{prefix}/confusion_matrix": wandb.plot.confusion_matrix(
                    y_true=labels.tolist(), preds=preds.tolist(), class_names=CLASS_NAMES
                ),
                f"{prefix}/confusion_matrix_img": wandb.Image(fig),
            }
        )
    import matplotlib.pyplot as plt

    plt.close(fig)
    return cm


def _plot_confusion(cm: list[list[int]]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    peak = max(max(r) for r in cm) or 1
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v > peak / 2 else "black",
                fontsize=9,
            )
    fig.tight_layout()
    return fig


def _metrics(trainer: L.Trainer) -> dict[str, float]:
    return {k: float(v) for k, v in trainer.callback_metrics.items()}


def train(
    cfg: DictConfig,
    output_dir: str | Path,
    *,
    backbone: nn.Module | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """One training run. Returns metrics, cost columns and the best checkpoint path."""
    cfg = _resolve_paths(cfg)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(int(cfg.seed), workers=True)

    dm = YouTubeDataModule(cfg.data, tokenizer=tokenizer)
    # Data first: a missing Kaggle token must fail before a W&B run is created.
    dm.prepare_data()
    lit = LitVideoClassifier(build_model(cfg, backbone=backbone), cfg)
    logger = _make_logger(cfg, output_dir, "train")
    profiler = CostProfilingCallback()
    checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="best-epoch{epoch}-f1{val/f1:.4f}",
        auto_insert_metric_name=False,
        monitor="val/f1",
        mode="max",
        save_top_k=1,
    )
    callbacks: list[L.Callback] = [profiler, checkpoint]
    if logger is not None:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    trainer = L.Trainer(
        **_trainer_kwargs(cfg),
        logger=logger if logger is not None else False,
        callbacks=callbacks,
        default_root_dir=str(output_dir),
    )

    run = logger.experiment if logger is not None else None
    try:
        trainer.fit(lit, datamodule=dm)
        val_metrics = _metrics(trainer)
        # fast_dev_run saves no checkpoint: then the last weights are tested.
        best = checkpoint.best_model_path or None
        trainer.test(lit, datamodule=dm, ckpt_path=best, weights_only=False)
        metrics = {**val_metrics, **_metrics(trainer)}
        cm = _write_confusion(lit, output_dir, run)

        result: dict[str, Any] = {
            "metrics": metrics,
            "cost": profiler.summary,
            "best_ckpt": best,
            "confusion_matrix": cm,
            "output_dir": str(output_dir),
        }
        (output_dir / "results.json").write_text(
            json.dumps({k: v for k, v in result.items() if k != "confusion_matrix"}, indent=1)
        )
        if run is not None:
            dm.log_split_stats(run)
            run.summary.update(profiler.summary)
            run.summary.update(
                {k: v for k, v in metrics.items() if k.startswith(("val/", "test/"))}
            )
            if best:
                run.summary["best_ckpt"] = best
            result["wandb_summary"] = dict(run.summary)
            result["wandb_url"] = getattr(run, "url", None)
        return result
    finally:
        if run is not None:
            run.finish()


def evaluate(
    cfg: DictConfig,
    ckpt_path: str | Path,
    output_dir: str | Path,
    *,
    backbone: nn.Module | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Test a saved checkpoint on the test split; confusion matrix to disk and W&B."""
    cfg = _resolve_paths(cfg)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(int(cfg.seed), workers=True)
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dm = YouTubeDataModule(cfg.data, tokenizer=tokenizer)
    dm.prepare_data()
    lit = LitVideoClassifier(build_model(cfg, backbone=backbone), cfg)
    logger = _make_logger(cfg, output_dir, "eval")
    trainer_kwargs = _trainer_kwargs(cfg)
    trainer_kwargs.pop("fast_dev_run", None)
    trainer = L.Trainer(
        **trainer_kwargs,
        logger=logger if logger is not None else False,
        default_root_dir=str(output_dir),
    )
    run = logger.experiment if logger is not None else None
    try:
        trainer.test(lit, datamodule=dm, ckpt_path=str(ckpt_path), weights_only=False)
        metrics = _metrics(trainer)
        cm = _write_confusion(lit, output_dir, run)
        torch.save(
            {"logits": lit.test_logits, "labels": lit.test_labels},
            output_dir / "test_predictions.pt",
        )
        result: dict[str, Any] = {
            "metrics": metrics,
            "confusion_matrix": cm,
            "ckpt_path": str(ckpt_path),
            "output_dir": str(output_dir),
        }
        if run is not None:
            run.summary.update(metrics)
            run.summary["ckpt_path"] = str(ckpt_path)
            result["wandb_url"] = getattr(run, "url", None)
        return result
    finally:
        if run is not None:
            run.finish()
