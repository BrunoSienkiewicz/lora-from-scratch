"""LitVideoClassifier: the training loop around any model that follows the model contract (B1.3).

Model contract: ``forward(input_ids, attention_mask) -> logits [B, num_classes]``.
Loss: CrossEntropyLoss. Logged: ``train/loss``, ``val/{loss,acc,f1}``, ``test/{loss,acc,f1}``.
Optimizer: AdamW over parameters with ``requires_grad=True`` only (head-only: just the head;
LoRA: A, B and the head), linear warmup over ``warmup_ratio`` of all steps, then linear decay to 0.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import lightning as L
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from training.metrics import make_metrics


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class LitVideoClassifier(L.LightningModule):
    def __init__(self, model: nn.Module, cfg: Any) -> None:
        super().__init__()
        model_cfg = _get(cfg, "model", cfg)
        # from_pretrained returns the backbone in eval mode and Lightning keeps the modes it finds,
        # so without this OPT's dropout would be off during training (as in HF Trainer: on).
        self.model = model.train()
        self.num_classes = int(_get(model_cfg, "num_classes", 6))
        self.lr = float(_get(model_cfg, "lr", 1e-3))
        self.weight_decay = float(_get(model_cfg, "weight_decay", 0.0))
        self.warmup_ratio = float(_get(model_cfg, "warmup_ratio", 0.05))
        self.criterion = nn.CrossEntropyLoss()
        self.val_metrics = make_metrics(self.num_classes, prefix="val/")
        self.test_metrics = make_metrics(self.num_classes, prefix="test/")
        # Frozen weights are not saved (see on_save_checkpoint), so loading must not be strict.
        self.strict_loading = False
        self.test_logits: torch.Tensor | None = None
        self.test_labels: torch.Tensor | None = None
        self._test_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask)

    def _shared_step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self(batch["input_ids"], batch["attention_mask"])
        loss = self.criterion(logits.float(), batch["labels"])
        return loss, logits

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, _ = self._shared_step(batch)
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["labels"].size(0),
        )
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        loss, logits = self._shared_step(batch)
        n = batch["labels"].size(0)
        self.val_metrics.update(logits.argmax(dim=-1), batch["labels"])
        self.log("val/loss", loss, on_epoch=True, prog_bar=True, batch_size=n)
        self.log_dict(self.val_metrics, on_epoch=True, prog_bar=True, batch_size=n)

    def on_test_epoch_start(self) -> None:
        self._test_outputs = []

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        loss, logits = self._shared_step(batch)
        n = batch["labels"].size(0)
        self.test_metrics.update(logits.argmax(dim=-1), batch["labels"])
        self.log("test/loss", loss, on_epoch=True, batch_size=n)
        self.log_dict(self.test_metrics, on_epoch=True, batch_size=n)
        self._test_outputs.append((logits.detach().float().cpu(), batch["labels"].cpu()))

    def on_test_epoch_end(self) -> None:
        # Kept for the confusion matrix (eval.py) and error analysis (B2.2, B2.5).
        self.test_logits = torch.cat([lg for lg, _ in self._test_outputs])
        self.test_labels = torch.cat([lb for _, lb in self._test_outputs])
        self._test_outputs = []

    def configure_optimizers(self) -> dict[str, Any]:
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        total = max(int(self.trainer.estimated_stepping_batches), 1)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(self.warmup_ratio * total),
            num_training_steps=total,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Save only trainable weights: head-only checkpoints take kB instead of 500 MB.

        Frozen weights are the pretrained ones, so ``build_model`` rebuilds them on load.
        """
        trainable = {f"model.{n}" for n, p in self.model.named_parameters() if p.requires_grad}
        checkpoint["state_dict"] = {
            k: v
            for k, v in checkpoint["state_dict"].items()
            if k in trainable or not k.startswith("model.")
        }
