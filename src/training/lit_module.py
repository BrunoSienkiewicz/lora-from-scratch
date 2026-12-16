"""LitVideoClassifier: training loop for any model with ``forward(input_ids, attention_mask) -> logits``.

CrossEntropyLoss; AdamW over ``requires_grad`` parameters only; linear warmup over
``warmup_ratio`` of all steps, then linear decay to 0 (B1.3).
"""

from __future__ import annotations

import lightning as L
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from training.metrics import make_metrics


class LitVideoClassifier(L.LightningModule):
    def __init__(self, model: nn.Module, cfg) -> None:
        super().__init__()
        model_cfg = cfg.get("model", cfg)
        # from_pretrained returns the backbone in eval mode and Lightning keeps the modes it finds,
        # so without this OPT's dropout would be off during training (as in HF Trainer: on).
        self.model = model.train()
        self.lr = float(model_cfg.get("lr", 1e-3))
        self.weight_decay = float(model_cfg.get("weight_decay", 0.0))
        self.warmup_ratio = float(model_cfg.get("warmup_ratio", 0.05))
        num_classes = int(model_cfg.get("num_classes", 6))
        self.criterion = nn.CrossEntropyLoss()
        self.val_metrics = make_metrics(num_classes, prefix="val/")
        self.test_metrics = make_metrics(num_classes, prefix="test/")
        # Frozen weights are not saved (see on_save_checkpoint), so loading must not be strict.
        self.strict_loading = False
        self.test_logits: torch.Tensor | None = None  # kept for the confusion matrix (eval.py)
        self.test_labels: torch.Tensor | None = None
        self._test_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask)

    def _step(self, batch):
        logits = self(batch["input_ids"], batch["attention_mask"])
        return self.criterion(logits.float(), batch["labels"]), logits

    def training_step(self, batch, batch_idx):
        loss, _ = self._step(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 batch_size=batch["labels"].size(0))
        return loss

    def _eval_step(self, batch, stage: str, metrics) -> torch.Tensor:
        loss, logits = self._step(batch)
        n, show = batch["labels"].size(0), stage == "val"
        metrics.update(logits.argmax(dim=-1), batch["labels"])
        self.log(f"{stage}/loss", loss, on_epoch=True, prog_bar=show, batch_size=n)
        self.log_dict(metrics, on_epoch=True, prog_bar=show, batch_size=n)
        return logits

    def validation_step(self, batch, batch_idx):
        self._eval_step(batch, "val", self.val_metrics)

    def test_step(self, batch, batch_idx):
        logits = self._eval_step(batch, "test", self.test_metrics)
        self._test_outputs.append((logits.detach().float().cpu(), batch["labels"].cpu()))

    def on_test_epoch_end(self) -> None:
        logits, labels = zip(*self._test_outputs)
        self.test_logits, self.test_labels = torch.cat(logits), torch.cat(labels)
        self._test_outputs = []

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        total = max(int(self.trainer.estimated_stepping_batches), 1)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(self.warmup_ratio * total), total)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_save_checkpoint(self, checkpoint) -> None:
        """Save only trainable weights (kB instead of 500 MB); ``build_model`` rebuilds the rest."""
        trainable = {f"model.{n}" for n, p in self.model.named_parameters() if p.requires_grad}
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items()
                                    if k in trainable or not k.startswith("model.")}
