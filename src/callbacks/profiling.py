"""Cost columns of a run (B1.4), written by the pipeline to results.json and wandb.summary.

- ``total_params``, ``trainable_params``, ``trainable_pct``: from ``get_param_stats``,
- ``train_time_s``: wall time of the whole ``fit`` (training + validation),
- ``epoch_time_s``: mean time of one training epoch, **without** the validation loop,
- ``samples_per_sec``: training samples per second of training time,
- ``peak_vram_mb``: ``torch.cuda.max_memory_allocated`` over the fit (CUDA only).

Only numbers measured on a T4 go into the report; CPU/MPS runs are for debugging.
"""

from __future__ import annotations

import time

import lightning as L
import torch

from models.lora_injector import get_param_stats


class CostProfilingCallback(L.Callback):
    """Collects ``summary``; per-epoch values are also logged as ``cost/*``."""

    def __init__(self) -> None:
        self.summary: dict = {}
        self.epoch_times: list[float] = []
        self._samples = 0

    @staticmethod
    def _now(trainer: L.Trainer) -> float:
        if trainer.strategy.root_device.type == "cuda":
            torch.cuda.synchronize(trainer.strategy.root_device)
        return time.perf_counter()

    def on_fit_start(self, trainer, pl_module) -> None:
        self.summary, self.epoch_times, self._samples = {}, [], 0
        if trainer.strategy.root_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.strategy.root_device)
        self._fit_start = self._now(trainer)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._val_time, self._epoch_samples = 0.0, 0
        self._epoch_start = self._now(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._epoch_samples += int(batch["labels"].size(0))

    def on_validation_start(self, trainer, pl_module) -> None:
        self._val_start = self._now(trainer)

    def on_validation_end(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self._val_time += self._now(trainer) - self._val_start

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        # In Lightning 2.x the end-of-epoch validation runs before this hook: subtract it.
        epoch_time = self._now(trainer) - self._epoch_start - self._val_time
        self.epoch_times.append(epoch_time)
        self._samples += self._epoch_samples
        pl_module.log("cost/epoch_time_s", epoch_time, on_epoch=True)
        pl_module.log("cost/samples_per_sec", self._epoch_samples / max(epoch_time, 1e-9),
                      on_epoch=True)

    def on_fit_end(self, trainer, pl_module) -> None:
        device = trainer.strategy.root_device
        fit_time = self._now(trainer) - self._fit_start
        train_time = sum(self.epoch_times)
        self.summary = {
            **get_param_stats(getattr(pl_module, "model", pl_module)),
            "train_time_s": fit_time,
            "epoch_time_s": train_time / max(len(self.epoch_times), 1),
            "samples_per_sec": self._samples / max(train_time, 1e-9),
            "train_samples": self._samples,
            "epochs": len(self.epoch_times),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        }
        if device.type == "cuda":
            self.summary["peak_vram_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
