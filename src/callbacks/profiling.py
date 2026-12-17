"""Run cost profiling: time, throughput, peak VRAM and parameter counts (B1.4).

``CostProfilingCallback.summary`` holds the cost columns of a run (the pipeline writes them to
``wandb.summary``):

- ``total_params``, ``trainable_params``, ``trainable_pct``: from ``get_param_stats``,
- ``train_time_s``: wall time of the whole ``fit`` (training + validation),
- ``epoch_time_s``: mean time of one training epoch, **without** the validation loop,
- ``samples_per_sec``: training samples per second of training time,
- ``peak_vram_mb``: ``torch.cuda.max_memory_allocated`` over the fit (CUDA only, absent elsewhere).

Only numbers measured on a T4 go into the report; CPU/MPS runs are for debugging.
"""

from __future__ import annotations

import time
from typing import Any

import lightning as L
import torch

from models.lora_injector import get_param_stats


def _cuda_device(device: torch.device | None = None) -> torch.device | None:
    if device is not None and device.type == "cuda":
        return device
    if device is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return None


class CostTracker:
    """Context manager: wall time and (on CUDA) peak allocated VRAM of the enclosed block."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = _cuda_device(device)
        self._start = 0.0
        self._time_s: float | None = None
        self._peak_mb: float | None = None

    def _sync(self) -> None:
        if self.device is not None:
            torch.cuda.synchronize(self.device)

    def start(self) -> CostTracker:
        if self.device is not None:
            torch.cuda.reset_peak_memory_stats(self.device)
        self._sync()
        self._start = time.perf_counter()
        return self

    def stop(self) -> None:
        self._sync()
        self._time_s = time.perf_counter() - self._start
        if self.device is not None:
            self._peak_mb = torch.cuda.max_memory_allocated(self.device) / 2**20

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def result(self) -> dict[str, float]:
        if self._time_s is None:
            raise RuntimeError("CostTracker.result() called before the block finished.")
        out = {"time_s": self._time_s}
        if self._peak_mb is not None:
            out["peak_vram_mb"] = self._peak_mb
        return out


class CostProfilingCallback(L.Callback):
    """Collects the cost columns of a run. Per-epoch values are also logged as ``cost/*``."""

    def __init__(self) -> None:
        self.summary: dict[str, Any] = {}
        self.epoch_times: list[float] = []
        self._tracker: CostTracker | None = None
        self._epoch_start = 0.0
        self._val_start = 0.0
        self._val_time = 0.0
        self._epoch_samples = 0
        self._samples = 0

    def _now(self, trainer: L.Trainer) -> float:
        dev = trainer.strategy.root_device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.summary, self.epoch_times, self._samples = {}, [], 0
        self._tracker = CostTracker(trainer.strategy.root_device).start()

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._val_time, self._epoch_samples = 0.0, 0
        self._epoch_start = self._now(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._epoch_samples += int(batch["labels"].size(0))

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._val_start = self._now(trainer)

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if not trainer.sanity_checking:
            self._val_time += self._now(trainer) - self._val_start

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # In Lightning 2.x the end-of-epoch validation runs before this hook: subtract it.
        epoch_time = self._now(trainer) - self._epoch_start - self._val_time
        self.epoch_times.append(epoch_time)
        self._samples += self._epoch_samples
        pl_module.log("cost/epoch_time_s", epoch_time, on_epoch=True)
        pl_module.log(
            "cost/samples_per_sec", self._epoch_samples / max(epoch_time, 1e-9), on_epoch=True
        )

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        assert self._tracker is not None
        self._tracker.stop()
        res = self._tracker.result()
        train_time = sum(self.epoch_times)
        self.summary = {
            **get_param_stats(getattr(pl_module, "model", pl_module)),
            "train_time_s": res["time_s"],
            "epoch_time_s": train_time / max(len(self.epoch_times), 1),
            "samples_per_sec": self._samples / max(train_time, 1e-9),
            "train_samples": self._samples,
            "epochs": len(self.epoch_times),
            "device": (
                torch.cuda.get_device_name(trainer.strategy.root_device)
                if trainer.strategy.root_device.type == "cuda"
                else trainer.strategy.root_device.type
            ),
        }
        if "peak_vram_mb" in res:
            self.summary["peak_vram_mb"] = res["peak_vram_mb"]
