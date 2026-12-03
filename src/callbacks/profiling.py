"""Run cost profiling (VRAM, time, samples/sec) - SKELETON (owner: Bruno)."""
from __future__ import annotations


class CostTracker:
    """TODO: training time (s) and peak VRAM (torch.cuda.max_memory_allocated; on CPU/MPS: none or a different method)."""

    def __enter__(self):
        raise NotImplementedError

    def __exit__(self, *exc):
        raise NotImplementedError

    def result(self) -> dict[str, float]:
        raise NotImplementedError
