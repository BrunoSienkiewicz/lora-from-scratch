"""Profilowanie kosztu runu (VRAM, czas, samples/sec) - SZKIELET (właściciel: Bruno)."""
from __future__ import annotations


class CostTracker:
    """TODO: czas treningu (s) i szczytowe VRAM (torch.cuda.max_memory_allocated; na CPU/MPS - brak/inna metoda)."""

    def __enter__(self):
        raise NotImplementedError

    def __exit__(self, *exc):
        raise NotImplementedError

    def result(self) -> dict[str, float]:
        raise NotImplementedError
