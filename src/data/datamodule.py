"""YouTubeDataModule - SZKIELET (właściciel: Bruno, zadanie B1.1).

Kontrakt: batch to dict[str, Tensor]: input_ids [B, T] (long), attention_mask [B, T] (long),
labels [B] (long), T = 128. Split z splits/splits.json (seed 42).
"""
from __future__ import annotations


class YouTubeDataModule:
    """TODO: LightningDataModule - prepare_data (Kaggle), setup (split, tokenizacja), dataloadery."""

    def __init__(self, cfg):
        raise NotImplementedError
