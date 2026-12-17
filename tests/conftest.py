"""Shared test fixtures: synthetic Kaggle-like data, a stub tokenizer and a tiny OPT backbone.

No network, no Kaggle, no W&B account: everything runs on CPU in seconds.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import torch
from transformers import OPTConfig, OPTModel

from data.preprocessing import CLASS_NAMES

CAT_IDS = {
    "Music": 10,
    "Gaming": 20,
    "Entertainment": 24,
    "Science & Technology": 28,
    "Sports": 17,
    "News & Politics": 25,
}


class StubTokenizer:
    """Word tokenizer with ids assigned on first use (the part of the HF API the datamodule uses)."""

    pad_token_id = 0
    bos_token_id = 1

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [self.vocab.setdefault(w, len(self.vocab) + 2) for w in text.split()]
        return {"input_ids": ([self.bos_token_id] if add_special_tokens else []) + ids}


def tiny_opt(hidden_size: int = 32, vocab_size: int = 2048, max_pos: int = 256) -> OPTModel:
    """A 2-layer OPT with random weights; deterministic (seeded) so it can be rebuilt identically."""
    torch.manual_seed(0)
    cfg = OPTConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        ffn_dim=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=max_pos,
        word_embed_proj_dim=hidden_size,
        pad_token_id=0,
    )
    return OPTModel(cfg)


@pytest.fixture
def synthetic_raw_dir(tmp_path: Path) -> Path:
    """12 unique videos per class in US, empty GB/CA files (all six classes, URLs and HTML)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for cls in CLASS_NAMES:
        slug = re.sub(r"\W", "", cls)
        for i in range(12):
            rows.append(
                (
                    f"{slug}{i}",
                    f"{cls} sample title {i}",
                    CAT_IDS[cls],
                    f"Short description {i} for {cls} with https://example.com/{i} and <b>tag</b>.",
                )
            )
    items = [{"id": str(cid), "snippet": {"title": name}} for name, cid in CAT_IDS.items()]
    for cc in ("US", "GB", "CA"):
        df_rows = rows if cc == "US" else []
        pd.DataFrame(df_rows, columns=["video_id", "title", "category_id", "description"]).to_csv(
            raw / f"{cc}videos.csv", index=False
        )
        (raw / f"{cc}_category_id.json").write_text(json.dumps({"items": items}))
    return raw
