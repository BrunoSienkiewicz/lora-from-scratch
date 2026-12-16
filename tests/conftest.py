"""Shared fixtures: synthetic Kaggle-like data, a stub tokenizer, a tiny OPT, Hydra compose.

No network, no Kaggle, no W&B account: everything runs on CPU in seconds.
"""

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import torch
from hydra import compose as hydra_compose
from hydra import initialize_config_dir
from transformers import OPTConfig, OPTModel

from data.preprocessing import CLASS_NAMES

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
CAT_IDS = {"Music": 10, "Gaming": 20, "Entertainment": 24, "Science & Technology": 28,
           "Sports": 17, "News & Politics": 25}
COLUMNS = ["video_id", "title", "category_id", "description"]


class StubTokenizer:
    """Word tokenizer with ids assigned on first use (the part of the HF API the datamodule uses)."""

    pad_token_id = 0
    bos_token_id = 1

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=True):
        ids = [self.vocab.setdefault(w, len(self.vocab) + 2) for w in text.split()]
        return {"input_ids": ([self.bos_token_id] if add_special_tokens else []) + ids}

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids if i > 1)


def tiny_opt(attn_implementation=None):
    """A 2-layer OPT (hidden 32) with random weights; seeded, so it can be rebuilt identically."""
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=2048, hidden_size=32, ffn_dim=64, num_hidden_layers=2,
                    num_attention_heads=4, max_position_embeddings=256, word_embed_proj_dim=32,
                    pad_token_id=0)
    if attn_implementation is not None:
        cfg._attn_implementation = attn_implementation
    return OPTModel(cfg)


def compose(*overrides, return_hydra_config=False):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return hydra_compose("config", overrides=list(overrides),
                             return_hydra_config=return_hydra_config)


def write_country(raw, cc, rows, extra_categories=()):
    pd.DataFrame(rows, columns=COLUMNS).to_csv(raw / f"{cc}videos.csv", index=False)
    cats = [*CAT_IDS.items(), *extra_categories]
    items = [{"id": str(i), "snippet": {"title": n}} for n, i in cats]
    (raw / f"{cc}_category_id.json").write_text(json.dumps({"items": items}))


@pytest.fixture
def synthetic_raw_dir(tmp_path: Path) -> Path:
    """12 unique videos per class in US, empty GB/CA files (all six classes, URLs and HTML)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for cls in CLASS_NAMES:
        slug = re.sub(r"\W", "", cls)
        rows += [(f"{slug}{i}", f"{cls} sample title {i}", CAT_IDS[cls],
                  f"Short description {i} for {cls} with https://example.com/{i} and <b>tag</b>.")
                 for i in range(12)]
    for cc in ("US", "GB", "CA"):
        write_country(raw, cc, rows if cc == "US" else [])
    return raw
