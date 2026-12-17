"""YouTubeDataModule (B1.1).

Contract: a batch is a dict[str, Tensor]: input_ids [B, T] (long), attention_mask [B, T] (long),
labels [B] (long), T = 128. Split is written to splits/splits.json (seed 42).
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.preprocessing import CLASS_NAMES, encode_text, load_videos


KAGGLE_HELP = ("Kaggle token not found. Create one at kaggle.com (Settings > API) and save it as "
               "~/.kaggle/access_token (or ~/.kaggle/kaggle.json), or set KAGGLE_API_TOKEN. "
               "On Colab add it as a Colab Secret named KAGGLE_API_TOKEN.")


def _colab_secret(name: str):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None


def _ensure_kaggle_credentials() -> None:
    """Make a Kaggle token available to the client or raise a RuntimeError saying what to fix.

    Sources, in order: environment, ~/.kaggle files, Colab Secrets. The token is never written
    anywhere (certainly not into the repo).
    """
    if os.environ.get("KAGGLE_API_TOKEN") or (
            os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return
    home = Path.home() / ".kaggle"
    if (home / "access_token").exists() or (home / "kaggle.json").exists():
        return
    token = _colab_secret("KAGGLE_API_TOKEN")
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        return
    user, key = _colab_secret("KAGGLE_USERNAME"), _colab_secret("KAGGLE_KEY")
    if user and key:
        os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = user, key
        return
    raise RuntimeError(KAGGLE_HELP)


def _kaggle_download(dataset: str, dest) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset, path=str(dest), unzip=True, quiet=False)


class _Encoded(Dataset):
    def __init__(self, ids: list[list[int]], labels: list[int], max_len: int, pad_id: int,
                 is_supplement: list[bool] | None = None):
        self.ids, self.labels, self.max_len, self.pad_id = ids, labels, max_len, pad_id
        self.is_supplement = is_supplement or [False] * len(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        ids = self.ids[i]
        n = len(ids)
        pad = self.max_len - n
        return {
            "input_ids": torch.tensor(ids + [self.pad_id] * pad, dtype=torch.long),
            "attention_mask": torch.tensor([1] * n + [0] * pad, dtype=torch.long),
            "labels": torch.tensor(self.labels[i], dtype=torch.long),
        }


class YouTubeDataModule(L.LightningDataModule):
    num_classes = len(CLASS_NAMES)
    class_names = CLASS_NAMES

    def __init__(self, cfg, tokenizer=None, downloader=None):
        super().__init__()
        self.cfg = cfg
        self._tokenizer = tokenizer
        self._download = downloader or _kaggle_download  # injectable: tests never hit the network

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
        return self._tokenizer

    def _missing_files(self) -> list[str]:
        raw = Path(self.cfg.raw_dir)
        names = [n for c in self.cfg.countries for n in (f"{c}videos.csv", f"{c}_category_id.json")]
        return [n for n in names if not (raw / n).exists()]

    def prepare_data(self):
        """Download the Kaggle dataset only when files are missing (needs a Kaggle token)."""
        if not self._missing_files():
            return
        _ensure_kaggle_credentials()
        Path(self.cfg.raw_dir).mkdir(parents=True, exist_ok=True)
        self._download(self.cfg.get("kaggle_dataset", "datasnaek/youtube-new"), self.cfg.raw_dir)
        still = self._missing_files()
        if still:
            raise FileNotFoundError(f"Download finished but files are missing in "
                                    f"{self.cfg.raw_dir}: {still}.")

    def setup(self, stage: str | None = None):
        if hasattr(self, "datasets"):
            return
        df = load_videos(self.cfg.raw_dir, self.cfg.countries)
        parts, supplements = self._make_splits(df)
        self._write_splits(df, parts, supplements)
        self.datasets = self._build_datasets(df, parts, supplements)

    def _make_splits(self, df) -> tuple[dict[str, list[int]], Counter]:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        supplements: Counter = Counter()  # df row -> number of extra copies in train
        nv, nt, ntr = cfg.val_per_class, cfg.test_per_class, cfg.train_per_class
        for label in range(self.num_classes):
            idx = rng.permutation(df.index[df["label"] == label].to_numpy())
            pool = idx[nv + nt:]
            if len(idx) < nv + nt or len(pool) == 0:
                raise ValueError(f"Class {CLASS_NAMES[label]} has {len(idx)} unique videos: "
                                 f"too few for val+test ({nv + nt}) plus a non-empty train pool.")
            parts["val"] += idx[:nv].tolist()
            parts["test"] += idx[nv:nv + nt].tolist()
            kept = pool[:ntr]  # surplus classes: random subsample (the pool is permuted)
            parts["train"] += kept.tolist()
            if len(kept) < ntr:  # deficit: oversample with replacement, train only
                supplements.update(rng.choice(kept, size=ntr - len(kept), replace=True).tolist())
        return parts, supplements

    def _build_datasets(self, df, parts: dict[str, list[int]], supplements: Counter) -> dict[str, _Encoded]:
        tok, pad_id = self.tokenizer, self.tokenizer.pad_token_id
        datasets = {}
        for name, rows in parts.items():
            rows = sorted(rows)
            flags = [False] * len(rows)
            if name == "train":
                extra = sorted(supplements.elements())
                rows, flags = rows + extra, flags + [True] * len(extra)
            sub = df.loc[rows]
            ids = [encode_text(tok, t, d, self.cfg.max_len)
                   for t, d in zip(sub["title"], sub["description"])]
            datasets[name] = _Encoded(ids, sub["label"].tolist(), self.cfg.max_len, pad_id, flags)
        return datasets

    def _write_splits(self, df, parts, supplements):
        def per_class(rows):
            return np.bincount(df.loc[list(rows), "label"], minlength=self.num_classes).tolist()

        train_with_sup = parts["train"] + list(supplements.elements())
        out = {
            "seed": int(self.cfg.seed),
            "train_per_class": int(self.cfg.train_per_class),
            "classes": CLASS_NAMES,
            "counts": {
                "unique": per_class(df.index),  # after dedup, before the split
                "train": per_class(train_with_sup),  # includes supplements
                "train_natural": per_class(parts["train"]),
                "val": per_class(parts["val"]),
                "test": per_class(parts["test"]),
            },
            **{k: sorted(df.loc[v, "video_id"].tolist()) for k, v in parts.items()},
            # video_id -> number of extra (oversampled) copies in train; never in val/test
            "supplements": {df.at[i, "video_id"]: n for i, n in sorted(supplements.items())},
        }
        path = Path(self.cfg.splits_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False))

    def log_split_stats(self, run) -> None:
        """Log class counts (after dedup, per split) and the supplemented share of train to W&B.

        `run` is a wandb run (works offline too). Keys: data/count/<split>/<class>,
        data/supplement_share.
        """
        counts = json.loads(Path(self.cfg.splits_path).read_text())["counts"]
        stats = {f"data/count/{split}/{name}": n
                 for split in ("unique", "train_natural", "train", "val", "test")
                 for name, n in zip(CLASS_NAMES, counts[split])}
        total = sum(counts["train"])
        stats["data/supplement_share"] = (total - sum(counts["train_natural"])) / total
        run.log(stats)
        run.summary.update(stats)

    def _loader(self, name, shuffle):
        g = torch.Generator().manual_seed(int(self.cfg.seed))
        return DataLoader(self.datasets[name], batch_size=self.cfg.batch_size, shuffle=shuffle,
                          num_workers=self.cfg.num_workers, generator=g if shuffle else None)

    def train_dataloader(self):
        return self._loader("train", True)

    def val_dataloader(self):
        return self._loader("val", False)

    def test_dataloader(self):
        return self._loader("test", False)
