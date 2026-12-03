"""Testy YouTubeDataModule (B1.1, ticket 01). Jeden szew: publiczny interfejs modułu.

Dane syntetyczne w katalogu tymczasowym, tokenizer podstawiony (bez sieci i bez Kaggle).
"""
import json
import re

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from data.datamodule import YouTubeDataModule

CLASSES = ["Music", "Gaming", "Entertainment", "Science & Technology", "Sports", "News & Politics"]
CAT_IDS = {"Music": 10, "Gaming": 20, "Entertainment": 24, "Science & Technology": 28,
           "Sports": 17, "News & Politics": 25}
OTHER_CAT = 99  # np. "Pets & Animals": poza sześcioma klasami
PER_CLASS = 20
MAX_LEN = 128


class StubTokenizer:
    """Tokenizer słów: id przypisywane przy pierwszym użyciu. Naśladuje potrzebny fragment HF."""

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


def _write_country(raw, cc, rows):
    pd.DataFrame(rows, columns=["video_id", "title", "category_id", "description"]).to_csv(
        raw / f"{cc}videos.csv", index=False)
    items = [{"id": str(i), "snippet": {"title": n}} for n, i in CAT_IDS.items()]
    items.append({"id": str(OTHER_CAT), "snippet": {"title": "Pets & Animals"}})
    (raw / f"{cc}_category_id.json").write_text(json.dumps({"items": items}))


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    us, gb = [], []
    for cls in CLASSES:
        for i in range(PER_CLASS):
            slug = re.sub(r"\W", "", cls)
            us.append((f"{slug}{i}", f"{cls} title number {i}", CAT_IDS[cls],
                       f"opis {i} see https://x.com/a?b=1 and <b>bold</b> end"))
    # ten sam video_id w US i GB, ale inny tytuł: ma wygrać US
    us.append(("dupid", "usversion unique", CAT_IDS["Music"], "opis"))
    gb.append(("dupid", "gbversion unique", CAT_IDS["Music"], "opis"))
    # inny video_id, ten sam znormalizowany tytuł
    us.append(("tA", "Same, Title!", CAT_IDS["Sports"], "opis"))
    gb.append(("tB", "same title", CAT_IDS["Sports"], "opis"))
    # poza sześcioma kategoriami
    us.append(("otherid", "other category video", OTHER_CAT, "opis"))
    # brak opisu, długi opis, i długi opis z unikalnym tytułem
    us.append(("nodesc", "no description here", CAT_IDS["News & Politics"], None))
    us.append(("longdesc", "keepme important title", CAT_IDS["Gaming"],
               " ".join(f"w{i}" for i in range(400))))
    _write_country(raw, "US", us)
    _write_country(raw, "GB", gb)
    _write_country(raw, "CA", [])
    return raw


def make_dm(tmp_path, raw_dir, seed=42, name="splits.json"):
    cfg = OmegaConf.create({
        "raw_dir": str(raw_dir), "countries": ["US", "GB", "CA"], "max_len": MAX_LEN,
        "batch_size": 8, "num_workers": 0, "seed": seed, "val_per_class": 3,
        "test_per_class": 3, "splits_path": str(tmp_path / name),
    })
    tok = StubTokenizer()
    dm = YouTubeDataModule(cfg, tokenizer=tok)
    dm.prepare_data()
    dm.setup()
    return dm, tok


def all_batches(loader):
    return list(loader)


def decoded_texts(dm, tok):
    out = []
    for loader in (dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()):
        for b in loader:
            for ids, m in zip(b["input_ids"], b["attention_mask"]):
                out.append(tok.decode(ids[m.bool()].tolist()))
    return out


def test_batch_shapes_types_and_right_padding(tmp_path, raw_dir):
    dm, _ = make_dm(tmp_path, raw_dir)
    b = next(iter(dm.train_dataloader()))
    assert set(b) == {"input_ids", "attention_mask", "labels"}
    B = b["labels"].shape[0]
    assert b["input_ids"].shape == (B, MAX_LEN) and b["attention_mask"].shape == (B, MAX_LEN)
    assert b["input_ids"].dtype == b["attention_mask"].dtype == b["labels"].dtype == torch.long
    assert b["labels"].min() >= 0 and b["labels"].max() < 6
    for m in b["attention_mask"]:  # padding wyłącznie z prawej: maska to 1...10...0
        n = int(m.sum())
        assert m[:n].all() and not m[n:].any()
    assert dm.num_classes == 6 and dm.class_names == CLASSES


def test_no_overlap_between_splits_by_id_and_title(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir)
    s = json.loads((tmp_path / "splits.json").read_text())
    ids = [set(s[k]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert ("tA" in set.union(*ids)) != ("tB" in set.union(*ids))  # ten sam tytuł: jeden film
    assert "dupid" in set.union(*ids)


def test_dedup_prefers_us_over_gb(tmp_path, raw_dir):
    dm, tok = make_dm(tmp_path, raw_dir)
    texts = " ".join(decoded_texts(dm, tok))
    assert "usversion" in texts and "gbversion" not in texts


def test_deterministic_and_seed_sensitive(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir, seed=42, name="a.json")
    make_dm(tmp_path, raw_dir, seed=42, name="b.json")
    make_dm(tmp_path, raw_dir, seed=7, name="c.json")
    a, b, c = (json.loads((tmp_path / f"{n}.json").read_text()) for n in "abc")
    assert a == b
    assert a["val"] != c["val"]


def test_val_test_sizes_and_stratification(tmp_path, raw_dir):
    dm, _ = make_dm(tmp_path, raw_dir)
    for loader in (dm.val_dataloader(), dm.test_dataloader()):
        labels = torch.cat([b["labels"] for b in loader])
        assert torch.bincount(labels, minlength=6).tolist() == [3] * 6


def test_out_of_category_video_excluded(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir)
    s = json.loads((tmp_path / "splits.json").read_text())
    assert "otherid" not in s["train"] + s["val"] + s["test"]


def test_title_kept_and_url_html_removed(tmp_path, raw_dir):
    dm, tok = make_dm(tmp_path, raw_dir)
    texts = decoded_texts(dm, tok)
    assert all("http" not in t and "<b>" not in t and "</b>" not in t for t in texts)
    assert any("bold" in t for t in texts)  # treść spoza tagu zostaje
    long = [t for t in texts if "keepme" in t]
    assert len(long) == 1
    assert long[0].startswith("[TITLE] keepme important title [DESC] w0 w1")
    assert len(tok(long[0], add_special_tokens=False)["input_ids"]) < MAX_LEN  # BOS + obcięcie


def test_long_description_truncated_to_max_len_from_the_end(tmp_path, raw_dir):
    dm, tok = make_dm(tmp_path, raw_dir)
    # film z długim opisem zajmuje całe okno, a jego ostatnie słowa opisu są obcięte
    texts = [t for t in decoded_texts(dm, tok) if "keepme" in t]
    assert "w399" not in texts[0]


def test_missing_description_does_not_fail(tmp_path, raw_dir):
    dm, tok = make_dm(tmp_path, raw_dir)
    texts = [t for t in decoded_texts(dm, tok) if "no description here" in t]
    assert len(texts) == 1 and texts[0].startswith("[TITLE] no description here [DESC]")


def test_splits_json_has_only_ids_and_metadata(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir)
    s = json.loads((tmp_path / "splits.json").read_text())
    assert s["seed"] == 42
    raw = (tmp_path / "splits.json").read_text()
    assert "usversion" not in raw and "description" not in raw


def test_val_loader_is_not_shuffled(tmp_path, raw_dir):
    dm, _ = make_dm(tmp_path, raw_dir)
    v1 = torch.cat([b["input_ids"] for b in dm.val_dataloader()])
    v2 = torch.cat([b["input_ids"] for b in dm.val_dataloader()])
    assert torch.equal(v1, v2)
