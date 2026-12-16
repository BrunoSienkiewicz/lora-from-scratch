"""YouTubeDataModule through its public interface (B1.1): synthetic data, stub tokenizer."""

import json
import re

import pytest
import torch
from conftest import CAT_IDS, StubTokenizer, compose, write_country
from omegaconf import OmegaConf

from data.datamodule import YouTubeDataModule
from data.preprocessing import CLASS_NAMES

PER_CLASS = 20
MAX_LEN = 128
TRAIN_PER_CLASS = 15  # Entertainment: surplus -> subsampled; Science & Technology: 14 -> +1


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    us = [(f"{re.sub(r'[^A-Za-z]', '', cls)}{i}", f"{cls} title number {i}", CAT_IDS[cls],
           f"opis {i} see https://x.com/a?b=1 and <b>bold</b> end")
          for cls in CLASS_NAMES for i in range(PER_CLASS)]
    us += [
        ("dupid", "usversion unique", CAT_IDS["Music"], "opis"),  # same id in GB: US wins
        ("tA", "Same, Title!", CAT_IDS["Sports"], "opis"),  # same normalized title as GB "tB"
        ("otherid", "other category video", 99, "opis"),  # outside the six classes
        ("nodesc", "no description here", CAT_IDS["News & Politics"], None),
        ("longdesc", "keepme important title", CAT_IDS["Gaming"], " ".join(f"w{i}" for i in range(400))),
        *[(f"Entx{i}", f"entertainment surplus {i}", CAT_IDS["Entertainment"], "opis") for i in range(6)],
    ]
    gb = [("dupid", "gbversion unique", CAT_IDS["Music"], "opis"),
          ("tB", "same title", CAT_IDS["Sports"], "opis")]
    for cc, rows in (("US", us), ("GB", gb), ("CA", [])):
        write_country(raw, cc, rows, extra_categories=[("Pets & Animals", 99)])
    return raw


def make_dm(tmp_path, raw_dir, seed=42, name="splits.json", downloader=None, **over):
    cfg = OmegaConf.create({
        "raw_dir": str(raw_dir), "countries": ["US", "GB", "CA"], "max_len": MAX_LEN,
        "batch_size": 8, "num_workers": 0, "seed": seed, "val_per_class": 3, "test_per_class": 3,
        "train_per_class": TRAIN_PER_CLASS, "splits_path": str(tmp_path / name),
        "kaggle_dataset": "datasnaek/youtube-new", **over})
    tok = StubTokenizer()
    dm = YouTubeDataModule(cfg, tokenizer=tok, downloader=downloader)
    return dm, tok


def setup_dm(tmp_path, raw_dir, **kw):
    dm, tok = make_dm(tmp_path, raw_dir, **kw)
    dm.prepare_data()
    dm.setup()
    return dm, tok, json.loads((tmp_path / kw.get("name", "splits.json")).read_text())


def texts(dm, tok, split):
    ds = dm.datasets[split]
    return [tok.decode(r["input_ids"][r["attention_mask"].bool()].tolist())
            for r in (ds[i] for i in range(len(ds)))]


def test_batch_contract_and_loaders(tmp_path, raw_dir):
    dm, _, _ = setup_dm(tmp_path, raw_dir)
    b = next(iter(dm.train_dataloader()))
    assert set(b) == {"input_ids", "attention_mask", "labels"}
    assert b["input_ids"].shape == b["attention_mask"].shape == (8, MAX_LEN)
    assert b["input_ids"].dtype == b["attention_mask"].dtype == b["labels"].dtype == torch.long
    for m in b["attention_mask"]:  # right padding only: 1...10...0
        n = int(m.sum())
        assert m[:n].all() and not m[n:].any()
    assert dm.num_classes == 6 and dm.class_names == CLASS_NAMES
    val = [torch.cat([x["input_ids"] for x in dm.val_dataloader()]) for _ in range(2)]
    assert torch.equal(*val)  # val is not shuffled
    datasets = dm.datasets
    dm.setup("test")
    assert dm.datasets is datasets  # setup is idempotent


def test_dedup_cleaning_and_truncation(tmp_path, raw_dir):
    dm, tok, s = setup_dm(tmp_path, raw_dir)
    all_texts = [t for split in ("train", "val", "test") for t in texts(dm, tok, split)]
    joined = " ".join(all_texts)
    ids = set(s["train"]) | set(s["val"]) | set(s["test"])
    assert "usversion" in joined and "gbversion" not in joined  # US wins over GB
    assert ("tA" in ids) != ("tB" in ids)  # same normalized title: one video
    assert "otherid" not in ids
    assert "http" not in joined and "<b>" not in joined and "bold" in joined
    [long] = [t for t in all_texts if "keepme" in t]
    assert long.startswith("[TITLE] keepme important title [DESC] w0 w1") and "w399" not in long
    assert len(tok(long, add_special_tokens=False)["input_ids"]) < MAX_LEN  # BOS + truncation
    [nodesc] = [t for t in all_texts if "no description here" in t]
    assert nodesc.startswith("[TITLE] no description here [DESC]")


def test_no_leak_between_splits(tmp_path, raw_dir):
    dm, tok, s = setup_dm(tmp_path, raw_dir)
    tr, va, te = (set(s[k]) for k in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te)
    assert not set(s["supplements"]) & (va | te)
    assert not set(texts(dm, tok, "train")) & set(texts(dm, tok, "val"))


def test_scheme_a_balance_and_splits_json(tmp_path, raw_dir):
    dm, _, s = setup_dm(tmp_path, raw_dir)
    labels = torch.cat([b["labels"] for b in dm.train_dataloader()])
    assert torch.bincount(labels, minlength=6).tolist() == [TRAIN_PER_CLASS] * 6
    for loader in (dm.val_dataloader(), dm.test_dataloader()):
        assert torch.bincount(torch.cat([b["labels"] for b in loader]), minlength=6).tolist() == [3] * 6
    sup = s["supplements"]
    assert sum(sup.values()) == 1 and all(v.startswith("ScienceTechnology") for v in sup)
    assert set(sup) <= set(s["train"])  # a supplement repeats a video already in train
    assert sum(dm.datasets["train"].is_supplement) == 1
    assert not any(dm.datasets["val"].is_supplement + dm.datasets["test"].is_supplement)
    assert len([v for v in s["train"] if v.startswith("Ent")]) == TRAIN_PER_CLASS  # 26 -> 15
    assert s["seed"] == 42 and s["train_per_class"] == TRAIN_PER_CLASS
    assert s["counts"]["unique"] == [21, 21, 26, 20, 21, 21]
    assert s["counts"]["train"] == [TRAIN_PER_CLASS] * 6
    assert s["counts"]["val"] == s["counts"]["test"] == [3] * 6
    raw = (tmp_path / "splits.json").read_text()
    assert "usversion" not in raw and "description" not in raw  # ids and metadata only


def test_split_is_deterministic_and_seed_sensitive(tmp_path, raw_dir):
    a = setup_dm(tmp_path, raw_dir, name="a.json")[2]
    b = setup_dm(tmp_path, raw_dir, name="b.json")[2]
    c = setup_dm(tmp_path, raw_dir, seed=7, name="c.json")[2]
    assert a == b
    assert a["val"] != c["val"]


def test_too_few_videos_for_a_train_pool_raises(tmp_path, raw_dir):
    dm, _ = make_dm(tmp_path, raw_dir, val_per_class=20, test_per_class=0, train_per_class=5)
    with pytest.raises(ValueError):
        dm.setup()  # classes with 20-21 videos: val takes 20, the pool left is empty or 1


def test_prepare_data_downloads_only_missing_files(tmp_path, raw_dir, monkeypatch):
    calls = []
    make_dm(tmp_path, raw_dir, downloader=lambda *a: calls.append(a))[0].prepare_data()
    assert calls == []  # files present: no download

    monkeypatch.setenv("KAGGLE_API_TOKEN", "dummy")  # credentials present; value never used
    target = tmp_path / "fresh"

    def fake(dataset, dest):
        calls.append((dataset, str(dest)))
        for f in raw_dir.iterdir():
            (target / f.name).write_bytes(f.read_bytes())

    dm, _ = make_dm(tmp_path, target, downloader=fake)
    dm.prepare_data()
    dm.prepare_data()  # second run: files are there
    assert calls == [("datasnaek/youtube-new", str(target))]


def test_hydra_overrides_reach_the_data(tmp_path, raw_dir):
    def dm_from(*ov):
        cfg = compose(f"data.raw_dir={raw_dir}", f"data.splits_path={tmp_path / 'h.json'}",
                      "data.num_workers=0", "data.val_per_class=3", "data.test_per_class=3",
                      f"data.train_per_class={TRAIN_PER_CLASS}", *ov)
        dm = YouTubeDataModule(cfg.data, tokenizer=StubTokenizer())
        dm.prepare_data()
        dm.setup()
        return dm, json.loads((tmp_path / "h.json").read_text())

    dm, a = dm_from("data.batch_size=4", "data.max_len=64")
    assert next(iter(dm.train_dataloader()))["input_ids"].shape == (4, 64)
    _, c = dm_from("seed=7")
    assert a["seed"] == 42 and c["seed"] == 7 and a["val"] != c["val"]


def test_wandb_offline_gets_class_counts_and_supplement_share(tmp_path, raw_dir, monkeypatch):
    import wandb

    monkeypatch.setenv("WANDB_MODE", "offline")
    dm, _, _ = setup_dm(tmp_path, raw_dir)
    run = wandb.init(project="youtube-lora-opt125m", dir=str(tmp_path), mode="offline")
    try:
        dm.log_split_stats(run)
        assert run.summary["data/count/train/Gaming"] == TRAIN_PER_CLASS
        assert run.summary["data/count/unique/Entertainment"] == 26
        assert run.summary["data/count/val/Music"] == 3
        assert run.summary["data/supplement_share"] == pytest.approx(1 / (6 * TRAIN_PER_CLASS))
    finally:
        run.finish()
