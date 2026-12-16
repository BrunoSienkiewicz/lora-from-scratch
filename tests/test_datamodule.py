"""YouTubeDataModule tests (B1.1, ticket 01). One seam: the module's public interface.

Synthetic data in a temp dir, stub tokenizer (no network, no Kaggle).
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
OTHER_CAT = 99  # e.g. "Pets & Animals": outside the six classes
PER_CLASS = 20
MAX_LEN = 128
TRAIN_PER_CLASS = 15  # Entertainment: surplus -> subsampled; Science & Technology: 14 -> +1


class StubTokenizer:
    """Word tokenizer: ids assigned on first use. Mimics the needed part of the HF API."""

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
    # same video_id in US and GB with different titles: US must win
    us.append(("dupid", "usversion unique", CAT_IDS["Music"], "opis"))
    gb.append(("dupid", "gbversion unique", CAT_IDS["Music"], "opis"))
    # different video_id, same normalized title
    us.append(("tA", "Same, Title!", CAT_IDS["Sports"], "opis"))
    gb.append(("tB", "same title", CAT_IDS["Sports"], "opis"))
    # outside the six categories
    us.append(("otherid", "other category video", OTHER_CAT, "opis"))
    # missing description, and a long description with a unique title
    us.append(("nodesc", "no description here", CAT_IDS["News & Politics"], None))
    us.append(("longdesc", "keepme important title", CAT_IDS["Gaming"],
               " ".join(f"w{i}" for i in range(400))))
    # surplus class: Entertainment has more natural videos than train_per_class allows
    for i in range(6):
        us.append((f"Entx{i}", f"entertainment surplus {i}", CAT_IDS["Entertainment"], "opis"))
    _write_country(raw, "US", us)
    _write_country(raw, "GB", gb)
    _write_country(raw, "CA", [])
    return raw


def make_dm(tmp_path, raw_dir, seed=42, name="splits.json"):
    cfg = OmegaConf.create({
        "raw_dir": str(raw_dir), "countries": ["US", "GB", "CA"], "max_len": MAX_LEN,
        "batch_size": 8, "num_workers": 0, "seed": seed, "val_per_class": 3,
        "test_per_class": 3, "train_per_class": TRAIN_PER_CLASS, "splits_path": str(tmp_path / name),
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
    for m in b["attention_mask"]:  # padding only on the right: mask is 1...10...0
        n = int(m.sum())
        assert m[:n].all() and not m[n:].any()
    assert dm.num_classes == 6 and dm.class_names == CLASSES


def test_no_overlap_between_splits_by_id_and_title(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir)
    s = json.loads((tmp_path / "splits.json").read_text())
    ids = [set(s[k]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert ("tA" in set.union(*ids)) != ("tB" in set.union(*ids))  # same title: one video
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
    assert any("bold" in t for t in texts)  # text outside the tag stays
    long = [t for t in texts if "keepme" in t]
    assert len(long) == 1
    assert long[0].startswith("[TITLE] keepme important title [DESC] w0 w1")
    assert len(tok(long[0], add_special_tokens=False)["input_ids"]) < MAX_LEN  # BOS + truncation


def test_long_description_truncated_to_max_len_from_the_end(tmp_path, raw_dir):
    dm, tok = make_dm(tmp_path, raw_dir)
    # the long-description video fills the window and its trailing description words are cut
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


# ---- ticket 02: scheme A (supplementing in train only, splits.json) ----

def _splits(tmp_path, name="splits.json"):
    return json.loads((tmp_path / name).read_text())


def test_train_has_exact_size_per_class_and_val_test_have_no_supplements(tmp_path, raw_dir):
    dm, _ = make_dm(tmp_path, raw_dir)
    labels = torch.cat([b["labels"] for b in dm.train_dataloader()])
    assert torch.bincount(labels, minlength=6).tolist() == [TRAIN_PER_CLASS] * 6
    s = _splits(tmp_path)
    assert not set(s["supplements"]) & (set(s["val"]) | set(s["test"]))
    assert not any(dm.datasets["val"].is_supplement) and not any(dm.datasets["test"].is_supplement)


def test_supplements_marked_and_only_in_deficient_classes(tmp_path, raw_dir):
    dm, _ = make_dm(tmp_path, raw_dir)
    s = _splits(tmp_path)
    sup = s["supplements"]
    assert sum(sup.values()) == 1  # only Science & Technology (14 natural vs 15) is short
    assert set(sup) <= set(s["train"])  # a supplement repeats a video already in train
    assert all(v.startswith("ScienceTechnology") for v in sup)
    ds = dm.datasets["train"]
    assert sum(ds.is_supplement) == sum(sup.values())
    assert len(ds) == 6 * TRAIN_PER_CLASS
    assert s["counts"]["train"] == [TRAIN_PER_CLASS] * 6


def test_surplus_class_subsampled_deterministically(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir, name="a.json")
    make_dm(tmp_path, raw_dir, name="b.json")
    a, b = _splits(tmp_path, "a.json"), _splits(tmp_path, "b.json")
    assert a["train"] == b["train"] and a["supplements"] == b["supplements"]
    ent = [v for v in a["train"] if v.startswith("Ent")]
    assert len(ent) == TRAIN_PER_CLASS  # 20 natural available, 15 kept
    assert a["counts"]["unique"][2] == 26  # Entertainment before subsampling (after dedup)


def test_different_seed_changes_supplements_or_train(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir, seed=42, name="a.json")
    make_dm(tmp_path, raw_dir, seed=7, name="c.json")
    a, c = _splits(tmp_path, "a.json"), _splits(tmp_path, "c.json")
    assert a["train"] != c["train"] or a["supplements"] != c["supplements"]


def test_splits_json_records_seed_and_counts_before_and_after(tmp_path, raw_dir):
    make_dm(tmp_path, raw_dir)
    s = _splits(tmp_path)
    assert s["seed"] == 42 and s["train_per_class"] == TRAIN_PER_CLASS
    assert s["counts"]["val"] == s["counts"]["test"] == [3] * 6
    assert s["counts"]["unique"] == [21, 21, 26, 20, 21, 21]


def test_no_leak_still_holds_with_supplements(tmp_path, raw_dir):
    dm, tok = make_dm(tmp_path, raw_dir)
    s = _splits(tmp_path)
    ids = [set(s[k]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    train_texts = {t for t in (tok.decode(r["input_ids"][r["attention_mask"].bool()].tolist())
                               for r in (dm.datasets["train"][i] for i in range(len(dm.datasets["train"]))))}
    val_texts = {tok.decode(r["input_ids"][r["attention_mask"].bool()].tolist())
                 for r in (dm.datasets["val"][i] for i in range(len(dm.datasets["val"])))}
    assert not train_texts & val_texts


def test_too_few_natural_videos_in_train_pool_raises(tmp_path, raw_dir):
    import data.datamodule as m
    cfg = OmegaConf.create({
        "raw_dir": str(raw_dir), "countries": ["US", "GB", "CA"], "max_len": MAX_LEN,
        "batch_size": 8, "num_workers": 0, "seed": 42, "val_per_class": 20,
        "test_per_class": 0, "train_per_class": 5, "splits_path": str(tmp_path / "x.json")})
    dm = m.YouTubeDataModule(cfg, tokenizer=StubTokenizer())
    with pytest.raises(ValueError):
        dm.setup()  # classes with 20-21 videos: val takes 20, pool left is empty/1


# ---- ticket 03: prepare_data downloads from Kaggle ----

def _dl_cfg(tmp_path, raw):
    return OmegaConf.create({
        "raw_dir": str(raw), "countries": ["US", "GB", "CA"], "max_len": MAX_LEN,
        "batch_size": 8, "num_workers": 0, "seed": 42, "val_per_class": 3, "test_per_class": 3,
        "train_per_class": TRAIN_PER_CLASS, "splits_path": str(tmp_path / "s.json"),
        "kaggle_dataset": "datasnaek/youtube-new"})


@pytest.fixture
def no_kaggle_creds(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_prepare_data_skips_download_when_files_exist(tmp_path, raw_dir):
    calls = []
    dm = YouTubeDataModule(_dl_cfg(tmp_path, raw_dir), tokenizer=StubTokenizer(),
                           downloader=lambda *a: calls.append(a))
    dm.prepare_data()
    assert calls == []


def test_prepare_data_downloads_when_missing(tmp_path, raw_dir, monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "dummy")  # credentials present; value never used
    target = tmp_path / "fresh"
    calls = []

    def fake(dataset, dest):
        calls.append((dataset, str(dest)))
        target.mkdir(parents=True, exist_ok=True)
        for f in raw_dir.iterdir():
            (target / f.name).write_bytes(f.read_bytes())

    dm = YouTubeDataModule(_dl_cfg(tmp_path, target), tokenizer=StubTokenizer(), downloader=fake)
    dm.prepare_data()
    assert calls == [("datasnaek/youtube-new", str(target))]
    dm.prepare_data()  # second run: files are there, no second download
    assert len(calls) == 1


def test_prepare_data_without_token_gives_actionable_error(tmp_path, no_kaggle_creds):
    dm = YouTubeDataModule(_dl_cfg(tmp_path, tmp_path / "empty"), tokenizer=StubTokenizer(),
                           downloader=lambda *a: pytest.fail("must not download without a token"))
    with pytest.raises(RuntimeError, match=r"(?s)Kaggle.*(access_token|kaggle\.json|KAGGLE_API_TOKEN)"):
        dm.prepare_data()


# ---- ticket 04: Hydra config and W&B counts ----

def _compose(tmp_path, raw_dir, *overrides):
    from hydra import compose, initialize_config_dir
    from pathlib import Path
    conf = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(config_dir=conf, version_base=None):
        return compose("config", overrides=[
            f"data.raw_dir={raw_dir}", f"data.splits_path={tmp_path / 'h.json'}",
            "data.num_workers=0", "data.val_per_class=3", "data.test_per_class=3",
            f"data.train_per_class={TRAIN_PER_CLASS}", *overrides])


def _dm_from(cfg):
    dm = YouTubeDataModule(cfg.data, tokenizer=StubTokenizer())
    dm.prepare_data()
    dm.setup()
    return dm


def test_cli_overrides_batch_size_and_max_len(tmp_path, raw_dir):
    default = _compose(tmp_path, raw_dir)
    assert default.data.batch_size == 32 and default.data.max_len == 128 and default.seed == 42
    dm = _dm_from(_compose(tmp_path, raw_dir, "data.batch_size=4", "data.max_len=64"))
    b = next(iter(dm.train_dataloader()))
    assert b["input_ids"].shape == (4, 64) and b["attention_mask"].shape == (4, 64)


def test_top_level_seed_drives_the_split(tmp_path, raw_dir):
    cfg7 = _compose(tmp_path, raw_dir, "seed=7")
    assert cfg7.data.seed == 7
    _dm_from(_compose(tmp_path, raw_dir)); a = _splits(tmp_path, "h.json")
    _dm_from(cfg7); c = _splits(tmp_path, "h.json")
    assert a["seed"] == 42 and c["seed"] == 7 and a["val"] != c["val"]


def test_setup_is_idempotent_across_stages(tmp_path, raw_dir):
    dm, _ = make_dm(tmp_path, raw_dir)
    first_datasets = dm.datasets
    dm.setup("test")
    assert dm.datasets is first_datasets


def test_wandb_offline_gets_class_counts_and_supplement_share(tmp_path, raw_dir, monkeypatch):
    import wandb
    monkeypatch.setenv("WANDB_MODE", "offline")
    dm, _ = make_dm(tmp_path, raw_dir)
    run = wandb.init(project="youtube-lora-opt125m", dir=str(tmp_path), mode="offline")
    try:
        dm.log_split_stats(run)
        assert run.summary["data/count/train/Gaming"] == TRAIN_PER_CLASS
        assert run.summary["data/count/unique/Entertainment"] == 26
        assert run.summary["data/count/val/Music"] == 3
        assert run.summary["data/supplement_share"] == pytest.approx(1 / (6 * TRAIN_PER_CLASS))
    finally:
        run.finish()
