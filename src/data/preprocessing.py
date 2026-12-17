"""Text cleaning and video uniqueness (B1.1).

Unique video: `video_id`, then normalized title (lowercase, no punctuation, single spaces).
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

CLASS_NAMES = ["Music", "Gaming", "Entertainment", "Science & Technology", "Sports",
               "News & Politics"]
_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^>]*>")
_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def clean_text(text) -> str:
    """Strip URLs and HTML tags, normalize whitespace. A missing value yields an empty string."""
    if not isinstance(text, str):
        return ""
    text = _TAG.sub(" ", html.unescape(text))
    text = _URL.sub(" ", text)
    return _WS.sub(" ", text).strip()


def normalize_title(title: str) -> str:
    return _WS.sub(" ", _PUNCT.sub("", title.lower())).strip()


def load_videos(raw_dir, countries) -> pd.DataFrame:
    """Load countries in order, map category_id to a name, keep the 6 classes and deduplicate.

    The order of `countries` resolves duplicates (the first row wins).
    Returns columns: video_id, title, description, label (index in CLASS_NAMES), sorted by
    video_id (a deterministic base for the split).
    """
    raw_dir = Path(raw_dir)
    frames = []
    for cc in countries:
        csv, js = raw_dir / f"{cc}videos.csv", raw_dir / f"{cc}_category_id.json"
        for p in (csv, js):
            if not p.exists():
                raise FileNotFoundError(f"Missing data file: {p}. Run prepare_data "
                                        "(needs a Kaggle token) or set a valid raw_dir.")
        names = {int(i["id"]): i["snippet"]["title"] for i in json.loads(js.read_text())["items"]}
        df = pd.read_csv(csv, usecols=["video_id", "title", "category_id", "description"],
                         encoding="utf-8")
        df["category"] = df["category_id"].map(names)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["category"].isin(CLASS_NAMES)].copy()
    df["title"] = df["title"].map(clean_text)
    df["description"] = df["description"].map(clean_text)
    df = df.drop_duplicates("video_id", keep="first")
    df = df.assign(_norm=df["title"].map(normalize_title))
    df = df.drop_duplicates("_norm", keep="first")
    df["label"] = df["category"].map({n: i for i, n in enumerate(CLASS_NAMES)})
    return df[["video_id", "title", "description", "label"]].sort_values(
        "video_id").reset_index(drop=True)


def encode_text(tokenizer, title: str, description: str, max_len: int) -> list[int]:
    """`[TITLE] <title> [DESC] <description>`: truncates the description from the end, keeps the title. No padding."""
    head = tokenizer(f"[TITLE] {title} [DESC]")["input_ids"]
    desc = tokenizer(" " + description, add_special_tokens=False)["input_ids"] if description else []
    room = max(max_len - len(head), 0)
    return (head + desc[:room])[:max_len]
