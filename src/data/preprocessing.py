"""Czyszczenie tekstu i unikalność filmów (B1.1).

Unikalny film: `video_id`, potem znormalizowany tytuł (małe litery, bez interpunkcji, spacje).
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
    """Usuwa URL i tagi HTML, ujednolica białe znaki. Brak wartości daje pusty tekst."""
    if not isinstance(text, str):
        return ""
    text = _TAG.sub(" ", html.unescape(text))
    text = _URL.sub(" ", text)
    return _WS.sub(" ", text).strip()


def normalize_title(title: str) -> str:
    return _WS.sub(" ", _PUNCT.sub("", title.lower())).strip()


def load_videos(raw_dir, countries) -> pd.DataFrame:
    """Wczytuje kraje po kolei, mapuje category_id na nazwę, zostawia 6 klas i deduplikuje.

    Kolejność krajów w `countries` rozstrzyga duplikaty (pierwszy wiersz wygrywa).
    Zwraca kolumny: video_id, title, description, label (indeks w CLASS_NAMES), posortowane po
    video_id (deterministyczna baza do splitu).
    """
    raw_dir = Path(raw_dir)
    frames = []
    for cc in countries:
        csv, js = raw_dir / f"{cc}videos.csv", raw_dir / f"{cc}_category_id.json"
        for p in (csv, js):
            if not p.exists():
                raise FileNotFoundError(f"Brak pliku danych: {p}. Uruchom prepare_data "
                                        "(wymaga tokenu Kaggle) lub podaj poprawne raw_dir.")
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
    """`[TITLE] <tytuł> [DESC] <opis>`: obcina opis od końca, tytuł zostaje. Bez paddingu."""
    head = tokenizer(f"[TITLE] {title} [DESC]")["input_ids"]
    desc = tokenizer(" " + description, add_special_tokens=False)["input_ids"] if description else []
    room = max(max_len - len(head), 0)
    return (head + desc[:room])[:max_len]
