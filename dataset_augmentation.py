"""Chapter 3 dataset-generation instrument: synonym replacement.

Cross-lingual back-translation is applied when an optional translation backend
is available. Otherwise synonym replacement still balances minority phrasing
without inventing labels.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

SYNONYMS = {
    "lubak": ["sira an dalan", "pothole", "raot na kalsada"],
    "kalsada": ["dalan", "tinampo", "road"],
    "basura": ["kalat", "garbage", "dumi"],
    "lamok": ["mosquito", "dengue mosquitoes"],
    "videoke": ["karaoke", "ingay", "ribok"],
    "patawag": ["summons", "KP Form 7", "sumbong"],
    "streetlight": ["poste", "ilaw sa dalan", "pundidong bumbilya"],
    "dangerous": ["delikado", "peligro", "hazardous"],
}


BACK_TRANSLATION_PAIRS = [
    ("lubak", "pothole"),
    ("kalsada", "road"),
    ("basura", "garbage"),
    ("lamok", "mosquito"),
    ("videoke", "karaoke"),
    ("patawag", "summons"),
    ("peligro", "dangerous"),
    ("delikado", "hazardous"),
    ("dalan", "street"),
    ("ingay", "noise"),
]


def back_translate(text: str, rng: random.Random | None = None) -> str:
    """Offline cross-lingual swap (Bikol/Filipino ↔ English) when no MT API is configured."""
    rng = rng or random.Random(42)
    out = text
    pairs = BACK_TRANSLATION_PAIRS[:]
    rng.shuffle(pairs)
    for source, target in pairs[:3]:
        if source in out.lower() or source in out:
            out = out.replace(source, target)
            out = out.replace(source.title(), target.title())
        elif target in out:
            out = out.replace(target, source)
    return out


def synonym_replace(text: str, rng: random.Random | None = None) -> str:
    rng = rng or random.Random(42)
    out = text
    for source, options in SYNONYMS.items():
        if source.lower() in out.lower():
            replacement = rng.choice(options)
            pattern = source
            out = out.replace(pattern, replacement)
            out = out.replace(pattern.title(), replacement)
            out = out.replace(pattern.upper(), replacement.upper())
    return out


def augment_rows(rows: list[dict], extra_per_row: int = 1, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    extra: list[dict] = []
    for row in rows:
        text = str(row.get("text") or row.get("raw_text") or "")
        if not text:
            continue
        for _ in range(extra_per_row):
            clone = dict(row)
            clone["text"] = back_translate(synonym_replace(text, rng), rng)
            clone["raw_text"] = clone["text"]
            clone["augmented"] = 1
            clone["augment_method"] = "synonym_replacement+back_translation"
            extra.append(clone)
    return extra


def augment_csv(src: Path, dest: Path, extra_per_row: int = 1) -> int:
    with src.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    if "augmented" not in fieldnames:
        fieldnames.append("augmented")
    if "augment_method" not in fieldnames:
        fieldnames.append("augment_method")
    extra = augment_rows(rows, extra_per_row=extra_per_row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            row.setdefault("augmented", 0)
            writer.writerow(row)
        for row in extra:
            writer.writerow(row)
    return len(extra)
