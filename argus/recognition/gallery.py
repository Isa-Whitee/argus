"""where your personal stuff lives: data/gallery/ (albums and pets). git-ignored, never uploaded."""

from __future__ import annotations

import json
import re
from pathlib import Path

from argus.config import PROJECT_ROOT

GALLERY = PROJECT_ROOT / "data" / "gallery"
ALBUMS_DIR = GALLERY / "albums"
PETS_DIR = GALLERY / "pets"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "item"


def load_album_index(root: Path = ALBUMS_DIR) -> list[dict]:
    p = root / "index.json"
    return json.loads(p.read_text()) if p.exists() else []


def save_album_index(entries: list[dict], root: Path = ALBUMS_DIR) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(entries, indent=2))
