"""recognizes your pets by name using feature prints from ~20 enrollment shots.

a pet only gets named if it clears the threshold and beats the runner up by a margin, otherwise it's "unknown".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from argus.recognition.featureprint import feature_print
from argus.recognition.gallery import PETS_DIR, slug

DEFAULT_THRESHOLD = 0.80
MARGIN = 0.03
TOP_K = 3


@dataclass
class PetGallery:
    names: list[str] = field(default_factory=list)
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)   # name -> (n, 768)
    threshold: float = DEFAULT_THRESHOLD

    @classmethod
    def load(cls, root: Path = PETS_DIR) -> "PetGallery":
        g = cls()
        if not root.exists():
            return g
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            vecs = []
            for img_path in sorted(d.glob("*.jpg")):
                npy = img_path.with_suffix(".npy")
                if npy.exists():
                    vecs.append(np.load(npy))
                else:
                    v = feature_print(cv2.imread(str(img_path)))
                    if v is not None:
                        np.save(npy, v)
                        vecs.append(v)
            if vecs:
                name = (d / "name.txt").read_text().strip() if (d / "name.txt").exists() else d.name
                g.names.append(name)
                g.embeddings[name] = np.vstack(vecs)
        thr = root / "threshold.txt"
        if thr.exists():
            g.threshold = float(thr.read_text())
        return g

    def __len__(self) -> int:
        return len(self.names)

    def scores(self, v: np.ndarray) -> dict[str, float]:
        out = {}
        for name, E in self.embeddings.items():
            sims = np.sort(E @ v)[::-1]
            out[name] = float(sims[:TOP_K].mean())
        return out

    def identify(self, v: np.ndarray | None) -> tuple[str | None, float]:
        """(name, score), or (None, best score) when unsure."""
        if v is None or not self.names:
            return None, 0.0
        s = self.scores(v)
        ranked = sorted(s.items(), key=lambda kv: -kv[1])
        best, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if score >= self.threshold and score - second >= MARGIN:
            return best, score
        return None, score


def calibrate(gallery: PetGallery) -> dict:
    """pick a threshold from your own photos and check how well the pets can be told apart."""
    intra, inter = [], []
    for name, E in gallery.embeddings.items():
        if len(E) >= 2:
            S = E @ E.T
            np.fill_diagonal(S, -np.inf)
            k = min(TOP_K, len(E) - 1)
            intra += list(np.sort(S, axis=1)[:, ::-1][:, :k].mean(axis=1))
        for other, F in gallery.embeddings.items():
            if other != name:
                k = min(TOP_K, len(F))
                inter += list(np.sort(E @ F.T, axis=1)[:, ::-1][:, :k].mean(axis=1))
    report = {"intra_p10": float(np.percentile(intra, 10)) if intra else None,
              "inter_p90": float(np.percentile(inter, 90)) if inter else None}
    if intra and inter:
        thr = (report["intra_p10"] + report["inter_p90"]) / 2      # halfway between same-pet and other-pet
    elif intra:
        thr = report["intra_p10"] - 0.05                             # only one pet, go just under its own spread
    else:
        thr = DEFAULT_THRESHOLD
    report["threshold"] = float(np.clip(thr, 0.6, 0.95))
    report["separable"] = (report["inter_p90"] is None or
                           (report["intra_p10"] is not None and report["intra_p10"] > report["inter_p90"]))
    return report


def enroll_sample(name: str, crop_bgr: np.ndarray, root: Path = PETS_DIR) -> bool:
    d = root / slug(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "name.txt").write_text(name)
    v = feature_print(crop_bgr)
    if v is None:
        return False
    n = len(list(d.glob("*.jpg")))
    cv2.imwrite(str(d / f"{n:02d}.jpg"), crop_bgr)
    np.save(d / f"{n:02d}.npy", v)
    return True


def make_pet_identifier(gallery: "PetGallery"):
    """worker fn: frame with annotations['pets'] -> [(key, name or None, score)]."""
    from argus.recognition.featureprint import crop

    def identify_all(frame):
        out = []
        for key, box in frame.annotations.get("pets", []):
            name, score = gallery.identify(feature_print(crop(frame.image, box)))
            out.append((key, name, score))
        return out
    return identify_all
