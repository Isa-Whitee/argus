"""recognizes your album covers with SIFT + RANSAC.

covers are flat so they match at any angle. needing 15+ agreeing points is what keeps false matches rare.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from argus.recognition.gallery import ALBUMS_DIR, load_album_index, save_album_index, slug

COVER_SIZE = 480          # long side of enrolled covers
FRAME_WIDTH = 960         # search width for live frames, speed vs spotting small covers
RATIO = 0.75              # lowe's ratio test
MIN_INLIERS = 15


@dataclass
class AlbumMatch:
    album_id: str
    title: str
    artist: str
    corners: np.ndarray   # 4x2 cover outline in frame pixels
    inliers: int

    @property
    def box(self):
        xs, ys = self.corners[:, 0], self.corners[:, 1]
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _resize_long(img: np.ndarray, side: int) -> tuple[np.ndarray, float]:
    k = side / max(img.shape[:2])
    return cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)), interpolation=cv2.INTER_AREA), k


class AlbumRecognizer:
    def __init__(self, root: Path = ALBUMS_DIR, nfeatures: int = 1200) -> None:
        self.root = root
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.entries: list[dict] = []
        self._kp: list[np.ndarray] = []        # keypoint coords per cover
        self._size: list[tuple[int, int]] = []
        self._owner = np.zeros(0, int)         # descriptor row -> cover index
        self._matcher = None
        self.last_ms = 0.0
        self._lock = threading.Lock()
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self._reload()

    def _reload(self) -> None:
        self.entries = [e for e in load_album_index(self.root) if (self.root / e["image"]).exists()]
        descs, owners, self._kp, self._size = [], [], [], []
        for i, e in enumerate(self.entries):
            img, _ = _resize_long(cv2.imread(str(self.root / e["image"])), COVER_SIZE)
            kp, d = self.sift.detectAndCompute(_gray(img), None)
            self._kp.append(np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32))
            self._size.append((img.shape[1], img.shape[0]))
            if d is not None:
                descs.append(d)
                owners.append(np.full(len(d), i))
        if descs:
            self._desc = np.vstack(descs).astype(np.float32)
            self._owner = np.concatenate(owners)
            self._local = np.concatenate([np.arange(len(o)) for o in owners])  # row -> keypoint in its cover
            self._matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
            self._matcher.add([self._desc])
            self._matcher.train()
        else:
            self._matcher = None

    def __len__(self) -> int:
        return len(self.entries)

    def recognize(self, frame: np.ndarray) -> list[AlbumMatch]:
        with self._lock:
            return self._recognize(frame)

    def _recognize(self, frame: np.ndarray) -> list[AlbumMatch]:
        t0 = time.perf_counter()
        if self._matcher is None:
            return []
        small, k = _resize_long(frame, FRAME_WIDTH) if frame.shape[1] > FRAME_WIDTH else (frame, 1.0)
        kp, d = self.sift.detectAndCompute(_gray(small), None)
        if d is None or len(kp) < MIN_INLIERS:
            return []
        pts = np.float32([p.pt for p in kp])
        pairs = self._matcher.knnMatch(d.astype(np.float32), k=2)
        by_cover: dict[int, list[tuple[int, int]]] = {}
        for m in pairs:
            if len(m) == 2 and m[0].distance < RATIO * m[1].distance:
                row = m[0].trainIdx
                by_cover.setdefault(int(self._owner[row]), []).append((m[0].queryIdx, int(self._local[row])))
        out = []
        for ci, matches in by_cover.items():
            if len(matches) < MIN_INLIERS:
                continue
            src = self._kp[ci][[j for _, j in matches]]
            dst = pts[[i for i, _ in matches]]
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is None or int(mask.sum()) < MIN_INLIERS:
                continue
            w, h = self._size[ci]
            corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None], H)[0] / k
            if not _plausible_quad(corners):
                continue
            e = self.entries[ci]
            out.append(AlbumMatch(e["id"], e["title"], e.get("artist", ""), corners, int(mask.sum())))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return sorted(out, key=lambda m: -m.inliers)


def _plausible_quad(c: np.ndarray) -> bool:
    """throw out junk homographies. outline has to be convex and not tiny or super skewed."""
    if not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(c.astype(np.float32))
    if area < 40 * 40:
        return False
    sides = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    return sides.max() / max(sides.min(), 1e-6) < 6


def find_cover_quad(region: np.ndarray):
    """biggest 4-sided outline in the region (the cover edges), or None."""
    gray = cv2.GaussianBlur(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.3 * region.shape[0] * region.shape[1]
    for c in contours:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            area = cv2.contourArea(approx)
            if area > best_area:
                best, best_area = approx.reshape(4, 2).astype(np.float32), area
    if best is None:
        return None
    # corners in order: tl, tr, br, bl
    s_, d_ = best.sum(1), np.diff(best, axis=1).ravel()
    return np.float32([best[s_.argmin()], best[d_.argmin()], best[s_.argmax()], best[d_.argmax()]])


def enroll_album(cover_bgr: np.ndarray, title: str, artist: str, root: Path = ALBUMS_DIR) -> dict:
    """save a cover with its title/artist, returns the new index entry."""
    root.mkdir(parents=True, exist_ok=True)
    entries = load_album_index(root)
    base = slug(f"{artist} {title}")
    album_id, n = base, 2
    while any(e["id"] == album_id for e in entries):
        album_id, n = f"{base}-{n}", n + 1
    img, _ = _resize_long(cover_bgr, 800)
    cv2.imwrite(str(root / f"{album_id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    entry = {"id": album_id, "title": title, "artist": artist, "image": f"{album_id}.jpg"}
    save_album_index(entries + [entry], root)
    return entry


def cover_quality(cover_bgr: np.ndarray) -> int:
    """sift keypoint count. really plain covers (under ~150) are hard to recognize."""
    img, _ = _resize_long(cover_bgr, COVER_SIZE)
    return len(cv2.SIFT_create(nfeatures=1200).detect(_gray(img), None))
