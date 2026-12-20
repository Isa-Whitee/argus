"""bytetrack style tracker. turns per frame boxes into track ids that stick.

predict each track with the kalman filter, score pairs by IoU, then hungarian matching so crossing objects don't swap ids.
two rounds: confident boxes first, then low confidence ones can keep an existing track going (half hidden car) but never start one.
ids only show up once a track is confirmed and they reset every session, so they're anonymous.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import count

import numpy as np
from scipy.optimize import linear_sum_assignment

from argus.perception.detection import Detection, category_of
from argus.tracking.kalman import KalmanBoxFilter

NOMINAL_FPS = 30.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """pairwise IoU between a (N x 4) and b (M x 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


@dataclass(eq=False)
class Track:
    key: int
    kf: KalmanBoxFilter
    category: str
    first_seen: float
    last_seen: float
    confidence: float
    id: int | None = None                    # public id, set once confirmed
    hits: int = 1
    label_votes: Counter = field(default_factory=Counter)
    trail: deque = field(default_factory=lambda: deque(maxlen=60))   # (t, x, y) ground points
    attrs: dict = field(default_factory=dict)
    tracker_time: float = 0.0

    @property
    def confirmed(self) -> bool:
        return self.id is not None

    @property
    def label(self) -> str:
        """most voted class so far, stops car/truck flicker."""
        return self.label_votes.most_common(1)[0][0]

    @property
    def box(self) -> np.ndarray:
        return self.kf.box

    def coasting(self, now: float | None = None) -> bool:
        """last update didn't see it, so we're showing the prediction."""
        return self.last_seen < self.tracker_time

    def velocity_px_s(self) -> tuple[float, float]:
        vx, vy = self.kf.velocity
        return vx * NOMINAL_FPS, vy * NOMINAL_FPS

    def age(self, now: float) -> float:
        return now - self.first_seen


class ByteTracker:
    def __init__(self, high_thresh: float = 0.35, low_thresh: float = 0.1,
                 match_iou: float = 0.2, low_match_iou: float = 0.5,
                 min_hits: int = 3, max_lost_s: float = 1.0) -> None:
        self.high_thresh, self.low_thresh = high_thresh, low_thresh
        self.match_iou, self.low_match_iou = match_iou, low_match_iou
        self.min_hits, self.max_lost_s = min_hits, max_lost_s
        self.tracks: list[Track] = []
        self._keys = count(1)
        self.total_ids = 0
        self._last_t: float | None = None

    def _match(self, tracks: list[Track], dets: list[Detection], min_iou: float):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        tb = np.array([t.box for t in tracks])
        db = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets])
        cost = 1.0 - iou_matrix(tb, db)
        # a person can't turn into a car
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                if t.category != category_of(d.label):
                    cost[i, j] = 1.0
        rows, cols = linear_sum_assignment(cost)
        matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= 1.0 - min_iou]
        mt = {r for r, _ in matches}
        md = {c for _, c in matches}
        return (matches, [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    def _apply(self, track: Track, det: Detection, now: float) -> None:
        track.kf.update((det.x1, det.y1, det.x2, det.y2))
        track.last_seen = now
        track.confidence = det.confidence
        track.label_votes[det.label] += det.confidence
        track.hits += 1
        if track.id is None and track.hits >= self.min_hits:
            self.total_ids += 1
            track.id = self.total_ids
        x1, y1, x2, y2 = track.box
        track.trail.append((now, (x1 + x2) / 2, y2))   # bottom center is about where it touches the ground

    def update(self, detections: list[Detection], now: float) -> list[Track]:
        dt = 1.0 if self._last_t is None else max((now - self._last_t) * NOMINAL_FPS, 1e-3)
        self._last_t = now
        for t in self.tracks:
            t.kf.predict(dt)

        high = [d for d in detections if d.confidence >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # round 1: confident boxes vs every track
        m1, un_t, un_d = self._match(self.tracks, high, self.match_iou)
        for ti, di in m1:
            self._apply(self.tracks[ti], high[di], now)

        # round 2: weak boxes can rescue confirmed tracks
        remaining = [self.tracks[i] for i in un_t if self.tracks[i].confirmed]
        m2, _, _ = self._match(remaining, low, self.low_match_iou)
        for ti, di in m2:
            self._apply(remaining[ti], low[di], now)

        # only confident boxes start new tracks
        for di in un_d:
            d = high[di]
            t = Track(key=next(self._keys), kf=KalmanBoxFilter((d.x1, d.y1, d.x2, d.y2)),
                      category=category_of(d.label), first_seen=now, last_seen=now,
                      confidence=d.confidence)
            t.label_votes[d.label] += d.confidence
            t.trail.append((now, (d.x1 + d.x2) / 2, d.y2))
            self.tracks.append(t)

        # drop unconfirmed tracks that missed a frame, and lost ones after max_lost_s
        self.tracks = [t for t in self.tracks
                       if (t.last_seen == now) or (t.confirmed and now - t.last_seen <= self.max_lost_s)]
        for t in self.tracks:
            t.tracker_time = now
        return self.visible(now)

    def visible(self, now: float, coast_s: float = 0.5) -> list[Track]:
        """confirmed tracks seen recently, short coasting included so they don't flicker."""
        return [t for t in self.tracks if t.confirmed and now - t.last_seen <= coast_s]
