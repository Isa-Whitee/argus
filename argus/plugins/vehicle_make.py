"""names the make of tracked cars ("VEH 0126  MERCEDES-BENZ CAR").

the reader is too slow for every car every frame, and a car's make doesn't change anyway.
so it looks at one car at a time and votes. shown once it has 3+ votes and 70%+ of them,
max 12 looks per car, and the least looked at car goes next.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from argus.core.worker import LatestFrameWorker

MAKE_LABELS = {"car", "truck"}      # buses and trains aren't on the list
MIN_SIDE_PX = 60                    # too small to tell
MAX_READS = 12
MIN_VOTES = 3
MIN_VOTE_SHARE = 0.7
READ_INTERVAL_S = 0.5               # each look fights detection for the GPU


@dataclass
class _Job:
    track_id: int
    image: np.ndarray
    t_capture: float


def decide(votes: dict) -> str | None:
    if not votes:
        return None
    make, n = max(votes.items(), key=lambda kv: kv[1])
    return make if n >= MIN_VOTES and n >= MIN_VOTE_SHARE * sum(votes.values()) else None


class VehicleMakePlugin:
    name = "make"

    def __init__(self, reader=None) -> None:
        if reader is None:
            from argus.perception.car_make import MakeReader
            reader = MakeReader()
        self.worker = LatestFrameWorker(lambda job: (job.track_id, reader(job.image)), name="make",
                                        min_interval_s=READ_INTERVAL_S)
        self._busy = False

    def update(self, pipeline, frame, tracks, now) -> None:
        res = self.worker.poll()
        if res is not None:
            self._busy = False
            tid, make = res.value
            t = next((t for t in tracks if t.id == tid), None)
            if t is not None:
                t.attrs["make_reads"] = t.attrs.get("make_reads", 0) + 1
                if make:
                    votes = t.attrs.setdefault("_make_votes", {})
                    votes[make] = votes.get(make, 0) + 1
                t.attrs["make"] = decide(t.attrs.get("_make_votes", {}))
        if self._busy:
            return
        h, w = frame.image.shape[:2]
        best = None
        for t in tracks:
            if t.label not in MAKE_LABELS or not t.confirmed or t.coasting(now):
                continue
            if t.attrs.get("make_reads", 0) >= MAX_READS:
                continue
            x1, y1, x2, y2 = (int(max(0, t.box[0])), int(max(0, t.box[1])), int(min(w, t.box[2])), int(min(h, t.box[3])))
            if min(x2 - x1, y2 - y1) < MIN_SIDE_PX:
                continue
            key = (t.attrs.get("make_reads", 0), -(x2 - x1) * (y2 - y1))
            if best is None or key < best[0]:
                best = (key, t.id, (x1, y1, x2, y2))
        if best is not None:
            _, tid, (x1, y1, x2, y2) = best
            self._busy = True
            self.worker.submit(_Job(tid, frame.image[y1:y2, x1:x2].copy(), frame.t_capture))

    def draw(self, view, pipeline, tracks, t) -> None:
        pass                                # make is drawn as part of the track label

    def section(self, pipeline, tracks):
        named = [f"#{t.id} {t.attrs['make'].upper()}" for t in tracks if t.attrs.get("make")]
        return "Vehicle make", [("MAKES", ", ".join(named[:4]) or "—"),
                                ("MAKE NET", f"{self.worker.times.p50_ms:4.0f} ms  {self.worker.rate.rate:4.1f} Hz")]

    def stop(self) -> None:
        self.worker.stop()
