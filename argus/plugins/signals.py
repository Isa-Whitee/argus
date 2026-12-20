"""text (OCR), traffic lights and a little environment summary.

OCR runs about once a second in the background and sticks each bit of text to the object it's on.
number plates are never read out, and text is never attached to people.
traffic light crops get read every third frame and voted on so glare can't flip them.
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher

import cv2

from argus.analysis.motion import MOVING, STATIONARY
from argus.analysis.traffic import light_state, luminance_level
from argus.core.worker import LatestFrameWorker
from argus.perception.detection import VEHICLE, category_of

TEXT_COLOR = (170, 200, 230)        # soft sand, BGR
TEXT_HOLD_S = 4.0
OCR_INTERVAL_S = 1.0
MIN_TEXT_CONF = 0.5
PLATE_RE = re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9 -]{4,9}$")


def _norm(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def worth_showing(text: str, conf: float) -> bool:
    """skip OCR junk. needs 3+ letters/digits and 2+ letters, so "19)" or "10" don't show."""
    n = _norm(text)
    return conf >= MIN_TEXT_CONF and len(n) >= 3 and sum(c.isalpha() for c in n) >= 2


def _rank(v: dict) -> float:
    return v["conf"] * len(_norm(v["text"]))


def looks_like_plate(text: str) -> bool:
    t = text.upper().strip()
    return bool(PLATE_RE.match(t)) and t.count(" ") <= 1


def _box_area(b) -> float:
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _inside(box, outer) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _vote(votes: dict, label, decay: float = 0.85):
    for k in votes:
        votes[k] *= decay
    if label:
        votes[label] = votes.get(label, 0.0) + 1.0
    if not votes:
        return None
    best, score = max(votes.items(), key=lambda kv: kv[1])
    return best if score >= 1.5 else None


class SignalsPlugin:
    name = "signals"

    def __init__(self, reader=None) -> None:
        if reader is None:
            from argus.perception.apple_text import recognize_text as reader
        self.worker = LatestFrameWorker(lambda f: reader(f.image), name="ocr", min_interval_s=OCR_INTERVAL_S)
        self.texts: dict[str, dict] = {}       # normalized text -> {text, conf, box, seen}
        self._n = 0

    def update(self, pipeline, frame, tracks, now: float) -> None:
        if self.worker.error:
            raise self.worker.error
        self.worker.submit(frame)
        res = self.worker.poll()
        objects = list(tracks) + list(pipeline.extra_tracks)
        # raw detections too, a brand new car isn't a track yet but its plate still can't be read
        vehicles = [t.box for t in tracks if t.category == VEHICLE] + \
                   [(d.x1, d.y1, d.x2, d.y2) for d in pipeline.detections
                    if category_of(d.label) == VEHICLE and d.confidence >= 0.25]
        if res is not None:
            for text, conf, box in res.value:
                if not worth_showing(text, conf):
                    continue
                if looks_like_plate(text) and any(_inside(box, v) for v in vehicles):
                    continue                    # never read number plates
                # text goes on things, never people (name badges would be getting close to ID).
                # smallest box wins, so a sign on a pole goes to the sign not the pole
                hosts = [t for t in objects if t.category != "person" and _inside(box, t.box)]
                host = min(hosts, key=lambda t: _box_area(t.box)) if hosts else None
                key = _norm(text)
                # same sign read a bit differently each time, replace it instead of piling up copies
                prev = self.texts.get(key)
                for k in list(self.texts):
                    if k != key and SequenceMatcher(None, k, key).ratio() >= 0.75:
                        prev = prev or self.texts[k]
                        del self.texts[k]
                # stable = read twice in about the same spot. when the camera pans, a one-off read
                # gets left behind where the sign used to be
                stable = prev is not None and _iou(prev["box"], box) >= 0.3
                self.texts[key] = {"text": text, "conf": conf, "box": box, "seen": res.t_capture,
                                           "stable": stable,
                                           "host": host.id if host is not None else None,
                                           "host_obj": host}
        # forget old text, and anything plate-like that turns out to be on a vehicle
        self.texts = {k: v for k, v in self.texts.items() if now - v["seen"] <= TEXT_HOLD_S
                      and not (looks_like_plate(v["text"]) and any(_inside(v["box"], b) for b in vehicles))}
        live = {id(t) for t in objects}
        for v in self.texts.values():           # re-host text whose object wasn't tracked yet or got lost
            if v.get("host_obj") is None or id(v["host_obj"]) not in live:
                hosts = [t for t in objects if t.category != "person" and _inside(v["box"], t.box)]
                v["host_obj"] = min(hosts, key=lambda t: _box_area(t.box)) if hosts else None
                v["host"] = v["host_obj"].id if v["host_obj"] is not None else None
        for t in objects:
            on = [v for v in self.texts.values() if v.get("host_obj") is t]
            if on:
                t.attrs["text"] = max(on, key=_rank)["text"]
            else:
                t.attrs.pop("text", None)
        self._n += 1
        if self._n % 3 == 0:
            h, w = frame.image.shape[:2]
            for t in tracks:
                if t.label != "traffic light" or t.coasting(now):
                    continue
                x1, y1, x2, y2 = (int(max(0, v)) for v in t.box)
                state = light_state(frame.image[y1:min(h, y2), x1:min(w, x2)])
                # forgets faster than posture since light_state already says None when unsure
                new = _vote(t.attrs.setdefault("_light_votes", {}), state, decay=0.6)
                if new != t.attrs.get("light"):
                    t.attrs["light_since"] = now
                t.attrs["light"] = new

    def draw(self, view, pipeline, tracks, t_capture: float) -> None:
        """text that isn't on any object gets its own thin box."""
        scale = max(view.shape[1] / 1280, 0.75)
        hosted = {id(v) for v in self.texts.values() if v["host"] is not None}
        for v in self.texts.values():
            if id(v) in hosted:
                continue
            x1, y1, x2, y2 = (int(c) for c in v["box"])
            cv2.rectangle(view, (x1, y1), (x2, y2), TEXT_COLOR, 1, cv2.LINE_AA)
            cv2.putText(view, f'"{v["text"][:40]}"', (x1, max(12, y1 - int(4 * scale))),
                        cv2.FONT_HERSHEY_PLAIN, 0.9 * scale, TEXT_COLOR, 1, cv2.LINE_AA)

    def section(self, pipeline, tracks):
        recent = sorted(self.texts.values(), key=_rank, reverse=True)[:3]
        lights = [f"#{t.id} {t.attrs['light'].upper()}" for t in tracks
                  if t.label == "traffic light" and t.attrs.get("light")]
        signs = [f"#{t.id} {t.label.upper()}" for t in tracks if t.label in ("stop sign", "parking meter")]
        return ("Text · signals", [
            ("TEXT", " · ".join(f'"{v["text"][:24]}"' for v in recent) or "—"),
            ("LIGHTS", ", ".join(lights) or "—"),
            ("SIGNS", ", ".join(signs) or "—"),
            ("OCR", f"{self.worker.times.p50_ms:4.0f} ms  every {OCR_INTERVAL_S:.0f} s"),
        ])

    def stop(self) -> None:
        self.worker.stop()


class EnvironmentPlugin:
    name = "environment"

    def __init__(self, every_n: int = 10) -> None:
        self.every_n, self._n = every_n, 0
        self.level, self.luma = "—", 0.0
        self.since = time.perf_counter()

    def update(self, pipeline, frame, tracks, now: float) -> None:
        if self._n % self.every_n == 0:
            self.level, self.luma = luminance_level(frame.image)
        self._n += 1

    def draw(self, view, pipeline, tracks, t_capture: float) -> None:
        pass

    def section(self, pipeline, tracks):
        by_cat: dict[str, int] = {}
        vehicles: dict[str, int] = {}
        moving = still = 0
        for t in tracks:
            if t.attrs.get("on_cover"):
                continue
            by_cat[t.category] = by_cat.get(t.category, 0) + 1
            if t.category == "vehicle":
                vehicles[t.label] = vehicles.get(t.label, 0) + 1
            m = t.attrs.get("motion")
            moving += m == MOVING
            still += m == STATIONARY
        return ("Environment", [
            ("LIGHT", f"{self.level}  (luma {self.luma:.0f})"),
            ("COUNTS", "  ".join(f"{k.upper()} {v}" for k, v in sorted(by_cat.items())) or "—"),
            ("VEHICLES", "  ".join(f"{k.upper()} {v}" for k, v in sorted(vehicles.items())) or "—"),
            ("MOTION", f"{moving} MOVING  ·  {still} STOPPED"),
            ("OBJECTS", f"{len(pipeline.extra_tracks)} OPEN-VOCAB  ·  {len(pipeline.albums)} ALBUMS"),
        ])

    def stop(self) -> None:
        pass
