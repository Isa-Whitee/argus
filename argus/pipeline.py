"""the main loop: detect, track, analyze. decides what runs on each frame.

slow stuff like color only gets re-checked every few frames and voted on, keeps it at 30 fps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from argus.analysis.color import dominant_color
from argus.analysis.distance import Calibration, estimate_distance, load_calibration
from argus.analysis.motion import MotionClassifier
from argus.core.frame import Frame
from argus.core.metrics import LatencyStats
from argus.perception.detection import VEHICLE
from argus.analysis.scene import SceneModel
from argus.perception.detection import Detection
from argus.tracking.tracker import ByteTracker, Track, iou_matrix

MAX_EXTRA_OBJECTS = 15       # cap on open-vocab-only boxes so the hud stays readable
MIN_EXTRA_AREA_FRAC = 0.001  # skip specks under 0.1% of the frame
MIN_EXTRA_CONF = 0.30


def _containment(inner, outer) -> float:
    """how much of `inner` sits inside `outer` (1.0 = fully inside)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
    area = max(inner[2] - inner[0], 0) * max(inner[3] - inner[1], 0)
    return inter / area if area > 0 else 0.0


def _vote(store: dict, key: str, weight: float, decay: float = 0.85) -> str:
    """decaying vote, returns whoever is winning."""
    for k in store:
        store[k] *= decay
    store[key] = store.get(key, 0.0) + weight
    return max(store, key=store.get)


@dataclass
class StageTimes:
    detect: LatencyStats = field(default_factory=LatencyStats)
    track: LatencyStats = field(default_factory=LatencyStats)
    analyze: LatencyStats = field(default_factory=LatencyStats)


class Pipeline:
    def __init__(self, detector, display_conf: float = 0.35, calibration: Calibration | None = None,
                 color_every: int = 5, distance_smoothing: float = 0.2, open_vocab=None,
                 scene_worker=None, album_worker=None, pet_worker=None, claude=None,
                 plugins=()) -> None:
        self.detector = detector
        # plugins get update() each frame, draw() for the view, section() for the hud
        self.plugins = list(plugins)
        self.plugin_times: dict[str, LatencyStats] = {}
        self.claude = claude                             # opt-in, None unless turned on
        self.ai_objects: list[tuple] = []                # stuff only claude saw
        self.ai_summary = ""
        self.ai_t = -1e9
        self.album_worker = album_worker
        self.pet_worker = pet_worker
        self.albums: dict[str, tuple] = {}               # album_id -> (match, last seen)
        self.open_vocab = open_vocab
        self.scene_worker = scene_worker
        self.scene = SceneModel()
        # things only open-vocab can name get their own tracker, updated when its slower results land
        self.extra_tracker = ByteTracker(high_thresh=MIN_EXTRA_CONF, low_thresh=0.2,
                                         min_hits=2, max_lost_s=1.5)
        self.extra_tracks: list[Track] = []
        # bytetrack wants the low-conf boxes too, so detect low and let the tracker split them
        self.detector.conf = min(detector.conf, 0.1)
        self.tracker = ByteTracker(high_thresh=display_conf, low_thresh=0.1)
        self.motion = MotionClassifier()
        self.calibration = calibration or load_calibration()
        self.color_every = color_every
        self.alpha = distance_smoothing
        self.times = StageTimes()
        self.detections = []
        self._n = 0

    def process(self, frame: Frame, now: float | None = None) -> list[Track]:
        now = frame.t_capture if now is None else now
        t0 = time.perf_counter()
        self.detections = self.detector.detect(frame.image)
        t1 = time.perf_counter()
        tracks = self.tracker.update(self.detections, now)
        if self.open_vocab is not None:
            if self.open_vocab.error:
                raise self.open_vocab.error
            self.open_vocab.submit(frame)            # never blocks, worker just takes the newest
            result = self.open_vocab.poll()
            if result is not None:
                self._merge_open(result, frame)
        self._run_personal(frame, tracks, now)
        if self.claude is not None:
            self._run_claude(frame, tracks, now)
        for plugin in self.plugins:
            tp = time.perf_counter()
            plugin.update(self, frame, tracks, now)
            self.plugin_times.setdefault(plugin.name, LatencyStats()).add(time.perf_counter() - tp)
        if self.scene_worker is not None:
            if self.scene_worker.error:
                raise self.scene_worker.error
            self.scene_worker.submit(frame)
            res = self.scene_worker.poll()
            if res is not None:
                self.scene.update_classifications(res.value, res.t_capture)
        t2 = time.perf_counter()
        for tr in tracks:
            self._analyze(tr, frame, now)
        t3 = time.perf_counter()
        self.times.detect.add(t1 - t0)
        self.times.track.add(t2 - t1)
        self.times.analyze.add(t3 - t2)
        self._n += 1
        return tracks

    # used by the renderer, the hud and shutdown
    @property
    def extra_layers(self):
        return [p.draw for p in self.plugins]

    @property
    def hud_sections(self):
        return [p.section for p in self.plugins]

    @property
    def workers(self):
        return self.plugins

    ALBUM_HOLD_S = 1.0       # keep a cover up this long after the last match
    AI_OBJECT_HOLD_S = 12.0  # claude-only boxes don't follow the object, so drop them after a bit

    def claude_refs(self, tracks: list[Track]) -> list[tuple[str, str, tuple]]:
        """what the local models see right now, as T<id> (main tracker) / E<id> (open-vocab)."""
        refs = [(f"T{t.id}", t.label, t.box) for t in tracks if t.confirmed and not t.attrs.get("on_cover")]
        return refs + [(f"E{t.id}", t.label, t.box) for t in self.extra_tracks]

    def ask_claude(self, frame: Frame, tracks: list[Track]) -> bool:
        """the `c` key. ask claude now (still capped by the budget)."""
        if self.claude is None:
            return False
        return self.claude.request(frame.image, self.claude_refs(tracks), frame.t_capture, force=True)

    def _run_claude(self, frame: Frame, tracks: list[Track], now: float) -> None:
        self.claude.request(frame.image, self.claude_refs(tracks), frame.t_capture)
        for look in self.claude.poll():
            if look.error:
                continue
            by_ref = {f"T{t.id}": t for t in tracks} | {f"E{t.id}": t for t in self.extra_tracks}
            for ref, (name, desc) in look.named.items():
                t = by_ref.get(ref)
                if t is not None and t.category != "person":   # people stay "person", never named
                    t.attrs["ai_name"], t.attrs["ai_desc"] = name, desc
                elif t is not None:
                    t.attrs["ai_desc"] = desc
            self.ai_objects = look.new_objects
            self.ai_summary, self.ai_t = look.summary, look.t_capture
            for m in look.albums:   # show now, the local matcher takes over in a sec
                self.albums[m.album_id] = (m, now + 2.0)
        if now - self.ai_t > self.AI_OBJECT_HOLD_S:
            self.ai_objects = []

    def _run_personal(self, frame: Frame, tracks: list[Track], now: float) -> None:
        if self.album_worker is not None:
            if self.album_worker.error:
                raise self.album_worker.error
            self.album_worker.submit(frame)
            res = self.album_worker.poll()
            if res is not None:
                for m in res.value:
                    self.albums[m.album_id] = (m, res.t_capture)
            self.albums = {k: v for k, v in self.albums.items() if now - v[1] <= self.ALBUM_HOLD_S}
            # a person printed on an album cover isn't someone in the room
            for t in tracks:
                t.attrs["on_cover"] = any(_containment(t.box, m.box) >= 0.8 for m, _ in self.albums.values())

        if self.pet_worker is not None:
            if self.pet_worker.error:
                raise self.pet_worker.error
            pets = [(t.key, tuple(t.box)) for t in tracks
                    if t.label in ("cat", "dog") and not t.coasting()]
            if pets:
                self.pet_worker.submit(Frame(frame.image, frame.index, frame.t_capture,
                                             frame.source_name, {"pets": pets}))
            res = self.pet_worker.poll()
            if res is not None:
                by_key = {t.key: t for t in self.tracker.tracks}
                for key, name, score in res.value:
                    t = by_key.get(key)
                    if t is None:
                        continue
                    votes = t.attrs.setdefault("_name_votes", {})
                    leader = _vote(votes, name or "?", max(score, 0.1), decay=0.8)
                    t.attrs["name"] = None if leader == "?" else leader
                    t.attrs["name_score"] = score

    def _merge_open(self, result, frame: Frame) -> None:
        """merge an open-vocab result in. overlaps a track = better name, mostly inside one = a part, else a new object."""
        detections = result.value
        self.scene.update(detections, result.t_capture)
        objs = [d for d in detections if d.role == "object"]
        tracks = [t for t in self.tracker.tracks if t.confirmed]
        if objs and tracks:
            iou = iou_matrix(np.array([d.box for d in objs]), np.array([t.box for t in tracks]))
        else:
            iou = np.zeros((len(objs), len(tracks)))

        extras = []
        frame_area = frame.width * frame.height
        covers = [m.box for m, _ in self.albums.values()]
        for i, d in enumerate(objs):
            if any(_containment(d.box, c) >= 0.8 for c in covers):
                continue      # it's printed on an album cover
            j = int(iou[i].argmax()) if len(tracks) else -1
            if j >= 0 and iou[i, j] >= 0.5:
                a = tracks[j].attrs
                # no detail labels on people. we say what's visible, not who someone is
                if d.label != tracks[j].label and tracks[j].category != "person":
                    a["detail"] = _vote(a.setdefault("_detail_votes", {}), d.label, d.confidence)
                if d.colors:
                    a["colors"] = d.colors
                continue
            parent = None
            for t in tracks:
                tb = t.box
                if _containment(d.box, tb) >= 0.85 and d.area < 0.5 * (tb[2] - tb[0]) * (tb[3] - tb[1]):
                    parent = t
                    break
            if parent is not None:
                _vote(parent.attrs.setdefault("_part_votes", {}), d.label, d.confidence)
                votes = parent.attrs["_part_votes"]
                parent.attrs["parts"] = [k for k, v in sorted(votes.items(), key=lambda kv: -kv[1])
                                         if v >= 0.5][:3]
                continue
            if d.confidence >= MIN_EXTRA_CONF and d.area >= MIN_EXTRA_AREA_FRAC * frame_area:
                extras.append(d)

        extras = sorted(extras, key=lambda d: -d.confidence)[:MAX_EXTRA_OBJECTS]
        dets = [Detection(*d.box, d.confidence, -1, d.label) for d in extras]
        self.extra_tracks = self.extra_tracker.update(dets, result.t_capture)
        if extras and self.extra_tracks:
            m = iou_matrix(np.array([t.box for t in self.extra_tracks]), np.array([d.box for d in extras]))
            for ti, t in enumerate(self.extra_tracks):
                j = int(m[ti].argmax())
                if m[ti, j] >= 0.5 and extras[j].colors:
                    t.attrs["colors"] = extras[j].colors

    def _analyze(self, tr: Track, frame: Frame, now: float) -> None:
        a = tr.attrs
        self.motion.update(tr, now)
        if tr.coasting(now):
            return   # box is just a guess right now, don't sample pixels from it
        box = tuple(tr.box)

        d = estimate_distance(tr.label, box, (frame.width, frame.height), self.calibration)
        if d is not None:
            prev = a.get("distance_m")
            a["distance_m"] = d if prev is None else self.alpha * d + (1 - self.alpha) * prev

        if tr.category == VEHICLE and (self._n + tr.key) % self.color_every == 0:
            # + tr.key spreads tracks across different frames
            res = dominant_color(frame.image, box)
            if res is not None:
                votes = a.setdefault("_color_votes", {})
                for k in votes:
                    votes[k] *= 0.9
                name, frac = res
                votes[name] = votes.get(name, 0.0) + frac
                a["color"] = max(votes, key=votes.get)
