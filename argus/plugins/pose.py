"""skeletons, posture and gestures on tracked people.

pose model only runs while someone's being tracked. skeletons get matched to people by IoU
and labels are voted over time so one weird frame doesn't flip sitting to standing.
"""

from __future__ import annotations

import cv2
import numpy as np

from argus.analysis.posture import MIN_CONF, SKELETON, classify_posture, gestures
from argus.core.worker import LatestFrameWorker
from argus.tracking.tracker import iou_matrix

POSE_COLOR = (200, 200, 120)     # muted cyan, BGR
MATCH_IOU = 0.3
SKELETON_MAX_AGE_S = 0.5         # don't draw an old skeleton on someone who moved


def _vote(votes: dict, label: str | None, decay: float = 0.85) -> str | None:
    for k in votes:
        votes[k] *= decay
    if label:
        votes[label] = votes.get(label, 0.0) + 1.0
    if not votes:
        return None
    best, score = max(votes.items(), key=lambda kv: kv[1])
    return best if score >= 1.5 else None


class PosePlugin:
    name = "pose"

    def __init__(self, estimator) -> None:
        self.worker = LatestFrameWorker(lambda f: estimator.detect(f.image), name="pose")
        self.counts: dict[str, int] = {}

    def update(self, pipeline, frame, tracks, now: float) -> None:
        people = [t for t in tracks if t.category == "person" and not t.attrs.get("on_cover")]
        if self.worker.error:
            raise self.worker.error
        if people:
            self.worker.submit(frame)
        res = self.worker.poll()
        if res is None or not people:
            return
        dets = res.value
        if not dets:
            return
        m = iou_matrix(np.array([t.box for t in people]), np.array([d.box for d in dets]))
        for i, t in enumerate(people):
            j = int(m[i].argmax())
            if m[i, j] < MATCH_IOU:
                continue
            k = dets[j].keypoints
            a = t.attrs
            a["keypoints"], a["kp_time"] = k, res.t_capture
            a["posture"] = _vote(a.setdefault("_posture_votes", {}), classify_posture(k))
            g_votes = a.setdefault("_gesture_votes", {})
            for g in g_votes:
                g_votes[g] *= 0.7
            for g in gestures(k):
                g_votes[g] = g_votes.get(g, 0.0) + 1.0
            a["gestures"] = [g for g, v in g_votes.items() if v >= 1.2]

    def draw(self, view, pipeline, tracks, t_capture: float) -> None:
        scale = max(view.shape[1] / 1280, 0.75)
        thick = max(int(round(1.5 * scale)), 1)
        for t in tracks:
            a = t.attrs
            k = a.get("keypoints")
            if k is None or t_capture - a.get("kp_time", -1e9) > SKELETON_MAX_AGE_S or a.get("on_cover"):
                continue
            for i, j in SKELETON:
                if k[i, 2] >= MIN_CONF and k[j, 2] >= MIN_CONF:
                    cv2.line(view, (int(k[i, 0]), int(k[i, 1])), (int(k[j, 0]), int(k[j, 1])),
                             POSE_COLOR, thick, cv2.LINE_AA)
            for x, y, c in k[5:]:              # body only, no face points
                if c >= MIN_CONF:
                    cv2.circle(view, (int(x), int(y)), thick + 1, POSE_COLOR, -1, cv2.LINE_AA)
            g = a.get("gestures")
            if g:
                # under the box so it doesn't fight the main label
                x1, y2 = int(t.box[0]), int(t.box[3])
                cv2.putText(view, " · ".join(g).upper(), (x1, y2 + int(16 * scale)),
                            cv2.FONT_HERSHEY_PLAIN, 0.95 * scale, POSE_COLOR, 1, cv2.LINE_AA)

    def section(self, pipeline, tracks):
        people = [t for t in tracks if t.category == "person" and not t.attrs.get("on_cover")]
        counts: dict[str, int] = {}
        for t in people:
            p = t.attrs.get("posture") or "unknown"
            counts[p] = counts.get(p, 0) + 1
        gest = sorted({f"#{t.id} {g}" for t in people for g in t.attrs.get("gestures", [])})
        return ("People · pose", [
            ("PEOPLE", str(len(people))),
            ("POSTURE", "  ".join(f"{k.upper()} {v}" for k, v in sorted(counts.items())) or "—"),
            ("GESTURE", ", ".join(g.upper() for g in gest) or "—"),
            ("POSE NET", f"{self.worker.times.p50_ms:4.0f} ms  {self.worker.rate.rate:4.1f} Hz"),
        ])

    def stop(self) -> None:
        self.worker.stop()
