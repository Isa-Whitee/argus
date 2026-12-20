"""posture and gestures from the 17 COCO body keypoints.

just geometry, no learned classifier. angle at joint B: theta = arccos((A-B).(C-B) / (|A-B||C-B|)).
lengths are compared to the person's own torso so it works at any distance.
no faces, emotions, identity or weight on purpose.
"""

from __future__ import annotations

import numpy as np

NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 11, 12, 13, 14, 15, 16

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

MIN_CONF = 0.4


def angle(a, b, c) -> float:
    """angle ABC in degrees."""
    v1, v2 = np.asarray(a[:2], float) - b[:2], np.asarray(c[:2], float) - b[:2]
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1.0, 1.0))))


def _ok(k, *idx) -> bool:
    return all(k[i, 2] >= MIN_CONF for i in idx)


def _mid(k, i, j):
    return (k[i, :2] + k[j, :2]) / 2


def torso(k):
    """(shoulder mid, hip mid, length) or None."""
    if not _ok(k, L_SH, R_SH, L_HIP, R_HIP):
        return None
    s, h = _mid(k, L_SH, R_SH), _mid(k, L_HIP, R_HIP)
    return s, h, float(np.linalg.norm(s - h))


def torso_tilt(k) -> float | None:
    """degrees from vertical. 0 upright, 90 lying flat."""
    t = torso(k)
    if t is None or t[2] < 1:
        return None
    v = t[0] - t[1]
    return float(np.degrees(np.arccos(np.clip(-v[1] / np.linalg.norm(v), -1, 1))))


def _leg(k, hip, knee, ankle):
    """(knee angle, thigh angle from vertical) or None."""
    if not _ok(k, hip, knee, ankle):
        return None
    thigh = k[knee, :2] - k[hip, :2]
    thigh_v = float(np.degrees(np.arccos(np.clip(thigh[1] / (np.linalg.norm(thigh) + 1e-6), -1, 1))))
    return angle(k[hip], k[knee], k[ankle]), thigh_v


def classify_posture(k: np.ndarray) -> str | None:
    tilt = torso_tilt(k)
    if tilt is None:
        return None
    if tilt > 60:
        return "lying"
    legs = [l for l in (_leg(k, L_HIP, L_KN, L_AN), _leg(k, R_HIP, R_KN, R_AN)) if l]
    if not legs:
        return None
    knee = float(np.mean([l[0] for l in legs]))
    thigh = float(np.mean([l[1] for l in legs]))
    _, hip_mid, tl = torso(k)
    ankle_y = np.mean([k[a, 1] for a in (L_AN, R_AN) if k[a, 2] >= MIN_CONF])
    hip_to_ankle = (ankle_y - hip_mid[1]) / tl        # in torso lengths
    if knee > 150 and thigh < 30:
        return "standing"
    if knee < 110 and hip_to_ankle < 0.75:
        return "crouching"                            # hips down near the feet
    if thigh > 45:
        return "sitting"                              # thighs out, hips still high
    return "standing" if knee > 135 else None


def gestures(k: np.ndarray) -> list[str]:
    t = torso(k)
    if t is None:
        return []
    out = []
    raised = []
    for sh, el, wr, side in ((L_SH, L_EL, L_WR, "left"), (R_SH, R_EL, R_WR, "right")):
        if _ok(k, sh, wr) and k[wr, 1] < k[sh, 1] - 0.25 * t[2]:
            raised.append(side)
        elif _ok(k, sh, el, wr):
            arm = k[wr, :2] - k[sh, :2]
            straight = angle(k[sh], k[el], k[wr]) > 150
            level = abs(np.degrees(np.arctan2(-arm[1], abs(arm[0])))) < 25
            if straight and level and np.linalg.norm(arm) > 0.8 * t[2]:
                # left/right as the viewer sees it
                out.append("pointing " + ("left" if arm[0] < 0 else "right"))
    if len(raised) == 2:
        out.insert(0, "both hands raised")
    elif raised:
        out.insert(0, "hand raised")
    return out
