"""reads traffic lights.

looks for a small glowing blob way brighter than the rest of the box, not just bright color,
since toronto paints its lights yellow. color comes from the blob plus the halo around it
(the core is often blown out white). yellow needs a bigger rounder blob since paint is the look-alike.
unsure -> None. it's just a color reading, don't drive by it.
"""

from __future__ import annotations

import cv2
import numpy as np

HUES = {"red": lambda h: (h <= 10) | (h >= 165),
        "yellow": lambda h: (h >= 15) & (h <= 35),
        "green": lambda h: (h >= 45) & (h <= 100)}


def light_state(crop_bgr: np.ndarray) -> str | None:
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 6:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., k].astype(int) for k in range(3))
    area = v.size
    vmax = int(np.percentile(v, 99.5))
    if vmax < 200:
        return None                                        # nothing lit
    core = (v >= max(200, vmax - 30)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    best = None
    for k in range(1, n):
        _x, _y, w, hh, a = stats[k]
        fill = a / float(w * hh)
        if a < 4 or not (0.004 <= a / area <= 0.25) or not (0.4 <= w / max(hh, 1) <= 2.5) or fill < 0.35:
            continue
        if best is None or a > best[0]:
            best = (a, k, w, hh, fill)
    if best is None:
        return None
    a, k, w, hh, fill = best
    blob = lab == k
    if v[blob].mean() - np.median(v[~blob]) < 60:
        return None                                        # not brighter than around it
    if ((s >= 100) & (v >= 150)).mean() >= 0.35 and s[blob].mean() >= 120:
        return None                                        # colored surface, like an orange sign
    r = max(2, int(0.6 * max(w, hh)))
    ring = cv2.dilate(blob.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    zone = (ring == 1) & (s >= 70) & (v >= 110)
    if zone.sum() < max(4, 0.3 * a):
        return None                                        # white glare, no colored halo
    weight = (s[zone] * v[zone]).astype(float)
    score = {c: weight[f(h[zone])].sum() for c, f in HUES.items()}
    color = max(score, key=score.get)
    if score[color] < 0.6 * weight.sum():
        return None
    if color == "yellow" and (a / area < 0.02 or fill < 0.5):
        return None                                        # could be yellow paint
    return color


def luminance_level(img_bgr: np.ndarray) -> tuple[str, float]:
    """('BRIGHT'|'NORMAL'|'DIM'|'DARK', mean brightness 0-255)."""
    small = cv2.resize(img_bgr, (64, 36), interpolation=cv2.INTER_AREA)
    y = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
    level = "BRIGHT" if y > 140 else "NORMAL" if y > 80 else "DIM" if y > 35 else "DARK"
    return level, y
