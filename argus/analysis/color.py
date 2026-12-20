"""guesses a car's color from its pixels.

uses HSV not RGB, since shadow vs sun mostly changes V (brightness) and the hue H stays put.
very dark -> black, low saturation -> white/silver/gray, otherwise name the hue band.
if the whole scene is tinted (rain, dusk) and the car comes out that same tint, don't trust it.
"""

from __future__ import annotations

import cv2
import numpy as np

NAMES = ("black", "white", "silver", "gray", "red", "orange", "brown", "yellow", "green", "blue", "purple",
         "beige", "pink")


def body_region(img: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = (int(v) for v in box)
    H, W = img.shape[:2]
    w, h = x2 - x1, y2 - y1
    if w < 24 or h < 16:
        return None
    # middle of the car, doors and bumper. skips windows, tires and road
    rx1, rx2 = x1 + int(0.2 * w), x2 - int(0.2 * w)
    ry1, ry2 = y1 + int(0.4 * h), y1 + int(0.8 * h)
    rx1, ry1, rx2, ry2 = max(rx1, 0), max(ry1, 0), min(rx2, W), min(ry2, H)
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return None
    return img[ry1:ry2, rx1:rx2]


def classify_pixels(hsv: np.ndarray) -> np.ndarray:
    """N x 3 HSV pixels -> indices into NAMES."""
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    out = np.full(len(h), NAMES.index("gray"))
    gray = s < 45
    out[gray & (v >= 185)] = NAMES.index("white")
    out[gray & (v >= 115) & (v < 185)] = NAMES.index("silver")
    hue_ok = ~gray
    bands = [((h < 8) | (h >= 165), "red"), ((h >= 8) & (h < 20), "orange"), ((h >= 20) & (h < 35), "yellow"),
             ((h >= 35) & (h < 85), "green"), ((h >= 85) & (h < 130), "blue"), ((h >= 130) & (h < 165), "purple")]
    for mask, name in bands:
        out[hue_ok & mask] = NAMES.index(name)
    brownish = hue_ok & (h >= 5) & (h < 25) & (v < 130) & (s < 170)
    out[brownish] = NAMES.index("brown")
    out[hue_ok & (h >= 8) & (h < 30) & (s < 110) & (v >= 150)] = NAMES.index("beige")
    out[hue_ok & ((h >= 150) | (h < 8)) & (s < 140) & (v >= 170)] = NAMES.index("pink")
    out[v < 50] = NAMES.index("black")
    return out


CAST_MIN_SATURATION = 30
HUE_NAMES = ("red", "orange", "yellow", "green", "blue", "purple")


def scene_cast(img: np.ndarray, exclude=None) -> str | None:
    """the tint over the whole frame ("blue" in rain or at dusk), or None.

    leaves out the car's own box so a big blue car doesn't count as blue light.
    """
    sy, sx = max(img.shape[0] // 36, 1), max(img.shape[1] // 64, 1)
    small = img[::sy, ::sx]
    keep = np.ones(small.shape[:2], bool)
    if exclude is not None:
        x1, y1, x2, y2 = (int(v) for v in exclude)
        keep[max(y1 // sy, 0):max(y2 // sy + 1, 0), max(x1 // sx, 0):max(x2 // sx + 1, 0)] = False
    px = small[keep].astype(float)
    v = px.max(axis=1)
    px = px[(v > 50) & (v < 235)]                 # skip pure black and blown out
    if len(px) < 50:
        return None
    mean = np.uint8([[px.mean(axis=0)]])
    hsv = cv2.cvtColor(mean, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    if hsv[0, 1] < CAST_MIN_SATURATION:
        return None
    name = NAMES[int(classify_pixels(hsv)[0])]
    return name if name in HUE_NAMES else None


def dominant_color(img: np.ndarray, box) -> tuple[str, float] | None:
    region = body_region(img, box)
    if region is None:
        return None
    small = cv2.resize(region, (32, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    if hsv[:, 2].mean() < 45:
        return None   # too dark (night)
    names = classify_pixels(hsv)
    counts = np.bincount(names, minlength=len(NAMES))
    i = int(counts.argmax())
    share = float(counts[i] / counts.sum())
    if NAMES[i] in HUE_NAMES and NAMES[i] == scene_cast(img, exclude=box):
        # car is the same color as the light, so it's probably a white car picking up the tint
        px = hsv[names == i]
        if np.median(px[:, 2]) >= 140 and np.median(px[:, 1]) < 120:
            return "white", share
        return None
    return NAMES[i], share


def colors_in_mask(img: np.ndarray, box, polygon=None, max_side: int = 48) -> list[tuple[str, float]]:
    """up to two main colors inside the object's mask (or box), like [("black", 0.62), ("white", 0.31)]."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return []
    crop = img[y1:y2, x1:x2]
    k = max_side / max(crop.shape[:2])
    if k < 1:   # 48 px is plenty for color and way less work
        crop = cv2.resize(crop, (max(int(crop.shape[1] * k), 1), max(int(crop.shape[0] * k), 1)),
                          interpolation=cv2.INTER_AREA)
    else:
        k = 1.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if polygon is not None and len(polygon) >= 3:
        mask = np.zeros(crop.shape[:2], np.uint8)
        pts = ((np.asarray(polygon, np.float32) - [x1, y1]) * k).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        px = hsv[mask.astype(bool)]
    else:
        px = hsv.reshape(-1, 3)
    if len(px) < 12 or px[:, 2].mean() < 40:
        return []
    counts = np.bincount(classify_pixels(px), minlength=len(NAMES))
    order = np.argsort(counts)[::-1]
    total = counts.sum()
    out = [(NAMES[order[0]], counts[order[0]] / total)]
    if counts[order[1]] / total >= 0.25:        # two-tone
        out.append((NAMES[order[1]], counts[order[1]] / total))
    return [(n, float(f)) for n, f in out]
