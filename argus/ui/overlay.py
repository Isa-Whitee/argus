"""draws boxes as thin corner brackets instead of chunky opencv rectangles.

everything scales with frame width so it looks the same at 720p or 4k.
"""

from __future__ import annotations

import cv2
import numpy as np

from argus.perception.detection import ANIMAL, OBJECT, PERSON, TRAFFIC, VEHICLE, Detection

FONT = cv2.FONT_HERSHEY_PLAIN

# muted colors (BGR), so it doesn't look like a video game
CATEGORY_COLORS = {
    VEHICLE: (235, 235, 235),
    PERSON: (170, 220, 255),
    TRAFFIC: (150, 230, 170),
    ANIMAL: (230, 200, 150),
    OBJECT: (180, 180, 180),
}


SHADOW = (20, 20, 20)


def _brackets(img, x1, y1, x2, y2, color, thickness, frac=0.18):
    lx = max(int((x2 - x1) * frac), 6)
    ly = max(int((y2 - y1) * frac), 6)
    corners = ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1))
    # dark line underneath first so it stays readable on bright sky and dark road
    for col, th in ((SHADOW, thickness + 2), (color, thickness)):
        for (cx, cy, dx, dy) in corners:
            cv2.line(img, (cx, cy), (cx + dx * lx, cy), col, th, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * ly), col, th, cv2.LINE_AA)


def draw_detections(img: np.ndarray, detections: list[Detection]) -> None:
    scale = max(img.shape[1] / 1280, 0.75)
    thick = max(int(round(2 * scale)), 2)
    for d in detections:
        color = CATEGORY_COLORS.get(d.category, CATEGORY_COLORS[OBJECT])
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
        # faint full outline blended in
        roi_y1, roi_y2 = max(y1, 0), min(y2 + 1, img.shape[0])
        roi_x1, roi_x2 = max(x1, 0), min(x2 + 1, img.shape[1])
        if roi_x2 > roi_x1 and roi_y2 > roi_y1:
            roi = img[roi_y1:roi_y2, roi_x1:roi_x2]
            outline = roi.copy()
            cv2.rectangle(outline, (x1 - roi_x1, y1 - roi_y1), (x2 - roi_x1, y2 - roi_y1), color, 1, cv2.LINE_AA)
            cv2.addWeighted(outline, 0.5, roi, 0.5, 0, dst=roi)
        _brackets(img, x1, y1, x2, y2, color, thick)

        text = f"{d.label.upper()}  {d.confidence * 100:.0f}%"
        fs = 1.1 * scale
        (tw, th), base = cv2.getTextSize(text, FONT, fs, 1)
        ty = y1 - int(6 * scale)
        if ty - th < 0:  # no room above, put it inside
            ty = y1 + th + int(6 * scale)
        tx = max(x1, 0)
        pad = int(3 * scale)
        bg = img[max(ty - th - pad, 0):min(ty + base + pad, img.shape[0]), tx:min(tx + tw + 2 * pad, img.shape[1])]
        bg[:] = (bg.astype(np.float32) * 0.25).astype(np.uint8)
        cv2.putText(img, text, (tx + pad, ty), FONT, fs, color, 1, cv2.LINE_AA)


def _fmt_duration(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}" if sec < 3600 else f"{sec // 3600}h{(sec % 3600) // 60:02d}"


def _text_box(text, x, y, fs, img_shape):
    """rect a label at baseline (x, y) takes up, clamped to the image."""
    (tw, th), base = cv2.getTextSize(text, FONT, fs, 1)
    pad = max(int(3 * fs), 2)
    y = min(max(y, th + pad), img_shape[0] - base - pad)
    x = min(max(x, 0), max(img_shape[1] - tw - 2 * pad, 0))
    return x, y - th - pad, x + tw + 2 * pad, y + base + pad


def _label(img, text, x, y, color, fs):
    x1, y1, x2, y2 = _text_box(text, x, y, fs, img.shape)
    bg = img[y1:y2, x1:x2]
    bg[:] = (bg.astype(np.float32) * 0.25).astype(np.uint8)
    pad = max(int(3 * fs), 2)
    (_, th), _ = cv2.getTextSize(text, FONT, fs, 1)
    cv2.putText(img, text, (x1 + pad, y1 + pad + th), FONT, fs, color, 1, cv2.LINE_AA)


def _overlaps(r, rects):
    return any(r[0] < o[2] and o[0] < r[2] and r[1] < o[3] and o[1] < r[3] for o in rects)


def _trail(img, trail, now, color, seconds=1.5):
    raw = np.array([(x, y) for (t, x, y) in trail if now - t <= seconds], float)
    if len(raw) >= 5:
        # 5 point moving average to smooth out detector jitter
        k = np.ones(5) / 5
        raw = np.c_[np.convolve(raw[:, 0], k, "valid"), np.convolve(raw[:, 1], k, "valid")]
    pts = [(int(x), int(y)) for x, y in raw]
    for i in range(1, len(pts)):
        # older bits fade out
        k = 0.25 + 0.75 * i / len(pts)
        c = tuple(int(v * k) for v in color)
        cv2.line(img, pts[i - 1], pts[i], c, 1, cv2.LINE_AA)


def _colors_text(attrs) -> str:
    if attrs.get("colors"):
        return "/".join(n.upper() for n, _ in attrs["colors"])
    return attrs["color"].upper() if attrs.get("color") else ""


NAMED_COLOR = (140, 230, 250)   # things argus knows by name
ALBUM_COLOR = (230, 170, 235)   # album covers
EXTRA_COLOR = (205, 190, 160)   # open-vocab only objects
AI_COLOR = (200, 225, 140)      # things only claude named


def draw_extra_tracks(img: np.ndarray, tracks) -> None:
    """stuff only the open-vocab model found. lighter style, one line."""
    scale = max(img.shape[1] / 1280, 0.75)
    fs = 0.95 * scale
    for tr in tracks:
        color = EXTRA_COLOR if not tr.coasting() else tuple(int(c * 0.55) for c in EXTRA_COLOR)
        x1, y1, x2, y2 = (int(v) for v in tr.box)
        _brackets(img, x1, y1, x2, y2, color, max(int(round(1.2 * scale)), 1), frac=0.12)
        text = f"{(tr.attrs.get('ai_name') or tr.label).upper()}  {tr.confidence * 100:.0f}%"
        ct = _colors_text(tr.attrs)
        if ct:
            text += f"  ·  {ct}"
        if tr.attrs.get("text"):
            text += f'  ·  "{tr.attrs["text"][:24]}"'
        _label(img, text, x1, y1 - int(5 * scale), color, fs)


def draw_tracks(img: np.ndarray, tracks, now: float) -> None:
    from argus.analysis.motion import MOVING, STATIONARY, direction_name, stopped_for

    scale = max(img.shape[1] / 1280, 0.75)
    thick = max(int(round(2 * scale)), 2)
    fs = 1.1 * scale
    placed: list[tuple] = []
    # nearest stuff (lowest on screen) picks label spots first
    for tr in sorted(tracks, key=lambda t: -t.box[3]):
        if tr.attrs.get("on_cover"):
            continue                 # printed on an album cover, not actually here
        color = CATEGORY_COLORS.get(tr.category, CATEGORY_COLORS[OBJECT])
        if tr.attrs.get("name"):
            color = NAMED_COLOR
        coasting = tr.coasting(now)
        if coasting:
            color = tuple(int(c * 0.55) for c in color)   # predicted not seen, so dimmed
        x1, y1, x2, y2 = (int(v) for v in tr.box)
        _trail(img, tr.trail, now, color)
        _brackets(img, x1, y1, x2, y2, color, thick)

        a = tr.attrs
        kind = f"{a['make'].upper()} {tr.label.upper()}" if a.get("make") else tr.label.upper()
        head = f"#{tr.id:<3d}{kind}  {tr.confidence * 100:.0f}%"
        if a.get("name"):
            head = f"#{tr.id:<3d}{a['name'].upper()}  ·  {tr.label.upper()}  {tr.confidence * 100:.0f}%"
        elif a.get("ai_name"):
            head = f"#{tr.id:<3d}{a['ai_name'].upper()}  {tr.confidence * 100:.0f}%"
        parts = []
        if a.get("detail"):
            parts.append(a["detail"].upper())
        color_text = _colors_text(a)
        if color_text:
            parts.append(color_text)
        motion = a.get("motion")
        if motion == STATIONARY:
            dur = stopped_for(tr, now)
            parts.append(f"STOPPED {_fmt_duration(dur)}" if dur is not None else "STOPPED")
        elif motion == MOVING:
            parts.append(f"MOVING {direction_name(a.get('heading_deg', 0.0))}")
        if a.get("distance_m") is not None:
            parts.append(f"~{a['distance_m']:.0f} M" if a["distance_m"] >= 10 else f"~{a['distance_m']:.1f} M")
        if coasting:
            parts.append("TRACKING")
        lines = [(head, fs)] + ([("  ·  ".join(parts), fs * 0.9)] if parts else [])
        if a.get("light"):
            lines.append((f"LIGHT {a['light'].upper()}", fs * 0.9))
        if a.get("text"):
            lines.append((f'"{a["text"][:32]}"', fs * 0.85))
        if a.get("ai_desc"):
            lines.append((a["ai_desc"].upper()[:48], fs * 0.85))
        if a.get("parts"):
            lines.append(("+ " + ", ".join(p.upper() for p in a["parts"]), fs * 0.85))
        lh = int(17 * scale)
        block_h = lh * len(lines)
        # try above, further up, inside the top, then below
        above = y1 - int(6 * scale) - lh * (len(lines) - 1)
        candidates = [above, above - block_h, above - 2 * block_h,
                      y1 + lh + int(4 * scale), y2 + lh + int(4 * scale)]
        chosen = None
        for y in candidates:
            if y - lh < 0:
                continue
            rects = [_text_box(t, x1, y + i * lh, sz, img.shape) for i, (t, sz) in enumerate(lines)]
            if not any(_overlaps(r, placed) for r in rects):
                chosen = y
                break
        if chosen is None:
            chosen = candidates[0] if candidates[0] - lh >= 0 else candidates[3]
        for i, (text, size) in enumerate(lines):
            placed.append(_text_box(text, x1, chosen + i * lh, size, img.shape))
            _label(img, text, x1, chosen + i * lh, color, size)


def draw_albums(img: np.ndarray, matches) -> None:
    scale = max(img.shape[1] / 1280, 0.75)
    for m in matches:
        pts = m.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, SHADOW, max(int(3 * scale), 3), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, ALBUM_COLOR, max(int(1.5 * scale), 1), cv2.LINE_AA)
        x1, y1 = int(m.corners[:, 0].min()), int(m.corners[:, 1].min())
        lh = int(17 * scale)
        _label(img, f"ALBUM  {m.title.upper()}", x1, y1 - int(6 * scale) - lh, ALBUM_COLOR, 1.1 * scale)
        sub = f"{m.artist.upper()}  ·  {m.inliers} PT MATCH" if m.artist else f"{m.inliers} PT MATCH"
        _label(img, sub, x1, y1 - int(6 * scale), ALBUM_COLOR, 0.95 * scale)


def draw_ai_objects(img: np.ndarray, objects) -> None:
    """stuff only claude noticed. stays put until the next look."""
    scale = max(img.shape[1] / 1280, 0.75)
    for name, desc, (x1, y1, x2, y2) in objects:
        _brackets(img, int(x1), int(y1), int(x2), int(y2), AI_COLOR, max(int(round(1.2 * scale)), 1), frac=0.1)
        text = name.upper() + (f"  ·  {desc.upper()[:36]}" if desc else "")
        _label(img, text, int(x1), int(y1) - int(5 * scale), AI_COLOR, 0.9 * scale)
