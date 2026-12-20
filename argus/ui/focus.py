"""FOCUS mode. only label what matters, and only once we're actually sure.

ALL mode draws every guess and the wrong ones make the right ones less believable.
so a track has to be relevant (road stuff, signs with real text), sure (mean confidence
over its life, not one frame), and fit in a small label budget.
plates are never read and people are never identified, they just get PER + an id.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from argus.analysis.motion import MOVING, STATIONARY, direction_name, stopped_for

MIN_AGE_S = 0.6
MIN_MEAN_CONF = 0.5
STEADY_AGE_S = 2.0              # or a track this old seen in most frames
STEADY_MIN_CONF = 0.3           # even at low conf. far cars in rain only score 0.3 to 0.45
STEADY_HIT_RATIO = 0.7
NOMINAL_FPS = 30.0
MIN_AREA_FRAC = 0.0003          # about 45x15 px at 1080p, smaller is too far away
MAX_LABELS = 6
MAX_PERSON_LABELS = 3           # nearest people get text, the rest just a thin box
MAX_PLAIN_BOXES = 10
STEADY_MAX_AREA = 0.03          # the steady/low conf route is only for small far stuff
TEXT_FRESH_S = 1.5              # older text boxes have drifted if the camera moves
NEAR_PERSON_HEIGHT = 0.25       # only trust posture when people are this tall in frame
CLASSIFYING_SLOTS = 2

FOCUS_CLASSES = {"traffic light", "stop sign"}
FOCUS_CATEGORIES = {"vehicle", "person", "animal"}
LANDMARK_WORDS = ("sign", "billboard", "board", "screen", "monitor", "display", "clock", "marquee")

PREFIX = {"vehicle": "VEH", "person": "PER", "animal": "ANI"}
WHITE = (235, 235, 235)
BOX = (225, 225, 225)
DIM = (150, 150, 150)
PANEL = (12, 12, 12)
LIGHT_COLORS = {"red": (60, 60, 235), "yellow": (40, 200, 240), "green": (120, 220, 90)}

# lower number gets labelled first
P_MOVING_VEH, P_LIGHT, P_PERSON, P_VEH, P_ANIMAL, P_SIGN, P_TEXT = range(7)


@dataclass
class Item:
    priority: int
    box: tuple[int, int, int, int]
    lines: list[str]
    accent: tuple[int, int, int] | None = None
    classifying: bool = False
    sort_key: float = 0.0
    extra: dict = field(default_factory=dict)


def mean_confidence(track) -> float:
    """average confidence over the track's life."""
    return sum(track.label_votes.values()) / max(track.hits, 1)


def is_sure(track, now: float, area_frac: float = 0.0) -> bool:
    """confident on average, or tracked steadily for a while.

    fake detections flicker in and out. a real far away car might only score 0.35
    but it keeps getting matched, so sticking around counts as evidence too.
    """
    age = track.age(now)
    if age < MIN_AGE_S:
        return False
    conf = mean_confidence(track)
    if conf >= MIN_MEAN_CONF:
        return True
    if area_frac > STEADY_MAX_AREA:
        return False        # big + low conf is usually like a storefront read as a bus
    hit_ratio = track.hits / max(1.0, age * NOMINAL_FPS)
    return age >= STEADY_AGE_S and conf >= STEADY_MIN_CONF and hit_ratio >= STEADY_HIT_RATIO


def _area_frac(box, shape) -> float:
    x1, y1, x2, y2 = box
    return max(x2 - x1, 0) * max(y2 - y1, 0) / float(shape[0] * shape[1])


def _ibox(box) -> tuple[int, int, int, int]:
    return tuple(int(v) for v in box)


def own_vehicle(box, shape) -> bool:
    """big box touching the bottom edge = our own dashboard/hood/seat."""
    h, w = shape[:2]
    return box[3] >= 0.97 * h and _area_frac(box, shape) >= 0.33


def _relevant(track) -> bool:
    return track.category in FOCUS_CATEGORIES or track.label in FOCUS_CLASSES


def _person_item(tr, now: float, frame_h: int) -> Item:
    """people get two short lines. never a name, posture only if they're close enough."""
    a = tr.attrs
    box = _ibox(tr.box)
    motion = a.get("motion")
    second = []
    if motion == MOVING:
        second.append(f"MOVING {direction_name(a.get('heading_deg', 0.0))}")
    elif (box[3] - box[1]) >= NEAR_PERSON_HEIGHT * frame_h and a.get("posture"):
        second.append(a["posture"].upper())
    elif motion == STATIONARY:
        second.append("STOPPED")
    if a.get("distance_m") is not None:
        second.append(f"~{a['distance_m']:.0f} M")
    return Item(P_PERSON, box, [f"PER {tr.id:04d}"] + (["  ".join(second)] if second else []))


def _track_item(tr, now: float, frame_h: int = 0) -> Item:
    if tr.category == "person":
        return _person_item(tr, now, frame_h)
    a = tr.attrs
    box = _ibox(tr.box)
    if tr.label == "traffic light":
        state = a.get("light")
        if state:
            since = a.get("light_since")
            t = f" {now - since:.1f}S" if since is not None else ""
            return Item(P_LIGHT, box, [f"SIGNAL {state.upper()}{t}"], accent=LIGHT_COLORS.get(state))
        return Item(P_LIGHT, box, ["SIGNAL"])
    if tr.label == "stop sign":
        return Item(P_SIGN, box, ["SIGN // STOP"])
    kind = (a.get('name') or tr.label).upper()
    if a.get("make"):                                   # only set when the make plugin is sure
        kind = f"{a['make'].upper()} {kind}"
    head = f"{PREFIX.get(tr.category, 'OBJ')} {tr.id:04d}  {kind}"
    lines = [head]
    motion = a.get("motion")
    if motion == MOVING:
        lines.append(f"MOVING {direction_name(a.get('heading_deg', 0.0))}")
    elif motion == STATIONARY:
        s = stopped_for(tr, now)
        lines.append(f"STOPPED {s:.1f}S" if s is not None else "STOPPED")
    detail = []
    if tr.category == "vehicle" and a.get("color"):
        detail.append(a["color"].upper())
    if a.get("distance_m") is not None:
        detail.append(f"RANGE ~{a['distance_m']:.0f} M")
    if detail:
        lines.append("  ".join(detail))
    if a.get("text") and tr.category != "person":
        lines.append(f'"{a["text"][:22].upper()}"')
    if tr.category == "vehicle":
        prio = P_MOVING_VEH if motion == MOVING else P_VEH
    else:
        prio = P_PERSON if tr.category == "person" else P_ANIMAL
    return Item(prio, box, lines)


def _center_in(box, outer) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _clear(v) -> bool:
    return v["conf"] >= 0.8


def select(pipeline, tracks, shape, now: float) -> list[Item]:
    """decides what gets drawn this frame. no drawing here so it's easy to test."""
    labelled: list[Item] = []
    pending: list[Item] = []
    for tr in tracks:
        if not tr.confirmed or tr.attrs.get("on_cover") or not _relevant(tr):
            continue
        if _area_frac(tr.box, shape) < MIN_AREA_FRAC or own_vehicle(tr.box, shape):
            continue
        if tr.label == "traffic light" and not tr.attrs.get("light"):
            continue          # no reading = back of a light or not a light at all
        if is_sure(tr, now, _area_frac(tr.box, shape)):
            item = _track_item(tr, now, shape[0])
            item.sort_key = -_area_frac(tr.box, shape)        # bigger (nearer) first
            labelled.append(item)
        elif mean_confidence(tr) >= STEADY_MIN_CONF and _area_frac(tr.box, shape) <= STEADY_MAX_AREA:
            pending.append(Item(9, _ibox(tr.box), ["CLASSIFYING..."], classifying=True,
                                sort_key=-_area_frac(tr.box, shape)))

    signals = next((p for p in getattr(pipeline, "plugins", ()) if getattr(p, "name", "") == "signals"), None)
    all_texts = list(signals.texts.values()) if signals is not None else []
    shown_text: set[int] = set()
    for v in all_texts:
        host = v.get("host_obj")
        if host is not None and getattr(host, "category", "") in FOCUS_CATEGORIES:
            shown_text.add(id(v))         # text on a vehicle goes in that vehicle's label

    for ex in getattr(pipeline, "extra_tracks", ()):          # open-vocab: only signs/boards/screens
        name = (ex.attrs.get("ai_name") or ex.label).lower()
        if not any(w in name for w in LANDMARK_WORDS):
            continue
        if ex.age(now) < MIN_AGE_S or mean_confidence(ex) < 0.35 or _area_frac(ex.box, shape) < MIN_AREA_FRAC \
                or own_vehicle(ex.box, shape):
            continue
        # two models have to agree: open-vocab says sign AND ocr finds text in it.
        # a window mistaken for a sign has no text. 0.5 conf text is ok here since fancy fonts score low
        inside = sorted((v for v in all_texts if _center_in(v["box"], ex.box) and v["conf"] >= 0.5
                         and now - v["seen"] <= TEXT_FRESH_S), key=lambda v: v["box"][1])
        text = " ".join(v["text"] for v in inside)
        if len("".join(c for c in text if c.isalnum())) < 3:
            continue
        shown_text.update(id(v) for v in inside)
        # the exact word ("billboard" etc) is a guess, so just call it SIGN
        lines = ["SIGN", f'"{text[:28].upper()}"']
        labelled.append(Item(P_SIGN, _ibox(ex.box), lines, sort_key=-_area_frac(ex.box, shape)))

    h = shape[0]                                               # other text: big, clear, few
    for v in all_texts:
        x1, y1, x2, y2 = v["box"]
        if id(v) in shown_text or not _clear(v) or not v.get("stable") or (y2 - y1) < 0.02 * h \
                or now - v["seen"] > TEXT_FRESH_S:
            continue
        if len("".join(c for c in v["text"] if c.isalnum())) < 4:
            continue
        labelled.append(Item(P_TEXT, _ibox(v["box"]), ["TEXT", f'"{v["text"][:26].upper()}"'],
                             sort_key=-(y2 - y1)))

    labelled.sort(key=lambda it: (it.priority, it.sort_key))
    pending.sort(key=lambda it: it.sort_key)
    # in a crowd only the nearest few people get text so there's room for cars/lights/signs
    out, plain, people = [], [], 0
    for it in labelled:
        if it.priority == P_PERSON:
            people += 1
            if people > MAX_PERSON_LABELS:
                plain.append(Item(it.priority, it.box, [], sort_key=it.sort_key))
                continue
        if len(out) < MAX_LABELS:
            out.append(it)
    return out + plain[:MAX_PLAIN_BOXES] + pending[:CLASSIFYING_SLOTS]


def _corners(img, x1, y1, x2, y2, color, t=1) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    k = max(4, min(x2 - x1, y2 - y1) // 6)
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * k, cy), color, t + 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * k), color, t + 1, cv2.LINE_AA)


def _overlaps(r, placed) -> tuple | None:
    return next((p for p in placed if not (r[2] < p[0] or r[0] > p[2] or r[3] < p[1] or r[1] > p[3])), None)


def _panel(img, lines, x, y, scale, accent=None) -> tuple[int, int, int, int]:
    """dark text block at (x, y), returns its rect."""
    font, fs, th = cv2.FONT_HERSHEY_PLAIN, 0.95 * scale, 1
    w, h, pad, lh, gap = _measure(lines, scale)
    roi = img[y:y + h, x:x + w]
    roi[:] = (roi * 0.25 + np.array(PANEL) * 0.75).astype(np.uint8)
    cv2.rectangle(img, (x, y), (x + w, y + h), DIM, 1)
    if accent is not None:
        cv2.rectangle(img, (x, y), (x + 3, y + h), accent, -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (x + pad + (3 if accent else 0), y + pad + lh * (i + 1) - gap + 1), font, fs,
                    WHITE if i == 0 else (200, 200, 200), th, cv2.LINE_AA)
    return (x, y, x + w, y + h)


def _measure(lines, scale):
    font, fs, th = cv2.FONT_HERSHEY_PLAIN, 0.95 * scale, 1
    sizes = [cv2.getTextSize(s, font, fs, th)[0] for s in lines]
    pad, gap = int(4 * scale), int(5 * scale)
    lh = max(sz[1] for sz in sizes) + gap
    return max(sz[0] for sz in sizes) + 2 * pad + 4, lh * len(lines) + pad, pad, lh, gap


def _block(img, lines, box, scale, accent=None, placed=None) -> None:
    """label above the box, pushed up past collisions, or below if there's no room. never overlaps."""
    placed = placed if placed is not None else []
    H, W = img.shape[:2]
    w, h, *_ = _measure(lines, scale)
    x1, y1, x2, y2 = box
    x = int(min(max(x1, 0), W - w - 1))
    y = int(y1 - h - 3)
    for _ in range(12):
        hit = _overlaps((x, y, x + w, y + h), placed)
        if hit is None or y < 0:
            break
        y = hit[1] - h - 2
    if y < 0 or _overlaps((x, y, x + w, y + h), placed):
        y = int(y2 + 3)                                  # no room above, go below
        for _ in range(12):
            hit = _overlaps((x, y, x + w, y + h), placed)
            if hit is None:
                break
            y = hit[3] + 2
    y = min(max(y, 0), H - h - 1)
    placed.append(_panel(img, lines, x, y, scale, accent))


def header(img, source_name: str, frame_index: int, scale: float) -> tuple[int, int, int, int]:
    lines = [f"ARGUS // {source_name.upper()[:28]}",
             time.strftime("%Y-%m-%d  %H:%M:%S %Z"),
             f"F{frame_index:05d}  FOCUS"]
    return _panel(img, lines, int(6 * scale), int(6 * scale), scale * 0.9)


def annotate_focus(view: np.ndarray, pipeline, tracks, t_capture: float,
                   source_name: str = "", frame_index: int = 0) -> list[Item]:
    scale = max(min(view.shape[:2]) / 720, 0.75)
    items = select(pipeline, tracks, view.shape, t_capture)
    placed: list[tuple] = [header(view, source_name, frame_index, scale)]
    # nearest first so they get the spot right above their box
    for it in sorted(items, key=lambda i: -i.box[3]):
        x1, y1, x2, y2 = it.box
        color = DIM if it.classifying else (it.accent or BOX)
        if not it.lines:                                   # crowd member, box only
            cv2.rectangle(view, (x1, y1), (x2, y2), DIM, 1, cv2.LINE_AA)
            continue
        _corners(view, x1, y1, x2, y2, color)
        _block(view, it.lines, it.box, scale * (0.85 if it.classifying else 1.0), it.accent, placed)
    return items
