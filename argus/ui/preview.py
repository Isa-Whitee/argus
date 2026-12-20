"""the simple opencv viewer (`argus run`). live feed plus a small telemetry readout."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from argus.capture.threaded import ThreadedCapture
from argus.core.frame import Frame
from argus.core.metrics import LatencyStats, RateMeter
from argus.perception.detection import ANIMAL, PERSON, TRAFFIC, VEHICLE
from argus.ui.render import annotate

FONT = cv2.FONT_HERSHEY_PLAIN
WHITE = (235, 235, 235)
DIM = (150, 150, 150)
ACCENT = (120, 220, 170)        # BGR


def _panel(img: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.55) -> None:
    H, W = img.shape[:2]
    x2, y2 = min(x + w, W), min(y + h, H)
    roi = img[y:y2, x:x2]
    roi[:] = (roi.astype(np.float32) * (1 - alpha)).astype(np.uint8)
    cv2.rectangle(img, (x, y), (x2 - 1, y2 - 1), DIM, 1, cv2.LINE_AA)


def draw_telemetry(img: np.ndarray, rows: list[tuple[str, str]], scale: float) -> None:
    line_h = int(18 * scale)
    pad = int(10 * scale)
    w = int(330 * scale)
    h = pad * 2 + line_h * len(rows)
    _panel(img, pad, pad, w, h)
    y = pad * 2 + int(8 * scale)
    for label, value in rows:
        cv2.putText(img, label, (pad * 2, y), FONT, 0.9 * scale, DIM, 1, cv2.LINE_AA)
        cv2.putText(img, value, (pad * 2 + int(110 * scale), y), FONT, 0.9 * scale, WHITE, 1, cv2.LINE_AA)
        y += line_h


def draw_scene(img: np.ndarray, scene, scale: float, ai_summary: str | None = None) -> None:
    """bottom-left box: what kind of place this is and what's around."""
    places = scene.top("places", 3)
    surfaces = scene.top("surfaces", 4)
    tags = scene.top("tags", 5)
    rows = [("SCENE", " · ".join(p.upper() for p in places) or "—"),
            ("ENV", " · ".join(p.upper() for p in surfaces) or "—"),
            ("TAGS", " · ".join(p.upper() for p in tags) or "—")]
    if ai_summary is not None:
        rows.append(("CLAUDE", ai_summary.upper()[:70] or "—"))
    line_h, pad = int(18 * scale), int(10 * scale)
    widest = max(cv2.getTextSize(v, FONT, 0.9 * scale, 1)[0][0] for _, v in rows)
    w = int(90 * scale) + widest + 2 * pad
    h = pad * 2 + line_h * len(rows)
    y0 = img.shape[0] - h - pad
    _panel(img, pad, y0, w, h)
    y = y0 + pad + int(13 * scale)
    for label, value in rows:
        cv2.putText(img, label, (pad * 2, y), FONT, 0.9 * scale, DIM, 1, cv2.LINE_AA)
        cv2.putText(img, value, (pad * 2 + int(80 * scale), y), FONT, 0.9 * scale, WHITE, 1, cv2.LINE_AA)
        y += line_h


def run_preview(capture: ThreadedCapture, title: str = "ARGUS // LIVE", fullscreen: bool = False,
                show_telemetry: bool = True, snapshot_dir: str | Path = "captures",
                pipeline=None) -> dict:
    display_rate = RateMeter()
    latency = LatencyStats()
    detect_on = pipeline is not None
    tracks = []
    t_start = time.perf_counter()
    paused = False
    last: Frame | None = None

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        if not paused:
            frame = capture.read(timeout=3.0)
            if frame is None:
                if capture.error:
                    raise capture.error
                break
            last = frame
        if last is None:
            break

        view = last.image.copy()
        if detect_on and not paused:
            tracks = pipeline.process(last)
        if detect_on:
            # tracker uses capture timestamps so draw at the frame's own time
            annotate(view, pipeline, tracks, last.t_capture)
            if show_telemetry and (pipeline.open_vocab is not None or pipeline.scene_worker is not None):
                draw_scene(view, pipeline.scene, scale=max(view.shape[1] / 1280, 0.75),
                           ai_summary=pipeline.ai_summary if pipeline.claude is not None else None)
        scale = max(view.shape[1] / 1280, 0.75)
        if show_telemetry:
            elapsed = time.perf_counter() - t_start
            src_w, src_h = last.width, last.height
            rows = [
                ("SOURCE", last.source_name[:22].upper()),
                ("RES", f"{src_w}x{src_h}"),
                ("CAPTURE", f"{capture.capture_rate.rate:5.1f} FPS"),
                ("DISPLAY", f"{display_rate.rate:5.1f} FPS"),
                ("LATENCY", f"{latency.p50_ms:4.0f} / {latency.p95_ms:4.0f} ms"),
            ]
            if pipeline is not None:
                counts = {c: sum(t.category == c for t in tracks) for c in (VEHICLE, PERSON, TRAFFIC, ANIMAL)}
                pt = pipeline.times
                cal = "CAL" if pipeline.calibration.calibrated else "UNCAL"
                rows += [
                    ("DETECT", f"{pipeline.detector.backend.upper()} {pt.detect.p50_ms:4.1f} ms" if detect_on else "OFF"),
                    ("TRACK", f"{pt.track.p50_ms + pt.analyze.p50_ms:4.1f} ms"),
                    ("TRACKS", f"{len(tracks):<3d} IDS {pipeline.tracker.total_ids}"),
                    ("", f"VEH {counts[VEHICLE]} PER {counts[PERSON]} TRF {counts[TRAFFIC]} ANI {counts[ANIMAL]}"),
                    ("RANGE", f"PINHOLE {cal}"),
                ]
                ov = pipeline.open_vocab
                if ov is not None:
                    rows += [
                        ("OPEN-VOC", f"GPU {ov.times.p50_ms:4.0f} ms {ov.rate.rate:4.1f} Hz"),
                        ("EXTRA", f"{len(pipeline.extra_tracks)} OBJECTS"),
                    ]
                cl = pipeline.claude
                if cl is not None:
                    rows += [("CLAUDE", cl.status[:22]),
                             ("CL COST", f"{cl.calls}/{cl.max_calls} ${cl.spent_usd:.3f}/{cl.max_usd:.2f}")]
            rows += [
                ("DROPPED", str(capture.dropped)),
                ("FRAME", str(last.index)),
                ("UTC", datetime.now(timezone.utc).strftime("%H:%M:%S")),
                ("SESSION", time.strftime("%H:%M:%S", time.gmtime(elapsed))),
            ]
            if paused:
                rows.append(("STATE", "PAUSED"))
            draw_telemetry(view, rows, scale)

        cv2.imshow(title, view)
        if not paused:
            # latency is driver to window only. exposure and wireless transfer from the phone aren't counted
            latency.add(time.perf_counter() - last.t_capture)
            display_rate.tick()

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key == ord("d") and pipeline is not None:
            detect_on = not detect_on
            tracks = []
        elif key == ord("c") and pipeline is not None and detect_on:
            if not pipeline.ask_claude(last, tracks) and pipeline.claude is None:
                print("Claude layer is off: start with  argus run --ask-claude")
        elif key == ord("t"):
            show_telemetry = not show_telemetry
        elif key == ord(" "):
            paused = not paused
        elif key == ord("s"):
            out = Path(snapshot_dir)
            out.mkdir(parents=True, exist_ok=True)
            p = out / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}_{last.index}.png"
            cv2.imwrite(str(p), last.image)   # raw frame, no overlay
            print(f"saved {p}")
        # window closed with the red button
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return {
        "frames_displayed": display_rate.count,
        "display_fps": display_rate.rate,
        "latency_p50_ms": latency.p50_ms,
        "latency_p95_ms": latency.p95_ms,
        "dropped": capture.dropped,
        "detect_p50_ms": pipeline.times.detect.p50_ms if pipeline else 0.0,
        "track_p50_ms": (pipeline.times.track.p50_ms + pipeline.times.analyze.p50_ms) if pipeline else 0.0,
        "unique_ids": pipeline.tracker.total_ids if pipeline else 0,
    }
