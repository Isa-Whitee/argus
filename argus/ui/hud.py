"""the HUD window (`argus hud`). Qt stuff lives here.

the engine thread does capture + models, the GUI thread only draws.
only the GUI thread touches widgets, buttons just set flags the engine reads next frame.
no blinking anywhere, status is just a steady color.
"""

from __future__ import annotations

import signal
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QMainWindow, QPushButton, QScrollArea, QSizePolicy,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from argus.analysis.motion import MOVING, STATIONARY, direction_name, stopped_for
from argus.core.metrics import LatencyStats, RateMeter
from argus.ui.focus import annotate_focus
from argus.ui.overlay import _colors_text
from argus.ui.render import annotate

BG, PANEL, LINE = "#0b0e11", "#12161b", "#263038"
TEXT, DIM, ACCENT, AMBER, OFF = "#d9dee3", "#7d8a96", "#6fd3a6", "#e3b25c", "#4a545d"
MONO = "Menlo"

STYLE = f"""
QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-family: {MONO}; font-size: 12px; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {LINE}; }}
QLabel#title {{ color: {DIM}; font-size: 10px; letter-spacing: 2px; }}
QLabel#brand {{ color: {ACCENT}; font-size: 15px; font-weight: bold; letter-spacing: 4px; }}
QLabel#key {{ color: {DIM}; }}
QTableWidget {{ background: {PANEL}; border: none; gridline-color: {LINE}; font-size: 11px; }}
QHeaderView::section {{ background: {PANEL}; color: {DIM}; border: none;
                        border-bottom: 1px solid {LINE}; font-size: 10px; padding: 2px; }}
QPushButton {{ background: {PANEL}; border: 1px solid {LINE}; padding: 5px 10px; color: {TEXT}; }}
QPushButton:checked {{ border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton:disabled {{ color: {OFF}; }}
QPushButton:hover {{ border-color: {DIM}; }}
"""


def _fmt_dur(s: float) -> str:
    return f"{s:.0f}s" if s < 60 else f"{int(s // 60)}m{int(s % 60):02d}s"


def track_rows(tracks, now: float) -> list[tuple]:
    """rows for the tracks table, nearest first."""
    rows = []
    for t in sorted(tracks, key=lambda t: -t.box[3]):
        a = t.attrs
        if a.get("on_cover"):
            continue
        name = a.get("name") or a.get("ai_name") or a.get("detail") or t.label
        motion = a.get("motion")
        if t.coasting(now):
            state = "TRACKING"
        elif motion == MOVING:
            state = f"MOVING {direction_name(a.get('heading_deg', 0.0))}"
        elif motion == STATIONARY:
            d = stopped_for(t, now)
            state = f"STOPPED {_fmt_dur(d)}" if d is not None else "STOPPED"
        else:
            state = "—"
        if a.get("posture"):
            state = a["posture"].upper() + ("" if state == "—" else f" · {state}")
        rng = a.get("distance_m")
        rows.append((t.id, name.upper(), t.category.upper(), state, _colors_text(a) or "—",
                     "—" if rng is None else f"{rng:.1f} m"))
    return rows


class Engine(QThread):
    """capture, pipeline, draw, hand a QImage to the GUI. runs off the GUI thread."""

    frame_ready = Signal(QImage, dict)
    stopped = Signal(str)

    def __init__(self, capture, pipeline=None, snapshot_dir: str | Path = "captures", focus: bool = True) -> None:
        super().__init__()
        self.focus_on = focus        # focus = only sure labels, all = every guess (A toggles)
        self.capture, self.pipeline = capture, pipeline
        self.snapshot_dir = Path(snapshot_dir)
        # the GUI sets these, we read them
        self.detect_on = pipeline is not None
        self.overlay_on = True
        self.paused = False
        self.snapshot_requested = False
        self.claude_requested = False
        self.record_on = False
        self.recorder = None
        self.last_recording: Path | None = None
        self._stop = False
        self.display_rate = RateMeter()
        self.latency = LatencyStats()
        self.frames = 0
        self.t_start = time.perf_counter()

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        tracks, last, view = [], None, None
        reason = "stopped"
        while not self._stop:
            if self.paused and last is not None:
                time.sleep(0.03)
                self._handle_requests(last, view, tracks)
                continue
            frame = self.capture.read(timeout=3.0)
            if frame is None:
                reason = f"capture error: {self.capture.error}" if self.capture.error else "end of video"
                break
            last = frame
            view = frame.image.copy()
            p = self.pipeline
            if p is not None and self.detect_on:
                tracks = p.process(frame)
                if self.overlay_on and self.focus_on:
                    annotate_focus(view, p, tracks, frame.t_capture, self.capture.source.name, frame.index)
                elif self.overlay_on:
                    annotate(view, p, tracks, frame.t_capture)
            else:
                tracks = []
            self._handle_requests(frame, view, tracks)
            self._record(view)
            rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()  # copy so Qt owns the pixels
            self.latency.add(time.perf_counter() - frame.t_capture)
            self.display_rate.tick()
            self.frames += 1
            self.frame_ready.emit(qimg, self._state(frame, tracks))
        self.record_on = False
        self._record(None)
        self.stopped.emit(reason)

    def _record(self, view) -> None:
        from argus.storage.recorder import VideoRecorder
        if self.record_on and self.recorder is None and view is not None:
            fps = self.capture.source.nominal_fps or 30.0
            self.recorder = VideoRecorder(VideoRecorder.default_path(self.snapshot_dir), fps,
                                          (view.shape[1], view.shape[0]))
        if self.recorder is not None:
            if self.record_on and view is not None:
                self.recorder.write(view)
            elif not self.record_on:
                self.last_recording = self.recorder.close()
                self.recorder = None

    def _handle_requests(self, frame, view, tracks) -> None:
        if self.snapshot_requested:
            self.snapshot_requested = False
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            stamp = f"{datetime.now():%Y%m%d_%H%M%S}_{frame.index}"
            cv2.imwrite(str(self.snapshot_dir / f"snapshot_{stamp}.png"), frame.image)
            cv2.imwrite(str(self.snapshot_dir / f"snapshot_{stamp}_hud.png"), view)
        if self.claude_requested:
            self.claude_requested = False
            if self.pipeline is not None:
                self.pipeline.ask_claude(frame, tracks)

    def _state(self, frame, tracks) -> dict:
        """plain data for the GUI, no live objects cross threads."""
        cap, p = self.capture, self.pipeline
        s = {
            "source": frame.source_name, "res": f"{frame.width}x{frame.height}",
            "capture_fps": cap.capture_rate.rate, "display_fps": self.display_rate.rate,
            "latency": (self.latency.p50_ms, self.latency.p95_ms), "dropped": cap.dropped,
            "frame": frame.index, "detect_on": self.detect_on, "paused": self.paused,
            "session_s": time.perf_counter() - self.t_start,
            "recording": self.recorder is not None,
            "rec_info": (self.recorder.path.name, self.recorder.frames, self.recorder.dropped)
                        if self.recorder is not None else None,
        }
        if p is None:
            return s
        s.update(detect_ms=p.times.detect.p50_ms, track_ms=p.times.track.p50_ms + p.times.analyze.p50_ms,
                 ids=p.tracker.total_ids, tracks=track_rows(tracks, frame.t_capture) if self.detect_on else [],
                 extra=len(p.extra_tracks), places=p.scene.top("places", 3),
                 surfaces=p.scene.top("surfaces", 4), tags=p.scene.top("tags", 6),
                 backend=getattr(p.detector, "backend", "?"))
        if p.open_vocab is not None:
            s["open_vocab"] = (p.open_vocab.times.p50_ms, p.open_vocab.rate.rate)
        if p.claude is not None:
            c = p.claude
            s["claude"] = {"status": c.status, "calls": c.calls, "max_calls": c.max_calls,
                           "spent": c.spent_usd, "max_usd": c.max_usd, "summary": p.ai_summary}
        # plugins can add their own side panels: [(title, [(key, value), ...]), ...]
        s["sections"] = [sec(p, tracks) for sec in getattr(p, "hud_sections", ())]
        return s


class VideoView(QWidget):
    """newest frame, letterboxed, with little corner marks."""

    def __init__(self) -> None:
        super().__init__()
        self.image: QImage | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 270)

    def set_image(self, img: QImage) -> None:
        self.image = img
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG))
        if self.image is None:
            p.setPen(QColor(DIM))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "WAITING FOR VIDEO")
            return
        iw, ih = self.image.width(), self.image.height()
        k = min(self.width() / iw, self.height() / ih)
        w, h = iw * k, ih * k
        target = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(target, self.image)
        pen = QPen(QColor(ACCENT))
        pen.setWidthF(1.5)
        p.setPen(pen)
        L = min(w, h) * 0.04
        x1, y1, x2, y2 = target.left(), target.top(), target.right(), target.bottom()
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x2, y2, -1, -1), (x1, y2, 1, -1)):
            p.drawLine(int(cx), int(cy), int(cx + dx * L), int(cy))
            p.drawLine(int(cx), int(cy), int(cx), int(cy + dy * L))


class Panel(QFrame):

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(10, 8, 10, 8)
        self.lay.setSpacing(4)
        t = QLabel(title.upper())
        t.setObjectName("title")
        self.lay.addWidget(t)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(2)
        self.lay.addLayout(self.grid)
        self._values: dict[str, QLabel] = {}

    def set_rows(self, rows: list[tuple[str, str]]) -> None:
        for key, value in rows:
            if key not in self._values:
                k = QLabel(key)
                k.setObjectName("key")
                v = QLabel()
                v.setWordWrap(True)
                r = self.grid.rowCount()
                self.grid.addWidget(k, r, 0, Qt.AlignmentFlag.AlignTop)
                self.grid.addWidget(v, r, 1)
                self._values[key] = v
            self._values[key].setText(value)


class Badge(QLabel):
    """status tag. green ok, amber degraded, grey off. never blinks."""

    def set_state(self, text: str, level: str) -> None:
        color = {"ok": ACCENT, "warn": AMBER, "off": OFF}[level]
        self.setText(text)
        self.setStyleSheet(f"color: {color}; border: 1px solid {color}; padding: 1px 6px; font-size: 10px;")


class HudWindow(QMainWindow):
    PANEL_HZ = 5.0

    def __init__(self, engine: Engine, title: str = "ARGUS // HUD") -> None:
        super().__init__()
        self.engine = engine
        self.setWindowTitle(title)
        self.setStyleSheet(STYLE)
        self.resize(1500, 860)
        self.last_state: dict = {}
        self._last_panel_t = 0.0
        self.frames_shown = 0
        self.end_reason: str | None = None

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(8)

        top = QHBoxLayout()
        brand = QLabel("ARGUS")
        brand.setObjectName("brand")
        top.addWidget(brand)
        self.source_lbl = QLabel("—")
        self.source_lbl.setObjectName("key")
        top.addWidget(self.source_lbl)
        top.addStretch(1)
        self.badges = {n: Badge() for n in ("CAPTURE", "DETECT", "OPEN-VOC", "CLAUDE", "REC")}
        for b in self.badges.values():
            top.addWidget(b)
        top.addSpacing(16)
        self.clock = QLabel()
        top.addWidget(self.clock)
        outer.addLayout(top)

        mid = QHBoxLayout()
        self.video = VideoView()
        mid.addWidget(self.video, 1)
        # scrolls when the window is short so panels don't get squished into each other
        self.side = QScrollArea()
        self.side.setFixedWidth(392)
        self.side.setWidgetResizable(True)
        self.side.setFrameShape(QFrame.Shape.NoFrame)
        self.side.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.side.setStyleSheet(f"QScrollArea, QScrollArea > QWidget > QWidget {{ background: {BG}; }}")
        inner = QWidget()
        inner.setFixedWidth(380)
        self.side.setWidget(inner)
        side = QVBoxLayout(inner)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        self.system = Panel("System")
        side.addWidget(self.system)
        tracks_box = Panel("Tracks")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "OBJECT", "CLASS", "STATE", "COLOR", "RANGE"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(180)
        tracks_box.lay.addWidget(self.table)
        side.addWidget(tracks_box, 1)
        self.scene = Panel("Scene")
        side.addWidget(self.scene)
        self.dynamic = QVBoxLayout()            # plugin panels go here
        side.addLayout(self.dynamic)
        self._dyn_panels: dict[str, Panel] = {}
        mid.addWidget(self.side)
        outer.addLayout(mid, 1)

        bar = QHBoxLayout()
        self.btn_detect = self._button("DETECT  [D]", self._toggle_detect, checkable=True,
                                       checked=engine.detect_on, enabled=engine.pipeline is not None)
        self.btn_overlay = self._button("OVERLAY  [O]", self._toggle_overlay, checkable=True, checked=True)
        self.btn_focus = self._button("FOCUS  [A]", self._toggle_focus, checkable=True, checked=engine.focus_on)
        self.btn_pause = self._button("PAUSE  [SPACE]", self._toggle_pause, checkable=True)
        self.btn_snap = self._button("SNAPSHOT  [S]", self._snapshot)
        has_claude = engine.pipeline is not None and engine.pipeline.claude is not None
        self.btn_claude = self._button("ASK CLAUDE  [C]", self._ask_claude, enabled=has_claude)
        self.btn_rec = self._button("RECORD  [R]", self._toggle_rec, checkable=True)
        self.btn_panel = self._button("PANELS  [T]", self._toggle_side, checkable=True, checked=True)
        for b in (self.btn_detect, self.btn_overlay, self.btn_focus, self.btn_pause, self.btn_snap, self.btn_rec,
                  self.btn_claude, self.btn_panel):
            bar.addWidget(b)
        bar.addStretch(1)
        self.status = QLabel("")
        self.status.setObjectName("key")
        bar.addWidget(self.status)
        outer.addLayout(bar)
        self.setCentralWidget(root)

        for key, fn in (("D", self.btn_detect.click), ("O", self.btn_overlay.click), ("A", self.btn_focus.click),
                        ("Space", self.btn_pause.click), ("S", self.btn_snap.click),
                        ("C", self.btn_claude.click), ("T", self.btn_panel.click), ("R", self.btn_rec.click),
                        ("F", self._toggle_fullscreen), ("Q", self.close), ("Esc", self.close)):
            QShortcut(QKeySequence(key), self, activated=fn)

        engine.frame_ready.connect(self._on_frame)
        engine.stopped.connect(self._on_stopped)
        self._clock_timer = QTimer(self, interval=500, timeout=self._tick_clock)
        self._clock_timer.start()
        self._tick_clock()
        self._set_badges({})

    def _button(self, text, fn, checkable=False, checked=False, enabled=True) -> QPushButton:
        b = QPushButton(text)
        b.setCheckable(checkable)
        b.setChecked(checked)
        b.setEnabled(enabled)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.clicked.connect(fn)
        return b

    def _toggle_detect(self):
        self.engine.detect_on = self.btn_detect.isChecked()

    def _toggle_focus(self):
        self.engine.focus_on = self.btn_focus.isChecked()
        self.btn_focus.setText("FOCUS  [A]" if self.engine.focus_on else "ALL  [A]")

    def _toggle_overlay(self):
        self.engine.overlay_on = self.btn_overlay.isChecked()

    def _toggle_pause(self):
        self.engine.paused = self.btn_pause.isChecked()

    def _snapshot(self):
        self.engine.snapshot_requested = True
        self.status.setText(f"SNAPSHOT SAVED → {self.engine.snapshot_dir}/")

    def _toggle_rec(self):
        self.engine.record_on = self.btn_rec.isChecked()
        if not self.engine.record_on:
            QTimer.singleShot(300, lambda: self.status.setText(
                f"SAVED {self.engine.last_recording}" if self.engine.last_recording else ""))

    def _ask_claude(self):
        self.engine.claude_requested = True

    def _toggle_side(self):
        self.side.setVisible(self.btn_panel.isChecked())

    def _toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def _tick_clock(self):
        utc = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        sess = self.last_state.get("session_s", 0.0)
        self.clock.setText(f"{utc}   T+{time.strftime('%H:%M:%S', time.gmtime(sess))}")

    def _on_frame(self, img: QImage, state: dict) -> None:
        self.video.set_image(img)
        self.frames_shown += 1
        self.last_state = state
        now = time.perf_counter()
        if now - self._last_panel_t >= 1.0 / self.PANEL_HZ:
            self._last_panel_t = now
            self._update_panels(state)

    def _set_badges(self, s: dict) -> None:
        fps = s.get("capture_fps", 0.0)
        self.badges["CAPTURE"].set_state(f"CAPTURE {fps:4.1f}", "ok" if fps >= 24 else ("warn" if fps > 0 else "off"))
        if "detect_ms" in s and s.get("detect_on"):
            self.badges["DETECT"].set_state(f"DETECT {s.get('backend', '').upper()}", "ok")
        else:
            self.badges["DETECT"].set_state("DETECT OFF", "off")
        if "open_vocab" in s:
            self.badges["OPEN-VOC"].set_state("OPEN-VOC", "ok" if s["open_vocab"][1] > 0 else "warn")
        else:
            self.badges["OPEN-VOC"].set_state("OPEN-VOC OFF", "off")
        c = s.get("claude")
        if c is None:
            self.badges["CLAUDE"].set_state("CLAUDE OFF", "off")
        else:
            bad = any(w in c["status"] for w in ("NO API", "BUDGET", "UNREACHABLE", "ERROR"))
            self.badges["CLAUDE"].set_state("CLAUDE", "warn" if bad else "ok")
        rec = s.get("recording")
        self.badges["REC"].set_state("REC" if rec else "REC OFF", "warn" if rec else "off")

    def _update_panels(self, s: dict) -> None:
        self.source_lbl.setText(f"{s['source'].upper()}  {s['res']}")
        self._set_badges(s)
        rows = [("CAPTURE", f"{s['capture_fps']:5.1f} FPS"), ("DISPLAY", f"{s['display_fps']:5.1f} FPS"),
                ("LATENCY", f"{s['latency'][0]:4.0f} / {s['latency'][1]:4.0f} ms  p50/p95")]
        if "detect_ms" in s:
            rows += [("DETECT", f"{s['backend'].upper()} {s['detect_ms']:4.1f} ms" if s["detect_on"] else "OFF"),
                     ("TRACK", f"{s['track_ms']:4.1f} ms"),
                     ("IDS", f"{len(s['tracks'])} live  ·  {s['ids']} total  ·  {s['extra']} extra")]
        if "open_vocab" in s:
            rows.append(("OPEN-VOC", f"GPU {s['open_vocab'][0]:4.0f} ms  {s['open_vocab'][1]:4.1f} Hz"))
        if "claude" in s:
            c = s["claude"]
            rows.append(("CLAUDE", f"{c['status'][:26]}  {c['calls']}/{c['max_calls']}  "
                                   f"${c['spent']:.3f}/{c['max_usd']:.2f}"))
        rows.append(("DROPPED", f"{s['dropped']}  ·  FRAME {s['frame']}"))
        if s.get("rec_info"):
            name, n, dropped = s["rec_info"]
            rows.append(("REC", f"● {name}  {n} frames  {dropped} dropped"))
        elif self.engine.last_recording is not None:      # rows never disappear, so say it stopped
            rows.append(("REC", f"saved {self.engine.last_recording.name}"))
        self.system.set_rows(rows)

        tracks = s.get("tracks", [])
        self.table.setRowCount(len(tracks))
        for r, row in enumerate(tracks):
            for c, val in enumerate(row):
                item = self.table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(r, c, item)
                item.setText(str(val))

        if "places" in s:
            scene = [("PLACE", " · ".join(x.upper() for x in s["places"]) or "—"),
                     ("ENV", " · ".join(x.upper() for x in s["surfaces"]) or "—"),
                     ("TAGS", " · ".join(x.upper() for x in s["tags"]) or "—")]
            if "claude" in s:
                scene.append(("CLAUDE", s["claude"]["summary"].upper() or "—"))
            self.scene.set_rows(scene)
        for title, srows in s.get("sections", []):
            if title not in self._dyn_panels:
                self._dyn_panels[title] = Panel(title)
                self.dynamic.addWidget(self._dyn_panels[title])
            self._dyn_panels[title].set_rows(srows)
        self.status.setText("PAUSED" if s.get("paused") else self.status.text().replace("PAUSED", ""))

    def _on_stopped(self, reason: str) -> None:
        self.end_reason = reason
        self.status.setText(reason.upper())

    def closeEvent(self, event) -> None:
        self.engine.stop()
        self.engine.wait(4000)
        super().closeEvent(event)


def run_hud(capture, pipeline=None, snapshot_dir="captures", fullscreen=False, title="ARGUS // HUD",
            focus: bool = True) -> dict:
    app = QApplication.instance() or QApplication([])
    app.setFont(QFont(MONO, 12))
    engine = Engine(capture, pipeline, snapshot_dir, focus=focus)
    win = HudWindow(engine, title)
    win.showFullScreen() if fullscreen else win.show()
    # ctrl-c closes the window like Q so stuff saves properly.
    # Qt's loop is C++ and python can't see signals there, so a no-op timer wakes python up every 200 ms
    previous = signal.signal(signal.SIGINT, lambda *_: win.close())
    tick = QTimer(interval=200, timeout=lambda: None)
    tick.start()
    engine.start()
    try:
        app.exec()
    finally:
        tick.stop()
        signal.signal(signal.SIGINT, previous)
    engine.stop()
    engine.wait(4000)
    return {"frames": engine.frames, "display_fps": engine.display_rate.rate,
            "latency_p50_ms": engine.latency.p50_ms}
