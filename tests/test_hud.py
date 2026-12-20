"""the HUD running headless (qt offscreen) on a fake video."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from argus.capture.sources import FileSource
from argus.capture.threaded import ThreadedCapture
from argus.perception.detection import Detection
from argus.pipeline import Pipeline
from argus.ui.hud import Engine, HudWindow, track_rows


class MovingDetector:
    """a car sliding right and a cat sitting still."""
    conf = 0.35
    backend = "fake"

    def __init__(self):
        self.n = 0

    def detect(self, image):
        self.n += 1
        x = 20 + 2 * self.n
        return [Detection(x, 60, x + 80, 120, 0.9, 2, "car"), Detection(200, 150, 260, 220, 0.9, 15, "cat")]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def run_window(app, video, pipeline, ms=4000, until=None):
    cap = ThreadedCapture(FileSource(video, realtime=True), drop_frames=False)
    cap.start()
    engine = Engine(cap, pipeline)
    win = HudWindow(engine)
    win.show()
    engine.start()
    deadline = QTimer(singleShot=True, interval=ms, timeout=app.quit)
    deadline.start()
    poll = QTimer(interval=20, timeout=lambda: (until and until(win)) and app.quit())
    poll.start()
    app.exec()
    poll.stop()
    win.close()
    cap.stop()
    return win, engine


def test_hud_shows_video_and_tracks(app, sample_video, tmp_path):
    p = Pipeline(MovingDetector(), display_conf=0.35)
    win, engine = run_window(app, sample_video, p, until=lambda w: w.end_reason is not None)
    assert win.frames_shown >= 50 and win.end_reason == "end of video"
    labels = {win.table.item(r, 2).text() for r in range(win.table.rowCount())}
    assert {"VEHICLE", "ANIMAL"} <= labels
    assert win.video.image is not None and win.video.image.width() == 320
    win.grab().save(str(tmp_path / "hud.png"))   # renders without error


def test_hud_without_detection(app, sample_video):
    win, engine = run_window(app, sample_video, None, until=lambda w: w.end_reason is not None)
    assert win.frames_shown >= 50 and win.table.rowCount() == 0
    assert not win.btn_detect.isEnabled()


def test_track_rows_states():
    p = Pipeline(MovingDetector(), display_conf=0.35)
    img = np.zeros((240, 320, 3), np.uint8)
    from argus.core.frame import Frame
    for i in range(40):
        tracks = p.process(Frame(img, i, i / 30))
    rows = {r[1]: r for r in track_rows(tracks, 39 / 30)}
    assert rows["CAR"][3].startswith("MOVING") and rows["CAT"][3].startswith("STOPPED")


def test_hud_records_playable_video(app, sample_video, tmp_path):
    import cv2
    cap = ThreadedCapture(FileSource(sample_video, realtime=True), drop_frames=False)
    cap.start()
    engine = Engine(cap, Pipeline(MovingDetector(), display_conf=0.35), snapshot_dir=tmp_path)
    win = HudWindow(engine)
    win.show()
    win.btn_rec.click()                              # start recording, like pressing R
    engine.start()
    stop_rec = QTimer(singleShot=True, interval=1200, timeout=win.btn_rec.click)   # stop after ~1.2 s
    stop_rec.start()                                 # keep a reference or the QTimer gets garbage collected
    deadline = QTimer(singleShot=True, interval=4000, timeout=app.quit)
    deadline.start()
    poll = QTimer(interval=20, timeout=lambda: win.end_reason and app.quit())
    poll.start()
    app.exec()
    poll.stop()
    win.close()
    cap.stop()
    path = engine.last_recording
    assert path is not None and path.exists()
    v = cv2.VideoCapture(str(path))
    n = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = v.read()
    assert ok and frame.shape[:2] == (240, 320) and 20 <= n <= 45
