"""session logging to sqlite, the html report and csv export."""
import csv

import numpy as np

from argus.core.frame import Frame
from argus.perception.detection import Detection
from argus.pipeline import Pipeline
from argus.storage.report import export_csv, latest_session, list_sessions, load, write_report
from argus.storage.sessions import SessionLogger, connect


class Script:
    """car drives right for 2 s then parks, a person is around from 1 s to 3 s."""
    conf, backend = 0.35, "fake"

    def __init__(self):
        self.t = 0.0

    def detect(self, img):
        x = 50 + 200 * min(self.t, 2.0)
        dets = [Detection(x, 300, x + 160, 400, 0.9, 2, "car")]
        if 1.0 <= self.t <= 3.0:
            dets.append(Detection(700, 100, 760, 300, 0.9, 0, "person"))
        return dets


def run_script(tmp_path, seconds=6.0):
    det = Script()
    log = SessionLogger(source="test", path=tmp_path / "t.db", fps_fn=lambda: 30.0)
    p = Pipeline(det, display_conf=0.35, plugins=[log])
    img = np.zeros((480, 960, 3), np.uint8)
    for i in range(int(seconds * 30)):
        det.t = i / 30
        p.process(Frame(img, i, i / 30))
    log.stop()
    return log


def test_session_logged(tmp_path):
    log = run_script(tmp_path)
    db = connect(tmp_path / "t.db")
    assert latest_session(db) == log.session_id
    data = load(db, log.session_id)
    kinds = [(e["kind"], e["label"]) for e in data["events"]]
    assert ("appeared", "car") in kinds and ("appeared", "person") in kinds
    assert ("left", "person") in kinds                      # left once the tracker gave up on it
    assert ("stopped", "car") in kinds                      # parked after 2 s
    assert 4 <= len(data["samples"]) <= 6                   # one sample per second
    assert max(s["people"] for s in data["samples"]) == 1
    car = next(t for t in data["tracks"] if t["label"] == "car")
    assert car["max_speed"] > 0.5 and car["frames"] > 100
    assert data["session"]["ended"] is not None and data["session"]["frames"] == 180
    assert list_sessions(db)[0]["objects"] == 2


def test_report_and_csv(tmp_path):
    log = run_script(tmp_path)
    path = write_report(log.session_id, tmp_path / "reports", db_path=tmp_path / "t.db")
    html = path.read_text()
    assert "ARGUS // SESSION" in html and "<polyline" in html and "Timeline as a table" in html
    assert "stopped" in html and "car" in html
    paths = export_csv(connect(tmp_path / "t.db"), log.session_id, tmp_path / "csv")
    rows = list(csv.DictReader(paths[1].open()))
    assert {r["kind"] for r in rows} >= {"appeared", "left", "stopped"}


def test_no_images_or_keypoints_stored(tmp_path):
    log = run_script(tmp_path, seconds=2)
    db = connect(tmp_path / "t.db")
    cols = {r[1] for tbl in ("sessions", "tracks", "events", "samples")
            for r in db.execute(f"PRAGMA table_info({tbl})")}
    assert not any(c in cols for c in ("image", "keypoints", "face", "crop"))


def test_crashed_session_is_closed_next_time(tmp_path):
    log = SessionLogger(source="crash", path=tmp_path / "t.db")
    log.pending.append(("sample", (log.session_id, 42.0, 0, 0, 0, 0, 0, 30.0, None)))
    log.flush()
    log.db.close()                                      # "crash": stop() never runs
    SessionLogger(source="next", path=tmp_path / "t.db").stop()
    db = connect(tmp_path / "t.db")
    s = db.execute("SELECT started, ended FROM sessions WHERE id = ?", (log.session_id,)).fetchone()
    assert abs(s["ended"] - s["started"] - 42.0) < 1e-6
