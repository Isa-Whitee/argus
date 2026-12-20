"""logs every session to sqlite (data/argus.db).

only labels and numbers go in. never images, faces or body keypoints.
writes get batched and flushed once a second so the main loop never waits on disk.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from argus.analysis.motion import MOVING, STATIONARY
from argus.perception.yolo import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "argus.db"
FLUSH_S = 1.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL NOT NULL, ended REAL,
  source TEXT, frames INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS tracks (
  session_id INTEGER NOT NULL, track_id INTEGER NOT NULL, label TEXT, category TEXT, name TEXT,
  first_seen REAL, last_seen REAL, frames INTEGER, max_speed REAL, colors TEXT, text TEXT, postures TEXT,
  PRIMARY KEY (session_id, track_id));
CREATE TABLE IF NOT EXISTS events (
  session_id INTEGER NOT NULL, t REAL NOT NULL, kind TEXT NOT NULL, track_id INTEGER, label TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS samples (
  session_id INTEGER NOT NULL, t REAL NOT NULL, people INTEGER, vehicles INTEGER, animals INTEGER,
  objects INTEGER, moving INTEGER, fps REAL, luma REAL);
CREATE INDEX IF NOT EXISTS events_by_session ON events (session_id, t);
CREATE INDEX IF NOT EXISTS samples_by_session ON samples (session_id, t);
"""


def close_orphans(db: sqlite3.Connection) -> int:
    """sessions that crashed never got an end time, so use their last sample."""
    with db:
        cur = db.execute("""UPDATE sessions SET ended = started + COALESCE(
                              (SELECT MAX(t) FROM samples WHERE session_id = sessions.id), 0)
                            WHERE ended IS NULL""")
    return cur.rowcount


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    db.row_factory = sqlite3.Row
    return db


def _display_name(t) -> str:
    a = t.attrs
    return a.get("name") or a.get("ai_name") or a.get("detail") or t.label


class SessionLogger:
    """plugin that watches tracks and writes the session to sqlite."""

    name = "log"

    def __init__(self, source: str, path: Path = DB_PATH, fps_fn=None) -> None:
        self.db = connect(path)
        self.path = path
        close_orphans(self.db)
        cur = self.db.execute("INSERT INTO sessions (started, source) VALUES (?, ?)", (time.time(), source))
        self.db.commit()
        self.session_id = cur.lastrowid
        self.fps_fn = fps_fn or (lambda: 0.0)
        self.t0: float | None = None
        self.frames = 0
        self.records: dict[int, dict] = {}       # track id -> row being built
        self.active: set[int] = set()
        self.prev: dict[int, dict] = {}          # last motion/light/text/gestures per track
        self.pending: list[tuple] = []
        self.n_events = 0
        self._last_flush = None

    def update(self, pipeline, frame, tracks, now: float) -> None:
        if self.t0 is None:
            self.t0, self._last_flush = now, now
        t = now - self.t0
        self.frames += 1
        visible = [tr for tr in tracks if tr.confirmed and not tr.attrs.get("on_cover")]
        for tr in visible:
            a = tr.attrs
            rec = self.records.get(tr.id)
            if rec is None:
                rec = self.records[tr.id] = {"label": tr.label, "category": tr.category, "first_seen": t,
                                             "frames": 0, "max_speed": 0.0, "colors": "", "text": "",
                                             "postures": set(), "name": tr.label}
                self._event(t, "appeared", tr, tr.category)
            if tr.id not in self.active:
                self.active.add(tr.id)
            rec.update(last_seen=t, name=_display_name(tr))
            rec["frames"] += 1
            rec["max_speed"] = max(rec["max_speed"], float(a.get("rel_speed") or 0.0))
            if a.get("colors"):
                rec["colors"] = "/".join(n for n, _ in a["colors"])
            elif a.get("color"):
                rec["colors"] = a["color"]
            if a.get("posture"):
                rec["postures"].add(a["posture"])
            p = self.prev.setdefault(tr.id, {})
            for key, kind in (("motion", None), ("light", "light"), ("text", "text"), ("posture", "posture")):
                val = a.get(key)
                if val and val != p.get(key):
                    if key == "motion":
                        if val in (MOVING, STATIONARY) and p.get(key) in (MOVING, STATIONARY):
                            self._event(t, "started moving" if val == MOVING else "stopped", tr, "")
                    else:
                        self._event(t, kind, tr, val)
                        if key == "text":
                            rec["text"] = val
                    p[key] = val
            for g in a.get("gestures", []):
                if g not in p.setdefault("gestures", set()):
                    self._event(t, "gesture", tr, g)
            p["gestures"] = set(a.get("gestures", []))
        alive = {tr.id for tr in pipeline.tracker.tracks}
        for tid in list(self.active):
            if tid not in alive:                     # tracker dropped it, so it left
                self.active.discard(tid)
                rec = self.records[tid]
                self.pending.append(("event", (self.session_id, t, "left", tid, rec["label"],
                                               f"{rec['last_seen'] - rec['first_seen']:.1f}s in view")))
                self.n_events += 1
        if now - self._last_flush >= FLUSH_S:
            self._last_flush = now
            self._sample(t, visible, pipeline)
            self.flush()

    def _event(self, t, kind, tr, detail) -> None:
        self.pending.append(("event", (self.session_id, t, kind, tr.id, tr.label, str(detail))))
        self.n_events += 1

    def _sample(self, t, visible, pipeline) -> None:
        cats = [tr.category for tr in visible]
        env = next((p for p in pipeline.plugins if getattr(p, "name", "") == "environment"), None)
        self.pending.append(("sample", (self.session_id, t, cats.count("person"), cats.count("vehicle"),
                                        cats.count("animal"),
                                        len(visible) - sum(cats.count(c) for c in ("person", "vehicle", "animal"))
                                        + len(pipeline.extra_tracks),
                                        sum(tr.attrs.get("motion") == MOVING for tr in visible),
                                        float(self.fps_fn()), env.luma if env else None)))

    def flush(self) -> None:
        with self.db:
            for kind, row in self.pending:
                if kind == "event":
                    self.db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)", row)
                else:
                    self.db.execute("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", row)
            self.pending = []
            for tid, r in self.records.items():
                self.db.execute(
                    "INSERT OR REPLACE INTO tracks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (self.session_id, tid, r["label"], r["category"], r["name"], r["first_seen"], r["last_seen"],
                     r["frames"], r["max_speed"], r["colors"], r["text"], json.dumps(sorted(r["postures"]))))
            self.db.execute("UPDATE sessions SET frames = ? WHERE id = ?", (self.frames, self.session_id))

    def draw(self, view, pipeline, tracks, t_capture: float) -> None:
        pass

    def section(self, pipeline, tracks):
        return ("Session log", [
            ("SESSION", f"#{self.session_id}  ·  {len(self.records)} objects  ·  {self.n_events} events"),
            ("DB", str(self.path.relative_to(PROJECT_ROOT)) if self.path.is_relative_to(PROJECT_ROOT) else str(self.path)),
        ])

    def stop(self) -> None:
        if self.db is None:
            return
        self.flush()
        with self.db:
            self.db.execute("UPDATE sessions SET ended = ?, frames = ? WHERE id = ?",
                            (time.time(), self.frames, self.session_id))
        self.db.close()
        self.db = None
