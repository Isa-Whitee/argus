"""turns a logged session into an offline html report, or csv files.

`argus report` makes one self-contained html page, `argus export` dumps the tables as csv.
"""

from __future__ import annotations

import csv
import html
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from argus.storage.sessions import DB_PATH, connect

SERIES = [("people", "People"), ("vehicles", "Vehicles"), ("animals", "Animals"), ("objects", "Other objects")]


def latest_session(db: sqlite3.Connection) -> int | None:
    row = db.execute("SELECT id FROM sessions WHERE frames > 0 ORDER BY id DESC LIMIT 1").fetchone()
    return row["id"] if row else None


def list_sessions(db: sqlite3.Connection) -> list[sqlite3.Row]:
    return db.execute("""SELECT s.id, s.started, s.ended, s.source, s.frames,
                                (SELECT COUNT(*) FROM tracks t WHERE t.session_id = s.id) AS objects,
                                (SELECT COUNT(*) FROM events e WHERE e.session_id = s.id) AS events
                         FROM sessions s ORDER BY s.id DESC""").fetchall()


def load(db: sqlite3.Connection, sid: int) -> dict:
    s = db.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
    if s is None:
        raise ValueError(f"no session #{sid}")
    return {
        "session": dict(s),
        "samples": [dict(r) for r in db.execute("SELECT * FROM samples WHERE session_id = ? ORDER BY t", (sid,))],
        "events": [dict(r) for r in db.execute("SELECT * FROM events WHERE session_id = ? ORDER BY t", (sid,))],
        "tracks": [dict(r) for r in db.execute(
            "SELECT * FROM tracks WHERE session_id = ? ORDER BY first_seen", (sid,))],
    }


def export_csv(db: sqlite3.Connection, sid: int, out_dir: Path) -> list[Path]:
    data = load(db, sid)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("tracks", "events", "samples"):
        rows = data[name]
        p = out_dir / f"session_{sid}_{name}.csv"
        with p.open("w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        paths.append(p)
    return paths


def _fmt_t(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _esc(x) -> str:
    return html.escape("" if x is None else str(x))


def _timeline_svg(samples: list[dict], W=920, H=280) -> str:
    """svg line chart of counts over time."""
    if len(samples) < 2:
        return '<p class="muted">Not enough samples for a timeline (needs ≥ 2 s of logging).</p>'
    L, R, T, B = 44, 120, 14, 30
    tmax = samples[-1]["t"] or 1.0
    ymax = max(1, max(max(s[k] or 0 for k, _ in SERIES) for s in samples))
    nice = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    step = next(n for n in nice if ymax / n <= 5)
    ytop = step * -(-ymax // step)
    X = lambda t: L + (W - L - R) * t / tmax
    Y = lambda v: T + (H - T - B) * (1 - v / ytop)
    parts = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Objects in view over time">']
    for v in range(0, int(ytop) + 1, step):
        y = Y(v)
        parts.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text class="tick" x="{L - 8}" y="{y + 4:.1f}" text-anchor="end">{v}</text>')
    ticks = 6
    for i in range(ticks + 1):
        t = tmax * i / ticks
        parts.append(f'<text class="tick" x="{X(t):.1f}" y="{H - 8}" text-anchor="middle">{_fmt_t(t)}</text>')
    ends = []
    for i, (key, label) in enumerate(SERIES):
        pts = " ".join(f"{X(s['t']):.1f},{Y(s[key] or 0):.1f}" for s in samples)
        parts.append(f'<polyline class="line s{i + 1}" points="{pts}"/>')
        ends.append([Y(samples[-1][key] or 0), label, i])
    ends.sort()
    for j in range(1, len(ends)):                       # keep end labels 14px apart
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 14)
    ends[-1][0] = min(ends[-1][0], H - B)               # but not below the plot
    for j in range(len(ends) - 2, -1, -1):
        ends[j][0] = min(ends[j][0], ends[j + 1][0] - 14)
    for y, label, i in ends:
        x = W - R + 8
        parts.append(f'<circle class="dot s{i + 1}" cx="{x:.1f}" cy="{y - 4:.1f}" r="4"/>'
                     f'<text class="endlabel" x="{x + 9:.1f}" y="{y:.1f}">{label}</text>')
    parts.append(f'<line id="cross" class="cross" x1="0" x2="0" y1="{T}" y2="{H - B}" visibility="hidden"/>')
    parts.append(f'<rect id="hit" x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="transparent"/>')
    parts.append("</svg>")
    return "".join(parts)


def _class_bars(tracks: list[dict], n=12) -> str:
    counts: dict[str, int] = {}
    for t in tracks:
        counts[t["label"]] = counts.get(t["label"], 0) + 1
    if not counts:
        return '<p class="muted">No objects logged.</p>'
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:n]
    mx = top[0][1]
    rows = "".join(
        f'<div class="bar-row" title="{_esc(k)}: {v}"><span class="bar-label">{_esc(k)}</span>'
        f'<span class="bar-track"><span class="bar" style="width:{100 * v / mx:.1f}%"></span></span>'
        f'<span class="bar-val">{v}</span></div>' for k, v in top)
    return f'<div class="bars">{rows}</div>'


def _table(rows: list[dict], cols: list[tuple[str, str]], limit: int | None = None) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for _, h in cols)
    body = []
    for r in rows[:limit] if limit else rows:
        cells = []
        for key, _ in cols:
            v = r.get(key)
            if key in ("t", "first_seen", "last_seen") and v is not None:
                v = _fmt_t(v)
            elif isinstance(v, float):
                v = f"{v:.2f}"
            cells.append(f"<td>{_esc(v)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    more = f'<p class="muted">Showing {limit} of {len(rows)}.</p>' if limit and len(rows) > limit else ""
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>{more}'


CSS = """
:root{--surface:#ffffff;--surface-2:#f6f6f6;--text:#191919;--text-2:#666666;--grid:#e6e6e6;
 --s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;color-scheme:light}
@media (prefers-color-scheme: dark){:root{--surface:#191919;--surface-2:#222222;--text:#efefef;
 --text-2:#9c9c9c;--grid:#333333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--text);
 font:14px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text",Helvetica,sans-serif}
main{max-width:1000px;margin:0 auto;padding:32px 24px 64px}
h1{font:600 22px/1.2 Menlo,monospace;letter-spacing:.12em;margin:0 0 4px}
h2{font-size:13px;letter-spacing:.12em;text-transform:uppercase;color:var(--text-2);margin:36px 0 10px;font-weight:600}
.muted{color:var(--text-2)}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:20px}
.tile{background:var(--surface-2);border-radius:8px;padding:14px 16px}.tile b{display:block;font:600 26px/1.1 Menlo,monospace}
.tile span{color:var(--text-2);font-size:12px}
.chart-box{position:relative}.chart{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.tick{fill:var(--text-2);font:11px Menlo,monospace}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.s1{stroke:var(--s1);fill:var(--s1)}.s2{stroke:var(--s2);fill:var(--s2)}.s3{stroke:var(--s3);fill:var(--s3)}.s4{stroke:var(--s4);fill:var(--s4)}
.line.s1,.line.s2,.line.s3,.line.s4{fill:none}.dot{stroke:var(--surface);stroke-width:2}
.endlabel{fill:var(--text);font-size:12px}.cross{stroke:var(--text-2);stroke-width:1}
.legend{display:flex;gap:18px;margin:0 0 8px;flex-wrap:wrap;font-size:12px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:6px;vertical-align:-1px}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--grid);border-radius:6px;
 padding:8px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;min-width:140px}
.tip div{display:flex;justify-content:space-between;gap:12px}.tip i{display:inline-block;width:8px;height:8px;border-radius:4px;margin-right:6px}
.bars{display:grid;gap:6px}.bar-row{display:grid;grid-template-columns:160px 1fr 40px;align-items:center;gap:10px}
.bar-label{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.bar-track{height:12px}
.bar{display:block;height:12px;background:var(--s1);border-radius:0 4px 4px 0;min-width:2px}.bar-val{font-family:Menlo,monospace;text-align:right}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12.5px}
th{text-align:left;color:var(--text-2);font-weight:600;border-bottom:1px solid var(--grid);padding:6px 8px}
td{border-bottom:1px solid var(--grid);padding:5px 8px;font-family:Menlo,monospace;font-size:12px}
details summary{cursor:pointer;color:var(--text-2);margin:10px 0}
"""

JS = """
const S = JSON.parse(document.getElementById('samples').textContent);
const KEYS = [['people','People',1],['vehicles','Vehicles',2],['animals','Animals',3],['objects','Other objects',4]];
const svg = document.querySelector('.chart'), hit = document.getElementById('hit'),
      cross = document.getElementById('cross'), tip = document.getElementById('tip');
if (svg && hit && S.length > 1) {
  const x0 = +hit.getAttribute('x'), w = +hit.getAttribute('width'), tmax = S[S.length-1].t || 1;
  const fmt = t => Math.floor(t/60) + ':' + String(Math.floor(t%60)).padStart(2,'0');
  hit.addEventListener('mousemove', ev => {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const t = Math.max(0, Math.min(tmax, (p.x - x0) / w * tmax));
    let best = S[0]; for (const s of S) if (Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
    const cx = x0 + w * best.t / tmax;
    cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
    tip.innerHTML = '<b>' + fmt(best.t) + '</b>' + KEYS.map(([k, n, i]) =>
      `<div><span><i style="background:var(--s${i})"></i>${n}</span><span>${best[k] ?? 0}</span></div>`).join('');
    const box = svg.parentElement.getBoundingClientRect();
    tip.style.display = 'block';
    let left = ev.clientX - box.left + 14; if (left + 170 > box.width) left -= 190;
    tip.style.left = left + 'px'; tip.style.top = (ev.clientY - box.top - 20) + 'px';
  });
  hit.addEventListener('mouseleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); });
}
"""


def render_html(data: dict) -> str:
    s, samples, events, tracks = data["session"], data["samples"], data["events"], data["tracks"]
    dur = (samples[-1]["t"] if samples else 0.0)
    started = datetime.fromtimestamp(s["started"]).strftime("%Y-%m-%d %H:%M")
    peak_people = max((x["people"] or 0 for x in samples), default=0)
    by_cat: dict[str, int] = {}
    for t in tracks:
        by_cat[t["category"]] = by_cat.get(t["category"], 0) + 1
    fps = [x["fps"] for x in samples if x["fps"]]
    tiles = [(_fmt_t(dur), "duration"), (len(tracks), "objects tracked"),
             (by_cat.get("person", 0), "people seen"), (by_cat.get("vehicle", 0), "vehicles seen"),
             (peak_people, "most people at once"), (len(events), "events"),
             (f"{sum(fps) / len(fps):.1f}" if fps else "—", "average FPS")]
    legend = "".join(f'<span><i style="background:var(--s{i + 1})"></i>{label}</span>'
                     for i, (_, label) in enumerate(SERIES))
    track_rows = [{**t, "postures": ", ".join(json.loads(t["postures"] or "[]")),
                   "seen_s": f"{(t['last_seen'] or 0) - (t['first_seen'] or 0):.1f}"} for t in tracks]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARGUS session #{s['id']}</title><style>{CSS}</style></head><body><main>
<h1>ARGUS // SESSION {s['id']}</h1>
<div class="muted">{_esc(started)} · {_esc(s['source'])} · {s['frames']} frames</div>
<div class="tiles">{"".join(f'<div class="tile"><b>{_esc(v)}</b><span>{_esc(k)}</span></div>' for v, k in tiles)}</div>
<h2>In view over time</h2>
<div class="legend">{legend}</div>
<div class="chart-box">{_timeline_svg(samples)}<div id="tip" class="tip"></div></div>
<details><summary>Timeline as a table</summary>{_table(samples, [("t", "Time"), ("people", "People"),
    ("vehicles", "Vehicles"), ("animals", "Animals"), ("objects", "Other objects"), ("moving", "Moving"),
    ("fps", "FPS"), ("luma", "Light")])}</details>
<h2>Objects by class</h2>{_class_bars(tracks)}
<h2>Events</h2>{_table(events, [("t", "Time"), ("kind", "Event"), ("track_id", "ID"), ("label", "Class"),
    ("detail", "Detail")], limit=300)}
<h2>Tracked objects</h2>{_table(track_rows, [("track_id", "ID"), ("name", "Name"), ("label", "Class"),
    ("first_seen", "First"), ("seen_s", "Seconds"), ("colors", "Colors"), ("text", "Text"),
    ("postures", "Postures"), ("max_speed", "Top speed (h/s)")], limit=500)}
<p class="muted" style="margin-top:40px">Generated offline by Argus. Stores labels and counts only —
no images, faces or body keypoints.</p>
<script type="application/json" id="samples">{json.dumps(samples)}</script>
<script>{JS}</script></main></body></html>"""


def write_report(sid: int | None = None, out_dir: Path = Path("captures/reports"),
                 db_path: Path = DB_PATH) -> Path:
    db = connect(db_path)
    sid = sid or latest_session(db)
    if sid is None:
        raise ValueError("no logged sessions yet — run `argus hud` or `argus run` first")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"session_{sid}.html"
    path.write_text(render_html(load(db, sid)))
    db.close()
    return path
