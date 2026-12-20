"""optional claude layer on top of the local models. off unless you run with --ask-claude.

every so often (or on `c`) one frame goes to claude for better names, album covers and a scene summary.
capped per session by calls and dollars. api key comes from the keychain or env, never the code.
people never get identified, and that's enforced in the prompt too.
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

from argus.recognition.albums import AlbumMatch, enroll_album, find_cover_quad
from argus.recognition.gallery import ALBUMS_DIR, load_album_index, slug

MODEL = "claude-opus-5-5"
SEND_LONG_SIDE = 1280      # downscale before sending to keep tokens down
EVERY_S = 10.0             # min gap between automatic looks
MAX_CALLS = 40             # hard caps per session. hit either and claude turns off
MAX_USD = 0.50             # and argus keeps going on the local models
CHANGE_THRESH = 10.0       # avg grey change on a tiny thumbnail that counts as "scene changed"
PRICE_IN, PRICE_OUT = 4.00 / 1e6, 20.00 / 1e6   # $/token

SYSTEM = """You are the semantic layer of a camera HUD. Fast local detectors have already boxed \
objects; you give them precise names and notice what they missed. Be concrete and visual: \
"tabby cat", "walnut record crate", "MacBook charger", not "object" or "animal".

Rules:
- People: name them only "person". Describe only what is visible (clothing, what they hold, pose). \
Never identify who anyone is, and never guess emotions, mood, age, weight, health or other personal traits.
- Album covers (vinyl, CD, cassette): identify the release from its design as a whole (artwork, layout, \
typography, logos, printed text). Never identify a pictured person from their face; the artist must come \
from recognizing the release. If unsure, confidence "low" and empty title/artist.
- Coordinates are pixels in the image you were sent, origin top-left.
- Keep names under 4 words and descriptions under 8 words."""


class SeenObject(BaseModel):
    ref: str            # a listed box ("T3", "E7") or "new" for something the detectors missed
    name: str
    description: str
    x1: int
    y1: int
    x2: int
    y2: int


class SeenAlbum(BaseModel):
    title: str
    artist: str
    year: str
    confidence: Literal["high", "medium", "low"]
    x1: int
    y1: int
    x2: int
    y2: int


class SceneLook(BaseModel):
    summary: str
    objects: list[SeenObject]
    albums: list[SeenAlbum]


@dataclass
class Look:
    """one finished look, in full-frame coords."""
    t_capture: float
    summary: str = ""
    named: dict[str, tuple[str, str]] = field(default_factory=dict)       # ref -> (name, description)
    new_objects: list[tuple[str, str, tuple]] = field(default_factory=list)  # (name, desc, box)
    albums: list[AlbumMatch] = field(default_factory=list)
    error: str | None = None


def encode(img: np.ndarray) -> tuple[str, float]:
    """downscale, jpeg, base64. returns (data, scale)."""
    k = min(1.0, SEND_LONG_SIDE / max(img.shape[:2]))
    if k < 1.0:
        img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.standard_b64encode(buf.tobytes()).decode(), k


def box_list(refs: list[tuple[str, str, tuple]], k: float) -> str:
    """local boxes as prompt text, in the sent image's pixels."""
    if not refs:
        return "The local detectors have nothing boxed right now."
    lines = [f"{r}: {label} at ({int(b[0]*k)}, {int(b[1]*k)}, {int(b[2]*k)}, {int(b[3]*k)})"
             for r, label, b in refs]
    return "Boxes from the local detectors (ref: label at x1, y1, x2, y2):\n" + "\n".join(lines)


def ask(client, image: np.ndarray, refs, model: str = MODEL) -> tuple[SceneLook | None, float, float, str | None]:
    """one api call. returns (answer, scale, cost in usd, error or None)."""
    data, k = encode(image)
    response = client.beta.messages.parse(
        model=model,
        max_tokens=8000,
        system=SYSTEM,
        output_config={"effort": "low"},      # just looking, no deep thinking needed, keeps it fast
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                  # retry the rare decline on a fallback model
        output_format=SceneLook,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            {"type": "text", "text": box_list(refs, k) + "\n\nName every listed box (use its ref), add up to "
             "8 notable objects the detectors missed (ref \"new\"), list any album covers, and summarize the scene."},
        ]}],
    )
    cost = response.usage.input_tokens * PRICE_IN + response.usage.output_tokens * PRICE_OUT
    if response.stop_reason == "refusal":
        return None, k, cost, "declined"
    return response.parsed_output, k, cost, None


class ClaudeVision:
    """runs looks on a background thread so the main loop never waits on the network."""

    def __init__(self, client, recognizer=None, root=ALBUMS_DIR, model: str = MODEL,
                 every_s: float = EVERY_S, max_calls: int = MAX_CALLS, max_usd: float = MAX_USD) -> None:
        self.client, self.recognizer, self.root, self.model = client, recognizer, root, model
        self.every_s, self.max_calls, self.max_usd = every_s, max_calls, max_usd
        self._last_thumb: np.ndarray | None = None
        self._last_refs: set[str] = set()
        self.calls, self.spent_usd, self.last_s = 0, 0.0, 0.0
        self.status = "READY"
        self.disabled_reason: str | None = None
        self.busy = False
        self._last_start = -1e9
        self._done: list[Look] = []
        self._lock = threading.Lock()

    def due(self) -> bool:
        return time.monotonic() - self._last_start >= self.every_s

    @staticmethod
    def _thumb(image: np.ndarray) -> np.ndarray:
        return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)

    def changed(self, image: np.ndarray, refs) -> bool:
        """only look if the picture changed or there's a new box. a still scene costs nothing."""
        if self._last_thumb is None:
            return True
        if {r for r, _, _ in refs} - self._last_refs:
            return True
        return float(np.abs(self._thumb(image) - self._last_thumb).mean()) > CHANGE_THRESH

    def _over_budget(self) -> bool:
        if self.calls >= self.max_calls or self.spent_usd >= self.max_usd:
            self.disabled_reason = self.status = f"BUDGET DONE ({self.calls} looks, ${self.spent_usd:.2f})"
            return True
        return False

    def request(self, image: np.ndarray, refs, t_capture: float, force: bool = False) -> bool:
        """start a look. False if busy, over budget, or nothing new.
        force=True (the `c` key) skips the timer and change check, never the budget."""
        if self.busy or self.disabled_reason or self._over_budget():
            return False
        if not force and (not self.due() or not self.changed(image, refs)):
            return False
        self._last_thumb, self._last_refs = self._thumb(image), {r for r, _, _ in refs}
        self.busy, self._last_start = True, time.monotonic()
        self.calls += 1
        self.status = "LOOKING…"
        threading.Thread(target=self._run, args=(image.copy(), list(refs), t_capture), daemon=True).start()
        return True

    def poll(self) -> list[Look]:
        with self._lock:
            out, self._done = self._done, []
        return out

    def _run(self, image: np.ndarray, refs, t_capture: float) -> None:
        import anthropic
        t0 = time.perf_counter()
        look = Look(t_capture)
        try:
            ans, k, cost, err = ask(self.client, image, refs, self.model)
            self.spent_usd += cost
            if ans is None:
                look.error, self.status = err, "CLAUDE DECLINED"
            else:
                self._convert(ans, k, image, look)
                self.status = f"OK {len(ans.objects)} OBJ {len(look.albums)} ALB"
        except anthropic.AuthenticationError:
            self.disabled_reason = self.status = look.error = "NO API KEY"
        except anthropic.BadRequestError as e:
            look.error = str(e)
            if "credit balance" in str(e).lower():
                self.disabled_reason = self.status = "NO API CREDITS"
            else:
                self.status = "API ERROR"
        except anthropic.APIError as e:      # network down, rate limited, server error
            look.error, self.status = str(e), "API UNREACHABLE"
        except Exception as e:               # a bad answer should never kill the hud
            look.error, self.status = repr(e), "BAD ANSWER"
        self.last_s = time.perf_counter() - t0
        with self._lock:
            self._done.append(look)
        self.busy = False

    def _convert(self, ans: SceneLook, k: float, image: np.ndarray, look: Look) -> None:
        h, w = image.shape[:2]

        def back(o) -> tuple[int, int, int, int]:
            x1, x2 = sorted((o.x1 / k, o.x2 / k))
            y1, y2 = sorted((o.y1 / k, o.y2 / k))
            return (max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2)))

        look.summary = ans.summary
        for o in ans.objects:
            if o.ref.lower() == "new":
                b = back(o)
                if b[2] - b[0] > 10 and b[3] - b[1] > 10:
                    look.new_objects.append((o.name, o.description, b))
            else:
                look.named[o.ref.upper()] = (o.name, o.description)
        for a in ans.albums:
            if a.confidence == "low" or not a.title:
                continue
            b = back(a)
            if b[2] - b[0] < 60 or b[3] - b[1] < 60:
                continue
            album_id = self._remember(image[b[1]:b[3], b[0]:b[2]], a)
            corners = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
            look.albums.append(AlbumMatch(album_id, a.title, a.artist, corners, 0))

    def _remember(self, cover: np.ndarray, a: SeenAlbum) -> str:
        """add a new cover to the local gallery so next time it's recognized offline."""
        known = {slug(f"{e['artist']} {e['title']}"): e["id"] for e in load_album_index(self.root)}
        album_id = known.get(slug(f"{a.artist} {a.title}"))
        if album_id is not None:
            return album_id
        quad = find_cover_quad(cover)
        if quad is not None:
            H = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [600, 0], [600, 600], [0, 600]]))
            cover = cv2.warpPerspective(cover, H, (600, 600))
        album_id = enroll_album(cover, a.title, a.artist, self.root)["id"]
        if self.recognizer is not None:
            self.recognizer.reload()
        return album_id
