"""the claude layer with a fake API client. no network, no credits spent."""
import time
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics.utils import ASSETS

from argus.core.frame import Frame
from argus.perception.detection import Detection
from argus.pipeline import Pipeline
from argus.recognition.albums import AlbumRecognizer
from argus.recognition.claude_vision import ClaudeVision, SceneLook, SeenAlbum, SeenObject


class FakeMessages:
    def __init__(self, answer, cost_tokens=(1500, 300), fail=False):
        self.answer, self.tokens, self.fail, self.calls = answer, cost_tokens, fail, []

    def parse(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise ValueError("garbled")
        answer = self.answer(kw) if callable(self.answer) else self.answer
        return SimpleNamespace(stop_reason="end_turn", parsed_output=answer,
                               usage=SimpleNamespace(input_tokens=self.tokens[0], output_tokens=self.tokens[1]))


def fake_client(answer, **kw):
    msgs = FakeMessages(answer, **kw)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


def wait_idle(cv, timeout=5.0):
    t0 = time.time()
    while cv.busy and time.time() - t0 < timeout:
        time.sleep(0.01)


def textured(seed, shape=(720, 1280, 3)):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, shape, dtype=np.uint8), (9, 9), 0)


EMPTY = SceneLook(summary="a desk", objects=[], albums=[])


def test_request_sends_downscaled_frame_and_box_refs():
    client, msgs = fake_client(EMPTY)
    cv = ClaudeVision(client, every_s=0)
    img = textured(0, (1080, 1920, 3))
    assert cv.request(img, [("T1", "cat", (960, 540, 1200, 900))], 0.0)
    wait_idle(cv)
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["output_format"] is SceneLook
    text = kw["messages"][0]["content"][1]["text"]
    assert "T1: cat at (640, 360, 800, 600)" in text          # 1920 -> 1280 means scale 2/3
    assert "Never identify who anyone is" in kw["system"]


def test_static_scene_costs_nothing():
    client, msgs = fake_client(EMPTY)
    cv = ClaudeVision(client, every_s=0)
    img = textured(1)
    refs = [("T1", "cat", (0, 0, 100, 100))]
    assert cv.request(img, refs, 0.0)
    wait_idle(cv)
    for _ in range(5):
        assert not cv.request(img, refs, 0.0)                 # same picture, same objects
    assert len(msgs.calls) == 1
    assert cv.request(img, refs + [("T2", "cup", (0, 0, 50, 50))], 0.0)   # something new appeared
    wait_idle(cv)
    moved = img.copy()
    cv2.rectangle(moved, (300, 150), (1000, 650), (250, 250, 250), -1)     # something big came into view
    assert cv.request(moved, refs, 0.0) is True


def test_budget_caps_calls_and_dollars():
    client, msgs = fake_client(EMPTY, cost_tokens=(50_000, 10_000))     # $0.40 per look
    cv = ClaudeVision(client, every_s=0, max_usd=0.50)
    for seed in range(5):
        cv.request(textured(seed), [], 0.0, force=True)
        wait_idle(cv)
    assert len(msgs.calls) == 2 and cv.disabled_reason.startswith("BUDGET DONE")
    client, msgs = fake_client(EMPTY)
    cv = ClaudeVision(client, every_s=0, max_calls=3)
    for seed in range(6):
        cv.request(textured(seed), [], 0.0, force=True)
        wait_idle(cv)
    assert len(msgs.calls) == 3


def test_bad_answer_does_not_crash():
    client, _ = fake_client(EMPTY, fail=True)
    cv = ClaudeVision(client, every_s=0)
    cv.request(textured(0), [], 0.0)
    wait_idle(cv)
    assert cv.poll()[0].error and cv.status == "BAD ANSWER"


class FakeDetector:
    conf = 0.35
    def __init__(self, dets): self.dets = dets
    def detect(self, image): return self.dets


def test_pipeline_names_tracks_and_learns_album(tmp_path):
    frame_img = textured(7)
    cover = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg"))[100:910, :], (360, 360))
    frame_img[200:560, 820:1180] = cover
    cat = Detection(100, 300, 400, 650, 0.9, 15, "cat")
    person = Detection(450, 100, 700, 700, 0.9, 0, "person")
    import re

    def answer(kw):          # like Claude: name the boxes it was actually given
        refs = dict((lab, ref) for ref, lab in re.findall(r"^(\w\d+): (\w+) at", kw["messages"][0]["content"][1]["text"], re.M))
        objs = []
        if "cat" in refs:
            objs.append(SeenObject(ref=refs["cat"], name="tabby cat", description="lying on rug", x1=0, y1=0, x2=1, y2=1))
        if "person" in refs:
            objs.append(SeenObject(ref=refs["person"], name="Taylor", description="blue hoodie", x1=0, y1=0, x2=1, y2=1))
        objs.append(SeenObject(ref="new", name="cat tree", description="beige carpeted tower",
                               x1=10, y1=10, x2=90, y2=290))
        return SceneLook(summary="living room with a record on the shelf", objects=objs,
                         albums=[SeenAlbum(title="Cero Emisiones", artist="EMT Madrid", year="",
                                           confidence="high", x1=820, y1=200, x2=1180, y2=560)])
    client, msgs = fake_client(answer)
    albums = AlbumRecognizer(tmp_path)
    cv = ClaudeVision(client, recognizer=albums, root=tmp_path, every_s=0)
    p = Pipeline(FakeDetector([cat, person]), display_conf=0.35, claude=cv)
    t = 0.0
    for _ in range(40):                       # until the look has been folded in
        tracks = p.process(Frame(frame_img, int(t * 30), t))
        wait_idle(cv)
        t += 1 / 30
        if any(tr.attrs.get("ai_name") for tr in tracks):
            break
    by_label = {tr.label: tr for tr in tracks}
    assert by_label["cat"].attrs["ai_name"] == "tabby cat"
    assert "ai_name" not in by_label["person"].attrs          # people stay "person", never a name
    assert p.ai_objects[0][0] == "cat tree"
    assert [m.title for m, _ in p.albums.values()] == ["Cero Emisiones"]
    # cover's in the local gallery now, so it's found without asking claude again
    assert len(albums) == 1
    assert [m.title for m in albums.recognize(frame_img)] == ["Cero Emisiones"]
