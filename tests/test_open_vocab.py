import time

import numpy as np
import pytest

from argus.analysis.color import colors_in_mask, dominant_color
from argus.analysis.scene import SceneModel
from argus.core.frame import Frame
from argus.core.worker import LatestFrameWorker, WorkerResult
from argus.perception.apple_scene import role_of_scene_label
from argus.perception.detection import Detection
from argus.perception.open_vocab import OpenDetection
from argus.perception.vocabulary import normalize_label, role_of
from argus.pipeline import Pipeline


# vocabulary roles and the people guard
def test_roles():
    assert role_of("driveway", 0.1) == "place"
    assert role_of("wall", 0.05) == "surface"
    assert role_of("bonnet", 0.02) == "object"
    assert role_of("cat tree", 0.6) == "surface"      # covers most of the frame -> scenery


def test_person_descriptors_become_person():
    for w in ("man", "woman", "girl", "tv actor", "businessman"):
        assert normalize_label(w) == "person"
    assert normalize_label("cat") == "cat"


def test_apple_scene_roles():
    assert role_of_scene_label("driveway") == "place"
    assert role_of_scene_label("outdoor") == "surface"
    assert role_of_scene_label("adult") is None        # people descriptors dropped
    assert role_of_scene_label("structure") is None    # too general
    assert role_of_scene_label("jeans") == "tag"


# colors
def test_mask_excludes_background():
    img = np.full((200, 200, 3), (240, 240, 240), np.uint8)       # white background
    img[60:140, 60:140] = (20, 20, 200)                           # red square
    poly = [(60, 60), (139, 60), (139, 139), (60, 139)]
    assert colors_in_mask(img, (0, 0, 200, 200), poly)[0][0] == "red"
    assert colors_in_mask(img, (0, 0, 200, 200))[0][0] == "white"   # no mask -> background wins


def test_two_tone():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :50] = (240, 240, 240)
    img[:, 50:] = (20, 20, 200)
    names = [n for n, _ in colors_in_mask(img, (0, 0, 100, 100))]
    assert set(names) == {"white", "red"}


@pytest.mark.parametrize("bgr,name", [((170, 200, 225), "beige"), ((200, 170, 245), "pink")])
def test_beige_and_pink(bgr, name):
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = bgr
    assert dominant_color(img, (0, 0, 300, 200))[0] == name


# scene model
def test_scene_votes_decay():
    s = SceneModel(half_life_s=1.0, show_threshold=0.6)
    s.update_classifications([("driveway", 0.9, "place")], now=0.0)
    assert s.top("places") == ["driveway"]
    s.update_classifications([("kitchen", 0.9, "place")], now=5.0)   # driveway decayed 2^-5
    assert s.top("places") == ["kitchen"]


# worker
def test_worker_skips_to_newest_frame():
    seen = []
    def slow(frame):
        time.sleep(0.05)
        seen.append(frame.index)
        return frame.index
    w = LatestFrameWorker(slow, name="t")
    for i in range(10):                        # 10 frames arrive while it's busy
        w.submit(Frame(np.zeros((2, 2, 3), np.uint8), i, float(i)))
        time.sleep(0.005)
    time.sleep(0.2)
    w.stop()
    assert seen[-1] == 9                       # newest frame processed
    assert len(seen) < 10                      # stale ones skipped


def test_worker_reports_errors():
    w = LatestFrameWorker(lambda f: 1 / 0, name="t")
    w.submit(Frame(np.zeros((2, 2, 3), np.uint8), 0, 0.0))
    time.sleep(0.1)
    assert isinstance(w.error, ZeroDivisionError)


# merging open-vocab results into tracks
class FakeDetector:
    conf = 0.35
    def __init__(self, dets): self.dets = dets
    def detect(self, image): return self.dets


def _pipeline_with_tracks(dets, n=5):
    p = Pipeline(FakeDetector(dets), display_conf=0.35)
    img = np.zeros((1080, 1920, 3), np.uint8)
    for i in range(n):
        tracks = p.process(Frame(img, i, i / 30))
    return p, tracks, Frame(img, n, n / 30)


def od(box, label, conf=0.8, colors=(("red", 0.9),)):
    return OpenDetection(*box, conf, label, role_of(label, 0.01), list(colors))


def test_merge_detail_parts_and_extras():
    car = Detection(100, 300, 500, 600, 0.9, 2, "car")
    p, tracks, frame = _pipeline_with_tracks([car])
    result = WorkerResult(frame.t_capture, [
        od((105, 305, 495, 595), "sports car"),          # same object -> detail + color
        od((120, 320, 300, 420), "bonnet", 0.6),          # inside the car -> part
        od((1200, 200, 1400, 500), "cat tree", 0.7),      # elsewhere -> extra object
        od((0, 0, 1920, 1080), "driveway", 0.7),          # place -> scene
    ])
    for _ in range(2):                                    # extras need 2 hits to confirm
        p._merge_open(result, frame)
    a = tracks[0].attrs
    assert a["detail"] == "sports car"
    assert a["colors"][0][0] == "red"
    assert "bonnet" in a["parts"]
    assert [t.label for t in p.extra_tracks] == ["cat tree"]
    assert p.scene.top("places") == ["driveway"]


def test_people_never_get_detail_labels():
    person = Detection(100, 100, 300, 700, 0.9, 0, "person")
    p, tracks, frame = _pipeline_with_tracks([person])
    p._merge_open(WorkerResult(frame.t_capture, [od((100, 100, 300, 700), "student")]), frame)
    assert "detail" not in tracks[0].attrs
