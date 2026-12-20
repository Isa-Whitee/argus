"""posture/gesture geometry on hand-made skeletons, plus the real pose model."""
import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

from argus.analysis.posture import angle, classify_posture, gestures, torso_tilt


def body(**pts):
    """17x3 keypoints, anything not given is invisible (conf 0)."""
    k = np.zeros((17, 3))
    names = dict(nose=0, lsh=5, rsh=6, lel=7, rel=8, lwr=9, rwr=10,
                 lhip=11, rhip=12, lkn=13, rkn=14, lan=15, ran=16)
    for n, (x, y) in pts.items():
        k[names[n]] = (x, y, 0.9)
    return k


# person ~400 px tall, torso 100 px. y goes down
STAND = dict(nose=(200, 60), lsh=(180, 100), rsh=(220, 100), lel=(175, 150), rel=(225, 150),
             lwr=(172, 195), rwr=(228, 195), lhip=(185, 200), rhip=(215, 200),
             lkn=(185, 300), rkn=(215, 300), lan=(185, 400), ran=(215, 400))


def test_angle_basics():
    assert angle(np.array([0, 0]), np.array([1, 0]), np.array([2, 0])) == pytest.approx(180)
    assert angle(np.array([1, 0]), np.array([0, 0]), np.array([0, 1])) == pytest.approx(90)


def test_standing():
    k = body(**STAND)
    assert torso_tilt(k) == pytest.approx(0, abs=1)
    assert classify_posture(k) == "standing"
    assert gestures(k) == []


def test_sitting():
    # thighs horizontal toward camera-right, shins straight down, hips stay high
    k = body(**{**STAND, "lkn": (285, 205), "rkn": (315, 205), "lan": (285, 300), "ran": (315, 300)})
    assert classify_posture(k) == "sitting"


def test_crouching():
    # knees forward and up, hips dropped to just above the ankles
    k = body(**{**STAND, "lsh": (180, 230), "rsh": (220, 230), "lhip": (185, 330), "rhip": (215, 330),
                "lkn": (240, 300), "rkn": (270, 300), "lan": (190, 400), "ran": (220, 400)})
    assert classify_posture(k) == "crouching"


def test_lying():
    k = body(lsh=(100, 300), rsh=(100, 330), lhip=(220, 300), rhip=(220, 330),
             lkn=(320, 300), rkn=(320, 330), lan=(420, 300), ran=(420, 330))
    assert classify_posture(k) == "lying"


def test_not_enough_visible():
    assert classify_posture(body(nose=(1, 1), lsh=(0, 0))) is None


def test_hand_raised_and_pointing():
    k = body(**{**STAND, "rel": (230, 60), "rwr": (235, 20)})
    assert gestures(k) == ["hand raised"]
    k = body(**{**STAND, "lel": (175, 40), "lwr": (170, 10), "rel": (230, 60), "rwr": (235, 20)})
    assert gestures(k) == ["both hands raised"]
    k = body(**{**STAND, "rel": (270, 102), "rwr": (320, 104)})     # arm straight out, level
    assert gestures(k) == ["pointing right"]


@pytest.mark.slow
def test_real_model_on_sample_photo():
    from argus.perception.pose import PoseEstimator
    est = PoseEstimator()
    dets = est.detect(cv2.imread(str(ASSETS / "bus.jpg")))
    assert len(dets) >= 3
    postures = [classify_posture(d.keypoints) for d in dets]
    assert postures.count("standing") >= 2          # people on the pavement are standing/walking


def test_plugin_attaches_pose_to_person_track_and_votes():
    import time
    from argus.core.frame import Frame
    from argus.perception.detection import Detection
    from argus.perception.pose import PoseDet
    from argus.pipeline import Pipeline
    from argus.plugins.pose import PosePlugin

    class FakeDet:
        conf, backend = 0.35, "fake"
        def detect(self, img):
            return [Detection(160, 50, 240, 410, 0.9, 0, "person"), Detection(400, 300, 470, 380, 0.9, 15, "cat")]

    raised = body(**{**STAND, "rel": (230, 60), "rwr": (235, 20)})

    class FakePose:
        def detect(self, img):
            return [PoseDet((165, 10, 240, 405), 0.9, raised)]

    plug = PosePlugin(FakePose())
    p = Pipeline(FakeDet(), display_conf=0.35, plugins=[plug])
    img = np.zeros((480, 640, 3), np.uint8)
    for i in range(30):
        tracks = p.process(Frame(img, i, i / 30))
        time.sleep(0.005)               # let the pose worker finish
    plug.stop()
    person = next(t for t in tracks if t.label == "person")
    cat = next(t for t in tracks if t.label == "cat")
    assert person.attrs["posture"] == "standing" and person.attrs["gestures"] == ["hand raised"]
    assert "keypoints" not in cat.attrs                      # pose only ever goes on people
    title, rows = plug.section(p, tracks)
    assert dict(rows)["POSTURE"] == "STANDING 1"
    view = img.copy()
    plug.draw(view, p, tracks, 29 / 30)
    assert view.any()                                        # skeleton drawn
