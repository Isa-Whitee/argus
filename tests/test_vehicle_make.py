"""car make: the reader stays quiet when unsure, and the plugin's voting. uses a fake reader, no model."""
import time

import numpy as np

from argus.core.frame import Frame
from argus.perception.car_make import MAKES, NOT_A_MAKE, pick_make
from argus.perception.detection import Detection
from argus.pipeline import Pipeline
from argus.plugins.vehicle_make import VehicleMakePlugin, decide
from argus.ui.focus import select

SHAPE = (720, 1280, 3)


def probs(**by_name):
    names = MAKES + NOT_A_MAKE
    p = np.zeros(len(names))
    for k, v in by_name.items():
        p[names.index(k.replace("_", " "))] = v
    return p


def test_reader_answers_only_when_one_make_dominates():
    assert pick_make(probs(Toyota=0.8, Honda=0.1, a_person=0.1)) == "Toyota"
    assert pick_make(probs(Toyota=0.45, Honda=0.45, a_person=0.1)) is None        # two makes tie
    assert pick_make(probs(Toyota=0.1, a_blurry_photo_of_a_car=0.9)) is None      # mostly "can't tell"


def test_votes_need_two_and_a_clear_majority():
    assert decide({}) is None
    assert decide({"Toyota": 2}) is None
    assert decide({"Toyota": 3}) == "Toyota"
    assert decide({"Toyota": 3, "Honda": 3}) is None
    assert decide({"Toyota": 5, "Honda": 1}) == "Toyota"


class Script:
    conf, backend = 0.35, "fake"

    def __init__(self, dets):
        self.dets = dets

    def detect(self, img):
        return list(self.dets)


def run(dets, reader, frames=60):
    plugin = VehicleMakePlugin(reader=reader)
    p = Pipeline(Script(dets), display_conf=0.35, plugins=[plugin])
    img = np.zeros(SHAPE, np.uint8)
    try:
        for i in range(frames):
            tracks = p.process(Frame(img, i, i / 30))
            time.sleep(0.02)
    finally:
        plugin.stop()
    return p, tracks, frames / 30


def test_car_gets_a_make_and_bus_and_person_are_never_asked():
    asked = []

    def reader(crop):
        asked.append(crop.shape[:2])
        return "Subaru"

    dets = [Detection(100, 300, 400, 480, 0.9, 2, "car"), Detection(600, 200, 1000, 500, 0.9, 5, "bus"),
            Detection(1100, 300, 1160, 460, 0.9, 0, "person")]
    p, tracks, now = run(dets, reader)
    by = {t.label: t for t in tracks}
    assert by["car"].attrs.get("make") == "Subaru"
    assert "make" not in by["bus"].attrs and "make" not in by["person"].attrs
    assert set(asked) == {(180, 300)}                               # only the car's crop was ever read
    heads = [it.lines[0] for it in select(p, tracks, SHAPE, now) if it.lines]
    assert "VEH 0001  SUBARU CAR" in heads


def test_unsure_reader_leaves_plain_car_and_stops_asking():
    calls = []
    p, tracks, now = run([Detection(100, 300, 400, 480, 0.9, 2, "car")], lambda c: calls.append(1), frames=120)
    car = tracks[0]
    assert car.attrs.get("make") is None
    assert [it.lines[0] for it in select(p, tracks, SHAPE, now)] == ["VEH 0001  CAR"]
    assert len(calls) <= 12


def test_small_far_car_is_not_read():
    calls = []
    run([Detection(100, 300, 150, 340, 0.9, 2, "car")], lambda c: calls.append(1), frames=30)
    assert calls == []
