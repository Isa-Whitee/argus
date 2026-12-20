"""focus mode: only sure, relevant stuff gets labels, and only so many."""
import numpy as np

from argus.core.frame import Frame
from argus.perception.detection import Detection
from argus.pipeline import Pipeline
from argus.ui.focus import MAX_LABELS, annotate_focus, mean_confidence, own_vehicle, select

SHAPE = (720, 1280, 3)


class Script:
    conf, backend = 0.35, "fake"

    def __init__(self, dets):
        self.dets = dets

    def detect(self, img):
        return list(self.dets)


def run(dets, frames=30):
    p = Pipeline(Script(dets), display_conf=0.35)
    img = np.zeros(SHAPE, np.uint8)
    for i in range(frames):
        tracks = p.process(Frame(img, i, i / 30))
    return p, tracks, frames / 30


def test_sure_vehicle_labelled_irrelevant_object_hidden():
    p, tracks, now = run([Detection(100, 300, 300, 420, 0.85, 2, "car"),
                          Detection(600, 300, 660, 380, 0.9, 41, "cup")])
    items = select(p, tracks, SHAPE, now)
    assert [it.lines[0] for it in items] == ["VEH 0001  CAR"]


def test_weak_detection_never_gets_a_name():
    p, tracks, now = run([Detection(100, 300, 300, 420, 0.40, 2, "car")])   # mean conf 0.40 < 0.5
    items = select(p, tracks, SHAPE, now)
    assert all(it.classifying for it in items)


def test_new_track_shows_classifying_first():
    p, tracks, now = run([Detection(100, 300, 300, 420, 0.85, 2, "car")], frames=8)   # 0.27 s old
    items = select(p, tracks, SHAPE, now)
    assert len(items) == 1 and items[0].lines == ["CLASSIFYING..."]


def test_own_dashboard_ignored():
    assert own_vehicle((0, 380, 1280, 720), SHAPE)
    assert not own_vehicle((400, 500, 700, 720), SHAPE)     # a near car touching the bottom: still shown
    p, tracks, now = run([Detection(0, 380, 1280, 720, 0.9, 2, "car")])
    assert select(p, tracks, SHAPE, now) == []


def test_label_budget_and_priority():
    dets = [Detection(20 + 110 * i, 300, 120 + 110 * i, 380, 0.9, 2, "car") for i in range(9)]
    dets.append(Detection(1150, 200, 1250, 400, 0.9, 0, "person"))
    p, tracks, now = run(dets)
    items = [it for it in select(p, tracks, SHAPE, now) if not it.classifying and it.lines]
    assert len(items) == MAX_LABELS
    assert any(it.lines[0].startswith("PER") for it in items)     # people outrank stopped cars


def test_mean_confidence_and_drawing():
    p, tracks, now = run([Detection(100, 300, 300, 420, 0.8, 2, "car")])
    assert abs(mean_confidence(tracks[0]) - 0.8) < 1e-6
    view = np.zeros(SHAPE, np.uint8)
    annotate_focus(view, p, tracks, now, "test", 30)
    assert view.any()


def test_steady_distant_car_counts_as_sure():
    # 0.38 every frame for 3 s is a real far away car, not a flicker
    p, tracks, now = run([Detection(100, 300, 150, 330, 0.38, 2, "car")], frames=90)
    items = select(p, tracks, SHAPE, now)
    assert items and not items[0].classifying and items[0].lines[0].startswith("VEH")


def test_text_goes_to_smallest_containing_box():
    from argus.plugins.signals import SignalsPlugin
    import time as _t
    sig = SignalsPlugin(reader=lambda img: [("NO STANDING", 0.95, (210, 120, 250, 140))])
    class Det:
        conf, backend = 0.35, "fake"
        def detect(self, img):
            return [Detection(180, 100, 300, 600, 0.9, 9, "traffic light"),   # big pole-sized box
                    Detection(200, 110, 260, 150, 0.9, 11, "stop sign")]      # the sign itself
    p = Pipeline(Det(), display_conf=0.35, plugins=[sig])
    img = np.zeros(SHAPE, np.uint8)
    for i in range(30):
        tracks = p.process(Frame(img, i, i / 30)); _t.sleep(0.04)
    sig.stop()
    sign = next(t for t in tracks if t.label == "stop sign")
    pole = next(t for t in tracks if t.label == "traffic light")
    assert sign.attrs.get("text") == "NO STANDING" and "text" not in pole.attrs


def test_label_near_top_goes_below_box_and_clears_header():
    from argus.ui.focus import _block, header
    view = np.zeros(SHAPE, np.uint8)
    placed = [header(view, "t", 1, 1.0)]
    _block(view, ["SIGN // TRAFFIC SIGN", '"NO STANDING"'], (20, 5, 120, 60), 1.0, placed=placed)
    hdr, lab = placed
    assert lab[1] >= 60                                         # below the box
    assert lab[1] > hdr[3] or lab[0] > hdr[2]                   # not on the header


def test_big_low_confidence_box_is_not_trusted():
    # storefront read as a "bus" at 0.42 the whole time, covering a quarter of the frame
    p, tracks, now = run([Detection(0, 300, 640, 720, 0.42, 5, "bus")], frames=120)
    assert all(it.classifying for it in select(p, tracks, SHAPE, now))


def test_crowd_gets_three_labels_and_a_bus_still_fits():
    dets = [Detection(100 + 90 * i, 300, 150 + 90 * i, 420 + 5 * i, 0.9, 0, "person") for i in range(8)]
    dets.append(Detection(900, 250, 1250, 450, 0.9, 5, "bus"))
    p, tracks, now = run(dets)
    items = select(p, tracks, SHAPE, now)
    texts = [it for it in items if it.lines]
    assert sum(it.lines[0].startswith("PER") for it in texts) == 3
    assert any(it.lines[0].endswith("BUS") for it in texts)
    assert sum(not it.lines for it in items) == 5             # the other five people: box only
    assert all("PERSON" not in it.lines[0] for it in texts)


def test_free_text_needs_two_reads_in_the_same_place():
    from types import SimpleNamespace
    entry = {"text": "WESTLAKE", "conf": 1.0, "box": (100, 100, 300, 150), "seen": 10.0,
             "host": None, "host_obj": None, "stable": False}
    sig = SimpleNamespace(name="signals", texts={"westlake": entry})
    p = SimpleNamespace(plugins=[sig], extra_tracks=())
    assert select(p, [], SHAPE, 10.2) == []                   # read once: could be left behind by a pan
    entry["stable"] = True
    assert [it.lines[1] for it in select(p, [], SHAPE, 10.2)] == ['"WESTLAKE"']
    assert select(p, [], SHAPE, 12.0) == []                   # too old to still be in the right place
