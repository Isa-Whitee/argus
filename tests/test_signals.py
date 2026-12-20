"""traffic light colors, OCR sticking to things + the plate guard, environment."""
import time

import cv2
import numpy as np
import pytest

from argus.analysis.traffic import light_state, luminance_level
from argus.core.frame import Frame
from argus.perception.detection import Detection
from argus.pipeline import Pipeline
from argus.plugins.signals import EnvironmentPlugin, SignalsPlugin, looks_like_plate

LAMP = {"red": (40, 40, 255), "yellow": (40, 210, 255), "green": (150, 255, 60)}   # BGR, bright + saturated


def light_img(lit: str, horizontal=False):
    img = np.full((150, 60, 3), 25, np.uint8)                  # dark housing
    for i, color in enumerate(("red", "yellow", "green")):
        c = LAMP[color] if color == lit else (45, 45, 55)      # unlit lamps are dim
        cv2.circle(img, (30, 25 + 50 * i), 18, c, -1)
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if horizontal else img


@pytest.mark.parametrize("state", ["red", "yellow", "green"])
@pytest.mark.parametrize("horizontal", [False, True])
def test_light_state(state, horizontal):
    assert light_state(light_img(state, horizontal)) == state


def test_light_state_unlit_or_white_glare():
    assert light_state(light_img("none")) is None
    glare = light_img("none")
    cv2.circle(glare, (30, 75), 18, (250, 250, 250), -1)       # bright but unsaturated
    assert light_state(glare) is None


def test_luminance_levels():
    assert luminance_level(np.full((90, 160, 3), 200, np.uint8))[0] == "BRIGHT"
    assert luminance_level(np.full((90, 160, 3), 20, np.uint8))[0] == "DARK"


def test_near_duplicates_merge_and_people_get_no_text():
    reads = iter([[("lin miniles 100% electri", 0.9, (150, 150, 350, 190))],
                  [("lin miniles 100% elcetri", 0.9, (150, 150, 350, 190))],
                  [("EXIT", 0.9, (705, 120, 740, 140))]])       # printed behind the person
    sig = SignalsPlugin(reader=lambda img: next(reads, []))
    class Det:
        conf, backend = 0.35, "fake"
        def detect(self, img):
            return [Detection(100, 100, 500, 300, 0.9, 5, "bus"), Detection(690, 100, 760, 300, 0.9, 0, "person")]
    p = Pipeline(Det(), display_conf=0.35, plugins=[sig])
    img = np.zeros((480, 960, 3), np.uint8)
    for i in range(90):                        # OCR runs at 1 Hz: ~3.6 s covers all three reads
        tracks = p.process(Frame(img, i, i / 30))
        time.sleep(0.04)
    sig.stop()
    texts = [v["text"] for v in sig.texts.values()]
    assert sum("miniles" in x for x in texts) == 1 and "EXIT" in texts
    person = next(t for t in tracks if t.label == "person")
    assert "text" not in person.attrs


def test_noise_filter():
    from argus.plugins.signals import worth_showing
    assert worth_showing("cero emisiones", 1.0) and worth_showing("EMT", 0.9)
    assert not worth_showing("19)", 1.0) and not worth_showing("10", 1.0) and not worth_showing("cero", 0.3)


def test_plate_rule():
    assert looks_like_plate("ABC 1234") and looks_like_plate("7XYZ123")
    assert not looks_like_plate("cero emisiones") and not looks_like_plate("McDONALD'S") and not looks_like_plate("STOP")


class FakeDet:
    conf, backend = 0.35, "fake"
    def detect(self, img):
        return [Detection(100, 100, 500, 300, 0.9, 5, "bus"),
                Detection(600, 50, 640, 140, 0.9, 9, "traffic light")]


def fake_reader(img):
    return [("cero emisiones", 1.0, (150, 150, 350, 190)),     # on the bus: kept
            ("7XYZ123", 1.0, (250, 260, 320, 280)),            # plate on the bus: dropped
            ("McDONALD'S", 0.9, (700, 300, 900, 340)),         # free-standing sign
            ("x", 0.9, (10, 10, 20, 20)),                      # too short
            ("19)", 0.9, (120, 110, 140, 130))]                # number noise on the bus


def test_signals_plugin_end_to_end():
    img = np.full((480, 960, 3), 90, np.uint8)
    img[50:140, 600:640] = cv2.resize(light_img("red"), (40, 90))
    sig, env = SignalsPlugin(reader=fake_reader), EnvironmentPlugin(every_n=1)
    p = Pipeline(FakeDet(), display_conf=0.35, plugins=[sig, env])
    for i in range(20):
        tracks = p.process(Frame(img, i, i / 30))
        time.sleep(0.01)
    sig.stop()
    bus = next(t for t in tracks if t.label == "bus")
    light = next(t for t in tracks if t.label == "traffic light")
    assert bus.attrs["text"] == "cero emisiones"
    assert "7XYZ123" not in {v["text"] for v in sig.texts.values()}
    assert light.attrs["light"] == "red"
    rows = dict(sig.section(p, tracks)[1])
    assert "McDONALD'S" in rows["TEXT"] and "RED" in rows["LIGHTS"]
    erows = dict(env.section(p, tracks)[1])
    assert "VEHICLE 1" in erows["COUNTS"] and "BUS 1" in erows["VEHICLES"]
    view = img.copy()
    sig.draw(view, p, tracks, 0)
    assert (view != img).any()           # the free-standing sign got a box


@pytest.mark.slow
def test_real_ocr_reads_bus():
    from ultralytics.utils import ASSETS
    from argus.perception.apple_text import recognize_text
    words = " ".join(t for t, _, _ in recognize_text(cv2.imread(str(ASSETS / "bus.jpg")))).lower()
    assert "emisiones" in words


def test_light_state_on_real_crops():
    """real traffic light crops (toronto at night, seattle by day), labelled by eye."""
    import json
    from pathlib import Path
    folder = Path(__file__).parent / "data" / "traffic_lights"
    truth = json.loads((folder / "truth.json").read_text())
    wrong = [(name, light_state(cv2.imread(str(folder / name))), ok)
             for name, ok in truth.items() if light_state(cv2.imread(str(folder / name))) not in ok]
    assert len(truth) == 55 and not wrong, wrong


def test_yellow_housing_and_orange_sign_are_not_lamps():
    housing = np.full((150, 60, 3), (30, 170, 215), np.uint8)       # yellow paint, lit by a street lamp
    assert light_state(housing) is None
    sign = np.full((80, 80, 3), (40, 120, 250), np.uint8)           # orange construction sign
    cv2.circle(sign, (40, 40), 3, (60, 150, 255), -1)
    assert light_state(sign) is None
