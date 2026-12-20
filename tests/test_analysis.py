import math

import numpy as np
import pytest

from argus.analysis.color import dominant_color
from argus.analysis.distance import (Calibration, default_calibration, estimate_distance,
                                     focal_from_measurement)
from argus.analysis.motion import MOVING, STATIONARY, MotionClassifier, direction_name, stopped_for
from argus.perception.detection import Detection
from argus.tracking.tracker import ByteTracker


@pytest.mark.parametrize("bgr,name", [
    ((20, 20, 200), "red"), ((200, 60, 20), "blue"), ((240, 240, 240), "white"),
    ((25, 25, 25), None), ((60, 60, 60), "gray"), ((150, 150, 150), "silver"),
    ((30, 200, 230), "yellow"), ((40, 160, 40), "green"),
])
def test_color_of_solid_patches(bgr, name):
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = bgr
    res = dominant_color(img, (0, 0, 300, 200))
    if name is None:
        assert res is None                   # too dark to judge
    else:
        assert res[0] == name and res[1] > 0.9


def test_color_ignores_background_outside_body_region():
    img = np.full((200, 300, 3), (240, 240, 240), np.uint8)   # white background / windows on top
    img[80:160, 60:240] = (20, 20, 200)                       # red body panel
    assert dominant_color(img, (0, 0, 300, 200))[0] == "red"


def test_tiny_box_has_no_color():
    assert dominant_color(np.zeros((100, 100, 3), np.uint8), (10, 10, 20, 20)) is None


def test_pinhole_distance():
    cal = Calibration(focal_px=1400, width=1920, calibrated=True)
    # car 1.5 m tall, 105 px tall in the image -> 1400 * 1.5 / 105 = 20 m
    d = estimate_distance("car", (500, 400, 700, 505), (1920, 1080), cal)
    assert d == pytest.approx(20.0)


def test_focal_scales_with_resolution():
    cal = Calibration(focal_px=1400, width=1920, calibrated=True)
    d_1080 = estimate_distance("person", (0, 100, 50, 400), (1920, 1080), cal)
    d_720 = estimate_distance("person", (0, 66.67, 33, 266.67), (1280, 720), cal)
    assert d_1080 == pytest.approx(d_720, rel=1e-3)


def test_truncated_and_unknown_boxes_have_no_distance():
    cal = default_calibration()
    assert estimate_distance("car", (0, 0, 100, 100), (1920, 1080), cal) is None      # touches top
    assert estimate_distance("car", (0, 900, 100, 1080), (1920, 1080), cal) is None   # touches bottom
    assert estimate_distance("cup", (0, 100, 100, 200), (1920, 1080), cal) is None    # no reference height


def test_calibration_round_trip():
    f = focal_from_measurement(h_px=420, distance_m=4.0, real_height_m=1.75)
    cal = Calibration(f, 1920, True)
    assert estimate_distance("person", (0, 300, 100, 720), (1920, 1080), cal) == pytest.approx(4.0 * 1.70 / 1.75)
    assert 40 < cal.hfov_deg < 110


def test_default_calibration_fov():
    assert default_calibration().hfov_deg == pytest.approx(70.0)


def _drive(speeds_px_per_frame, h=100):
    """runs one object through tracker + motion, returns (track, states, times)."""
    tr, mc = ByteTracker(), MotionClassifier()
    x, states, t = 100.0, [], 0.0
    for i, v in enumerate(speeds_px_per_frame):
        x += v
        t = i / 30
        tracks = tr.update([Detection(x, 200, x + 60, 200 + h, 0.9, 2, "car")], t)
        for track in tracks:
            mc.update(track, t)
            states.append(track.attrs["motion"])
    return tr.tracks[0], states, t


def test_parked_car_is_stationary_with_timer():
    track, states, t = _drive([0.0] * 90)
    assert states[-1] == STATIONARY
    assert stopped_for(track, t) == pytest.approx(t, abs=0.05)   # stopped since first seen


def test_moving_car_then_stops():
    # 6 px/frame on a 100 px box = 1.8 heights/s, so moving. then stop for 2 s
    track, states, t = _drive([6.0] * 60 + [0.0] * 60)
    assert MOVING in states
    assert states[-1] == STATIONARY
    assert 0.8 < stopped_for(track, t) < 2.0


def test_hysteresis_no_flicker_near_threshold():
    # wobbling around the threshold shouldn't flip it back and forth
    speeds = [0.7 if (i // 3) % 2 else 0.5 for i in range(150)]
    _, states, _ = _drive(speeds)
    changes = sum(1 for a, b in zip(states, states[1:]) if a != b)
    assert changes <= 2


def test_direction_names():
    assert direction_name(0) == "RIGHT"
    assert direction_name(180) == "LEFT"
    assert direction_name(90) == "TOWARD"
    assert direction_name(-90) == "AWAY"


def test_box_stopping_just_short_of_bottom_edge_counts_as_cut_off():
    # a person cut off at mid thigh had a box ending ~15 px above the bottom
    cal = default_calibration()
    assert estimate_distance("person", (700, 60, 1100, 1065), (1920, 1080), cal) is None


def _hsv_frame(h, s, v, shape=(360, 640)):
    import cv2
    return cv2.cvtColor(np.full((*shape, 3), (h, s, v), np.uint8), cv2.COLOR_HSV2BGR)


def test_scene_cast_names_a_blue_tint_and_ignores_neutral_light():
    from argus.analysis.color import scene_cast
    assert scene_cast(_hsv_frame(105, 90, 120)) == "blue"
    assert scene_cast(_hsv_frame(105, 10, 120)) is None
    assert scene_cast(np.zeros((360, 640, 3), np.uint8)) is None          # night: nothing to measure


def test_blue_tinted_scene_white_car_is_white_and_shadowed_car_gets_no_color():
    scene = _hsv_frame(105, 90, 120)                                       # rainy, blue-tinted frame
    bright = scene.copy(); bright[100:300, 100:400] = _hsv_frame(104, 100, 155, (200, 300))
    assert dominant_color(bright, (100, 100, 400, 300))[0] == "white"      # bright + mild tint = white panel
    shaded = scene.copy(); shaded[100:300, 100:400] = _hsv_frame(104, 180, 95, (200, 300))
    assert dominant_color(shaded, (100, 100, 400, 300)) is None            # silver in shade or truly blue: can't tell


def test_other_colors_survive_a_tint_and_blue_survives_neutral_light():
    scene = _hsv_frame(105, 90, 120)
    scene[100:300, 100:400] = _hsv_frame(0, 220, 180, (200, 300))
    assert dominant_color(scene, (100, 100, 400, 300))[0] == "red"
    neutral = np.full((360, 640, 3), 120, np.uint8)
    neutral[100:300, 100:400] = _hsv_frame(110, 200, 170, (200, 300))
    assert dominant_color(neutral, (100, 100, 400, 300))[0] == "blue"
