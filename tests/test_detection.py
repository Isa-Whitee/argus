import cv2
import numpy as np
import pytest

from argus.perception.detection import ANIMAL, OBJECT, PERSON, TRAFFIC, VEHICLE, Detection, category_of, iou
from argus.ui.overlay import draw_detections


def box(x1, y1, x2, y2, label="car", conf=0.9):
    return Detection(x1, y1, x2, y2, conf, 2, label)


def test_iou_identical_and_disjoint():
    a = box(0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, box(20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    # Two 10x10 boxes overlapping by a 5x10 strip: 50 / (100 + 100 - 50) = 1/3
    assert iou(box(0, 0, 10, 10), box(5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_categories():
    assert category_of("truck") == VEHICLE
    assert category_of("person") == PERSON
    assert category_of("traffic light") == TRAFFIC
    assert category_of("dog") == ANIMAL
    assert category_of("cup") == OBJECT


def test_geometry():
    d = box(10, 20, 50, 100)
    assert (d.width, d.height, d.area, d.center) == (40, 80, 3200, (30, 60))


def test_overlay_draws_and_handles_edge_boxes():
    img = np.zeros((720, 1280, 3), np.uint8)
    draw_detections(img, [box(100, 100, 300, 250), box(-20, -10, 50, 40, "person"),
                          box(1200, 650, 1300, 760, "dog")])
    assert img.any()  # something was drawn, and boxes past the edges didn't crash


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["coreml", "mps", "cpu"])
def test_yolo_finds_bus_and_people(backend):
    pytest.importorskip("ultralytics")
    from ultralytics.utils import ASSETS
    from argus.perception.yolo import YoloDetector

    if backend == "mps":
        import torch
        if not torch.backends.mps.is_available():
            pytest.skip("no MPS")
    det = YoloDetector(backend=backend, conf=0.35)
    found = det.detect(cv2.imread(str(ASSETS / "bus.jpg")))
    labels = [d.label for d in found]
    assert "bus" in labels
    assert labels.count("person") >= 3
    assert all(0 <= d.x1 < d.x2 <= 810 and 0 <= d.y1 < d.y2 <= 1080 for d in found)
    assert det.last_ms > 0
