"""how far away stuff is, with the pinhole camera model.

similar triangles: d = f * H / h  (f focal length in px, H real height in m, h box height in px).
H is just a typical height for the class so it's an estimate, roughly +-12% if calibrated.
calibrate by putting something of known height at a known distance: f = h * d / H.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from argus.config import PROJECT_ROOT

CALIBRATION_PATH = PROJECT_ROOT / "config" / "calibration.toml"

# typical real heights in m. stop sign is 30 in, a 3 lamp signal head is about 1.07 m
REAL_HEIGHT_M = {
    "person": 1.70, "bicycle": 1.05, "motorcycle": 1.20, "car": 1.50, "truck": 3.00, "bus": 3.20,
    "train": 3.80, "traffic light": 1.07, "stop sign": 0.76, "fire hydrant": 0.75,
    "dog": 0.55, "cat": 0.25, "horse": 1.60, "cow": 1.40, "bird": 0.20,
}

DEFAULT_HFOV_DEG = 70.0   # rough iphone main camera fov in 16:9 video


@dataclass
class Calibration:
    focal_px: float          # focal length in px at this width
    width: int
    calibrated: bool

    def focal_at(self, image_width: int) -> float:
        # same lens, more pixels, so f scales with width
        return self.focal_px * image_width / self.width

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / 2 / self.focal_px))


def default_calibration(width: int = 1920) -> Calibration:
    f = (width / 2) / math.tan(math.radians(DEFAULT_HFOV_DEG) / 2)
    return Calibration(f, width, calibrated=False)


def load_calibration(path: Path = CALIBRATION_PATH) -> Calibration:
    if not path.exists():
        return default_calibration()
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    return Calibration(float(raw["focal_px"]), int(raw["width"]), calibrated=True)


def save_calibration(cal: Calibration, note: str = "", path: Path = CALIBRATION_PATH) -> None:
    path.write_text(
        "# Written by `argus calibrate`. Delete this file to return to the default estimate.\n"
        f"focal_px = {cal.focal_px:.1f}\nwidth = {cal.width}\n"
        f"# implied horizontal field of view: {cal.hfov_deg:.1f} deg\n# {note}\n")


def focal_from_measurement(h_px: float, distance_m: float, real_height_m: float) -> float:
    return h_px * distance_m / real_height_m


EDGE_MARGIN_FRAC = 0.02   # this close to top/bottom counts as cut off


def touches_edge(box, image_height: int) -> bool:
    """box reaches the top or bottom 2% of the frame.

    cut off boxes look too small so the thing looks farther than it is. the detector
    usually stops a few px short of the edge, so an exact edge check misses them.
    """
    m = EDGE_MARGIN_FRAC * image_height
    return box[1] <= m or box[3] >= image_height - m


def estimate_distance(label: str, box, image_size: tuple[int, int], cal: Calibration) -> float | None:
    H = REAL_HEIGHT_M.get(label)
    if H is None:
        return None
    w_img, h_img = image_size
    x1, y1, x2, y2 = box
    if touches_edge(box, h_img):
        return None
    h_px = y2 - y1
    if h_px < 8:
        return None
    return cal.focal_at(w_img) * H / h_px
