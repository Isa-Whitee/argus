"""the Detection box plus a few categories (vehicle, person, animal...) the hud cares about."""

from __future__ import annotations

from dataclasses import dataclass

VEHICLE = "vehicle"
PERSON = "person"
ANIMAL = "animal"
TRAFFIC = "traffic"
OBJECT = "object"

_CATEGORY_BY_LABEL = {
    "person": PERSON,
    **{k: VEHICLE for k in ("bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat")},
    **{k: TRAFFIC for k in ("traffic light", "fire hydrant", "stop sign", "parking meter")},
    **{k: ANIMAL for k in ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
                           "zebra", "giraffe")},
}


def category_of(label: str) -> str:
    return _CATEGORY_BY_LABEL.get(label, OBJECT)


@dataclass(slots=True, frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str

    @property
    def category(self) -> str:
        return category_of(self.label)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.height, 0.0)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


def iou(a: Detection, b: Detection) -> float:
    """overlap / combined area. 0 = no overlap, 1 = same box."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0
