"""yoloe open-vocab detection. can name like 4.5k things ("bonnet", "cat tree", "hiking boot").

too slow for every frame, so it runs on the gpu in its own thread while main yolo uses the neural engine.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from argus.analysis.color import colors_in_mask
from argus.config import PROJECT_ROOT
from argus.core.worker import LatestFrameWorker
from argus.perception.vocabulary import normalize_label, role_of

MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(slots=True)
class OpenDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    label: str
    role: str                                   # "object", "place" or "surface"
    colors: list = field(default_factory=list)  # [(name, fraction), ...]

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def area(self) -> float:
        return max(self.x2 - self.x1, 0) * max(self.y2 - self.y1, 0)


class OpenVocabDetector:
    def __init__(self, model: str = "yoloe-11s-seg-pf", device: str = "mps",
                 conf: float = 0.25, imgsz: int = 640) -> None:
        from ultralytics import YOLOE
        self.model = YOLOE(str(MODELS_DIR / f"{model}.pt"))
        self.names = self.model.names
        self.device, self.conf, self.imgsz = device, conf, imgsz
        self.last_ms = 0.0
        self.detect(np.zeros((720, 1280, 3), np.uint8))    # warm up

    def detect(self, image: np.ndarray) -> list[OpenDetection]:
        t0 = time.perf_counter()
        r = self.model.predict(image, device=self.device, imgsz=self.imgsz, conf=self.conf,
                               verbose=False, retina_masks=False)[0]
        H, W = image.shape[:2]
        frame_area = float(H * W)
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        polys = r.masks.xy if r.masks is not None else [None] * len(boxes)
        out = []
        for b, c, k, poly in zip(boxes, confs, cls, polys):
            label = normalize_label(self.names[int(k)])
            area = float((b[2] - b[0]) * (b[3] - b[1]))
            role = role_of(label, area / frame_area)
            colors = colors_in_mask(image, b, poly) if role == "object" else []
            out.append(OpenDetection(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                                     float(c), label, role, colors))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out


class AsyncOpenVocab(LatestFrameWorker):
    """runs OpenVocabDetector in a background thread, always on the newest frame."""

    def __init__(self, detector: OpenVocabDetector) -> None:
        self.detector = detector
        super().__init__(lambda frame: detector.detect(frame.image), name="open-vocab")
