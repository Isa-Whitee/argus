"""yolo pose. people plus 17 keypoints each, on the neural engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from argus.perception.yolo import MODELS_DIR


@dataclass(slots=True)
class PoseDet:
    box: tuple[float, float, float, float]
    confidence: float
    keypoints: np.ndarray        # (17, 3): x, y, confidence


class PoseEstimator:
    def __init__(self, model: str = "yolo11n-pose", conf: float = 0.4, imgsz: int = 640) -> None:
        from ultralytics import YOLO
        ml = MODELS_DIR / f"{model}.mlpackage"
        if not ml.exists():                      # first run, export once for the neural engine
            pt = YOLO(str(MODELS_DIR / f"{model}.pt"))
            out = pt.export(format="coreml", half=True, nms=False, imgsz=imgsz)
            ml = Path(out)
        self.model = YOLO(str(ml), task="pose")
        self.conf, self.imgsz = conf, imgsz
        # warm up now, otherwise core ml compiles on the first person and fps tanks for a sec
        self.detect(np.zeros((imgsz, imgsz, 3), np.uint8))

    def detect(self, image: np.ndarray) -> list[PoseDet]:
        r = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        kpts = r.keypoints.data.cpu().numpy()
        return [PoseDet(tuple(map(float, b)), float(c), k) for b, c, k in zip(boxes, confs, kpts)]
