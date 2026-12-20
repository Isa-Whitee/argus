"""yolo on the neural engine. finds cars, people, etc.

coreml is the fastest and leaves the gpu free. mps and cpu are there as fallbacks.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from argus.config import PROJECT_ROOT
from argus.perception.detection import Detection

MODELS_DIR = PROJECT_ROOT / "models"
BACKENDS = ("mps", "coreml", "cpu")


class YoloDetector:
    def __init__(self, model: str = "yolo11n", backend: str = "coreml", conf: float = 0.35,
                 iou: float = 0.5, imgsz: int = 640, classes: list[int] | None = None) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        from ultralytics import YOLO  # lazy import so other commands start fast

        self.backend = backend
        self.conf, self.iou, self.imgsz, self.classes = conf, iou, imgsz, classes
        path = self._model_path(model, backend)
        self.model = YOLO(str(path), task="detect")
        self.names: dict[int, str] = self.model.names
        self.last_ms = 0.0
        # warm up so the first live frame doesn't stall
        blank = np.zeros((720, 1280, 3), np.uint8)
        for _ in range(3):
            self.detect(blank)

    @staticmethod
    def _model_path(model: str, backend: str) -> Path:
        stem = Path(model).stem
        if backend == "coreml":
            p = MODELS_DIR / f"{stem}.mlpackage"
            if not p.exists():
                print(f"No Core ML model yet; converting {stem}.pt (one time, ~30 s)...")
                p = export_coreml(stem)
            return p
        p = MODELS_DIR / f"{stem}.pt"
        # ultralytics downloads the weights here if they're missing
        return p

    def detect(self, image: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        kwargs = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, classes=self.classes, verbose=False)
        if self.backend != "coreml":
            kwargs["device"] = self.backend
        result = self.model.predict(image, **kwargs)[0]
        boxes = result.boxes
        # copy off the gpu once as a block, way faster than per box
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        dets = [Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c), int(k), self.names[int(k)])
                for b, c, k in zip(xyxy, confs, cls)]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets


def export_coreml(model: str = "yolo11n", imgsz: int = 640) -> Path:
    """convert the .pt weights to core ml (fp16) for the neural engine."""
    from ultralytics import YOLO

    MODELS_DIR.mkdir(exist_ok=True)
    pt = YOLO(str(MODELS_DIR / f"{Path(model).stem}.pt"))
    # nms=False because the built-in nms layer won't convert. python nms is under 1 ms anyway
    out = pt.export(format="coreml", imgsz=imgsz, half=True, nms=False)
    return Path(out)
