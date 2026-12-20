"""apple vision image fingerprints. similar looking things end up close together. runs on device."""

from __future__ import annotations

import cv2
import numpy as np


def feature_print(image_bgr: np.ndarray) -> np.ndarray | None:
    """normalized embedding, so a dot product is cosine similarity."""
    import Foundation
    import Vision

    if image_bgr is None or image_bgr.size == 0 or min(image_bgr.shape[:2]) < 16:
        return None
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data = Foundation.NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    req = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
    ok, err = handler.performRequests_error_([req], None)
    if not ok or not req.results():
        return None
    obs = req.results()[0]
    dtype = np.float32 if obs.elementType() == 1 else np.float64
    v = np.frombuffer(bytes(obs.data()), dtype=dtype).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def crop(image: np.ndarray, box, pad: float = 0.05) -> np.ndarray:
    """crop with a little padding, clamped to the image."""
    H, W = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(x1 - px, 0)), int(max(y1 - py, 0))
    x2, y2 = int(min(x2 + px, W)), int(min(y2 + py, H))
    return image[y1:y2, x1:x2]
