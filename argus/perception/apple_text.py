"""on-device ocr with apple vision. reads album covers, signs, storefronts."""

from __future__ import annotations

import cv2
import numpy as np


def recognize_text(image_bgr: np.ndarray, accurate: bool = True, min_confidence: float = 0.4):
    """[(text, confidence, (x1, y1, x2, y2) in pixels)], largest text first."""
    import Foundation
    import Vision

    h, w = image_bgr.shape[:2]
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data = Foundation.NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(0 if accurate else 1)      # 0 = accurate, 1 = fast
    req.setUsesLanguageCorrection_(True)
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        return []
    out = []
    for obs in req.results() or []:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        text, conf = str(cands[0].string()), float(cands[0].confidence())
        if conf < min_confidence or not text.strip():
            continue
        bb = obs.boundingBox()          # normalized, origin is bottom-left
        x1, x2 = bb.origin.x * w, (bb.origin.x + bb.size.width) * w
        y1, y2 = (1 - bb.origin.y - bb.size.height) * h, (1 - bb.origin.y) * h
        out.append((text, conf, (x1, y1, x2, y2)))
    # bigger text is usually the title/artist
    return sorted(out, key=lambda t: -(t[2][3] - t[2][1]))
