"""apple's scene classifier (the one behind photos search). tells you where you are: kitchen, driveway, beach.

people labels (adult, child, teen) get dropped. argus says what's visible, not who someone is.
"""

from __future__ import annotations

import cv2
import numpy as np

PLACE_LABELS = {
    "airport", "alley", "balcony", "bar", "bathroom", "bathroom room", "beach", "bedroom", "bridge",
    "cityscape", "classroom", "closet", "crosswalk", "dining room", "dirt road", "driveway", "farm",
    "forest", "garage", "garden", "kitchen", "kitchen room", "lake", "library", "living room",
    "mountain", "nightclub", "ocean", "park", "parking lot", "patio", "playground", "porch",
    "restaurant", "river", "road", "sidewalk", "stadium", "stairs", "storefront", "street",
    "train station", "tunnel", "interior room",
}
ENVIRONMENT_LABELS = {"outdoor", "sky", "blue sky", "night sky", "grass", "snow", "water", "building",
                      "skyscraper", "land", "plant", "tree"}
DROP_LABELS = {
    # people, never labelled
    "people", "adult", "child", "baby", "teen", "crowd",
    # too vague to be useful
    "structure", "conveyance", "portal", "material", "textile", "object", "machine", "equipment",
    "furniture", "container", "consumable", "art", "liquid", "sign", "document", "screenshot",
}


def _normalize(identifier: str) -> str:
    return identifier.replace("_", " ")


def role_of_scene_label(label: str) -> str | None:
    if label in DROP_LABELS:
        return None
    if label in PLACE_LABELS:
        return "place"
    if label in ENVIRONMENT_LABELS:
        return "surface"
    return "tag"


class AppleSceneClassifier:
    def __init__(self, min_confidence: float = 0.3, input_width: int = 360) -> None:
        import Foundation
        import Vision
        self._Foundation, self._Vision = Foundation, Vision
        self.min_confidence = min_confidence
        self.input_width = input_width

    def classify(self, image: np.ndarray) -> list[tuple[str, float, str]]:
        """[(label, confidence, role)] for the whole frame, best first."""
        h, w = image.shape[:2]
        # 360px wide is plenty for a scene and keeps it around 10 ms
        small = cv2.resize(image, (self.input_width, int(self.input_width * h / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        data = self._Foundation.NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
        handler = self._Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        request = self._Vision.VNClassifyImageRequest.alloc().init()
        ok, err = handler.performRequests_error_([request], None)
        if not ok:
            return []
        out = []
        for obs in request.results():
            conf = float(obs.confidence())
            if conf < self.min_confidence:
                continue
            label = _normalize(str(obs.identifier()))
            role = role_of_scene_label(label)
            if role:
                out.append((label, conf, role))
        return sorted(out, key=lambda x: -x[1])
