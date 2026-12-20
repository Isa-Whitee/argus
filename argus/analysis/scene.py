"""where is the camera? driveway, kitchen, parking lot...

each label gets a score that goes up when seen and decays: score *= 2^(-dt / half_life).
3 s half life so labels have to keep showing up to stay on top.
"""

from __future__ import annotations

from collections import defaultdict


class SceneModel:
    def __init__(self, half_life_s: float = 3.0, show_threshold: float = 0.6) -> None:
        self.half_life = half_life_s
        self.threshold = show_threshold
        self.places: dict[str, float] = defaultdict(float)
        self.surfaces: dict[str, float] = defaultdict(float)
        self.tags: dict[str, float] = defaultdict(float)
        self._t: float | None = None

    def _decay(self, now: float) -> None:
        if self._t is not None:
            k = 0.5 ** ((now - self._t) / self.half_life)
            for d in (self.places, self.surfaces, self.tags):
                for key in list(d):
                    d[key] *= k
                    if d[key] < 0.05:
                        del d[key]
        self._t = now

    def update(self, detections, now: float) -> None:
        self._decay(now)
        for d in detections:
            if d.role == "place":
                self.places[d.label] += d.confidence
            elif d.role == "surface":
                self.surfaces[d.label] += d.confidence

    def update_classifications(self, labels, now: float) -> None:
        """labels from the scene classifier: [(label, confidence, role)]."""
        self._decay(now)
        store = {"place": self.places, "surface": self.surfaces, "tag": self.tags}
        for label, conf, role in labels:
            store[role][label] += conf

    def top(self, which: str = "places", n: int = 3) -> list[str]:
        d = {"places": self.places, "surfaces": self.surfaces, "tags": self.tags}[which]
        ranked = sorted(d.items(), key=lambda kv: -kv[1])
        return [k for k, v in ranked[:n] if v >= self.threshold]
