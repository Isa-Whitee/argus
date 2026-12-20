"""one frame plus when it was captured. everything downstream hangs its results off this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class Frame:
    image: np.ndarray          # H x W x 3 uint8, BGR like opencv
    index: int
    t_capture: float           # perf_counter() when it came off the camera
    source_name: str = ""
    # detections, tracks, poses, text etc. go here
    annotations: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]
