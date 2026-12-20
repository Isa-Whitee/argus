"""records the hud to an mp4 on a background thread.

if the encoder falls behind it drops frames instead of making the hud stutter.
"""

from __future__ import annotations

import queue
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class VideoRecorder:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], queue_size: int = 8) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = size
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
        if not self.writer.isOpened():                       # no h264, fall back to mp4v
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"can't open a video writer for {self.path}")
        self.frames = self.dropped = 0
        self._q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    @staticmethod
    def default_path(directory: str | Path = "captures") -> Path:
        return Path(directory) / f"rec_{datetime.now():%Y%m%d_%H%M%S}.mp4"

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1::-1] != self.size:
            frame_bgr = cv2.resize(frame_bgr, self.size)
        try:
            self._q.put_nowait(frame_bgr)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            f = self._q.get()
            if f is None:
                break
            self.writer.write(f)
            self.frames += 1

    def close(self) -> Path:
        self._q.put(None)
        self._thread.join(timeout=10)
        self.writer.release()
        return self.path
