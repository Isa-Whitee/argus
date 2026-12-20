"""video sources. iphone, webcam or a video file all have the same open / read / close,
so the rest of the code doesn't care where frames come from and tests can just feed a file.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from argus.capture.devices import find_camera


class SourceError(RuntimeError):
    pass


class VideoSource(ABC):
    name: str = "source"
    is_live: bool = True

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """waits for the next image. None at end of stream."""

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def resolution(self) -> tuple[int, int]: ...

    @property
    @abstractmethod
    def nominal_fps(self) -> float: ...

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()


class CameraSource(VideoSource):
    is_live = True

    def __init__(self, index: int, name: str | None = None,
                 width: int = 1920, height: int = 1080, fps: int = 30) -> None:
        self.index = index
        self.name = name or f"camera:{index}"
        self.req = (width, height, fps)
        self._cap: cv2.VideoCapture | None = None
        self._res: tuple[int, int] = (width, height)
        self._fps: float = float(fps)

    OPEN_TIMEOUT_S = 8.0

    def open(self) -> None:
        # continuity camera can show up but send nothing and then opencv hangs forever,
        # so open in a thread and give up after a timeout
        result: dict = {}

        def _open():
            try:
                result["cap"] = self._open_blocking()
            except BaseException as exc:
                result["error"] = exc

        t = threading.Thread(target=_open, name=f"open-{self.index}", daemon=True)
        t.start()
        t.join(self.OPEN_TIMEOUT_S)
        if t.is_alive():
            raise SourceError(
                f"{self.name} was found but sent no video for {self.OPEN_TIMEOUT_S:.0f} s. "
                "For an iPhone: lock it, keep it still in landscape near the Mac, then retry. "
                "If that fails, toggle Wi-Fi/Bluetooth on the phone or pick it once in "
                "FaceTime/Photo Booth to wake the Continuity link.")
        if "error" in result:
            raise result["error"]
        self._cap = result["cap"]

    def _open_blocking(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            raise SourceError(f"Could not open {self.name} (index {self.index}).")
        w, h, fps = self.req
        # these are just requests, we read back what we actually got below
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, fps)
        # buffered frames are just latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # first few frames are often black while exposure settles
        for _ in range(3):
            cap.read()
        self._res = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(fps)
        return cap

    def read(self) -> np.ndarray | None:
        assert self._cap is not None, "call open() first"
        ok, img = self._cap.read()
        return img if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def resolution(self) -> tuple[int, int]:
        return self._res

    @property
    def nominal_fps(self) -> float:
        return self._fps


class FileSource(VideoSource):
    is_live = False

    def __init__(self, path: str | Path, realtime: bool = True, loop: bool = False) -> None:
        self.path = Path(path)
        self.name = f"file:{self.path.name}"
        self.realtime = realtime
        self.loop = loop
        self._cap: cv2.VideoCapture | None = None
        self._t0 = 0.0
        self._n = 0
        self._res: tuple[int, int] = (0, 0)
        self._fps: float = 30.0

    def open(self) -> None:
        if not self.path.exists():
            raise SourceError(f"Video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise SourceError(f"Could not decode video: {self.path}")
        self._cap = cap
        self._res = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(fps) if fps and fps > 0 else 30.0
        self._t0 = time.perf_counter()
        self._n = 0

    def read(self) -> np.ndarray | None:
        assert self._cap is not None, "call open() first"
        ok, img = self._cap.read()
        if not ok and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._t0, self._n = time.perf_counter(), 0
            ok, img = self._cap.read()
        if not ok:
            return None
        if self.realtime:
            # frame n is due at t0 + n / fps, sleep till then so it acts like a live camera
            due = self._t0 + self._n / self._fps
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        self._n += 1
        return img

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def resolution(self) -> tuple[int, int]:
        return self._res

    @property
    def nominal_fps(self) -> float:
        return self._fps


def resolve_source(spec: str | int, width: int = 1920, height: int = 1080, fps: int = 30,
                   realtime: bool = True, loop: bool = False) -> VideoSource:
    """"iphone", "0" or "drive.mp4" -> a VideoSource."""
    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        return CameraSource(int(spec), width=width, height=height, fps=fps)
    path = Path(spec).expanduser()
    if path.suffix or path.exists():
        return FileSource(path, realtime=realtime, loop=loop)
    cam = find_camera(spec)
    if cam is None:
        raise SourceError(
            f"No camera matching {spec!r}. Run `argus cameras` to list devices. "
            "For the iPhone: unlock it, keep it near the Mac on the same Apple ID "
            "with Wi-Fi and Bluetooth on, and mount it in landscape."
        )
    return CameraSource(cam.index, name=cam.name, width=width, height=height, fps=fps)
