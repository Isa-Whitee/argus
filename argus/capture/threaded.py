"""reads frames on its own thread so the camera wait and the model run overlap instead of adding up.

drop_frames=True keeps only the newest frame (live camera). a queue would just keep growing and lag behind.
drop_frames=False uses a small queue and waits when full, so nothing's lost (for offline video).
"""

from __future__ import annotations

import queue
import threading
import time

from argus.capture.sources import VideoSource
from argus.core.frame import Frame
from argus.core.metrics import RateMeter


class ThreadedCapture:
    def __init__(self, source: VideoSource, drop_frames: bool = True, queue_size: int = 4) -> None:
        self.source = source
        self.drop_frames = drop_frames
        self.capture_rate = RateMeter()
        self.dropped = 0
        self.error: BaseException | None = None

        self._latest: Frame | None = None
        self._cond = threading.Condition()
        self._queue: queue.Queue[Frame | None] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._ended = False
        self._thread: threading.Thread | None = None
        self._last_returned = -1

    def start(self) -> "ThreadedCapture":
        self.source.open()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.source.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    @property
    def ended(self) -> bool:
        return self._ended

    def _run(self) -> None:
        index = 0
        try:
            while not self._stop.is_set():
                img = self.source.read()
                t = time.perf_counter()
                if img is None:
                    break
                frame = Frame(image=img, index=index, t_capture=t, source_name=self.source.name)
                index += 1
                self.capture_rate.tick(t)
                if self.drop_frames:
                    with self._cond:
                        if self._latest is not None and self._latest.index > self._last_returned:
                            self.dropped += 1  # replaced before anyone read it
                        self._latest = frame
                        self._cond.notify_all()
                else:
                    while not self._stop.is_set():
                        try:
                            self._queue.put(frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:  # main thread picks this up
            self.error = exc
        finally:
            self._ended = True
            with self._cond:
                self._cond.notify_all()
            if not self.drop_frames:
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    pass

    def read(self, timeout: float = 2.0) -> Frame | None:
        """next new frame, or None at the end or on timeout."""
        if self.drop_frames:
            deadline = time.perf_counter() + timeout
            with self._cond:
                while True:
                    f = self._latest
                    if f is not None and f.index > self._last_returned:
                        self._last_returned = f.index
                        return f
                    if self._ended or self._stop.is_set():
                        return None
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
        try:
            f = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if f is not None:
            self._last_returned = f.index
        return f
