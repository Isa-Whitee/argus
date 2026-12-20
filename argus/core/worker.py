"""background thread that always works on the newest frame, older ones just get dropped.

submit() every frame (never blocks), poll() for whatever finished. min_interval_s is for stuff
that doesn't need every frame, like the scene classifier, rooms don't change 30 times a second.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from argus.core.frame import Frame
from argus.core.metrics import LatencyStats, RateMeter


@dataclass
class WorkerResult:
    t_capture: float     # capture time of the frame this came from
    value: Any


class LatestFrameWorker:
    def __init__(self, fn: Callable[[Frame], Any], name: str, min_interval_s: float = 0.0) -> None:
        self.fn = fn
        self.min_interval_s = min_interval_s
        self.rate = RateMeter()
        self.times = LatencyStats()
        self.error: BaseException | None = None
        self._cond = threading.Condition()
        self._pending: Frame | None = None
        self._result: WorkerResult | None = None
        self._stop = False
        self._last_start = 0.0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, frame: Frame) -> None:
        with self._cond:
            self._pending = frame
            self._cond.notify()

    def poll(self) -> WorkerResult | None:
        with self._cond:
            r, self._result = self._result, None
            return r

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            while True:
                wait = self._last_start + self.min_interval_s - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                with self._cond:
                    while self._pending is None and not self._stop:
                        self._cond.wait()
                    if self._stop:
                        return
                    frame, self._pending = self._pending, None
                self._last_start = t0 = time.perf_counter()
                value = self.fn(frame)
                self.times.add(time.perf_counter() - t0)
                self.rate.tick()
                with self._cond:
                    self._result = WorkerResult(frame.t_capture, value)
        except BaseException as exc:
            self.error = exc
