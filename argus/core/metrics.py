"""fps and latency numbers.

fps is an EMA of the frame interval: ema = alpha * sample + (1 - alpha) * ema, then 1 / that.
averaging the interval not the rate avoids over-weighting short gaps.
latency uses p50 and p95 since averages hide stutters.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np


class RateMeter:
    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self._last: float | None = None
        self._interval_ema: float | None = None
        self.count = 0

    def tick(self, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else now
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                if self._interval_ema is None:
                    self._interval_ema = dt
                else:
                    self._interval_ema = self.alpha * dt + (1 - self.alpha) * self._interval_ema
        self._last = now
        self.count += 1

    @property
    def rate(self) -> float:
        if not self._interval_ema:
            return 0.0
        return 1.0 / self._interval_ema


class LatencyStats:
    def __init__(self, window: int = 120) -> None:
        self._samples: deque[float] = deque(maxlen=window)

    def add(self, seconds: float) -> None:
        self._samples.append(seconds)

    def percentile_ms(self, q: float) -> float:
        if not self._samples:
            return 0.0
        return float(np.percentile(np.fromiter(self._samples, float), q) * 1000.0)

    @property
    def p50_ms(self) -> float:
        return self.percentile_ms(50)

    @property
    def p95_ms(self) -> float:
        return self.percentile_ms(95)

    def __len__(self) -> int:
        return len(self._samples)
