import pytest

from argus.core.metrics import LatencyStats, RateMeter


def test_rate_meter_steady_30fps():
    m = RateMeter(alpha=0.1)
    for i in range(100):
        m.tick(now=i / 30)
    assert m.rate == pytest.approx(30, rel=1e-6)
    assert m.count == 100


def test_rate_meter_smooths_a_single_hitch():
    m = RateMeter(alpha=0.1)
    for i in range(50):
        m.tick(now=i / 30)
    m.tick(now=49 / 30 + 0.2)   # one 200 ms stall
    # raw rate would be 5 fps here, the EMA should only dip a bit
    assert 15 < m.rate < 30


def test_rate_meter_empty():
    assert RateMeter().rate == 0.0


def test_latency_percentiles():
    s = LatencyStats(window=100)
    for ms in range(1, 101):
        s.add(ms / 1000)
    assert s.p50_ms == pytest.approx(50.5, abs=0.01)
    assert s.p95_ms == pytest.approx(95.05, abs=0.01)


def test_latency_window_forgets_old_samples():
    s = LatencyStats(window=10)
    for _ in range(10):
        s.add(1.0)
    for _ in range(10):
        s.add(0.010)
    assert s.p95_ms == pytest.approx(10.0)
    assert len(s) == 10
