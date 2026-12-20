import time

import pytest

from argus.capture.sources import CameraSource, FileSource, SourceError, resolve_source
from argus.capture.threaded import ThreadedCapture


def test_file_source_reads_all_frames(sample_video):
    with FileSource(sample_video, realtime=False) as src:
        assert src.resolution == (320, 240)
        assert src.nominal_fps == pytest.approx(30)
        n = 0
        while src.read() is not None:
            n += 1
    assert n == 60


def test_file_source_realtime_pacing(sample_video):
    # 15 frames at 30 fps should take ~0.47 s, not instantly
    with FileSource(sample_video, realtime=True) as src:
        t0 = time.perf_counter()
        for _ in range(15):
            src.read()
        dt = time.perf_counter() - t0
    assert 0.40 < dt < 0.70


def test_file_source_loops(sample_video):
    with FileSource(sample_video, realtime=False, loop=True) as src:
        frames = [src.read() for _ in range(90)]
    assert all(f is not None for f in frames)


def test_missing_file_raises(tmp_path):
    with pytest.raises(SourceError):
        FileSource(tmp_path / "nope.mp4").open()


def test_resolve_source_kinds(sample_video):
    assert isinstance(resolve_source("0"), CameraSource)
    assert isinstance(resolve_source(1), CameraSource)
    assert isinstance(resolve_source(str(sample_video)), FileSource)


def test_threaded_every_frame_mode_loses_nothing(sample_video):
    cap = ThreadedCapture(FileSource(sample_video, realtime=False), drop_frames=False)
    indices = []
    with cap:
        while (f := cap.read(timeout=2)) is not None:
            indices.append(f.index)
            time.sleep(0.002)  # slow consumer
    assert indices == list(range(60))
    assert cap.dropped == 0


def test_threaded_latest_wins_drops_when_consumer_is_slow(sample_video):
    cap = ThreadedCapture(FileSource(sample_video, realtime=True), drop_frames=True)
    indices = []
    with cap:
        while (f := cap.read(timeout=2)) is not None:
            indices.append(f.index)
            time.sleep(0.1)  # consumer runs at ~10 FPS against a 30 FPS source
    assert indices == sorted(set(indices)), "frames must be strictly increasing, never repeated"
    assert 10 <= len(indices) <= 30
    assert cap.dropped > 0
    assert cap.dropped + len(indices) <= 60


def test_threaded_frames_carry_capture_timestamps(sample_video):
    cap = ThreadedCapture(FileSource(sample_video, realtime=True), drop_frames=True)
    with cap:
        f = cap.read(timeout=2)
        latency = time.perf_counter() - f.t_capture
    assert 0 <= latency < 0.1
    assert f.source_name == "file:sample.avi"
    assert f.image.shape == (240, 320, 3)
