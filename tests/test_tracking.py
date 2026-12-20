import numpy as np
import pytest

from argus.perception.detection import Detection
from argus.tracking.kalman import KalmanBoxFilter, xyah_to_xyxy, xyxy_to_xyah
from argus.tracking.tracker import ByteTracker, iou_matrix

DT = 1 / 30


def det(x, y, w=80, h=60, label="car", conf=0.9):
    return Detection(x, y, x + w, y + h, conf, 2, label)


def test_box_conversion_round_trip():
    b = np.array([10.0, 20.0, 110.0, 70.0])
    assert np.allclose(xyah_to_xyxy(xyxy_to_xyah(b)), b)


def test_kalman_learns_constant_velocity():
    kf = KalmanBoxFilter((0, 100, 50, 150))
    for i in range(1, 40):
        kf.predict(1.0)
        kf.update((5 * i, 100, 5 * i + 50, 150))      # moving 5 px/frame to the right
    vx, vy = kf.velocity
    assert vx == pytest.approx(5, abs=0.3)
    assert vy == pytest.approx(0, abs=0.3)
    kf.predict(1.0)                                     # one step with no measurement
    assert kf.box[0] == pytest.approx(5 * 40, abs=2)


def test_kalman_smooths_noise():
    rng = np.random.default_rng(0)
    kf = KalmanBoxFilter((100, 100, 200, 200))
    errs_raw, errs_kf = [], []
    for _ in range(100):
        noisy = np.array([100, 100, 200, 200]) + rng.normal(0, 4, 4)
        kf.predict(1.0)
        kf.update(noisy)
        errs_raw.append(abs(noisy[0] - 100))
        errs_kf.append(abs(kf.box[0] - 100))
    # bytetrack's settings favor responsiveness, so only ~30% less jitter, not heavy smoothing
    assert np.mean(errs_kf[20:]) < 0.8 * np.mean(errs_raw[20:])


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])


def run(tracker, frames):
    out = []
    for i, dets in enumerate(frames):
        out.append(tracker.update(dets, i * DT))
    return out


def test_ids_confirm_after_three_hits_and_persist():
    tr = ByteTracker()
    frames = [[det(100 + 3 * i, 100)] for i in range(30)]
    out = run(tr, frames)
    assert out[0] == [] and out[1] == []          # tentative, not shown yet
    assert [t.id for t in out[2]] == [1]
    assert all([t.id for t in o] == [1] for o in out[2:])
    assert tr.total_ids == 1


def test_track_survives_short_occlusion():
    tr = ByteTracker()
    frames = [[det(100 + 4 * i, 100)] for i in range(15)]
    frames += [[] for _ in range(10)]                         # hidden for 1/3 s
    frames += [[det(100 + 4 * i, 100)] for i in range(25, 35)]
    out = run(tr, frames)
    assert [t.id for t in out[-1]] == [1]
    assert tr.total_ids == 1


def test_track_dropped_after_long_absence():
    tr = ByteTracker(max_lost_s=1.0)
    run(tr, [[det(100, 100)] for _ in range(10)] + [[] for _ in range(40)])
    assert tr.tracks == []


def test_crossing_objects_keep_their_ids():
    tr = ByteTracker()
    frames = []
    for i in range(40):
        frames.append([det(100 + 8 * i, 100, label="car"), det(420 - 8 * i, 110, label="car")])
    start = end = None
    for i, dets in enumerate(frames):
        out = tr.update(dets, i * DT)
        # copy now, tracks keep updating so reading later gives the final positions
        if i == 3:
            start = {t.id: float(t.box[0]) for t in out}
    end = {t.id: float(t.box[0]) for t in out}
    left_id = min(start, key=start.get)
    assert end[left_id] > end[max(start, key=start.get)], "the object that started left should end right"
    assert tr.total_ids == 2


def test_low_confidence_detection_keeps_track_alive_but_cannot_start_one():
    tr = ByteTracker(high_thresh=0.5)
    frames = [[det(100 + 2 * i, 100, conf=0.9)] for i in range(10)]
    frames += [[det(120 + 2 * i, 100, conf=0.2)] for i in range(10, 50)]   # partly occluded: weak scores
    frames += [[det(600, 300, label="person", conf=0.2)]]                  # weak new object
    out = run(tr, frames)
    assert [t.id for t in out[-2]] == [1]          # rescued for > max_lost_s by round 2
    assert tr.total_ids == 1


def test_categories_never_swap():
    tr = ByteTracker()
    frames = [[det(100, 100, label="person")] for _ in range(5)]
    frames += [[det(100, 100, label="car")] for _ in range(5)]
    run(tr, frames)
    assert {t.category for t in tr.tracks} == {"person", "vehicle"}


def test_label_vote_smooths_flicker():
    tr = ByteTracker()
    labels = ["car", "car", "truck", "car", "car", "truck", "car", "car"]
    out = run(tr, [[det(100, 100, label=l)] for l in labels])
    assert out[-1][0].label == "car"
