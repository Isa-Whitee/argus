import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

from argus.core.frame import Frame
from argus.core.worker import WorkerResult
from argus.perception.detection import Detection
from argus.pipeline import Pipeline
from argus.recognition.albums import AlbumRecognizer, enroll_album
from argus.recognition.gallery import load_album_index
from argus.recognition.pets import PetGallery, calibrate


def covers():
    bus = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg"))[100:910, :], (600, 600))
    zid = cv2.resize(cv2.imread(str(ASSETS / "zidane.jpg"))[:, 280:1000], (600, 600))
    return bus, zid


def place(frame, cover, dst):
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [600, 0], [600, 600], [0, 600]]), np.float32(dst))
    w = cv2.warpPerspective(cover, H, (frame.shape[1], frame.shape[0]))
    m = cv2.warpPerspective(np.full((600, 600), 255, np.uint8), H, (frame.shape[1], frame.shape[0]))
    frame[m > 0] = w[m > 0]


def background(seed=1):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8), (9, 9), 0)


@pytest.fixture
def album_root(tmp_path):
    a, b = covers()
    enroll_album(a, "Cero Emisiones", "EMT Madrid", tmp_path)
    enroll_album(b, "Match Day", "Zidane", tmp_path)
    return tmp_path


def test_enroll_writes_index(album_root):
    idx = load_album_index(album_root)
    assert [e["title"] for e in idx] == ["Cero Emisiones", "Match Day"]
    assert all((album_root / e["image"]).exists() for e in idx)


def test_recognizes_tilted_partly_covered_cover(album_root):
    rec = AlbumRecognizer(album_root)
    frame = background()
    dst = [[700, 300], [1080, 340], [1060, 720], [690, 700]]
    place(frame, covers()[0], dst)
    cv2.rectangle(frame, (950, 500), (1200, 800), (30, 30, 30), -1)        # hand over a corner
    res = rec.recognize(frame)
    assert [m.title for m in res] == ["Cero Emisiones"]
    assert np.abs(res[0].corners - np.float32(dst)).max() < 5


def test_two_covers_at_once(album_root):
    rec = AlbumRecognizer(album_root)
    frame = background(2)
    a, b = covers()
    place(frame, a, [[100, 100], [600, 100], [600, 600], [100, 600]])
    place(frame, b, [[1100, 300], [1600, 280], [1620, 780], [1090, 760]])
    assert {m.title for m in rec.recognize(frame)} == {"Cero Emisiones", "Match Day"}


def test_no_false_positive_on_clutter(album_root):
    assert AlbumRecognizer(album_root).recognize(background(3)) == []


def test_empty_gallery(tmp_path):
    rec = AlbumRecognizer(tmp_path)
    assert len(rec) == 0 and rec.recognize(background()) == []


# pets: logic with synthetic embeddings
def unit(v):
    return v / np.linalg.norm(v)


def make_gallery(seed=0, spread=0.15):
    rng = np.random.default_rng(seed)
    centers = {"Luna": unit(rng.normal(size=768)), "Milo": unit(rng.normal(size=768))}
    g = PetGallery()
    for name, c in centers.items():
        g.names.append(name)
        g.embeddings[name] = np.vstack([unit(c + spread * unit(rng.normal(size=768))) for _ in range(15)])
    return g, centers, rng


def test_pet_identify_and_unknown():
    g, centers, rng = make_gallery()
    g.threshold = calibrate(g)["threshold"]
    probe = unit(centers["Milo"] + 0.15 * unit(rng.normal(size=768)))
    assert g.identify(probe)[0] == "Milo"
    stranger = unit(rng.normal(size=768))
    assert g.identify(stranger)[0] is None


def test_calibration_separates_distinct_pets():
    g, _, _ = make_gallery()
    rep = calibrate(g)
    assert rep["separable"]
    assert rep["inter_p90"] < rep["threshold"] < rep["intra_p10"]


@pytest.mark.slow
def test_apple_feature_print_same_vs_different():
    from argus.recognition.featureprint import feature_print
    a, b = covers()
    va, va2, vb = feature_print(a), feature_print(cv2.flip(a, 1)), feature_print(b)
    assert va @ va2 > va @ vb + 0.1


# pipeline: printed people on a recognized cover are hidden
class FakeDetector:
    conf = 0.35
    def __init__(self, dets): self.dets = dets
    def detect(self, image): return self.dets


class FakeWorker:
    error = None
    def __init__(self, value): self.value, self.t = value, None
    def submit(self, frame): self.t = frame.t_capture
    def poll(self): return WorkerResult(self.t, self.value)


def test_person_on_album_cover_is_hidden(album_root):
    rec = AlbumRecognizer(album_root)
    frame_img = background()
    place(frame_img, covers()[1], [[600, 200], [1200, 200], [1200, 800], [600, 800]])
    matches = rec.recognize(frame_img)
    printed = Detection(700, 250, 900, 790, 0.9, 0, "person")      # face on the cover
    real = Detection(1400, 200, 1700, 1000, 0.9, 0, "person")      # someone in the room
    p = Pipeline(FakeDetector([printed, real]), display_conf=0.35, album_worker=FakeWorker(matches))
    for i in range(5):
        tracks = p.process(Frame(frame_img, i, i / 30))
    on_cover = {round(t.box[0]): t.attrs["on_cover"] for t in tracks}
    assert on_cover[700] is True and on_cover[1400] is False
    assert [m.title for m, _ in p.albums.values()] == ["Match Day"]
