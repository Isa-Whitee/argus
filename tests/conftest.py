import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory):
    """60 frame 30 fps fake video, frame number is baked into the pixels."""
    path = tmp_path_factory.mktemp("video") / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    assert writer.isOpened()
    for i in range(60):
        img = np.full((240, 320, 3), (i * 4) % 256, np.uint8)
        writer.write(img)
    writer.release()
    return path
