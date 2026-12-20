"""finds cameras on the mac by name.

opencv only knows cameras by number, so we ask AVFoundation (through pyobjc) for the names
in the same order, so you can say "iphone" instead of guessing 0 or 1.
"""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass


@contextlib.contextmanager
def _quiet_stderr():
    """hides a harmless AVFoundation warning it prints straight to fd 2 for continuity cameras."""
    try:
        saved = os.dup(2)
    except OSError:
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


@dataclass(frozen=True)
class CameraInfo:
    index: int          # the number opencv wants
    name: str
    unique_id: str
    kind: str           # "built-in", "continuity" or "external"


def _avfoundation():
    if sys.platform != "darwin":
        return None
    try:
        import AVFoundation  # type: ignore
        return AVFoundation
    except ImportError:
        return None


def list_cameras() -> list[CameraInfo]:
    """cameras in opencv index order. empty if there's no AVFoundation."""
    AVF = _avfoundation()
    if AVF is None:
        return []
    # opencv looks for these two types in this order. iphones show up as "External"
    # since a python script doesn't have the Info.plist entry for continuity camera
    with _quiet_stderr():
        session = AVF.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
            [AVF.AVCaptureDeviceTypeBuiltInWideAngleCamera, AVF.AVCaptureDeviceTypeExternal],
            AVF.AVMediaTypeVideo,
            AVF.AVCaptureDevicePositionUnspecified,
        )
        devices = list(session.devices())
    cams = []
    for i, dev in enumerate(devices):
        name = str(dev.localizedName())
        if dev.deviceType() == AVF.AVCaptureDeviceTypeBuiltInWideAngleCamera:
            kind = "built-in"
        elif "iphone" in name.lower() or "ipad" in name.lower():
            kind = "continuity"
        else:
            kind = "external"
        cams.append(CameraInfo(index=i, name=name, unique_id=str(dev.uniqueID()), kind=kind))
    return cams


_AUTH_NAMES = {0: "not-determined", 1: "restricted", 2: "denied", 3: "authorized"}


def camera_authorization() -> str:
    AVF = _avfoundation()
    if AVF is None:
        return "unknown"
    status = AVF.AVCaptureDevice.authorizationStatusForMediaType_(AVF.AVMediaTypeVideo)
    return _AUTH_NAMES.get(int(status), f"unknown({status})")


PERMISSION_HELP = """\
macOS has not granted camera access to this program.

  1. Run Argus from the Terminal app (not from inside another app), e.g.:
         source .venv/bin/activate && argus run
     The first time, macOS asks "Terminal would like to access the camera" -> Allow.
  2. If you clicked "Don't Allow" earlier, open
         System Settings -> Privacy & Security -> Camera
     and switch on Terminal (or iTerm / VS Code — whichever app you run Argus from),
     then quit and reopen that app.
"""


def find_camera(query: str) -> CameraInfo | None:
    q = query.lower()
    for cam in list_cameras():
        if q in cam.name.lower() or (q == "facetime" and cam.kind == "built-in"):
            return cam
    return None


def request_camera_access(timeout: float = 60.0) -> str:
    """ask macos for camera access and actually wait for the answer.

    opencv asks too but doesn't wait, so the popup sometimes never shows up.
    """
    AVF = _avfoundation()
    if AVF is None:
        return "unknown"
    status = camera_authorization()
    if status != "not-determined":
        return status
    import threading
    import time

    from Foundation import NSDate, NSRunLoop  # type: ignore

    done = threading.Event()
    AVF.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
        AVF.AVMediaTypeVideo, lambda granted: done.set())
    deadline = time.monotonic() + timeout
    while not done.is_set() and time.monotonic() < deadline:
        # let macos deliver the popup and its answer
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.1))
    return camera_authorization()
