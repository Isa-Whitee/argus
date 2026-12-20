"""what's this mac got. cores, memory, gpu, cameras.
on apple silicon cpu, gpu and neural engine share the same memory, so RAM caps model size.
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys

import cv2
import psutil

from argus.capture.devices import camera_authorization, list_cameras


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                              timeout=2).stdout.strip()
    except Exception:
        return ""


def _model_name() -> str:
    try:
        out = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True,
                             text=True, timeout=10).stdout
        m = re.search(r"Model Name:\s*(.+)", out)
        return m.group(1).strip() if m else platform.machine()
    except Exception:
        return platform.machine()


def _gpu_cores() -> str:
    try:
        out = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True,
                             text=True, timeout=10).stdout
        m = re.search(r"Total Number of Cores:\s*(\d+)", out)
        return m.group(1) if m else "?"
    except Exception:
        return "?"


def collect() -> dict[str, str]:
    info: dict[str, str] = {}
    info["Model"] = _model_name()
    info["Chip"] = _sysctl("machdep.cpu.brand_string") or platform.processor()
    p, e = _sysctl("hw.perflevel0.physicalcpu"), _sysctl("hw.perflevel1.physicalcpu")
    info["CPU cores"] = f"{psutil.cpu_count()} ({p} performance + {e} efficiency)" if p else str(psutil.cpu_count())
    info["GPU cores"] = _gpu_cores()
    info["Unified memory"] = f"{psutil.virtual_memory().total / 2**30:.0f} GB"
    info["macOS"] = platform.mac_ver()[0]
    info["Python"] = sys.version.split()[0]
    info["OpenCV"] = cv2.__version__
    try:
        import torch  # optional
        info["PyTorch"] = f"{torch.__version__} (MPS GPU: {'yes' if torch.backends.mps.is_available() else 'no'})"
    except ImportError:
        info["PyTorch"] = "not installed"
    batt = psutil.sensors_battery()
    if batt is not None:
        info["Power"] = f"{'plugged in' if batt.power_plugged else 'battery'} ({batt.percent:.0f}%)"
    info["Camera permission"] = camera_authorization()
    cams = list_cameras()
    info["Cameras"] = "; ".join(f"[{c.index}] {c.name} ({c.kind})" for c in cams) or "none found"
    return info


def assessment(info: dict[str, str]) -> list[str]:
    """plain notes about what this machine can handle."""
    notes = []
    mem = int(re.sub(r"\D", "", info.get("Unified memory", "0")) or 0)
    if mem and mem <= 8:
        notes.append("8 GB unified memory: use small/nano models (YOLO11n/s) and run heavy "
                     "modules (OCR, pose) every few frames instead of every frame.")
    if "Air" in info.get("Model", ""):
        notes.append("MacBook Air has no fan: sustained GPU load causes thermal throttling "
                     "after a few minutes. Benchmark for 5+ minutes, not 10 seconds.")
    if "battery" in info.get("Power", ""):
        notes.append("Running on battery: plug in for benchmarks so macOS doesn't limit performance.")
    if info.get("Camera permission") != "authorized":
        notes.append("Camera permission not granted yet: run `argus run` from Terminal and click Allow.")
    if "continuity" not in info.get("Cameras", ""):
        notes.append("iPhone not detected: unlock it, place it near the Mac, same Apple ID, "
                     "Wi-Fi + Bluetooth on.")
    return notes
