"""loads config/default.toml into dataclasses so typos get caught early."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.toml"


@dataclass
class CaptureConfig:
    source: str | int = "iphone"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    drop_frames: bool = True
    realtime_playback: bool = True
    loop_video: bool = False


@dataclass
class DetectionConfig:
    enabled: bool = True
    model: str = "yolo11n"
    backend: str = "coreml"
    confidence: float = 0.35
    iou: float = 0.5
    imgsz: int = 640
    open_vocab: bool = True
    open_vocab_model: str = "yoloe-11s-seg-pf"


@dataclass
class DisplayConfig:
    window_title: str = "ARGUS // LIVE"
    fullscreen: bool = False
    show_telemetry: bool = True


@dataclass
class StorageConfig:
    snapshot_dir: str = "captures"


@dataclass
class AppConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)


def _fill(cls, values: dict):
    """build `cls` from a dict, unknown keys are an error."""
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} setting(s): {sorted(unknown)}")
    return cls(**values)


def load_config(path: Path | None = None) -> AppConfig:
    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        return AppConfig()
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    return AppConfig(
        capture=_fill(CaptureConfig, raw.get("capture", {})),
        detection=_fill(DetectionConfig, raw.get("detection", {})),
        display=_fill(DisplayConfig, raw.get("display", {})),
        storage=_fill(StorageConfig, raw.get("storage", {})),
    )
