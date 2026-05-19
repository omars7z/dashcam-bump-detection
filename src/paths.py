"""Project root paths and constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "config" / "settings.yaml"
MODELS_WEIGHTS_DIR = ROOT / "models" / "weights"
MODELS_LEGACY_DIR = ROOT / "models"

INPUT_VIDEO_DIR = ROOT / "input_video"
OUTPUT_VIDEO_DIR = ROOT / "output_video"
SAMPLES_VIDEOS_DIR = ROOT / "samples" / "videos"
SAMPLES_IMAGES_DIR = ROOT / "samples" / "images"
RUNS_DIR = ROOT / "runs"
SCRIPTS_DIR = ROOT / "scripts"

YOLO_FALLBACK = "yolo11n.pt"
FRCNN_NUM_CLASSES = 3
FRCNN_CLASS_NAMES = {1: "Marked Bump", 2: "Unmarked Bump"}

CLASS_COLORS_BGR = {
    "Marked Bump": (0, 200, 0),
    "Unmarked Bump": (0, 140, 255),
}


def yolo_weights_path() -> Path:
    """Prefer models/weights/yolo_best.pt, then legacy models/yolo_best.pt."""
    for candidate in (
        MODELS_WEIGHTS_DIR / "yolo_best.pt",
        MODELS_LEGACY_DIR / "yolo_best.pt",
    ):
        if candidate.is_file():
            return candidate
    return MODELS_WEIGHTS_DIR / "yolo_best.pt"


def frcnn_weights_path() -> Path:
    for candidate in (
        MODELS_WEIGHTS_DIR / "frcnn_best.pth",
        MODELS_LEGACY_DIR / "frcnn_best.pth",
    ):
        if candidate.is_file():
            return candidate
    return MODELS_WEIGHTS_DIR / "frcnn_best.pth"


def resolve_yolo_weights() -> tuple[str, bool]:
    path = yolo_weights_path()
    if path.is_file():
        return str(path), True
    return YOLO_FALLBACK, False


def frcnn_weights_available() -> bool:
    return frcnn_weights_path().is_file()


def ensure_project_dirs() -> None:
    for folder in (
        MODELS_WEIGHTS_DIR,
        INPUT_VIDEO_DIR,
        OUTPUT_VIDEO_DIR,
        SAMPLES_VIDEOS_DIR,
        SAMPLES_IMAGES_DIR,
        RUNS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
