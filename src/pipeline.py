"""High-level inference pipeline for images and videos."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from detection.frcnn_detector import FasterRCNNDetector
from detection.yolo_detector import YOLODetector
from src.paths import RUNS_DIR, ensure_project_dirs, frcnn_weights_available, resolve_yolo_weights
from tracking.video_processor import VideoProcessor


def load_image_bgr(source: bytes | Path) -> np.ndarray | None:
    if isinstance(source, Path):
        return cv2.imread(str(source))
    arr = np.frombuffer(source, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def process_image(
    image_bgr: np.ndarray,
    *,
    model: str = "yolo",
    conf: float = 0.3,
    device: str | None = None,
) -> tuple[np.ndarray, float]:
    use_yolo = model.lower().startswith("yolo")
    if use_yolo:
        detector = YOLODetector()
        return detector.predict_image(image_bgr, conf)
    if not frcnn_weights_available():
        raise FileNotFoundError("Faster R-CNN weights missing in models/weights/")
    detector = FasterRCNNDetector(device=device)
    return detector.predict_image(image_bgr, conf)


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model: str = "yolo",
    conf: float = 0.3,
    device: str | None = None,
    tracker: str = "bytetrack.yaml",
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    use_yolo = model.lower().startswith("yolo")
    yolo_path, _ = resolve_yolo_weights()
    processor = VideoProcessor(
        use_yolo=use_yolo,
        yolo_weights=yolo_path if use_yolo else None,
        device=device,
        tracker=tracker,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    processor.process(str(input_path), str(out), conf=conf, on_progress=on_progress)
    return out


def default_run_output(input_path: Path, suffix: str = "_tracked") -> Path:
    ensure_project_dirs()
    stem = input_path.stem
    return RUNS_DIR / f"{stem}{suffix}.mp4"
