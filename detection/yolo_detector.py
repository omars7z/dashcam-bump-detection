"""YOLO11 one-stage detector wrapper (Ultralytics)."""

from __future__ import annotations

import time

import numpy as np
from ultralytics import YOLO

from src.paths import YOLO_FALLBACK, resolve_yolo_weights
from src.visualization import bgr_to_rgb


class YOLODetector:
    def __init__(self, weights_path: str | None = None):
        if weights_path is None:
            weights_path, self.is_custom = resolve_yolo_weights()
        else:
            self.is_custom = weights_path != YOLO_FALLBACK
        self.weights_path = weights_path
        self.model = YOLO(weights_path)

    def predict_image(self, image_bgr: np.ndarray, conf: float = 0.3) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        results = self.model.predict(image_bgr, conf=conf, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        annotated = bgr_to_rgb(results[0].plot())
        return annotated, elapsed_ms

    def track_frame(self, frame_bgr: np.ndarray, conf: float = 0.3, tracker: str = "bytetrack.yaml"):
        return self.model.track(
            frame_bgr,
            persist=True,
            tracker=tracker,
            conf=conf,
            verbose=False,
        )[0]
