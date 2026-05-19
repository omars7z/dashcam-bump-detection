"""Process dashcam videos with YOLO tracking or Faster R-CNN detection."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from detection.frcnn_detector import FasterRCNNDetector
from detection.yolo_detector import YOLODetector
from src.visualization import bgr_to_rgb, draw_boxes_pil


class VideoProcessor:
    def __init__(
        self,
        *,
        use_yolo: bool = True,
        yolo_weights: str | None = None,
        frcnn_weights: str | None = None,
        device: str | None = None,
        tracker: str = "bytetrack.yaml",
    ):
        self.use_yolo = use_yolo
        self.tracker = tracker
        if use_yolo:
            self.detector = YOLODetector(yolo_weights)
        else:
            self.detector = FasterRCNNDetector(frcnn_weights, device=device)

    def process(
        self,
        input_path: str,
        output_path: str,
        conf: float = 0.3,
        on_progress: Callable[[float], None] | None = None,
    ) -> None:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if self.use_yolo:
                    result = self.detector.track_frame(frame, conf=conf, tracker=self.tracker)
                    writer.write(result.plot())
                else:
                    boxes, labels, scores = self.detector.predict_frame(frame, conf)
                    annotated_rgb = draw_boxes_pil(bgr_to_rgb(frame), boxes, labels, scores)
                    writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

                frame_idx += 1
                if on_progress and total_frames > 0:
                    on_progress(min(frame_idx / total_frames, 1.0))
        finally:
            cap.release()
            writer.release()
