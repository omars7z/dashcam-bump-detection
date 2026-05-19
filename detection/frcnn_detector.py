"""Faster R-CNN two-stage detector wrapper (torchvision)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.paths import FRCNN_CLASS_NAMES, FRCNN_NUM_CLASSES, frcnn_weights_path
from src.visualization import bgr_to_rgb, draw_boxes_pil


class FasterRCNNDetector:
    def __init__(self, weights_path: str | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(weights_path) if weights_path else frcnn_weights_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Faster R-CNN weights not found at {path}. "
                "Place frcnn_best.pth in models/weights/."
            )
        self.weights_path = str(path)
        self.model = self._build_model(self.weights_path)
        self.model.eval()

    def _build_model(self, weights_path: str):
        model = fasterrcnn_resnet50_fpn(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, FRCNN_NUM_CLASSES)
        try:
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
        except TypeError:
            state = torch.load(weights_path, map_location=self.device)
        model.load_state_dict(state)
        return model.to(self.device)

    def predict_frame(self, frame_bgr: np.ndarray, conf: float = 0.3):
        image_rgb = bgr_to_rgb(frame_bgr)
        tensor = transforms.ToTensor()(Image.fromarray(image_rgb)).to(self.device)

        with torch.no_grad():
            pred = self.model([tensor])[0]

        boxes, labels, scores = [], [], []
        for box, label, score in zip(
            pred["boxes"].cpu().numpy(),
            pred["labels"].cpu().numpy(),
            pred["scores"].cpu().numpy(),
        ):
            if score < conf:
                continue
            label_int = int(label)
            if label_int not in FRCNN_CLASS_NAMES:
                continue
            boxes.append(box)
            labels.append(FRCNN_CLASS_NAMES[label_int])
            scores.append(float(score))
        return boxes, labels, scores

    def predict_image(self, image_bgr: np.ndarray, conf: float = 0.3) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        boxes, labels, scores = self.predict_frame(image_bgr, conf)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        annotated = draw_boxes_pil(bgr_to_rgb(image_bgr), boxes, labels, scores)
        return annotated, elapsed_ms
