"""Object detection backends (YOLO11 & Faster R-CNN)."""

from detection.frcnn_detector import FasterRCNNDetector
from detection.yolo_detector import YOLODetector

__all__ = ["YOLODetector", "FasterRCNNDetector"]
