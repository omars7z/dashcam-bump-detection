"""Torchvision dataset: YOLO bump labels -> Faster R-CNN targets."""

from __future__ import annotations

from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

# YOLO class id -> Faster R-CNN label (0 = background, unused in targets)
YOLO_TO_FRCNN_LABEL = {0: 1, 1: 2}  # Marked Bump, Unmarked Bump


class BumpFRCNNDataset(Dataset):
    def __init__(self, images_dir: Path, labels_dir: Path):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.samples: list[tuple[Path, Path | None]] = []
        for img_path in sorted(self.images_dir.glob("*.jpg")):
            lbl = self.labels_dir / f"{img_path.stem}.txt"
            self.samples.append((img_path, lbl if lbl.is_file() else None))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, lbl_path = self.samples[index]
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            raise RuntimeError(f"Cannot read {img_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]

        boxes, labels = [], []
        if lbl_path and lbl_path.stat().st_size > 0:
            for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_yolo = int(parts[0])
                if cls_yolo not in YOLO_TO_FRCNN_LABEL:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h
                boxes.append([x1, y1, x2, y2])
                labels.append(YOLO_TO_FRCNN_LABEL[cls_yolo])

        image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
        if boxes:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
            }
        else:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
            }
        return image_tensor, target


def bump_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
