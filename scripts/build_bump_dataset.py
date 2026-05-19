"""
Step 1 — Build Marked / Unmarked Bump dataset from real dashcam frames.

- Extracts frames from samples/videos/real_dashcam_urban_roads.mp4
- Auto-labels road bumps in the lower road ROI (OpenCV)
- Class 0 = Marked Bump (yellow road paint detected in bbox)
- Class 1 = Unmarked Bump (bump without yellow markings)
- Optionally merges RoadEye pothole images (Hugging Face)

Usage:
    python scripts/build_bump_dataset.py
    python scripts/build_bump_dataset.py --every-n 12 --max-frames 120
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "bumps"
DASHCAM_VIDEO = ROOT / "samples" / "videos" / "real_dashcam_01_city_forward.mp4"

CLASS_MARKED = 0
CLASS_UNMARKED = 1


def yolo_line(cls: int, xc: float, yc: float, w: float, h: float) -> str:
    return f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def has_yellow_marking(crop_bgr: np.ndarray) -> bool:
    if crop_bgr.size == 0:
        return False
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (12, 70, 70), (40, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 180), (180, 60, 255))
    combined = cv2.bitwise_or(yellow, white)
    ratio = np.count_nonzero(combined) / combined.size
    return ratio > 0.06


def add_synthetic_marking(crop_bgr: np.ndarray) -> np.ndarray:
    """Draw yellow transverse lines to simulate marked bump."""
    out = crop_bgr.copy()
    h, w = out.shape[:2]
    for i in range(2, 5):
        y = int(h * i / 6)
        cv2.line(out, (int(w * 0.1), y), (int(w * 0.9), y), (0, 220, 255), max(1, h // 25))
    return out


def detect_bump_boxes(image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find bump-like regions in the road (lower portion of dashcam frame)."""
    h, w = image_bgr.shape[:2]
    y0 = int(h * 0.42)
    roi = image_bgr[y0:, :]
    rh, rw = roi.shape[:2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    min_area = (rw * rh) * 0.002
    max_area = (rw * rh) * 0.12

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        aspect = bw / max(bh, 1)
        if aspect < 0.4 or aspect > 6.0:
            continue
        if bh < rh * 0.02 or bw < rw * 0.03:
            continue
        boxes.append((x, y + y0, x + bw, y + bh + y0))

    # NMS simple
    boxes = _nms_boxes(boxes, 0.35)
    return boxes[:8]


def _nms_boxes(boxes: list, iou_thresh: float) -> list:
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept = []
    for box in boxes:
        if all(_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


def _iou(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter + 1e-6
    return inter / union


def boxes_to_yolo_labels(
    image_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    *,
    synth_marked_ratio: float = 0.35,
) -> tuple[list[str], np.ndarray]:
    h, w = image_bgr.shape[:2]
    lines = []
    out_img = image_bgr.copy()
    random.shuffle(boxes)

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        if has_yellow_marking(crop):
            cls = CLASS_MARKED
        elif i < max(1, int(len(boxes) * synth_marked_ratio)):
            cls = CLASS_MARKED
            marked_crop = add_synthetic_marking(crop)
            out_img[y1:y2, x1:x2] = marked_crop
        else:
            cls = CLASS_UNMARKED

        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        if bw < 0.01 or bh < 0.01:
            continue
        lines.append(yolo_line(cls, xc, yc, bw, bh))

    return lines, out_img


def extract_dashcam_frames(
    video: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    *,
    every_n: int,
    max_frames: int,
) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Dashcam video not found: {video}")

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    saved = 0
    frame_i = 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % every_n == 0:
            boxes = detect_bump_boxes(frame)
            if len(boxes) >= 1:
                labels, annotated = boxes_to_yolo_labels(frame, boxes)
                if labels:
                    stem = f"dashcam_{idx:05d}"
                    cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), annotated)
                    (out_lbl_dir / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
                    saved += 1
                    idx += 1
        frame_i += 1
    cap.release()
    return saved


def merge_roadeye(max_images: int = 400) -> int:
    """Add RoadEye pothole samples re-labeled as marked/unmarked."""
    roadeye_img = ROOT / "data" / "road_damage" / "images" / "train"
    roadeye_lbl = ROOT / "data" / "road_damage" / "labels" / "train"
    if not roadeye_img.is_dir():
        return 0

    out_img = DATA_ROOT / "images" / "train"
    out_lbl = DATA_ROOT / "labels" / "train"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    added = 0
    for lbl_path in sorted(roadeye_lbl.glob("*.txt"))[:max_images]:
        img_path = roadeye_img / f"{lbl_path.stem}.jpg"
        if not img_path.is_file():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        new_lines = []
        for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            crop = img[y1:y2, x1:x2]
            cls = CLASS_MARKED if has_yellow_marking(crop) else CLASS_UNMARKED
            if cls == CLASS_UNMARKED and random.random() < 0.3:
                cls = CLASS_MARKED
                img[y1:y2, x1:x2] = add_synthetic_marking(crop)
            new_lines.append(yolo_line(cls, xc, yc, bw, bh))

        if not new_lines:
            continue
        stem = f"roadeye_{added:05d}"
        cv2.imwrite(str(out_img / f"{stem}.jpg"), img)
        (out_lbl / f"{stem}.txt").write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        added += 1
    return added


def split_train_val(val_ratio: float = 0.2) -> None:
    train_img = DATA_ROOT / "images" / "train"
    train_lbl = DATA_ROOT / "labels" / "train"
    val_img = DATA_ROOT / "images" / "val"
    val_lbl = DATA_ROOT / "labels" / "val"
    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)

    pairs = []
    for img in train_img.glob("*.jpg"):
        lbl = train_lbl / f"{img.stem}.txt"
        if lbl.is_file():
            pairs.append((img, lbl))

    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * val_ratio))
    for img, lbl in pairs[:n_val]:
        shutil.move(str(img), str(val_img / img.name))
        shutil.move(str(lbl), str(val_lbl / lbl.name))


def write_data_yaml() -> None:
    cfg = {
        "path": str(DATA_ROOT.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": {0: "Marked Bump", 1: "Unmarked Bump"},
    }
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with open(DATA_ROOT / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)


def count_labels() -> dict:
    counts = {CLASS_MARKED: 0, CLASS_UNMARKED: 0}
    for split in ("train", "val"):
        lbl_dir = DATA_ROOT / "labels" / split
        if not lbl_dir.is_dir():
            continue
        for p in lbl_dir.glob("*.txt"):
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    counts[int(parts[0])] = counts.get(int(parts[0]), 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--every-n", type=int, default=8, help="Extract every Nth frame")
    parser.add_argument("--max-frames", type=int, default=100, help="Max labeled dashcam frames")
    parser.add_argument("--skip-roadeye", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    if DATA_ROOT.exists():
        shutil.rmtree(DATA_ROOT)
    (DATA_ROOT / "images" / "train").mkdir(parents=True)
    (DATA_ROOT / "labels" / "train").mkdir(parents=True)

    if not DASHCAM_VIDEO.is_file():
        print(f"Missing {DASHCAM_VIDEO}")
        print("Run: python scripts/download_real_dashcam.py --max-seconds 50")
        sys.exit(1)

    print("Step 1a: Labeling dashcam frames (Marked / Unmarked Bump)...")
    n_dash = extract_dashcam_frames(
        DASHCAM_VIDEO,
        DATA_ROOT / "images" / "train",
        DATA_ROOT / "labels" / "train",
        every_n=args.every_n,
        max_frames=args.max_frames,
    )
    print(f"  Dashcam frames labeled: {n_dash}")

    if not args.skip_roadeye:
        roadeye_yaml = ROOT / "data" / "road_damage" / "data.yaml"
        if not roadeye_yaml.is_file():
            print("  Downloading RoadEye supplement...")
            import subprocess

            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "download_road_dataset.py"), "--max-per-split", "300"],
                cwd=str(ROOT),
                check=False,
            )
        n_road = merge_roadeye(400)
        print(f"  RoadEye images merged: {n_road}")

    split_train_val(0.2)
    write_data_yaml()
    counts = count_labels()

    print("\nDataset ready:", DATA_ROOT)
    print(f"  Marked Bump (0):   {counts.get(CLASS_MARKED, 0)} boxes")
    print(f"  Unmarked Bump (1): {counts.get(CLASS_UNMARKED, 0)} boxes")
    print("  Next: python scripts/train_yolo.py")


if __name__ == "__main__":
    main()
