"""
Train YOLO11 on the road damage dataset and install weights for the dashcam app.

Prerequisites:
    python scripts/download_road_dataset.py
    pip install ultralytics

Usage:
    python scripts/train_yolo.py
    python scripts/train_yolo.py --epochs 50 --model yolo11s.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Prefer your 2-class bump dataset; fallback to public pothole (RoadEye)
BUMP_YAML = ROOT / "data" / "bumps" / "data.yaml"
ROADEYE_YAML = ROOT / "data" / "road_damage" / "data.yaml"
WEIGHTS_OUT = ROOT / "models" / "weights" / "yolo_best.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt", help="Base checkpoint (yolov8n works with older torch)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="cuda:0 or cpu")
    args = parser.parse_args()

    if BUMP_YAML.is_file():
        data_yaml = BUMP_YAML
        print("Using Marked / Unmarked Bump dataset (data/bumps/)")
    elif ROADEYE_YAML.is_file():
        data_yaml = ROADEYE_YAML
        print("Using RoadEye pothole dataset (pretrain) — relabel bumps for final model")
    else:
        print("No dataset found.")
        print("  Marked/Unmarked: label frames -> data/bumps/ (see config/bump_detection_data.yaml)")
        print("  Or pretrain:     python scripts/download_road_dataset.py")
        sys.exit(1)

    from ultralytics import YOLO

    print(f"Training {args.model} on {data_yaml} …")
    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or "cpu",
        workers=0,
        amp=False,
        cache=False,
        project=str(ROOT / "runs" / "train"),
        name="bump_detection",
        exist_ok=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        best = Path(results.save_dir) / "weights" / "last.pt"

    WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, WEIGHTS_OUT)
    print(f"\nTraining complete.")
    print(f"  Weights copied to: {WEIGHTS_OUT}")
    print(f"  Test video:  python scripts/test_detection.py")
    print(f"  Web UI:      streamlit run dashcam_webapp/app.py")


if __name__ == "__main__":
    main()
