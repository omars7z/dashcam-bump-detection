"""
Download RoadEye — YOLO road/pothole dataset for dashcam object detection.

Dataset: https://huggingface.co/datasets/AkumaDachi/RoadEye_Yolo_Aug
Backend reference: https://github.com/parthubhe/RoadEye_Backend

Usage:
    pip install datasets huggingface_hub
    python scripts/download_road_dataset.py
    python scripts/download_road_dataset.py --max-per-split 500
"""

from __future__ import annotations

import argparse
import shutil
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "road_damage"


def _save_pil(pil, dest: Path) -> tuple[int, int]:
    pil = pil.convert("RGB")
    pil.save(dest, quality=92)
    return pil.size


def _objects_to_yolo(objects: dict, img_w: int, img_h: int) -> str:
    """Convert HF 'objects' column to YOLO txt lines."""
    lines = []
    areas = objects.get("area") or objects.get("bbox")
    if areas is None:
        return ""
    # HF often stores bbox as sequence of {xmin, ymin, width, height} in pixels
    bbox = objects.get("bbox")
    category = objects.get("category") or objects.get("label") or [0] * len(bbox or [])
    if not bbox:
        return ""
    for i, box in enumerate(bbox):
        if len(box) == 4:
            x, y, w, h = box
            if max(x, y, w, h) <= 1.0:
                # normalized xywh
                xc, yc = x + w / 2, y + h / 2
            else:
                xc = (x + w / 2) / img_w
                yc = (y + h / 2) / img_h
                w, h = w / img_w, h / img_h
            cls = int(category[i]) if i < len(category) else 0
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines)


def _row_to_files(row: dict, stem: str, img_dir: Path, lbl_dir: Path) -> bool:
    img = row.get("image")
    if img is None:
        return False

    if hasattr(img, "save"):
        pil = img
    elif isinstance(img, dict) and "bytes" in img:
        from PIL import Image

        pil = Image.open(BytesIO(img["bytes"]))
    else:
        return False

    img_path = img_dir / f"{stem}.jpg"
    w, h = _save_pil(pil, img_path)

    label_text = ""
    for key in ("label", "labels", "yolo_label", "yolo_labels", "annotation"):
        if key in row and row[key]:
            val = row[key]
            label_text = val if isinstance(val, str) else str(val)
            break

    if not label_text and "objects" in row and row["objects"]:
        label_text = _objects_to_yolo(row["objects"], w, h)

    (lbl_dir / f"{stem}.txt").write_text(
        (label_text.strip() + "\n") if label_text.strip() else "",
        encoding="utf-8",
    )
    return True


def export_split(rows, split_folder: str, max_n: int | None) -> int:
    img_dir = DATA_ROOT / "images" / split_folder
    lbl_dir = DATA_ROOT / "labels" / split_folder
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for i, row in enumerate(rows):
        if max_n is not None and i >= max_n:
            break
        if _row_to_files(row, f"{split_folder}_{i:06d}", img_dir, lbl_dir):
            count += 1
    return count


def download_from_huggingface(max_per_split: int | None) -> bool:
    try:
        from datasets import load_dataset
    except ImportError:
        print("Install: pip install datasets huggingface_hub")
        return False

    print("Loading RoadEye_Yolo_Aug from Hugging Face (~1.2 GB full)…")
    ds = load_dataset("AkumaDachi/RoadEye_Yolo_Aug")

    if DATA_ROOT.exists():
        shutil.rmtree(DATA_ROOT)
    DATA_ROOT.mkdir(parents=True)

    split_map = {"train": "train", "validation": "val", "val": "val", "test": "test"}
    total = 0
    for src_name, folder in split_map.items():
        if src_name not in ds:
            continue
        n = export_split(ds[src_name], folder, max_per_split)
        print(f"  {folder}: {n} images")
        total += n

    if total == 0:
        return False

    shutil.copy(ROOT / "config" / "road_damage_data.yaml", DATA_ROOT / "data.yaml")
    print(f"\nDataset ready at {DATA_ROOT} ({total} images)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-split", type=int, default=None)
    args = parser.parse_args()

    if download_from_huggingface(args.max_per_split):
        print("Next: python scripts/train_yolo.py")
        sys.exit(0)

    print("\nDownload failed. Alternatives:")
    print("  1. Roboflow Universe → search 'pothole' → Export YOLO → unzip to data/road_damage/")
    print("  2. https://github.com/parthubhe/RoadEye_Backend")
    sys.exit(1)


if __name__ == "__main__":
    main()
