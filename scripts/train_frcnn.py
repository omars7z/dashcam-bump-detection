"""
Train Faster R-CNN (ResNet50-FPN) for Marked / Unmarked road bumps.

Uses the same YOLO-format dataset as YOLO training: data/bumps/
Outputs: models/weights/frcnn_best.pth

Prerequisites:
    python scripts/build_bump_dataset.py

Usage:
    python scripts/train_frcnn.py
    python scripts/train_frcnn.py --epochs 15 --batch-size 2
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.bump_frcnn_dataset import BumpFRCNNDataset, bump_collate_fn
from src.paths import FRCNN_NUM_CLASSES

DATA_ROOT = ROOT / "data" / "bumps"
WEIGHTS_OUT = ROOT / "models" / "weights" / "frcnn_best.pth"
RUNS_DIR = ROOT / "runs" / "train" / "frcnn_bump"


def build_model(pretrained: bool = True):
    if pretrained:
        try:
            model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
            print("Loaded COCO pretrained backbone.")
        except OSError as exc:
            print(f"COCO weights unavailable ({exc}); training from scratch.")
            model = fasterrcnn_resnet50_fpn(weights=None)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, FRCNN_NUM_CLASSES)
    return model


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate_loss(model, loader, device) -> float:
    model.train()  # torchvision returns losses only in train mode
    total_loss = 0.0
    n = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        total_loss += sum(loss_dict.values()).item()
        n += 1
    return total_loss / max(n, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train_img = DATA_ROOT / "images" / "train"
    train_lbl = DATA_ROOT / "labels" / "train"
    val_img = DATA_ROOT / "images" / "val"
    val_lbl = DATA_ROOT / "labels" / "val"

    if not train_img.is_dir() or not any(train_img.glob("*.jpg")):
        print("Dataset missing. Run: python scripts/build_bump_dataset.py")
        sys.exit(1)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = BumpFRCNNDataset(train_img, train_lbl)
    val_ds = BumpFRCNNDataset(val_img, val_lbl)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=bump_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=bump_collate_fn,
    )

    model = build_model(pretrained=not args.no_pretrained)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_path = RUNS_DIR / "best.pth"

    print(f"Training Faster R-CNN on {len(train_ds)} train / {len(val_ds)} val images")
    print("Classes: 1=Marked Bump, 2=Unmarked Bump (0=background)")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate_loss(model, val_loader, device)
        lr_scheduler.step()
        print(f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)

    WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best_path, WEIGHTS_OUT)

    print(f"\nFaster R-CNN training complete.")
    print(f"  Best val loss: {best_val:.4f}")
    print(f"  Weights: {WEIGHTS_OUT}")
    print(f"  Test: python scripts/test_detection.py --model frcnn")


if __name__ == "__main__":
    main()
