"""
Quick test: run dashcam bump detection on a video or image (YOLO or Faster R-CNN).

Usage:
    python scripts/test_detection.py --model yolo
    python scripts/test_detection.py --model frcnn --conf 0.25
    python scripts/test_detection.py --video samples/videos/real_dashcam_urban_roads.mp4 --model frcnn
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.paths import (
    RUNS_DIR,
    SAMPLES_IMAGES_DIR,
    SAMPLES_VIDEOS_DIR,
    ensure_project_dirs,
    frcnn_weights_available,
    frcnn_weights_path,
    resolve_yolo_weights,
)
from src.pipeline import load_image_bgr, process_image, process_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Test dashcam bump detection")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--model", choices=["yolo", "frcnn"], default="yolo")
    parser.add_argument("--weights", type=Path, default=None, help="YOLO weights override")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    ensure_project_dirs()
    run_dir = RUNS_DIR / f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    use_yolo = args.model == "yolo"
    if use_yolo:
        weights, custom = resolve_yolo_weights()
        if args.weights and args.weights.is_file():
            weights = str(args.weights)
            custom = True
        print(f"Model: YOLO  weights={weights} ({'trained' if custom else 'demo'})")
    else:
        if not frcnn_weights_available():
            print(f"Missing {frcnn_weights_path()}. Run: python scripts/train_frcnn.py")
            sys.exit(1)
        print(f"Model: Faster R-CNN  weights={frcnn_weights_path()}")

    print(f"Confidence: {args.conf}")

    default_video = SAMPLES_VIDEOS_DIR / "real_dashcam_urban_roads.mp4"
    if not default_video.is_file():
        default_video = next(iter(SAMPLES_VIDEOS_DIR.glob("real_*.mp4")), None)

    img_path = args.image
    if img_path and Path(img_path).is_file():
        import cv2

        bgr = load_image_bgr(Path(img_path))
        annotated, ms = process_image(bgr, model=args.model, conf=args.conf)
        out = run_dir / f"detection_{args.model}.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        print(f"Image output: {out}  ({ms:.1f} ms)")
        return

    video = args.video or default_video
    if video is None or not Path(video).is_file():
        print("No video found.")
        sys.exit(1)

    out = run_dir / f"{'tracking' if use_yolo else 'detection'}_{args.model}.mp4"
    print(f"Processing: {video}")

    def progress(p):
        print(f"\r  Progress: {p*100:.0f}%", end="", flush=True)

    process_video(
        video,
        out,
        model=args.model,
        conf=args.conf,
        on_progress=progress,
    )
    print(f"\nVideo output: {out}")


if __name__ == "__main__":
    main()
