"""
Run the Road Bump Detection pipeline from the command line.

Edit the variables below, then:
    python main.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config
from src.paths import (
    INPUT_VIDEO_DIR,
    OUTPUT_VIDEO_DIR,
    RUNS_DIR,
    SAMPLES_VIDEOS_DIR,
    ensure_project_dirs,
    frcnn_weights_available,
)
from src.pipeline import process_image, process_video

# ---------------------------------------------------------------------------
# Edit these before running (similar to Basketball_Project/main.py)
# ---------------------------------------------------------------------------
VIDEO_PATH = SAMPLES_VIDEOS_DIR / "real_dashcam_01_city_forward.mp4"
IMAGE_PATH = None  # e.g. Path("samples/images/dashcam_road_drive_frame.jpg")
MODEL = "yolo"  # "yolo" | "frcnn"
CONFIDENCE = 0.3
DEVICE = None  # None = auto (cuda if available)


def main() -> None:
    cfg = load_config()
    conf = cfg.get("inference", {}).get("confidence", CONFIDENCE)
    model = MODEL
    if model == "frcnn" and not frcnn_weights_available():
        print("Faster R-CNN weights not found — falling back to YOLO.")
        model = "yolo"

    ensure_project_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    if IMAGE_PATH and Path(IMAGE_PATH).is_file():
        import cv2

        image_bgr = cv2.imread(str(IMAGE_PATH))
        annotated, ms = process_image(image_bgr, model=model, conf=conf, device=DEVICE)
        out = run_dir / "detection_output.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        print(f"Image saved: {out}")
        print(f"Inference time: {ms:.1f} ms")
        return

    video = Path(VIDEO_PATH)
    if not video.is_file():
        # Try first file in input_video/
        candidates = list(INPUT_VIDEO_DIR.glob("*.mp4")) + list(SAMPLES_VIDEOS_DIR.glob("*.mp4"))
        if not candidates:
            print("No video found. Add an .mp4 to input_video/ or samples/videos/.")
            print("  python scripts/generate_samples.py")
            sys.exit(1)
        video = candidates[0]
        print(f"Using video: {video}")

    out_video = run_dir / "tracking_output.mp4"
    print(f"Processing with {model.upper()} …")
    process_video(video, out_video, model=model, conf=conf, device=DEVICE)

    # Copy to output_video for easy access
    OUTPUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    copy_path = OUTPUT_VIDEO_DIR / out_video.name
    copy_path.write_bytes(out_video.read_bytes())

    print(f"Done.\n  Run folder: {run_dir}\n  Latest copy: {copy_path}")


if __name__ == "__main__":
    main()
