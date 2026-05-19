"""
Trim all real sample dashcam clips to max duration (default 50 seconds).

Usage:
    python scripts/trim_sample_videos.py
    python scripts/trim_sample_videos.py --max-seconds 50
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
VIDEOS_DIR = ROOT / "samples" / "videos"
IMAGES_DIR = ROOT / "samples" / "images"


def trim_video(path: Path, max_seconds: float = 50.0) -> tuple[float, float]:
    """Trim in place; returns (old_seconds, new_seconds)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    old_sec = total / fps if total > 0 else 0.0
    max_frames = int(fps * max_seconds)

    if total <= max_frames:
        cap.release()
        return old_sec, old_sec

    tmp = path.with_suffix(".trimming.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()

    path.unlink()
    tmp.rename(path)
    new_sec = n / fps
    return old_sec, new_sec


def extract_preview(video_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if ok:
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMAGES_DIR / f"{video_path.stem}_frame.jpg"), frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seconds", type=float, default=50.0)
    args = parser.parse_args()

    videos = sorted(VIDEOS_DIR.glob("real_*.mp4"))
    if not videos:
        print("No real_*.mp4 files in samples/videos/")
        return

    for path in videos:
        old, new = trim_video(path, args.max_seconds)
        mb = path.stat().st_size / 1_048_576
        print(f"{path.name}: {old:.1f}s -> {new:.1f}s ({mb:.1f} MB)")
        extract_preview(path)

    print(f"\nAll clips capped at {args.max_seconds}s.")


if __name__ == "__main__":
    main()
