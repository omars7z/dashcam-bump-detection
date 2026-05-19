"""
Download free dashcam-style sample videos and preview frames for the Streamlit app.

Usage:
    python download_samples.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = ROOT / "samples" / "videos"
IMAGES_DIR = ROOT / "samples" / "images"

# Mixkit license: free for commercial and personal use (https://mixkit.co/license/)
SAMPLE_VIDEOS = {
    "dashcam_road_drive.mp4": (
        "https://assets.mixkit.co/videos/preview/mixkit-view-from-a-car-driving-on-a-road-4430-large.mp4"
    ),
    "dashcam_city_night.mp4": (
        "https://assets.mixkit.co/videos/preview/mixkit-driving-through-the-city-at-night-4047-large.mp4"
    ),
    "dashcam_country_road.mp4": (
        "https://assets.mixkit.co/videos/preview/mixkit-countryside-mountain-road-aerial-view-41547-large.mp4"
    ),
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} …")
    urllib.request.urlretrieve(url, dest)
    print(f"  Saved {dest.stat().st_size / 1_048_576:.1f} MB")


def extract_preview_frame(video_path: Path, image_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read a frame from {video_path}")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), frame)
    print(f"  Preview frame -> {image_path.name}")


def main() -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_any = False
    for filename, url in SAMPLE_VIDEOS.items():
        dest = VIDEOS_DIR / filename
        if dest.is_file() and dest.stat().st_size > 100_000:
            print(f"Already present: {filename}")
        else:
            try:
                download_file(url, dest)
                downloaded_any = True
            except Exception as exc:
                print(f"Download failed for {filename}: {exc}")

        if dest.is_file():
            extract_preview_frame(dest, IMAGES_DIR / f"{dest.stem}_frame.jpg")

    if not downloaded_any and not any(VIDEOS_DIR.glob("*.mp4")):
        print("Online download blocked — generating local dashcam samples instead…")
        from generate_samples import main as generate_main

        generate_main()
        return

    print("\nDone. Sample files are in samples/videos and samples/images.")


if __name__ == "__main__":
    main()
