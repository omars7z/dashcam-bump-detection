"""
Download 3 REAL forward-facing dashcam clips (road ahead while driving).

Each clip is trimmed to MAX_SECONDS (default 45s). Sources are CC0 / CC licensed.

Usage:
    python scripts/download_real_dashcam.py
    python scripts/download_real_dashcam.py --max-seconds 40
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = ROOT / "samples" / "videos"
IMAGES_DIR = ROOT / "samples" / "images"
SYNTHETIC_DIR = VIDEOS_DIR / "_synthetic_backup"

MAX_SECONDS_DEFAULT = 45.0

# Three forward dashcam sources (camera faces the road ahead)
CLIPS = [
    {
        "file": "real_dashcam_01_city_forward.mp4",
        "desc": "Wikimedia CC0 - urban streets (day, start of clip)",
        "url": (
            "https://upload.wikimedia.org/wikipedia/commons/transcoded/e/ea/"
            "Dashcam_Recording_%28urban%29.ogv/Dashcam_Recording_%28urban%29.ogv.480p.webm"
        ),
        "start_sec": 0.0,
    },
    {
        "file": "real_dashcam_02_city_forward.mp4",
        "desc": "Wikimedia CC0 - urban streets (mid-drive segment)",
        "url": (
            "https://upload.wikimedia.org/wikipedia/commons/transcoded/e/ea/"
            "Dashcam_Recording_%28urban%29.ogv/Dashcam_Recording_%28urban%29.ogv.480p.webm"
        ),
        "start_sec": 50.0,
    },
    {
        "file": "real_dashcam_03_road_forward.mp4",
        "desc": "Wikimedia CC0 - urban streets (end of drive segment)",
        "url": (
            "https://upload.wikimedia.org/wikipedia/commons/transcoded/e/ea/"
            "Dashcam_Recording_%28urban%29.ogv/Dashcam_Recording_%28urban%29.ogv.480p.webm"
        ),
        "start_sec": 75.0,
    },
]

# Remove non-forward clips (rear-window POV, old names)
REMOVE_PATTERNS = (
    "real_dashcam_highway_drive.mp4",
    "real_dashcam_urban_roads.mp4",
    "real_dashcam_city_cc0.mp4",
    "real_driving_pov_highway.mp4",
)


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading source...")
    req = urllib.request.Request(url, headers={"User-Agent": "DashcamCVProject/1.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)


def export_clip(
    src_path: Path,
    out_path: Path,
    *,
    start_sec: float,
    duration_sec: float,
) -> None:
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    max_frames = int(fps * duration_sec)
    n = 0
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()
    print(f"  Wrote {out_path.name} ({n / fps:.1f}s, {out_path.stat().st_size // 1_048_576} MB)")


def extract_preview(video_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if ok:
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMAGES_DIR / f"{video_path.stem}_frame.jpg"), frame)


def archive_non_forward() -> None:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    for name in REMOVE_PATTERNS:
        p = VIDEOS_DIR / name
        if p.is_file():
            dst = SYNTHETIC_DIR / name
            if not dst.exists():
                shutil.move(str(p), str(dst))
            else:
                p.unlink()
            print(f"  Removed non-forward clip: {name}")
    for src in VIDEOS_DIR.glob("dashcam_*.mp4"):
        dst = SYNTHETIC_DIR / src.name
        if not dst.exists():
            shutil.move(str(src), str(dst))


def download_three_clips(max_seconds: float) -> None:
    cache_dir = VIDEOS_DIR / "_download_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for i, spec in enumerate(CLIPS, 1):
        print(f"\nClip {i}/3: {spec['desc']}")
        out = VIDEOS_DIR / spec["file"]
        url_key = spec["url"].split("/")[-1]
        cached = cache_dir / url_key

        if not cached.is_file() or cached.stat().st_size < 200_000:
            download_url(spec["url"], cached)
        else:
            print(f"  Using cached {url_key}")

        export_clip(cached, out, start_sec=spec["start_sec"], duration_sec=max_seconds)
        extract_preview(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 3 forward dashcam sample videos")
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS_DEFAULT)
    args = parser.parse_args()

    print(f"=== 3 forward dashcam videos (max {args.max_seconds}s each) ===\n")
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    archive_non_forward()

    # Clear old real_* so we end with exactly 3 new ones
    for old in VIDEOS_DIR.glob("real_dashcam_*.mp4"):
        old.unlink()
        print(f"  Replaced: {old.name}")

    try:
        download_three_clips(args.max_seconds)
    except Exception as exc:
        print(f"\nDownload failed: {exc}")
        sys.exit(1)

    clips = sorted(VIDEOS_DIR.glob("real_dashcam_0*.mp4"))
    print(f"\nReady: {len(clips)} forward dashcam clips in samples/videos/")
    for p in clips:
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        print(f"  - {p.name} ({n/fps:.1f}s)")

    print("\nIn Streamlit: Built-in real dashcam sample -> pick 01 / 02 / 03")
    print("Run YOLO: streamlit run dashcam_webapp/app.py")


if __name__ == "__main__":
    main()
