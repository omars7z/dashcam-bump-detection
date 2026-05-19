"""
Generate dashcam-style sample videos and preview frames (works offline).

Usage:
    python scripts/generate_samples.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEOS_DIR = ROOT / "samples" / "videos"
IMAGES_DIR = ROOT / "samples" / "images"

WIDTH, HEIGHT, FPS = 1280, 720, 25


def _draw_road_scene(
    frame_idx: int,
    total_frames: int,
    *,
    night: bool = False,
    winding: bool = False,
    aerial: bool = False,
) -> np.ndarray:
    t = frame_idx / max(total_frames - 1, 1)
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    if night:
        top = np.array([15, 20, 45], dtype=np.float32)
        bottom = np.array([5, 8, 25], dtype=np.float32)
    else:
        top = np.array([235, 180, 120], dtype=np.float32)
        bottom = np.array([200, 220, 255], dtype=np.float32)

    for y in range(HEIGHT // 2):
        alpha = y / (HEIGHT // 2)
        img[y, :] = (top * (1 - alpha) + bottom * alpha).astype(np.uint8)

    horizon = int(HEIGHT * (0.42 if aerial else 0.48))
    vanish_x = WIDTH // 2 + int(80 * np.sin(t * 6.28 * (2 if winding else 1)))

    road_top_w = int(WIDTH * (0.08 if aerial else 0.12))
    road_bot_w = int(WIDTH * (0.95 if aerial else 0.88))
    pts = np.array(
        [
            [vanish_x - road_top_w, horizon],
            [vanish_x + road_top_w, horizon],
            [WIDTH // 2 + road_bot_w, HEIGHT],
            [WIDTH // 2 - road_bot_w, HEIGHT],
        ],
        dtype=np.int32,
    )
    asphalt = (35, 38, 42) if night else (55, 58, 62)
    cv2.fillPoly(img, [pts], asphalt)

    scroll = (frame_idx * (14 if winding else 10)) % 80
    for offset in range(-80, HEIGHT - horizon, 40):
        y = horizon + offset + scroll
        if y < horizon + 10 or y > HEIGHT - 5:
            continue
        progress = (y - horizon) / (HEIGHT - horizon)
        cx = vanish_x + int((WIDTH // 2 - vanish_x) * progress)
        dash_len = max(8, int(30 * progress))
        if offset % 80 < 40:
            cv2.line(img, (cx, y), (cx, min(y + dash_len, HEIGHT)), (220, 220, 220), 3)

    cv2.polylines(img, [pts], isClosed=True, color=(90, 90, 100), thickness=2)

    if not aerial:
        cv2.line(img, (0, horizon + 20), (WIDTH // 2 - road_bot_w - 10, HEIGHT), (30, 90, 30), 4)
        cv2.line(img, (WIDTH, horizon + 20), (WIDTH // 2 + road_bot_w + 10, HEIGHT), (30, 90, 30), 4)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, int(HEIGHT * 0.82)), (WIDTH, HEIGHT), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    if night:
        for dx in (-120, 120):
            cv2.ellipse(img, (WIDTH // 2 + dx, HEIGHT - 30), (90, 35), 180, 0, 60, (80, 200, 255), -1)

    cv2.putText(
        img,
        f"DASHCAM frame {frame_idx:04d}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return img


def write_sample_video(filename: str, seconds: int = 10, **kwargs) -> Path:
    dest = VIDEOS_DIR / filename
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    total = seconds * FPS
    for i in range(total):
        writer.write(_draw_road_scene(i, total, **kwargs))
    writer.release()

    cap = cv2.VideoCapture(str(dest))
    ok, frame = cap.read()
    cap.release()
    if ok:
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMAGES_DIR / f"{dest.stem}_frame.jpg"), frame)

    print(f"Created {dest.name}")
    return dest


def main() -> None:
    write_sample_video("dashcam_road_drive.mp4", night=False, winding=False)
    write_sample_video("dashcam_city_night.mp4", night=True, winding=True)
    write_sample_video("dashcam_country_road.mp4", night=False, winding=True, aerial=True)
    print("Samples ready in samples/videos and samples/images.")


if __name__ == "__main__":
    main()
