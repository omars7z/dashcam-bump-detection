"""Drawing utilities for detection overlays."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.paths import CLASS_COLORS_BGR


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr is None:
        return image_bgr
    if len(image_bgr.shape) == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def draw_boxes_pil(
    image_rgb: np.ndarray,
    boxes: list,
    labels: list[str],
    scores: list[float],
    track_ids: list[int | None] | None = None,
) -> np.ndarray:
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        x1, y1, x2, y2 = [int(v) for v in box]
        color_bgr = CLASS_COLORS_BGR.get(label, (255, 255, 255))
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

        draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=3)
        tid = track_ids[i] if track_ids else None
        suffix = f" ID:{tid}" if tid is not None else ""
        text = f"{label} {score:.2f}{suffix}"
        text_bbox = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle(text_bbox, fill=color_rgb)
        draw.text((x1, y1), text, fill=(255, 255, 255), font=font)

    return np.array(pil_img)
