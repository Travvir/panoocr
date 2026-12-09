"""Debug equirect mask with recognized text and a confidence tint."""

from __future__ import annotations

import os
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from .models import SphereOCRResult

DEBUG_MASK_FILENAME = "panoocr_mask_debug.png"


def _normalize_yaw(yaw: float) -> float:
    while yaw > 180:
        yaw -= 360
    while yaw < -180:
        yaw += 360
    return yaw


def _confidence_rgb(confidence: float) -> tuple[int, int, int]:
    try:
        t = float(confidence)
    except (TypeError, ValueError):
        t = 0.0
    t = max(0.0, min(1.0, t))
    pink = (255, 80, 160)
    white = (255, 255, 255)
    return tuple(int(round(pink[i] + (white[i] - pink[i]) * t)) for i in range(3))


def _x_spans(x1: int, x2: int, image_width: int) -> list[tuple[int, int]]:
    if x1 < 0 and x2 > image_width:
        return [(0, x2 % image_width), (x1 % image_width, image_width)]
    if x1 < 0:
        return [(x1 % image_width, image_width), (0, x2)]
    if x2 > image_width:
        return [(x1, image_width), (0, x2 % image_width)]
    return [(x1, x2)]


def _font(size: int, cache: dict[int, ImageFont.ImageFont]) -> ImageFont.ImageFont:
    size = max(8, int(size))
    cached = cache.get(size)
    if cached is not None:
        return cached
    font = None
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(path):
            font = ImageFont.truetype(path, size=size)
            break
    if font is None:
        font = ImageFont.load_default()
    cache[size] = font
    return font


def write_confidence_mask(
    image_size: tuple[int, int],
    results: Sequence[SphereOCRResult],
    output_path: str,
) -> str:
    """Write a debug panorama mask.

    Each detection is filled pink at low confidence and white at high
    confidence, with the recognized text in black.
    """
    image_width, image_height = image_size
    canvas = Image.new("RGB", (image_width, image_height), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    labels: list[tuple[str, float, float, float, float]] = []

    for result in results:
        cx = (_normalize_yaw(result.yaw) + 180) / 360 * image_width
        pitch = max(-90.0, min(90.0, float(result.pitch)))
        cy = (90 - pitch) / 180 * image_height
        pw = (abs(result.width) / 360.0) * image_width
        ph = (abs(result.height) / 180.0) * image_height
        x1 = int(cx - pw / 2)
        x2 = int(cx + pw / 2)
        y1 = max(0, min(int(cy - ph / 2), image_height))
        y2 = max(0, min(int(cy + ph / 2), image_height))
        if y1 >= y2:
            continue
        color = _confidence_rgb(result.confidence)
        for x_start, x_end in _x_spans(x1, x2, image_width):
            if x_end > x_start:
                draw.rectangle([x_start, y1, x_end - 1, y2 - 1], fill=color)
        text = "" if result.text is None else str(result.text)
        if text:
            labels.append((text, cx, cy, pw, ph))

    font_cache: dict[int, ImageFont.ImageFont] = {}
    for text, cx, cy, pw, ph in labels:
        font_size = max(8, min(256, int(ph * 0.62)))
        font = _font(font_size, font_cache)
        max_w = max(1, int(pw * 0.9))
        while font_size > 8:
            bbox = font.getbbox(text)
            if bbox[2] - bbox[0] <= max_w:
                break
            font_size -= 1
            font = _font(font_size, font_cache)
        bbox = font.getbbox(text)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            (cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]),
            text,
            fill=(0, 0, 0),
            font=font,
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    canvas.save(output_path)
    return output_path
