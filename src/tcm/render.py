from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def overlay_outline(
    photo: Image.Image | np.ndarray,
    user_mask_128: np.ndarray,
    animal_box_xywh,
    mirrored: bool,
    color: tuple[int, int, int] = (255, 80, 30),
    alpha: float = 0.28,
    width: int = 3,
) -> Image.Image:
    base = np.asarray(photo.convert("RGB") if isinstance(photo, Image.Image) else photo).copy()
    mask = np.fliplr(user_mask_128) if mirrored else np.asarray(user_mask_128)
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return Image.fromarray(base)
    x, y, box_w, box_h = map(float, animal_box_xywh)
    object_w = xs.max() - xs.min() + 1
    object_h = ys.max() - ys.min() + 1
    scale = min(box_w / object_w, box_h / object_h)
    target_w = max(1, int(round(object_w * scale)))
    target_h = max(1, int(round(object_h * scale)))
    tight = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8)
    resized = cv2.resize(tight, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    left = int(round(x + box_w / 2 - target_w / 2))
    top = int(round(y + box_h / 2 - target_h / 2))
    canvas = np.zeros(base.shape[:2], dtype=np.uint8)
    _paste_clipped(canvas, resized, left, top)
    fill = np.empty_like(base)
    fill[:] = color
    selected = canvas.astype(bool)
    base[selected] = ((1 - alpha) * base[selected] + alpha * fill[selected]).astype(np.uint8)
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, color, width, lineType=cv2.LINE_AA)
    return Image.fromarray(base)


def _paste_clipped(canvas: np.ndarray, item: np.ndarray, left: int, top: int) -> None:
    y0 = max(top, 0)
    x0 = max(left, 0)
    y1 = min(top + item.shape[0], canvas.shape[0])
    x1 = min(left + item.shape[1], canvas.shape[1])
    if y0 >= y1 or x0 >= x1:
        return
    canvas[y0:y1, x0:x1] = item[y0 - top : y1 - top, x0 - left : x1 - left]
