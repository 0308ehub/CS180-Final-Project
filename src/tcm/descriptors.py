from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import label


def normalize_mask(mask: np.ndarray, size: int, pad: int, threshold: float = 0.5) -> np.ndarray:
    binary = mask.astype(bool)
    labels, count = label(binary)
    if not count:
        raise ValueError("cannot normalize an empty mask")
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    binary = labels == ids[np.argmax(counts)]
    ys, xs = np.where(binary)
    y0, y1 = max(0, ys.min()-pad), min(binary.shape[0], ys.max()+pad+1)
    x0, x1 = max(0, xs.min()-pad), min(binary.shape[1], xs.max()+pad+1)
    crop = binary[y0:y1, x0:x1].astype(np.uint8)
    side = max(crop.shape)
    square = np.zeros((side, side), np.uint8)
    oy, ox = (side-crop.shape[0])//2, (side-crop.shape[1])//2
    square[oy:oy+crop.shape[0], ox:ox+crop.shape[1]] = crop
    return (cv2.resize(square, (size, size), interpolation=cv2.INTER_NEAREST) >= threshold).astype(np.uint8)


def hu_descriptor(mask: np.ndarray, epsilon: float) -> np.ndarray:
    hu = cv2.HuMoments(cv2.moments(mask.astype(np.uint8))).ravel()
    return (-np.sign(hu) * np.log10(np.abs(hu) + epsilon)).astype(np.float32)


def silhouette_rgb(mask: np.ndarray, size: int) -> np.ndarray:
    resized = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return np.repeat(((1-resized)*255)[..., None], 3, axis=2).astype(np.uint8)


def similarity(query: np.ndarray, db: np.ndarray, kind: str, stats: dict | None = None) -> np.ndarray:
    if kind == "iou":
        q, d = query.astype(bool), db.astype(bool)
        inter = np.logical_and(d, q).sum(axis=(-2, -1))
        union = np.logical_or(d, q).sum(axis=(-2, -1))
        return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)
    if kind == "hu":
        mean, std = stats["mean"], stats["std"]
        return -np.linalg.norm((db-mean)/std - (query-mean)/std, axis=1)
    if kind == "dino":
        return db @ query
    raise ValueError(f"unknown descriptor kind: {kind}")
