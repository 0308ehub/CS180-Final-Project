from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import label


def shape_features(mask: np.ndarray, box_xywh, cfg: dict) -> dict[str, float]:
    binary = mask > 0
    labels, count = label(binary)
    area = int(binary.sum())
    counts = np.bincount(labels.ravel())[1:] if count else np.array([])
    largest = int(counts.max()) if len(counts) else 0
    points = np.column_stack(np.where(binary))[:, ::-1].astype(np.int32) if area else np.empty((0, 2), np.int32)
    hull_area = cv2.contourArea(cv2.convexHull(points)) if len(points) >= 3 else 0.0
    ys, xs = np.where(binary)
    coverage = 0.0
    if area:
        x0, x1 = xs.min(), xs.max() + 1
        y0, y1 = ys.min(), ys.max() + 1
        fraction = cfg["quality"]["flat_bottom_rows_frac"]
        rows = max(1, int(np.ceil((y1 - y0) * fraction)))
        coverage = float(binary[y1 - rows : y1, x0:x1].any(axis=0).mean())
    _, _, box_width, box_height = box_xywh
    return {
        "straight_edge_score": straight_edge_score(binary, cfg["quality"]["straight_edge_band_px"]),
        "largest_cc_frac": largest / max(area, 1),
        "fill_frac": area / max(float(box_width) * float(box_height), 1),
        "solidity": area / max(hull_area, 1),
        "flat_bottom_score": coverage,
    }


def straight_edge_score(binary: np.ndarray, band: int) -> float:
    """Largest fraction of the left, right or top side of the tight mask box that the mask touches.

    A real animal outline touches each side of its bounding box at a few points only. A mask that runs
    along most of one side was cut by something straight: the SAM crop, a post, a wall or the frame banner.
    The bottom side is handled separately by the flat-bottom (hidden legs) rule.
    """
    ys, xs = np.where(binary)
    if not len(xs):
        return 0.0
    tight = binary[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    left = tight[:, :band].any(axis=1).mean()
    right = tight[:, -band:].any(axis=1).mean()
    top = tight[:band, :].any(axis=0).mean()
    return float(max(left, right, top))
