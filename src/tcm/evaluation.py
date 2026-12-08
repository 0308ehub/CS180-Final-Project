from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import beta, norm

from tcm.descriptors import normalize_mask


def perturb_mask(mask: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    ecfg = cfg["evaluation"]
    size = mask.shape[0]
    angle = rng.uniform(-ecfg["rotation_deg"], ecfg["rotation_deg"])
    scale = rng.uniform(ecfg["scale_min"], ecfg["scale_max"])
    shift = ecfg["shift_px"]
    center = ((size - 1) / 2, (size - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += rng.integers(-shift, shift + 1, size=2)
    moved = cv2.warpAffine(mask.astype(np.uint8), matrix, (size, size), flags=cv2.INTER_NEAREST)
    kernel_size = int(rng.integers(1, ecfg["morphology_kernel_max"] + 1))
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    operation = rng.choice(["erode", "dilate", "open", "none"])
    if operation == "erode":
        moved = cv2.erode(moved, kernel)
    elif operation == "dilate":
        moved = cv2.dilate(moved, kernel)
    elif operation == "open":
        moved = cv2.morphologyEx(moved, cv2.MORPH_OPEN, kernel)
    if not moved.any():
        moved = mask.astype(np.uint8)
    ncfg = cfg["normalization"]
    return normalize_mask(moved, ncfg["size"], ncfg["crop_pad"], ncfg["binary_threshold"])


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("total must be positive")
    z = float(norm.ppf(1 - (1 - confidence) / 2))
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * np.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def clopper_pearson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("total must be positive")
    alpha = 1 - confidence
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return low, high
