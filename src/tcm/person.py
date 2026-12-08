from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import requests
import torch
from scipy.ndimage import label

LOG = logging.getLogger(__name__)
_SEGMENTERS: dict[str, object] = {}
_DETECTORS: dict[str, object] = {}
_HANDS: dict[str, object] = {}
HAND_POINTS = [0, 5, 9, 13, 17]  # wrist and knuckles: always on the hand, unlike bent fingertips


def _hand_landmarker(cfg: dict):
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    hand_cfg = cfg["person"]["hands"]
    path = Path(hand_cfg["model"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(hand_cfg["model_url"], timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    if str(path) not in _HANDS:
        options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(path)),
                                               num_hands=2, min_hand_detection_confidence=hand_cfg["min_confidence"])
        _HANDS[str(path)] = vision.HandLandmarker.create_from_options(options)
    return _HANDS[str(path)]


def detect_hands(rgb: np.ndarray, cfg: dict) -> list[np.ndarray]:
    """Pixel landmarks (21 x 2) for each hand MediaPipe finds."""
    import mediapipe as mp

    contiguous = np.ascontiguousarray(rgb[..., :3].astype(np.uint8))
    result = _hand_landmarker(cfg).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous))
    height, width = rgb.shape[:2]
    return [np.array([[point.x * width, point.y * height] for point in hand]) for hand in result.hand_landmarks]


def _download_model(cfg: dict) -> Path:
    path = Path(cfg["person"]["mediapipe_model"])
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    response = requests.get(cfg["person"]["mediapipe_model_url"], timeout=120)
    response.raise_for_status()
    temporary.write_bytes(response.content)
    os.replace(temporary, path)
    return path


def _segmenter(cfg: dict):
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    model_path = str(_download_model(cfg))
    if model_path not in _SEGMENTERS:
        base = python.BaseOptions(model_asset_path=model_path)
        options = vision.ImageSegmenterOptions(
            base_options=base,
            output_confidence_masks=True,
            output_category_mask=True,
        )
        _SEGMENTERS[model_path] = vision.ImageSegmenter.create_from_options(options)
    return _SEGMENTERS[model_path]


def _mediapipe_mask(rgb: np.ndarray, cfg: dict) -> np.ndarray:
    import mediapipe as mp

    contiguous = np.ascontiguousarray(rgb.astype(np.uint8))
    result = _segmenter(cfg).segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous))
    if result.confidence_masks:
        arrays = [np.asarray(mask.numpy_view()) for mask in result.confidence_masks]
        foreground = arrays[-1] if len(arrays) > 1 else arrays[0]
        foreground = np.squeeze(foreground)
        return (foreground >= cfg["person"]["threshold"]).astype(np.uint8)
    category = np.squeeze(np.asarray(result.category_mask.numpy_view()))
    return (category > 0).astype(np.uint8)


def mask_quality(mask: np.ndarray) -> tuple[float, float]:
    binary = mask.astype(bool)
    area = int(binary.sum())
    labels, count = label(binary)
    counts = np.bincount(labels.ravel())[1:] if count else np.array([], dtype=int)
    largest = int(counts.max()) if len(counts) else 0
    return area / mask.size, largest / max(area, 1)


def _basic_mask_ok(mask: np.ndarray, cfg: dict) -> bool:
    area, largest = mask_quality(mask)
    pcfg = cfg["person"]
    return pcfg["area_frac_min"] <= area <= pcfg["area_frac_max"] and largest >= pcfg["largest_cc_frac_min"]


def _detector(cfg: dict):
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

    key = "fasterrcnn_mobilenet_v3_large_fpn_coco"
    if key not in _DETECTORS:
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        _DETECTORS[key] = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval()
    return _DETECTORS[key]


def detect_person_box(rgb: np.ndarray, cfg: dict) -> list[float] | None:
    tensor = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        result = _detector(cfg)([tensor])[0]
    threshold = cfg["person"]["detector_score_min"]
    candidates = []
    for box, label_id, score in zip(result["boxes"], result["labels"], result["scores"]):
        if int(label_id) == 1 and float(score) >= threshold:
            values = box.detach().cpu().tolist()
            area = max(0.0, values[2] - values[0]) * max(0.0, values[3] - values[1])
            candidates.append((area, values))
    return max(candidates, default=(0.0, None), key=lambda item: item[0])[1]


def _tight_box(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _box_iou(first: list[float], second: list[float]) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(first_area + second_area - intersection, 1.0)


def _inside_fraction(mask: np.ndarray, box: list[float]) -> float:
    binary = mask.astype(bool)
    x0, y0 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x1 = min(mask.shape[1], int(np.ceil(box[2])))
    y1 = min(mask.shape[0], int(np.ceil(box[3])))
    return float(binary[y0:y1, x0:x1].sum()) / max(int(binary.sum()), 1)


def _clean_sam_mask(mask: np.ndarray, cfg: dict) -> np.ndarray:
    binary = mask.astype(bool)
    labels, count = label(binary)
    if count:
        counts = np.bincount(labels.ravel())[1:]
        binary = labels == int(np.argmax(counts) + 1)
    inverse_labels, inverse_count = label(~binary)
    maximum = cfg["person"]["hole_area_max"]
    for component in range(1, inverse_count + 1):
        region = inverse_labels == component
        touches_edge = region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any()
        if not touches_edge and int(region.sum()) <= maximum:
            binary[region] = True
    return binary.astype(np.uint8)


def _sam_box_mask(rgb: np.ndarray, box: list[float], cfg: dict) -> np.ndarray:
    from tcm.sam import segment_box

    mask, score = segment_box(rgb, box, cfg)
    if score < cfg["person"]["sam_mask_score_min"]:
        raise ValueError(f"SAM person mask score {score:.3f} is below threshold")
    return _clean_sam_mask(mask, cfg)


def center_box(shape: tuple[int, ...], cfg: dict) -> list[float]:
    """Fixed guide box in the middle of the frame, as [x0, y0, x1, y1]."""
    height, width = shape[:2]
    box_cfg = cfg["person"]["center_box"]
    half_w, half_h = width * box_cfg["width_frac"] / 2, height * box_cfg["height_frac"] / 2
    return [width / 2 - half_w, height / 2 - half_h, width / 2 + half_w, height / 2 + half_h]


def _box_edge_fraction(mask: np.ndarray) -> float:
    """Share of the box's border pixels covered by the mask: high for background, low for hands."""
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return float(border.mean()) if border.size else 1.0


def _hands_mask(rgb: np.ndarray, box: list[float], cfg: dict) -> np.ndarray | None:
    """Union of SAM masks for every hand inside the guide box, prompted with its landmarks."""
    from tcm.sam import segment_points_candidates

    x0, y0, x1, y1 = box
    height, width = rgb.shape[:2]
    pad = cfg["person"]["hands"]["box_pad_frac"]
    union = np.zeros((height, width), bool)
    for landmarks in detect_hands(rgb, cfg):
        cx, cy = landmarks.mean(axis=0)
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        lx0, ly0 = landmarks.min(axis=0)
        lx1, ly1 = landmarks.max(axis=0)
        margin = pad * max(lx1 - lx0, ly1 - ly0)
        hand_box = [max(0.0, lx0 - margin), max(0.0, ly0 - margin), min(width, lx1 + margin), min(height, ly1 + margin)]
        points = [landmarks[index].tolist() for index in HAND_POINTS]
        candidates = segment_points_candidates(rgb, hand_box, points, cfg)
        scored = []
        for mask, score in candidates:
            on = mask.astype(bool)
            hits = sum(on[min(height - 1, int(y)), min(width - 1, int(x))] for x, y in points)
            scored.append((hits, score, on))
        union |= max(scored, key=lambda item: (item[0], item[1]))[2]
    return union if union.any() else None


def _center_box_mask(rgb: np.ndarray, cfg: dict) -> np.ndarray:
    """Segment the hands inside the fixed guide box.

    First choice: MediaPipe hand landmarks as SAM click prompts (robust against a plain wall).
    Fallback when no hand is detected: SAM gives several candidates for a box prompt; with an empty-looking wall behind the hands the
    top-scoring one is sometimes the wall. Candidates covering much of the box border are background,
    so pick the best-scoring candidate that does not; if all do, use the inverse of the least-bordered one.
    """
    from tcm.sam import segment_box_candidates

    box_cfg = cfg["person"]["center_box"]
    box = center_box(rgb.shape, cfg)
    x0, y0, x1, y1 = (int(round(value)) for value in box)
    if cfg["person"]["hands"]["enabled"]:
        hands = _hands_mask(rgb, box, cfg)
        if hands is not None:
            clipped = np.zeros(rgb.shape[:2], np.uint8)
            clipped[y0:y1, x0:x1] = hands[y0:y1, x0:x1]
            if clipped.any():
                return _clean_sam_mask(clipped, cfg)
    inside = [(mask[y0:y1, x0:x1].astype(bool), score) for mask, score in segment_box_candidates(rgb, box, cfg)]
    fill_max = box_cfg["max_fill_frac"]
    good = [(score, mask) for mask, score in inside
            if mask.any() and mask.mean() <= fill_max and _box_edge_fraction(mask) <= box_cfg["max_edge_frac"]]
    if good:
        chosen = max(good, key=lambda item: item[0])[1]
    else:
        least = min(inside, key=lambda item: _box_edge_fraction(item[0]))[0]
        chosen = ~least
        if not chosen.any() or chosen.mean() > fill_max or _box_edge_fraction(chosen) > box_cfg["max_edge_frac"]:
            raise ValueError("Nothing found in the center box; put your hands inside it")
    clipped = np.zeros(rgb.shape[:2], np.uint8)
    clipped[y0:y1, x0:x1] = chosen
    return _clean_sam_mask(clipped, cfg)


def person_mask(rgb: np.ndarray, cfg: dict, method: str | None = None) -> tuple[np.ndarray, str]:
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("person_mask expects an RGB image array")
    selected_method = method or cfg["person"]["method"]
    if selected_method not in {"auto", "mediapipe", "sam_box", "center_box"}:
        raise ValueError(f"unknown person segmentation method: {selected_method}")
    if selected_method == "center_box":
        return _center_box_mask(rgb[..., :3], cfg), "center_box"
    try:
        mask = _mediapipe_mask(rgb[..., :3], cfg)
    except Exception as exc:
        LOG.warning("MediaPipe person segmentation failed: %s", exc)
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    if selected_method == "mediapipe":
        return mask, "mediapipe"
    box = detect_person_box(rgb[..., :3], cfg)
    if box is None:
        if selected_method == "auto" and _basic_mask_ok(mask, cfg):
            return mask, "mediapipe"
        raise ValueError("No person found; step back so your whole body is visible")
    if selected_method == "sam_box":
        return _sam_box_mask(rgb[..., :3], box, cfg), "sam_box"
    tight = _tight_box(mask)
    agrees = tight is not None and _box_iou(tight, box) >= cfg["person"]["detector_box_iou_min"]
    agrees = agrees and _inside_fraction(mask, box) >= cfg["person"]["mask_inside_box_min"]
    if _basic_mask_ok(mask, cfg) and agrees:
        return mask, "mediapipe"
    LOG.info("MediaPipe mask rejected by quality or detector agreement")
    return _sam_box_mask(rgb[..., :3], box, cfg), "sam_box"
