from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from tcm.common import device_name

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _load_sam_model(primary: str, fallback: str, active: str):
    from transformers import Sam2Model, Sam2Processor, SamModel, SamProcessor

    try:
        classes = (Sam2Model, Sam2Processor) if "sam2" in primary else (SamModel, SamProcessor)
        model = classes[0].from_pretrained(primary).to(active).eval()
        return model, classes[1].from_pretrained(primary), primary, active
    except Exception as exc:
        LOG.warning("SAM load failed (%s); falling back to %s", exc, fallback)
        model = SamModel.from_pretrained(fallback).to(active).eval()
        return model, SamProcessor.from_pretrained(fallback), fallback, active


def load_sam(cfg: dict, device: str | None = None):
    active = device or device_name()
    primary = cfg["sam"]["models"][active]
    fallback = cfg["sam"]["fallback_id"]
    return _load_sam_model(primary, fallback, active)


def infer_box(model, processor, image: Image.Image, box: list[float], device: str, cfg: dict,
              return_all: bool = False):
    inputs = processor(images=image, input_boxes=[[box]], return_tensors="pt")
    original = inputs["original_sizes"]
    reshaped = inputs.get("reshaped_input_sizes")
    excluded = {"original_sizes", "reshaped_input_sizes"}
    moved = {key: value.to(device) for key, value in inputs.items() if key not in excluded}
    with torch.inference_mode():
        outputs = model(**moved, multimask_output=cfg["sam"]["multimask_output"])
    if reshaped is None:
        masks = processor.image_processor.post_process_masks(outputs.pred_masks.cpu(), original)[0]
    else:
        masks = processor.image_processor.post_process_masks(outputs.pred_masks.cpu(), original, reshaped)[0]
    scores = outputs.iou_scores.detach().cpu().reshape(-1)
    best = int(torch.argmax(scores))
    candidates = masks.reshape(-1, masks.shape[-2], masks.shape[-1])
    if return_all:
        return [(candidate.numpy() > 0, float(score)) for candidate, score in zip(candidates, scores)]
    return candidates[best].numpy() > 0, float(scores[best])


def segment_box(rgb: np.ndarray, box: list[float], cfg: dict) -> tuple[np.ndarray, float]:
    image = Image.fromarray(rgb.astype(np.uint8), "RGB")
    model, processor, _, device = load_sam(cfg)
    mask, score = infer_box(model, processor, image, box, device, cfg)
    return mask.astype(np.uint8), score


def segment_box_candidates(rgb: np.ndarray, box: list[float], cfg: dict) -> list[tuple[np.ndarray, float]]:
    """Every SAM candidate mask for the box (multimask output), with its predicted IoU score."""
    image = Image.fromarray(rgb.astype(np.uint8), "RGB")
    model, processor, _, device = load_sam(cfg)
    return [(mask.astype(np.uint8), score) for mask, score in infer_box(model, processor, image, box, device, cfg, True)]


def segment_points_candidates(rgb: np.ndarray, box: list[float], points: list[list[float]],
                              cfg: dict) -> list[tuple[np.ndarray, float]]:
    """SAM candidates for one object given a box and positive click points inside it."""
    image = Image.fromarray(rgb.astype(np.uint8), "RGB")
    model, processor, _, device = load_sam(cfg)
    inputs = processor(images=image, input_boxes=[[box]], input_points=[[points]],
                       input_labels=[[[1] * len(points)]], return_tensors="pt")
    original = inputs["original_sizes"]
    excluded = {"original_sizes", "reshaped_input_sizes"}
    moved = {key: value.to(device) for key, value in inputs.items() if key not in excluded}
    with torch.inference_mode():
        outputs = model(**moved, multimask_output=True)
    masks = processor.image_processor.post_process_masks(outputs.pred_masks.cpu(), original)[0]
    scores = outputs.iou_scores.detach().cpu().reshape(-1)
    candidates = masks.reshape(-1, masks.shape[-2], masks.shape[-1])
    return [(candidate.numpy().astype(np.uint8), float(score)) for candidate, score in zip(candidates, scores)]
