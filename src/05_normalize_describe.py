#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from tcm.common import add_common_args, atomic_json, atomic_npy, atomic_parquet
from tcm.common import device_name, load_config, result_dir, run_dir
from tcm.common import seed_all, setup_logging, write_funnel
from tcm.descriptors import hu_descriptor, normalize_mask, silhouette_rgb

LOG = logging.getLogger("normalize")
ARRAY_NAMES = ["masks", "masks_mirror", "hu", "hu_mirror", "dino", "dino_mirror"]


def dino_vectors(masks: np.ndarray, cfg: dict) -> np.ndarray:
    if not len(masks):
        return np.empty((0, 0), np.float32)
    from transformers import AutoImageProcessor, AutoModel

    model_id = cfg["descriptors"]["dino_model"]
    device = device_name()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    return embed_mask_batches(masks, processor, model, device, cfg)


def embed_mask_batches(masks, processor, model, device: str, cfg: dict) -> np.ndarray:
    output = []
    batch_size = cfg["descriptors"]["dino_batch_size"]
    size = cfg["descriptors"]["input_size"]
    for start in range(0, len(masks), batch_size):
        images = [silhouette_rgb(mask, size) for mask in masks[start : start + batch_size]]
        inputs = processor(images=images, return_tensors="pt")
        moved = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            vectors = model(**moved).last_hidden_state[:, 0].cpu().numpy()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors /= np.maximum(norms, np.finfo(np.float32).eps)
        output.append(vectors.astype(np.float32))
    return np.concatenate(output)


def contact_sheet(masks: np.ndarray, meta: pd.DataFrame, path: Path, cfg: dict) -> None:
    contact_cfg = cfg["contact_sheet"]
    count = min(len(masks), contact_cfg["max_items"])
    if not count:
        return
    rng = np.random.default_rng(cfg["seed"])
    indices = np.sort(rng.choice(len(masks), count, replace=False))
    columns = contact_cfg["columns"]
    cell = contact_cfg["cell_size"]
    rows = int(np.ceil(count / columns))
    sheet = Image.new("RGB", (columns * cell, rows * cell), "white")
    draw = ImageDraw.Draw(sheet)
    for position, index in enumerate(indices):
        paste_contact_cell(sheet, draw, masks[index], meta.iloc[index], position, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    sheet.save(temporary, format="PNG")
    os.replace(temporary, path)


def paste_contact_cell(sheet, draw, mask, row, position: int, cfg: dict) -> None:
    contact_cfg = cfg["contact_sheet"]
    cell = contact_cfg["cell_size"]
    columns = contact_cfg["columns"]
    image = Image.fromarray((1 - mask) * 255).convert("RGB")
    image.thumbnail((cell, cell - contact_cfg["font_size"] * 2))
    x = (position % columns) * cell
    y = (position // columns) * cell
    sheet.paste(image, (x + (cell - image.width) // 2, y))
    draw.text((x + 2, y + cell - contact_cfg["font_size"] * 2), str(row.species)[:22], fill="black")


def normalized_masks(clean: pd.DataFrame, cfg: dict) -> np.ndarray:
    normalization = cfg["normalization"]
    masks = []
    for row in clean.itertuples(index=False):
        raw = np.asarray(Image.open(row.mask_path).convert("L")) > 0
        masks.append(
            normalize_mask(raw, normalization["size"], normalization["crop_pad"], normalization["binary_threshold"])
        )
    shape = (0, normalization["size"], normalization["size"])
    return np.stack(masks).astype(np.uint8) if masks else np.empty(shape, np.uint8)


def descriptor_arrays(masks: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    mirrors = masks[:, :, ::-1]
    epsilon = cfg["descriptors"]["hu_epsilon"]
    empty_hu = np.empty((0, 7), np.float32)
    hu = np.stack([hu_descriptor(mask, epsilon) for mask in masks]) if len(masks) else empty_hu
    hu_mirror = np.stack([hu_descriptor(mask, epsilon) for mask in mirrors]) if len(masks) else empty_hu
    return {
        "masks": masks,
        "masks_mirror": mirrors,
        "hu": hu,
        "hu_mirror": hu_mirror,
        "dino": dino_vectors(masks, cfg),
        "dino_mirror": dino_vectors(mirrors, cfg),
    }


def metadata(clean: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "frame_id", "dataset", "image_path", "box_xywh", "mask_path", "crop_xyxy",
        "species", "location", "datetime", "is_infrared", "sam_score", "p_clean",
    ]
    return clean[columns].rename(columns={"mask_path": "mask_crop_path", "crop_xyxy": "mask_crop_xyxy"})


def write_outlines(arrays: dict, meta: pd.DataFrame, out: Path, cfg: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        atomic_npy(value, out / f"{name}.npy")
    combined = np.concatenate([arrays["hu"], arrays["hu_mirror"]])
    epsilon = cfg["descriptors"]["hu_epsilon"]
    mean = combined.mean(0) if len(combined) else np.zeros(7)
    std = combined.std(0) if len(combined) else np.ones(7)
    atomic_json({"mean": mean.tolist(), "std": np.where(std > epsilon, std, 1).tolist()}, out / "hu_stats.json")
    atomic_parquet(meta, out / "meta.parquet")


def needs_rebuild(root: Path, force: bool) -> bool:
    out = root / "outlines"
    required = [out / f"{name}.npy" for name in ARRAY_NAMES] + [out / "meta.parquet"]
    if force or not all(path.exists() for path in required):
        return True
    return (root / "quality.parquet").stat().st_mtime > (out / "meta.parquet").stat().st_mtime


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.dataset:
        parser.error("--dataset is required")
    cfg = load_config(args.config)
    setup_logging(cfg)
    seed_all(cfg["seed"])
    root = run_dir(cfg, args.run, args.dataset)
    if not needs_rebuild(root, args.force):
        LOG.info("resume: outline outputs are newer than quality.parquet")
        return
    quality = pd.read_parquet(root / "quality.parquet")
    clean = quality[quality.keep].reset_index(drop=True)
    masks = normalized_masks(clean, cfg)
    arrays = descriptor_arrays(masks, cfg)
    meta = metadata(clean)
    write_outlines(arrays, meta, root / "outlines", cfg)
    contact_sheet(masks, meta, result_dir(cfg, args.run) / f"outline_grid_{args.dataset}.png", cfg)
    write_funnel(cfg, args.run, args.dataset, [{"stage": "final_outlines", "count": len(meta)}], "normalize")
    LOG.info("wrote %d normalized outlines", len(meta))


if __name__ == "__main__":
    main()
