#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tcm.common import add_common_args, atomic_parquet, device_name, load_config
from tcm.common import run_dir, seed_all, setup_logging
from tcm.sam import infer_box, load_sam

LOG = logging.getLogger("segment")


def scaled_box(row, width: int, height: int) -> list[float]:
    x, y, width_box, height_box = map(float, row.boxes[0])
    scale_x = width / row.width
    scale_y = height / row.height
    return [x * scale_x, y * scale_y, (x + width_box) * scale_x, (y + height_box) * scale_y]


def expanded_crop(box: list[float], width: int, height: int, frac: float) -> list[int]:
    x0, y0, x1, y1 = box
    pad = frac * max(x1 - x0, y1 - y0)
    return [
        max(0, int(x0 - pad)),
        max(0, int(y0 - pad)),
        min(width, int(np.ceil(x1 + pad))),
        min(height, int(np.ceil(y1 + pad))),
    ]


def infrared(image: Image.Image, cfg: dict) -> bool:
    thumb = image.copy()
    size = cfg["ir"]["thumbnail_size"]
    thumb.thumbnail((size, size))
    arr = np.asarray(thumb, dtype=np.float32)
    diff = (
        np.abs(arr[..., 0] - arr[..., 1])
        + np.abs(arr[..., 0] - arr[..., 2])
        + np.abs(arr[..., 1] - arr[..., 2])
    ) / 3
    return float(diff.mean()) < cfg["ir"]["channel_difference_threshold"]


def segment_rows(selected: pd.DataFrame, prior: pd.DataFrame, root: Path, out: Path, cfg: dict) -> None:
    done = set(prior.get("frame_id", []))
    device = device_name()
    if device == "cpu" and len(selected) > cfg["sam"]["cpu_image_cap"]:
        selected = selected.head(cfg["sam"]["cpu_image_cap"])
    model, processor, model_id, active_device = load_sam(cfg, device)
    rows = prior.to_dict("records")
    mask_dir = root / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    failures = 0
    for pos, row in enumerate(selected.itertuples(index=False), 1):
        if row.frame_id in done:
            continue
        try:
            image = Image.open(row.image_path).convert("RGB")
            box = scaled_box(row, *image.size)
            try:
                mask, score = infer_box(model, processor, image, box, active_device, cfg)
            except RuntimeError as exc:
                if active_device != "mps":
                    raise
                LOG.warning("MPS inference failed; moving SAM to CPU: %s", exc)
                active_device = "cpu"
                model = model.to("cpu")
                mask, score = infer_box(model, processor, image, box, active_device, cfg)
            crop = expanded_crop(box, *image.size, cfg["sam"]["crop_margin_frac"])
            x0, y0, x1, y1 = crop
            cut = mask[y0:y1, x0:x1]
            path = mask_dir / f"{row.frame_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".png.tmp")
            Image.fromarray(cut.astype(np.uint8) * 255).save(tmp, format="PNG")
            os.replace(tmp, path)
            rows.append({"frame_id": row.frame_id, "mask_path": str(path), "crop_xyxy": crop, "box_xyxy": box,
                         "box_xywh": [box[0],box[1],box[2]-box[0],box[3]-box[1]], "sam_score": score,
                         "sam_model": model_id, "is_infrared": infrared(image, cfg), "mask_area": int(cut.sum()),
                         "image_width": image.width, "image_height": image.height})
        except Exception as exc:
            failures += 1
            LOG.exception("segmentation failed for %s: %s", row.frame_id, exc)
        if pos % cfg["sam"]["checkpoint_every"] == 0:
            atomic_parquet(pd.DataFrame(rows), out)
    atomic_parquet(pd.DataFrame(rows), out)
    seconds = time.perf_counter() - start
    LOG.info("segmented %d/%d, failures=%d, %.3f img/s, %.1fs", len(rows), len(selected), failures, (len(rows)-len(prior))/max(seconds,1e-9), seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    if not args.dataset:
        parser.error("--dataset is required")
    cfg = load_config(args.config)
    setup_logging(cfg)
    seed_all(cfg["seed"])
    root = run_dir(cfg, args.run, args.dataset)
    source = root / "stageA_selected.parquet"
    out = root / "masks.parquet"
    if not source.exists():
        raise FileNotFoundError(source)
    selected = pd.read_parquet(source)
    selected = selected.head(args.limit) if args.limit else selected
    prior = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    done = set(prior.get("frame_id", []))
    if len(done) >= len(selected):
        LOG.info("resume: all %d masks already complete", len(done))
        return
    segment_rows(selected, prior, root, out, cfg)


if __name__ == "__main__": main()
