from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from _common import ROOT, arguments, output_dir
from tcm.filters import stage_a_rules
from tcm.matcher import match_image


def boxed_image(path: str, box, size=(480, 360)) -> Image.Image:
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    boxes = box if box is not None and len(box) and isinstance(box[0], (list, np.ndarray)) else [box]
    for value in boxes:
        if value is None:
            continue
        x, y, width, height = map(float, value)
        draw.rectangle((x, y, x + width, y + height), outline=(255, 80, 30), width=max(3, image.width // 400))
    image.thumbnail(size)
    return image


def data_quality_grid(cfg: dict, run: str, path: Path) -> None:
    records = usable_examples(cfg, run)
    records.extend(rejected_examples(cfg, run))
    figure, axes = plt.subplots(2, 4, figsize=(14, 7))
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (row, title, boxes) in zip(axes.ravel(), records):
        axis.imshow(boxed_image(row.image_path, boxes))
        axis.set_title(title, fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def diverse_keepers(cfg: dict, run: str, dataset: str, count: int) -> pd.DataFrame:
    """Seeded sample of kept masks from one dataset, one per species."""
    path = Path(cfg["paths"]["data"]) / "runs" / run / dataset / "quality.parquet"
    if not path.exists():
        return pd.DataFrame()
    quality = pd.read_parquet(path)
    kept = quality[quality.keep].sample(frac=1, random_state=cfg["seed"])
    return kept.drop_duplicates("species").head(count)


def usable_examples(cfg: dict, run: str) -> list[tuple]:
    datasets = cfg["app"]["datasets"]
    per_dataset = max(1, 4 // len(datasets))
    records = []
    for dataset in datasets:
        for _, row in diverse_keepers(cfg, run, dataset, per_dataset).iterrows():
            records.append((row, f"usable ({row.species}, {dataset})", [row.box_xywh]))
    return records[:4]


def rejected_examples(cfg: dict, run: str) -> list[tuple]:
    root = Path(cfg["paths"]["data"]) / "runs" / run / "ena24"
    frames = pd.read_parquet(root / "frames.parquet")
    selected = []
    for _, row in frames.iterrows():
        title = stage_a_reject_title(row, cfg)
        if title and title not in {item[1] for item in selected}:
            selected.append((row, title, row.boxes))
    quality = pd.read_parquet(root / "quality.parquet")
    titles = {
        "sam_score": "low SAM score",
        "fill": "implausible mask fill",
        "solidity": "low silhouette solidity",
        "flat_bottom": "flat bottom / occlusion",
        "straight_edge": "cut by a straight edge",
        "largest_cc": "fragmented silhouette",
    }
    for _, row in quality[~quality.keep].drop_duplicates("reject_reason").iterrows():
        title = titles.get(row.reject_reason)
        if title and title not in {item[1] for item in selected}:
            selected.append((row, title, [row.box_xywh]))
        if len(selected) == 4:
            break
    return selected[:4]


def stage_a_reject_title(row: pd.Series, cfg: dict) -> str | None:
    if len(row.boxes) > 1:
        return "multiple animals"
    if len(row.boxes) != 1:
        return None
    checks = stage_a_rules(row, cfg, "ena24")
    if not checks["minimum_box_height"]:
        return "animal too small (<25% of frame height)"
    return None if checks["away_from_edges"] else "cut off at frame edge"


def pipeline_strip(cfg: dict, run: str, path: Path) -> None:
    parts = [diverse_keepers(cfg, run, dataset, 2) for dataset in cfg["app"]["datasets"]]
    examples = pd.concat(parts).head(3)
    figure, axes = plt.subplots(3, 4, figsize=(13, 9))
    for row_number, (_, row) in enumerate(examples.iterrows()):
        raw = Image.open(row.image_path).convert("RGB")
        boxed = boxed_image(row.image_path, row.box_xywh, raw.size)
        mask = Image.open(row.mask_path).convert("L")
        crop = raw.crop(tuple(map(int, row.crop_xyxy)))
        resized = mask.resize(crop.size)
        tint = Image.new("RGB", crop.size, (255, 80, 30))
        overlay = Image.composite(Image.blend(crop, tint, 0.35), crop, resized)
        from tcm.descriptors import normalize_mask

        normalized = normalize_mask(np.asarray(mask) > 0, 128, cfg["normalization"]["crop_pad"])
        values = [raw, boxed, overlay, Image.fromarray((1 - normalized) * 255)]
        for column, value in enumerate(values):
            axes[row_number, column].imshow(value, cmap="gray")
            axes[row_number, column].axis("off")
    for axis, title in zip(axes[0], ["raw frame", "selected box", "SAM mask", "normalized outline"]):
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def match_grid(cfg: dict, run: str, path: Path, kind: str) -> None:
    poses = sorted((ROOT / "test_poses").glob("*.jpg"))
    figure, axes = plt.subplots(len(poses), 5, figsize=(15, 3 * len(poses)))
    for row_number, pose in enumerate(poses):
        rgb = np.asarray(Image.open(pose).convert("RGB"))
        result = match_image(rgb, kind, run)
        images = [rgb, result["mask"] * 255] + [item["image"] for item in result["matches"]]
        for column, value in enumerate(images):
            axes[row_number, column].imshow(value, cmap="gray")
            axes[row_number, column].axis("off")
        axes[row_number, 0].set_title(pose.stem, fontsize=11)
        axes[row_number, 1].set_title(result["method"], fontsize=11)
        for column, match in enumerate(result["matches"], 2):
            meta = match["meta"]
            short = f"{meta.get('species', 'unknown')} · {meta.get('dataset', 'unknown')} · {match['score']:.2f}"
            axes[row_number, column].set_title(short, fontsize=11)
    figure.suptitle(f"descriptor: {kind}", fontsize=14, y=1.0)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args, cfg = arguments("Build paper figures")
    out = output_dir(cfg, args.run)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    data_quality_grid(cfg, args.run, figures / "data_quality_grid.png")
    pipeline_strip(cfg, args.run, figures / "pipeline_strip.png")
    default = cfg["app"]["default_descriptor"]
    match_grid(cfg, args.run, figures / "match_grid.png", default)
    for kind in ("iou", "hu", "dino"):
        if kind != default:
            match_grid(cfg, args.run, figures / f"match_grid_{kind}.png", kind)
    for script in ["funnel.py", "self_retrieval.py"]:
        subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "eval" / script), "--run", args.run], check=True)


if __name__ == "__main__":
    main()
