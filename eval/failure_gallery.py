from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from _common import ROOT, arguments, output_dir
from tcm.database import OutlineDatabase
from tcm.evaluation import perturb_mask
from tcm.matcher import match_image
from tcm.render import overlay_outline


def pose_failures(cfg: dict, run: str) -> list[dict]:
    paths = sorted((ROOT / "test_poses").glob("*.jpg"))
    paths += sorted(Path(cfg["app"]["pose_dir"]).glob("*.jpg"))
    rows = []
    for path in paths:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        result = match_image(rgb, cfg["app"]["default_descriptor"], run)
        rows.append({"source": f"pose: {path.name}", "mask": result["mask"], "match": result["matches"][0]})
    return rows


def synthetic_failures(cfg: dict, run: str, count: int) -> list[dict]:
    database = OutlineDatabase(cfg, run)
    rng = np.random.default_rng(cfg["seed"] + 91)
    rows = []
    for index in rng.choice(len(database.meta), min(len(database.meta), count * 3), replace=False):
        query = perturb_mask(database.arrays["masks"][index], rng, cfg)
        result = database.search(query, "iou", 1)[0]
        meta = result.meta
        photo = Image.open(meta["image_path"]).convert("RGB")
        rendered = overlay_outline(photo, query, meta["box_xywh"], result.mirrored)
        match = {"image": np.asarray(rendered), "score": result.similarity, "mirrored": result.mirrored, "meta": meta}
        rows.append({"source": f"perturbed outline {index}", "mask": query, "match": match})
    return rows


def flagged_failures(cfg: dict, run: str) -> list[dict]:
    path = Path(cfg["paths"]["results"]) / "flagged_failures.csv"
    if not path.exists():
        return []
    database = OutlineDatabase(cfg, run)
    flagged = pd.read_csv(path)
    keys = set(zip(flagged.match_id.astype(str), flagged.dataset.astype(str)))
    rows = []
    for index, meta_row in database.meta.iterrows():
        meta = meta_row.to_dict()
        if (str(meta["frame_id"]), str(meta["dataset"])) not in keys:
            continue
        query = database.arrays["masks"][index]
        photo = Image.open(meta["image_path"]).convert("RGB")
        rendered = overlay_outline(photo, query, meta["box_xywh"], False)
        match = {"image": np.asarray(rendered), "score": 1.0, "mirrored": False, "meta": meta}
        rows.append({"source": "manually flagged match", "mask": query, "match": match, "flagged": True})
    return rows


def tile(row: dict, path: Path) -> Image.Image:
    mask = Image.fromarray((1 - row["mask"]) * 255).convert("RGB").resize((320, 320))
    match = Image.fromarray(row["match"]["image"]).convert("RGB")
    match.thumbnail((480, 320))
    canvas = Image.new("RGB", (800, 390), "white")
    canvas.paste(mask, (0, 0))
    canvas.paste(match, (320 + (480 - match.width) // 2, 0))
    draw = ImageDraw.Draw(canvas)
    meta = row["match"]["meta"]
    label = f"{meta.get('species', 'unknown')} · {meta.get('dataset', 'unknown')} · {row['match']['score']:.2f}"
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    draw.multiline_text((8, 330), textwrap.fill(label, 70), fill="black", font=font, spacing=4)
    canvas.save(path)
    return canvas


def main() -> None:
    args, cfg = arguments("Build failure gallery")
    count = cfg["evaluation"]["failure_count"]
    rows = flagged_failures(cfg, args.run)
    rows.extend(pose_failures(cfg, args.run))
    rows.extend(synthetic_failures(cfg, args.run, max(0, count - len(rows))))
    rows.sort(key=lambda row: (not row.get("flagged", False), row["match"]["score"]))
    rows = rows[:count]
    out = output_dir(cfg, args.run)
    folder = out / "failure_gallery"
    folder.mkdir(parents=True, exist_ok=True)
    images = [tile(row, folder / f"failure_{index + 1:02d}.png") for index, row in enumerate(rows)]
    figure, axes = plt.subplots(3, 4, figsize=(16, 9))
    for axis in axes.ravel():
        axis.axis("off")
    for axis, image in zip(axes.ravel(), images):
        axis.imshow(image)
    figure.tight_layout()
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "failure_gallery.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
