"""Build a small match database from your own photos, with the same pipeline as ENA24.

    .venv/bin/python build_custom_db.py shadows --run shadows
    .venv/bin/python app.py --run shadows        # the app now matches against only these photos

Steps per photo: downscale to 1280 px -> COCO detector box around the animal (whole frame if none)
-> stage 3 (SAM 2 mask, src/03_segment.py) -> every mask kept (stage 4's quality filter is skipped:
the photos are hand-picked) -> stage 5 (normalized outlines + IoU/Hu/DINO descriptors,
src/05_normalize_describe.py). The species shown in the app is the file name (bird.jpg -> "bird").

The run uses the "ena24" dataset slot, so `--run shadows` contains only these photos. Each call
rebuilds the run from scratch, so add or remove photos and re-run.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tcm.common import load_config, setup_logging  # noqa: E402
from tcm.person import _detector  # noqa: E402

SLOT = "ena24"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def detect_box(rgb: np.ndarray, cfg: dict, min_score: float) -> tuple[list[float], str]:
    tensor = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        result = _detector(cfg)([tensor])[0]
    for box, label_id, score in zip(result["boxes"], result["labels"], result["scores"]):
        if int(label_id) != 1 and float(score) >= min_score:  # highest-scoring non-person detection
            x0, y0, x1, y1 = box.tolist()
            return [x0, y0, x1 - x0, y1 - y0], f"detector {float(score):.2f}"
    h, w = rgb.shape[:2]
    return [0.03 * w, 0.03 * h, 0.94 * w, 0.94 * h], "whole frame"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--run", default="shadows")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--min-score", type=float, default=0.3, help="detector score for an animal box")
    args = parser.parse_args()
    if args.run == "full":
        parser.error("refusing to overwrite the 'full' run; pick another --run name")
    cfg = load_config(args.config)
    setup_logging(cfg)

    data = Path(cfg["paths"]["data"])
    root = data / "runs" / args.run / SLOT
    images_dir = data / "custom" / args.run / "images"
    for path in (root, images_dir):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)

    rows = []
    for path in sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in EXTENSIONS):
        image = Image.open(path).convert("RGB")
        image.thumbnail((args.max_side, args.max_side))
        saved = images_dir / f"{path.stem}.jpg"
        image.save(saved, quality=92)
        box, how = detect_box(np.asarray(image), cfg, args.min_score)
        print(f"{path.name}: box from {how}")
        rows.append({"frame_id": path.stem, "dataset": args.run, "image_path": str(saved),
                     "width": image.width, "height": image.height, "boxes": [box],
                     "box_species": [path.stem], "species": path.stem, "location": None,
                     "datetime": None, "seq_id": None, "n_person": 0, "n_vehicle": 0})
    if not rows:
        parser.error(f"no images in {args.folder}")
    frames = pd.DataFrame(rows)
    frames.to_parquet(root / "stageA_selected.parquet")

    common = ["--dataset", SLOT, "--run", args.run, "--config", args.config]
    subprocess.run([sys.executable, "src/03_segment.py", *common], check=True)

    masks = pd.read_parquet(root / "masks.parquet")
    quality = masks.merge(frames, on="frame_id")
    quality["p_clean"], quality["keep"] = 1.0, True
    quality.to_parquet(root / "quality.parquet")

    subprocess.run([sys.executable, "src/05_normalize_describe.py", *common, "--force"], check=True)
    print(f"\nbuilt {len(quality)} outlines in {root / 'outlines'}")
    print(f"run the app with: .venv/bin/python app.py --run {args.run}")


if __name__ == "__main__":
    main()
