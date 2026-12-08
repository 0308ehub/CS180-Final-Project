"""Match image files from the command line, for quick iteration (e.g. shadow puppets).

Examples:
    .venv/bin/python try_match.py my_images/*.jpg --mask shadow --kind all
    .venv/bin/python try_match.py test_poses/tree_pose.jpg --mask person

Mask methods:
    person   the app's person segmentation (MediaPipe / detector + SAM)
    shadow   dark shape on a light background (Otsu threshold): shadow puppets, silhouettes
    light    light shape on a dark background
    animal   a photo of an animal/object: COCO detector box (else whole frame) -> SAM mask
    file     the image already is a mask: non-black pixels are foreground

For each input, writes <out>/<name>/ with the input mask, normalized outline, each top match
with the outline drawn on it, and a summary sheet (summary.png). <out>/viewer.html cycles
through the summary sheets of the images in this run.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, label

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tcm.common import load_config, setup_logging  # noqa: E402
from tcm.descriptors import normalize_mask  # noqa: E402
from tcm.matcher import _render_matches, _resources, caption  # noqa: E402
from tcm.person import _clean_sam_mask, _detector, person_mask  # noqa: E402

KINDS = ["iou", "hu", "dino"]


def threshold_mask(rgb: np.ndarray, dark_foreground: bool, blur: int) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if blur > 1:
        gray = cv2.GaussianBlur(gray, (blur | 1, blur | 1), 0)
    flag = cv2.THRESH_BINARY_INV if dark_foreground else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 1, flag + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    labels, count = label(binary)
    if not count:
        raise ValueError("threshold found no foreground")
    sizes = np.bincount(labels.ravel())[1:]
    largest = labels == (np.argmax(sizes) + 1)
    return binary_fill_holes(largest).astype(np.uint8)


def animal_mask(rgb: np.ndarray, cfg: dict, min_score: float = 0.3) -> tuple[np.ndarray, str]:
    import torch

    from tcm.sam import segment_box

    tensor = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        result = _detector(cfg)([tensor])[0]
    box, how = None, "whole frame"
    for candidate, label_id, score in zip(result["boxes"], result["labels"], result["scores"]):
        if int(label_id) != 1 and float(score) >= min_score:  # highest-scoring non-person detection
            box, how = candidate.tolist(), f"detector box, score {float(score):.2f}"
            break
    if box is None:
        h, w = rgb.shape[:2]
        box = [0.03 * w, 0.03 * h, 0.97 * w, 0.97 * h]
    mask, _ = segment_box(rgb, box, cfg)
    return _clean_sam_mask(mask, cfg), f"animal ({how})"


def get_mask(rgb: np.ndarray, method: str, cfg: dict, blur: int) -> tuple[np.ndarray, str]:
    if method == "person":
        return person_mask(rgb, cfg)
    if method == "shadow":
        return threshold_mask(rgb, True, blur), "shadow"
    if method == "light":
        return threshold_mask(rgb, False, blur), "light"
    if method == "animal":
        return animal_mask(rgb, cfg)
    if method == "file":
        return (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) > 127).astype(np.uint8), "file"
    raise ValueError(method)


def tile(image: np.ndarray, height: int) -> Image.Image:
    pil = Image.fromarray(image if image.ndim == 3 else (image * 255).astype(np.uint8)).convert("RGB")
    return pil.resize((max(1, round(pil.width * height / pil.height)), height))


def summary_sheet(rgb, raw_mask, rows: dict[str, list[dict]], height: int = 240) -> Image.Image:
    header = [tile(rgb, height), tile(raw_mask, height)]
    lines = [header] + [[tile(m["image"], height) for m in matches] for matches in rows.values()]
    labels = ["input / mask"] + list(rows)
    width = max(sum(t.width for t in line) for line in lines) + 10 * 4
    sheet = Image.new("RGB", (width, (height + 30) * len(lines)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (name, line) in enumerate(zip(labels, lines)):
        y, x = r * (height + 30), 0
        draw.text((4, y + 4), name, fill="black")
        for t in line:
            sheet.paste(t, (x, y + 26))
            x += t.width + 10
    return sheet


VIEWER = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Trail Cam Mirror tries</title>
<style>
 body{margin:0;font:15px system-ui,sans-serif;background:#111;color:#eee;text-align:center}
 header{padding:10px;display:flex;gap:12px;justify-content:center;align-items:center}
 button{font:inherit;padding:4px 12px;background:#333;color:#eee;border:1px solid #555;border-radius:4px;cursor:pointer}
 img{max-width:98vw;max-height:calc(100vh - 60px);background:#fff}
</style></head><body>
<header><button id="prev">&larr;</button><button id="play">pause</button><button id="next">&rarr;</button>
<span id="label"></span></header>
<img id="img" alt="">
<script>
const slides = __SLIDES__, interval = __INTERVAL__;
let i = 0, timer = null;
const show = () => { const s = slides[i]; img.src = s.src;
  label.textContent = `${i + 1}/${slides.length}  ${s.name}  (mask: ${s.method})`; };
const step = d => { i = (i + d + slides.length) % slides.length; show(); };
const play = on => { clearInterval(timer); timer = on ? setInterval(() => step(1), interval) : null;
  document.getElementById("play").textContent = on ? "pause" : "play"; };
prev.onclick = () => { play(false); step(-1); }; next.onclick = () => { play(false); step(1); };
document.getElementById("play").onclick = () => play(!timer);
document.onkeydown = e => { if (e.key === "ArrowLeft") prev.click(); if (e.key === "ArrowRight") next.click();
  if (e.key === " ") { e.preventDefault(); play(!timer); } };
show(); play(true);
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--mask", default="shadow", choices=["person", "shadow", "light", "animal", "file"])
    parser.add_argument("--kind", default="all", choices=KINDS + ["all"])
    parser.add_argument("--run", default="full")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--blur", type=int, default=7, help="Gaussian blur before thresholding")
    parser.add_argument("--out", default="tries")
    parser.add_argument("--max-side", type=int, default=1280, help="downscale inputs larger than this")
    parser.add_argument("--interval", type=float, default=4.0, help="viewer seconds per image")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg)
    cfg, database, embedder = _resources(args.config, args.run)
    ncfg = cfg["normalization"]
    kinds = KINDS if args.kind == "all" else [args.kind]

    done = []
    for path in map(Path, args.images):
        image = Image.open(path).convert("RGB")
        image.thumbnail((args.max_side, args.max_side))
        rgb = np.asarray(image)
        try:
            raw, method = get_mask(rgb, args.mask, cfg, args.blur)
            normalized = normalize_mask(raw, ncfg["size"], ncfg["crop_pad"], ncfg["binary_threshold"])
        except ValueError as exc:
            print(f"{path.name}: mask failed: {exc}")
            continue
        out = Path(args.out) / path.stem
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(raw * 255).save(out / "mask.png")
        Image.fromarray(normalized * 255).save(out / "outline.png")
        print(f"\n{path.name}  (mask: {method})")
        rows = {}
        for kind in kinds:
            query = database.query_descriptor(normalized, kind, embedder)
            matches = _render_matches(database.search_descriptor(query, kind, args.top_k), normalized, cfg, 800)
            rows[kind] = matches
            for i, m in enumerate(matches, 1):
                Image.fromarray(m["image"]).save(out / f"{kind}_{i}.jpg", quality=90)
                print(f"  {kind:4s} #{i}: {caption(m)}")
        summary_sheet(rgb, raw, rows).save(out / "summary.png")
        print(f"  -> {out / 'summary.png'}")
        sheet = summary_sheet(rgb, raw, rows)
        buffer = io.BytesIO()
        sheet.save(buffer, "JPEG", quality=85)
        done.append({"name": path.name, "method": method,
                     "src": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()})
    if done:
        viewer = Path(args.out) / "viewer.html"
        viewer.write_text(VIEWER.replace("__SLIDES__", json.dumps(done))
                          .replace("__INTERVAL__", str(int(args.interval * 1000))))
        print(f"\nviewer: {viewer.resolve()}")


if __name__ == "__main__":
    main()
