from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tcm.common import load_config


def load_samples(cfg: dict, run: str, mode: str, only: str | None = None) -> pd.DataFrame:
    frames = []
    datasets = [only] if only else cfg["app"]["datasets"]
    for dataset in datasets:
        root = Path(cfg["paths"]["data"]) / "runs" / run / dataset
        path = root / ("quality.parquet" if mode == "quality" else "outlines/meta.parquet")
        if path.exists():
            frame = pd.read_parquet(path)
            frame["dataset"] = dataset
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no {mode} samples exist for run {run}")
    data = pd.concat(frames, ignore_index=True)
    if mode == "quality":
        passed = data[data["keep"]].sample(frac=1, random_state=cfg["seed"])
        rejected = data[~data["keep"]].sample(frac=1, random_state=cfg["seed"])
        ratio = cfg["labels"]["quality_pass_fraction"]
        target = min(cfg["labels"]["quality_target"], len(data))
        data = pd.concat([passed.head(round(target * ratio)), rejected.head(round(target * (1 - ratio)))])
    else:
        data = data.sample(min(cfg["labels"]["audit_target"], len(data)), random_state=cfg["seed"])
    return data.sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)


def sample_image(row: pd.Series, mode: str) -> np.ndarray:
    image = Image.open(row.image_path).convert("RGB")
    x, y, w, h = map(int, row.box_xywh)
    crop = image.crop((x, y, x + w, y + h))
    mask_path = row.mask_path if mode == "quality" else row.mask_crop_path
    mask = Image.open(mask_path).convert("L")
    mask.thumbnail(crop.size)
    overlay = crop.copy()
    color = Image.new("RGB", crop.size, (255, 80, 30))
    placed = Image.new("L", crop.size)
    placed.paste(mask, ((crop.width - mask.width) // 2, (crop.height - mask.height) // 2))
    overlay = Image.composite(Image.blend(crop, color, 0.35), crop, placed)
    outline = Image.fromarray(np.asarray(placed) > 0).convert("L").resize(crop.size)
    canvas = Image.new("RGB", (crop.width * 2, crop.height), "white")
    canvas.paste(overlay, (0, 0))
    canvas.paste(outline.convert("RGB"), (crop.width, 0))
    return np.asarray(canvas)


def build_tool(run: str, mode: str, config_path: str, only: str | None = None) -> gr.Blocks:
    cfg = load_config(config_path)
    samples = load_samples(cfg, run, mode, only)
    label_path = Path(cfg["labels"]["quality_path" if mode == "quality" else "audit_path"])
    done = set()
    if label_path.exists():
        existing = pd.read_csv(label_path)
        done = set(zip(existing.frame_id.astype(str), existing.dataset))
    samples = samples[~samples.apply(lambda row: (str(row.frame_id), row.dataset) in done, axis=1)].reset_index(drop=True)
    history: list[dict] = []

    def show(index):
        if index >= len(samples):
            return None, f"Complete: {len(done) + len(history)} labelled", index
        row = samples.iloc[index]
        target = cfg["labels"]["quality_target" if mode == "quality" else "audit_target"]
        return sample_image(row, mode), f"{index + 1}/{len(samples)} remaining · target about {target}", index

    def record(label_value, index):
        if index >= len(samples):
            return show(index)
        row = samples.iloc[index]
        entry = {
            "frame_id": row.frame_id,
            "dataset": row.dataset,
            "label": label_value,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        label_path.parent.mkdir(parents=True, exist_ok=True)
        exists = label_path.exists()
        with label_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=entry.keys())
            if not exists:
                writer.writeheader()
            writer.writerow(entry)
            handle.flush()
        history.append(entry)
        return show(index + 1)

    def undo(index):
        if not history:
            return show(index)
        history.pop()
        rows = pd.read_csv(label_path)
        rows.iloc[:-1].to_csv(label_path, index=False)
        return show(max(0, index - 1))

    with gr.Blocks(title=f"Trail Cam Mirror {mode} labels") as demo:
        gr.Markdown(f"# {mode.title()} labelling")
        display = gr.Image(type="numpy", label="crop + normalized outline")
        progress = gr.Markdown()
        index = gr.State(0)
        with gr.Row():
            clean = gr.Button("clean", variant="primary")
            bad = gr.Button("bad")
            skip = gr.Button("skip")
            back = gr.Button("undo")
        for button, value in [(clean, "clean"), (bad, "bad"), (skip, "skip")]:
            button.click(lambda i, value=value: record(value, i), index, [display, progress, index])
        back.click(undo, index, [display, progress, index])
        demo.load(show, index, [display, progress, index])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quality", "audit"], default="quality")
    parser.add_argument("--run")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", help="label only this dataset")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_tool(args.run or cfg["app"]["run"], args.mode, args.config, args.dataset).launch(server_port=args.port)


if __name__ == "__main__":
    main()
