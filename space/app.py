"""CPU snapshot demo. This directory runs independently of the research checkout."""

import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from tcm.descriptors import normalize_mask, similarity
from tcm.person import center_box, person_mask

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
torch.set_num_threads(2)


def find_match(rgb):
    if rgb is None:
        raise gr.Error("Take a snapshot, upload a photo or select an example.")
    image = Image.fromarray(rgb).convert("RGB")
    image.thumbnail((640, 640))
    try:
        mask, _ = person_mask(np.asarray(image), CFG, "center_box")
        query = normalize_mask(mask, 128, 2)
    except ValueError as exc:
        raise gr.Error("Hold your hand in the middle of the picture against a plain wall.") from exc
    masks = np.load(ROOT / "library.npz")["masks"]
    records = json.loads((ROOT / "animals.json").read_text())
    normal = similarity(query, masks, "iou")
    reflected = similarity(query[:, ::-1], masks, "iou")
    scores = np.maximum(normal, reflected)
    index = int(scores.argmax())
    entry = records[index]
    animal = Image.open(ROOT / entry["path"]).convert("RGB")
    if reflected[index] > normal[index]:
        animal = ImageOps.mirror(animal)
    overlay = Image.composite(
        Image.blend(image, Image.new("RGB", image.size, "#ff6028"), 0.55), image, Image.fromarray(mask * 255)
    )
    ImageDraw.Draw(overlay).rectangle(center_box(np.asarray(image).shape, CFG), outline="#bbffbb", width=3)
    pair = np.hstack(
        (
            query,
            np.zeros((128, 8), np.uint8),
            np.fliplr(masks[index]) if reflected[index] > normal[index] else masks[index],
        )
    )
    outlines = ImageOps.colorize(Image.fromarray(pair * 255), "#f7f4e9", "#142c28").resize((528, 256))
    label = f"**{entry['species']}** · {entry['source']} · {scores[index]:.1%} overlap"
    return overlay, outlines, animal, label


def build():
    with gr.Blocks(title="Trail Cam Mirror") as app:
        gr.Markdown("# Trail Cam Mirror\nMake a puppet with your hand. Find its closest wildlife silhouette.")
        with gr.Row():
            with gr.Column():
                photo = gr.Image(
                    type="numpy", sources=["upload", "webcam"], label="Centre one hand against a plain wall"
                )
                button = gr.Button("Find my animal", variant="primary")
                gr.Examples(
                    examples=[[str(p)] for p in sorted((ROOT / "examples").glob("*.png"))], inputs=photo
                )
            with gr.Column():
                result = gr.Image(label="Camera trap", height=320)
                status = gr.Markdown()
                with gr.Row():
                    guide = gr.Image(label="Detected area", height=180)
                    masks = gr.Image(label="Hand and animal", height=180)
        button.click(find_match, photo, [guide, masks, result, status], concurrency_limit=1)
        gr.Markdown(
            "The server processes each snapshot. Use an example to keep your own photos private. "
            "The green box marks the middle half of the image width and 60% of its height. "
            "Overlap measures shape only. Photos may be reflected to face your hand. "
            "Data from [ENA24](https://lila.science/datasets/ena24detection) and "
            "[Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti)."
        )
    return app


if __name__ == "__main__":
    build().launch()
