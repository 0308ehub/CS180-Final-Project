from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timezone
from pathlib import Path
import sys

import gradio as gr
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcm.common import load_config
from tcm.database import OutlineDatabase
from tcm.matcher import match_image
from tcm.render import overlay_outline


def random_tile(cfg: dict, database: OutlineDatabase, mask: np.ndarray, seed: int) -> np.ndarray:
    """A random clean photo with the user's outline drawn on it, exactly like a real match."""
    meta = database.meta.iloc[int(np.random.default_rng(seed).integers(len(database.meta)))]
    style = cfg["render"]
    photo = Image.open(meta.image_path).convert("RGB")
    overlay = overlay_outline(
        photo,
        mask,
        meta.box_xywh,
        bool(seed % 2),
        tuple(style["outline_color"]),
        style["fill_alpha"],
        style["contour_width"],
    )
    return np.asarray(overlay)


def build_questions(cfg: dict) -> list[tuple[Path, str]]:
    pose_paths = sorted((ROOT / "test_poses").glob("*.jpg"))
    pose_paths += sorted(Path(cfg["app"]["pose_dir"]).glob("*.jpg"))
    kinds = cfg["evaluation"]["user_study_descriptors"]
    questions = [(path, kind) for path in pose_paths for kind in kinds]
    random.Random(cfg["seed"]).shuffle(questions)
    return questions


def build_app(run: str, config_path: str = "config.yaml") -> gr.Blocks:
    cfg = load_config(config_path)
    database = OutlineDatabase(cfg, run)
    questions = build_questions(cfg)
    state = gr.State({"index": 0})

    def item(index):
        if index >= len(questions):
            done = "All done, thank you! You can close this page." if questions else "No poses available"
            return None, None, None, None, done, {"index": index}
        path, descriptor = questions[index]
        rgb = np.asarray(Image.open(path).convert("RGB"))
        result = match_image(rgb, descriptor, run, config_path)
        ours = result["matches"][0]["image"]
        other = random_tile(cfg, database, result["mask"], cfg["seed"] + index)
        ours_side = random.choice(["A", "B"])
        sides = (ours, other) if ours_side == "A" else (other, ours)
        new_state = {"index": index, "pose": str(path), "ours_side": ours_side, "descriptor": descriptor}
        return rgb, result["mask"] * 255, sides[0], sides[1], f"Question {index + 1}/{len(questions)}", new_state

    def answer(choice, participant, value):
        if not value.get("pose"):
            return item(value.get("index", 0))
        path = Path(cfg["paths"]["results"]) / "user_study_answers.csv"
        exists = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "participant_id": participant or "anonymous",
            "pose": value["pose"],
            "ours_side": value["ours_side"],
            "choice": choice,
            "descriptor": value["descriptor"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=row.keys())
            if not exists:
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
        return item(value["index"] + 1)

    with gr.Blocks(title="Trail Cam Mirror user study") as demo:
        gr.Markdown("# Which animal matches this pose better?\nThe orange outline is the person's pose drawn over each animal. Pick the photo where the animal's body fits the outline better.")
        participant = gr.Textbox(label="Participant ID")
        status = gr.Markdown()
        with gr.Row():
            pose = gr.Image(label="Pose")
            mask = gr.Image(label="Pose mask")
        with gr.Row():
            left = gr.Image(label="A")
            right = gr.Image(label="B")
        with gr.Row():
            a = gr.Button("A")
            b = gr.Button("B")
        outputs = [pose, mask, left, right, status, state]
        a.click(lambda p, s: answer("A", p, s), [participant, state], outputs)
        b.click(lambda p, s: answer("B", p, s), [participant, state], outputs)
        demo.load(lambda: item(0), outputs=outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_app(args.run or cfg["app"]["run"], args.config).launch(server_port=args.port)


if __name__ == "__main__":
    main()
