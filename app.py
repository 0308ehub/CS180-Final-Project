from __future__ import annotations

import argparse
import csv
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tcm.common import load_config, setup_logging
from tcm.database import OutlineDatabase
from tcm.matcher import caption, match_image
from tcm.render import overlay_outline

LOG = logging.getLogger("app")


def default_kind(cfg: dict, run: str) -> str:
    path = Path(cfg["paths"]["results"]) / run / "self_retrieval.json"
    if path.exists():
        import json

        return json.loads(path.read_text()).get("best", cfg["app"]["default_descriptor"])
    return cfg["app"]["default_descriptor"]


def retain_pose(source: Path, cfg: dict) -> str:
    root = Path(cfg["app"]["pose_dir"])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = root / f"{stamp}{source.suffix or '.jpg'}"
    shutil.move(str(source), path)
    return str(path)


def result_outputs(result: dict) -> list:
    pairs = [(match["image"], caption(match)) for match in result["matches"]]
    pairs.extend([(None, "No result")] * (3 - len(pairs)))
    return [result["mask"] * 255, *(value for pair in pairs for value in pair)]


def _friendly_error(exc: Exception) -> gr.Error:
    message = str(exc).strip() or "Something went wrong while matching this image."
    return gr.Error(message)


def _snapshot_rgb(filepath: str | None, state: dict | None) -> tuple[np.ndarray, Path | None]:
    if state and state.get("rgb") is not None:
        return np.asarray(state["rgb"]), None
    if filepath is None:
        raise ValueError("Take or upload an image first.")
    temporary = Path(filepath)
    return np.asarray(Image.open(temporary).convert("RGB")), temporary


def perform_upload(filepath, kind: str, person_method: str, consent: bool, state: dict | None,
                   run: str, config_path: str, cfg: dict):
    temporary = None
    result = None
    saved = state.get("saved_pose") if state else None
    try:
        rgb, temporary = _snapshot_rgb(filepath, state)
        result = match_image(rgb, kind, run, config_path, person_method)
        if temporary and temporary.exists() and consent:
            saved = retain_pose(temporary, cfg)
        new_state = {"rgb": rgb, "result": result, "saved_pose": saved, "consent": bool(consent)}
        return *result_outputs(result), new_state
    except Exception as exc:
        LOG.exception("Snapshot match failed")
        raise _friendly_error(exc) from exc
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def reset_snapshot_state() -> dict:
    try:
        return {}
    except Exception as exc:
        LOG.exception("Snapshot state reset failed")
        raise _friendly_error(exc) from exc


def should_replace_matches(new_index: int, new_score: float, current_index: int | None,
                           current_score: float | None, min_score_gain: float) -> bool:
    if current_index is None or new_index == current_index:
        return True
    if current_score is None:
        return True
    return new_score - current_score >= min_score_gain


def stabilize_matches(matches: list[dict], current_index: int | None, min_score_gain: float) -> list[dict]:
    """Keep the previously shown top match first while it is still a near-tie, so the display does not flicker.

    Every frame still shows the new mask and new overlays; only the order of near-tied results is held.
    """
    if not matches or current_index is None:
        return matches
    top = matches[0]
    held = [match for match in matches if match["index"] == current_index]
    if not held or should_replace_matches(top["index"], top["score"], current_index, held[0]["score"], min_score_gain):
        return matches
    return held + [match for match in matches if match["index"] != current_index]


def _resize_frame(frame: np.ndarray, max_side: int) -> np.ndarray:
    rgb = np.asarray(frame)[..., :3]
    if max(rgb.shape[:2]) <= max_side:
        return rgb
    scale = max_side / max(rgb.shape[:2])
    size = (max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def _live_no_person(state: dict, message: str, elapsed_ms: float, method: str, kind: str):
    count = state.get("frames", 0) + 1
    state = {**state, "frames": count}
    status = f"frame {count} · {message} · requested: {method} · descriptor: {kind} · {elapsed_ms:.0f} ms"
    if state.get("outputs"):
        return *state["outputs"], status, state
    return None, None, "", None, "", None, "", status, state


def process_live_frame(frame, kind: str, person_method: str, state: dict | None,
                       run: str, config_path: str, cfg: dict):
    state = state or {}
    started = time.perf_counter()
    try:
        if frame is None:
            raise ValueError("Start the webcam to begin live matching.")
        live_cfg = cfg["app"]["live"]
        rgb = _resize_frame(frame, live_cfg["max_side"])
        result = match_image(rgb, kind, run, config_path, person_method, live_cfg["render_max_side"])
        matches = stabilize_matches(result["matches"], state.get("top_index"), live_cfg["min_score_gain"])
        displayed = {**result, "matches": matches}
        outputs = result_outputs(displayed)
        elapsed = (time.perf_counter() - started) * 1000
        count = state.get("frames", 0) + 1
        status = f"frame {count} · person: {result['method']} · descriptor: {kind} · {elapsed:.0f} ms"
        new_state = {"result": displayed, "outputs": outputs, "top_index": matches[0]["index"], "frames": count}
        return *outputs, status, new_state
    except ValueError as exc:
        LOG.info("Live frame skipped: %s", exc)
        elapsed = (time.perf_counter() - started) * 1000
        if cfg["app"]["live"]["hold_on_no_person"]:
            return _live_no_person(state, str(exc), elapsed, person_method, kind)
        raise _friendly_error(exc) from exc
    except Exception as exc:
        LOG.exception("Live frame match failed")
        raise _friendly_error(exc) from exc


def random_matches(value: dict | None, database: OutlineDatabase, cfg: dict):
    try:
        ids = np.random.default_rng().choice(len(database.meta), min(3, len(database.meta)), replace=False)
        values = []
        for index in ids:
            meta = database.meta.iloc[index].to_dict()
            image = Image.open(meta["image_path"]).convert("RGB")
            result = value.get("result") if value else None
            mask = result["mask"] if result else database.arrays["masks"][index]
            rendered = overlay_outline(image, mask, meta["box_xywh"], False)
            values.extend([np.asarray(rendered), f"Random · {caption({'meta': meta, 'score': 0.0, 'mirrored': False})}"])
        return values + [item for _ in range(3 - len(ids)) for item in (None, "No result")]
    except Exception as exc:
        LOG.exception("Random match failed")
        raise _friendly_error(exc) from exc


def flag_match(value: dict | None, kind: str, cfg: dict) -> str:
    try:
        if not value or not value.get("result", {}).get("matches"):
            return "Nothing to flag yet."
        top = value["result"]["matches"][0]
        path = Path(cfg["paths"]["results"]) / "flagged_failures.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["query_id", "match_id", "dataset", "descriptor", "similarity", "timestamp"]
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if not path.exists() or path.stat().st_size == 0:
                writer.writeheader()
            writer.writerow({"query_id": value.get("saved_pose") or "in_memory", "match_id": top["meta"]["frame_id"],
                             "dataset": top["meta"]["dataset"], "descriptor": kind, "similarity": top["score"],
                             "timestamp": datetime.now(timezone.utc).isoformat()})
        return "Top match flagged. The pose was retained only if consent was enabled."
    except Exception as exc:
        LOG.exception("Flagging match failed")
        raise _friendly_error(exc) from exc


def _result_components(prefix: str):
    mask = gr.Image(type="numpy", format="jpeg", label=f"{prefix} matched mask")
    images = [gr.Image(type="numpy", format="jpeg", label=f"Match {number}") for number in range(1, 4)]
    captions = [gr.Markdown() for _ in range(3)]
    outputs = [mask]
    for image, text in zip(images, captions):
        outputs.extend([image, text])
    return images, captions, outputs


def _build_live_tab(cfg: dict, run: str, config_path: str):
    live_cfg = cfg["app"]["live"]
    state = gr.State({})
    frame = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live webcam")
    kind = gr.Dropdown(["iou", "hu", "dino"], value=default_kind(cfg, run), label="Descriptor")
    method = gr.Dropdown(["auto", "mediapipe", "sam_box"], value=live_cfg["person_method"], label="Person segmentation")
    _, _, outputs = _result_components("Your")
    status = gr.Markdown("Start the webcam to begin live matching.")
    handler = partial(process_live_frame, run=run, config_path=config_path, cfg=cfg)
    frame.stream(handler, [frame, kind, method, state], outputs + [status, state],
                 stream_every=live_cfg["interval_s"], time_limit=live_cfg["time_limit_s"],
                 concurrency_limit=1, show_progress="hidden")


def _build_snapshot_tab(cfg: dict, run: str, config_path: str, database: OutlineDatabase):
    state = gr.State({})
    image = gr.Image(sources=["webcam", "upload"], type="filepath", label="Pose snapshot")
    kind = gr.Dropdown(["iou", "hu", "dino"], value=default_kind(cfg, run), label="Descriptor")
    method = gr.Dropdown(["auto", "mediapipe", "sam_box"], value=cfg["person"]["method"], label="Person segmentation")
    consent = gr.Checkbox(False, label="I agree to save this image for the user study")
    with gr.Row():
        match_button = gr.Button("Match", variant="primary")
        random_button = gr.Button("Random match")
    images, captions, outputs = _result_components("Your")
    handler = partial(perform_upload, run=run, config_path=config_path, cfg=cfg)
    inputs = [image, kind, method, consent, state]
    match_button.click(handler, inputs, outputs + [state])
    kind.change(handler, inputs, outputs + [state])
    method.change(handler, inputs, outputs + [state])
    image.change(reset_snapshot_state, outputs=state)
    image.clear(reset_snapshot_state, outputs=state)
    random_outputs = [item for pair in zip(images, captions) for item in pair]
    random_button.click(partial(random_matches, database=database, cfg=cfg), state, random_outputs)
    flag_button = gr.Button("Flag top match as bad")
    flag_status = gr.Markdown()
    flag_button.click(partial(flag_match, cfg=cfg), [state, kind], flag_status)


def build_app(run: str, config_path: str = "config.yaml") -> gr.Blocks:
    cfg = load_config(config_path)
    database = OutlineDatabase(cfg, run)
    privacy = ("**Privacy:** Live webcam frames are processed only in memory and are never saved. Snapshot images "
               "are read into memory and the Gradio temporary file is deleted immediately after the first match; "
               "if consent is checked then, it is moved to `data/study_poses/` instead.")
    with gr.Blocks(delete_cache=(3600, 3600), title="Trail Cam Mirror") as demo:
        gr.Markdown("# Trail Cam Mirror\nPose like an animal and find your trail-camera silhouette twin.")
        gr.Markdown(privacy)
        with gr.Tabs():
            with gr.Tab("Live"):
                _build_live_tab(cfg, run, config_path)
            with gr.Tab("Snapshot"):
                _build_snapshot_tab(cfg, run, config_path, database)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg)
    build_app(args.run or cfg["app"]["run"], args.config).launch(server_port=args.port)


if __name__ == "__main__":
    main()
