"""Offline ablations. Keep the per-frame masks so a render never needs to repeat SAM."""
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from tcm import person, sam

METHODS = ["Selfie", "Person box", "Guide only", "Edge checks", "Clicks", "Fixed"]


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames or not fps:
        raise ValueError(f"Cannot read {path}")
    return frames, fps


def ablate(rgb, cfg):
    h, w = rgb.shape[:2]
    guide = person.center_box(rgb.shape, cfg)
    x, y, r, b = map(round, guide)
    masks = np.zeros((len(METHODS), h, w), np.uint8)
    masks[0] = person._mediapipe_mask(rgb, cfg)
    box = person.detect_person_box(rgb, cfg)
    if box:
        masks[1] = person._sam_box_mask(rgb, box, cfg)
    raw, _ = sam.segment_box(rgb, guide, cfg)
    masks[2, y:b, x:r] = raw[y:b, x:r]
    masks[2] = person._clean_sam_mask(masks[2], cfg)
    no_clicks = copy.deepcopy(cfg)
    no_clicks["person"]["hands"]["enabled"] = False
    try:
        masks[3] = person.person_mask(rgb, no_clicks, "center_box")[0]
    except ValueError as exc:
        if "Nothing found" not in str(exc):
            raise
    clicks = person._hands_mask(rgb, (0, 0, w, h), cfg)
    if clicks is not None:
        masks[4] = person._clean_sam_mask(clicks, cfg)
    try:
        masks[5] = person.person_mask(rgb, cfg, "center_box")[0]
    except ValueError as exc:
        if "Nothing found" not in str(exc):
            raise
    return masks


def masks_for(path, frames, cfg):
    digest = hashlib.sha256(Path(path).read_bytes())
    for file in (__file__, person.__file__, sam.__file__):
        digest.update(Path(file).read_bytes())
    digest.update(json.dumps([cfg["person"], cfg["sam"], sam.device_name()]).encode())
    root = Path("data/replays") / digest.hexdigest()[:16]
    root.mkdir(parents=True, exist_ok=True)
    output = []
    for i, rgb in enumerate(frames):
        name = root / f"{i:04}.npy"
        if not name.exists():
            values = ablate(rgb, cfg)
            temp = name.with_suffix(".tmp.npy")
            np.save(temp, np.packbits(values, axis=-1))
            temp.replace(name)
            if i % 10 == 0:
                print(f"Segmented frame {i}", flush=True)
        output.append(np.unpackbits(np.load(name), axis=-1, count=rgb.shape[1]))
    return np.stack(output)


if __name__ == "__main__":
    from tcm.common import load_config
    path = "control/hands.mp4"
    masks_for(path, read_clip(path)[0], load_config("config.yaml"))
