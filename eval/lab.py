"""Package the clip as a scrubber that reruns exact mirrored IoU entirely offline."""

import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hands import masks_for, read_clip
from tcm.common import load_config
from tcm.descriptors import normalize_mask


def bits(mask):
    return base64.b64encode(np.packbits(mask)).decode()


def main():
    root = Path("docs/lab")
    root.mkdir(exist_ok=True)
    path = "control/hands.mp4"
    frames, fps = read_clip(path)
    masks = masks_for(path, frames, load_config("config.yaml"))
    animals = json.loads(Path("space/animals.json").read_text())
    outlines = np.load("space/library.npz")["masks"]
    for entry, mask in zip(animals, outlines):
        filename = Path(entry.pop("path"))
        entry["photo"] = filename.name
        entry["bits"] = bits(mask)
        shutil.copyfile("space" / filename, root / filename.name)
    sheet = Image.new("RGB", (3200, 180 * ((len(frames) + 9) // 10)))
    queries = []
    for i, (frame, m) in enumerate(zip(frames, masks[:, -1])):
        im = Image.fromarray(frame).resize((320, 180))
        sheet.paste(im, (i % 10 * 320, i // 10 * 180))
        queries.append(bits(normalize_mask(m, 128, 2)) if m.any() else "")
    sheet.save(root / "clip.jpg", quality=84)
    data = dict(animals=animals, queries=queries, fps=fps)
    (root / "masks.js").write_text("const library = " + json.dumps(data) + ";\n")


if __name__ == "__main__":
    main()
