"""Package only the chosen photographs, masks and inference code."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hands import read_clip
from names import species_name
from tcm.common import load_config
from tcm.database import OutlineDatabase

OUT = Path("space")


def export(run):
    cfg = load_config("config.yaml")
    db = OutlineDatabase(cfg, run)
    (OUT / "animals").mkdir(exist_ok=True)
    (OUT / "examples").mkdir(exist_ok=True)
    for file in (OUT / "animals").glob("*.jpg"):
        file.unlink()
    records = []
    for i, row in db.meta.iterrows():
        file = f"animals/{i:03}.jpg"
        with Image.open(row.image_path) as frame:
            animal = frame.crop(tuple(row.mask_crop_xyxy)).convert("RGB")
        animal.thumbnail((640, 480))
        animal.save(OUT / file, quality=88)
        source = {"ena24": "ENA24", "serengeti": "Snapshot Serengeti"}[row.dataset]
        records.append(dict(source=source, species=species_name(row.species), path=file, id=row.frame_id))
    (OUT / "animals.json").write_text(json.dumps(records, indent=2))
    np.savez_compressed(OUT / "library.npz", masks=db.arrays["masks"])
    cfg["sam"]["models"]["cpu"] = "facebook/sam2.1-hiera-small"
    (OUT / "config.json").write_text(json.dumps({k: cfg[k] for k in ("person", "sam")}, indent=2))
    for name in ("__init__", "person", "sam", "descriptors"):
        shutil.copyfile(f"src/tcm/{name}.py", OUT / "tcm" / f"{name}.py")
    frames, _ = read_clip("control/hands.mp4")
    for f in (23, 49, 73, 132):
        Image.fromarray(frames[f]).save(OUT / f"examples/{f:03}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    export(parser.parse_args().run)
