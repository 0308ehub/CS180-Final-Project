"""Build the two silhouette libraries used by the live demo.

clean.json     the 50-animal library (space/) measured in the report
original.json  camera-trap outlines only: the 50-animal library (space/) plus a
               species-balanced selection of the full run

picked.json (the bird, rabbit and dog from the class demo) and its puppet-*.jpg photos
are kept as they are; this script does not rebuild them.

Needs a local full pipeline run that is not in git, so the output is committed:
    python live/library/build_library.py <repo holding data/runs/full>
"""
import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "eval")]
from names import species_name  # noqa: E402

OUT = Path(__file__).resolve().parent
PHOTO_SIDE = 320
DUPLICATE = 0.93  # overlap at which an outline repeats one of the original fifty
MIN_CLEAN = 0.6
SOURCES = {"ena24": "ENA24", "serengeti": "Snapshot Serengeti"}
LABELS = {"batearedfox": "Bat-eared fox", "hyenastriped": "Striped hyena", "koribustard": "Kori bustard",
          "monkeyvervet": "Vervet monkey", "otherbird": "Bird", "reptiles": "Reptile", "lioncub": "Lion cub",
          "honeybadger": "Honey badger", "dikdik": "Dik-dik"}


def label(species):
    return LABELS.get(species) or species_name(species)


def pack(mask):
    return base64.b64encode(np.packbits(mask.astype(np.uint8))).decode()


def load(root, dataset):
    folder = root / "data/runs/full" / dataset / "outlines"
    meta = pd.read_parquet(folder / "meta.parquet").assign(library=dataset, root=str(root))
    return meta, np.load(folder / "masks.npy").astype(np.uint8)


def save_photo(row, name):
    image = Image.open(Path(row.root) / row.image_path).convert("RGB")
    image = image.crop(tuple(int(v) for v in row.mask_crop_xyxy))
    image.thumbnail((PHOTO_SIDE, PHOTO_SIDE))
    image.save(OUT / "photos" / name, quality=68, optimize=True)


def varied(masks, order, limit, threshold, originals):
    """Walk outlines in order, skipping any too close to one already kept."""
    small = masks[:, ::2, ::2].reshape(len(masks), -1).astype(np.float32)
    flipped = masks[:, ::2, ::-1][:, :, ::2].reshape(len(masks), -1).astype(np.float32)
    area, closest, kept = small.sum(1), np.zeros(len(masks), np.float32), []
    for original in originals[:, ::2, ::2].reshape(len(originals), -1).astype(np.float32):
        overlap = small @ original
        closest[overlap / (area + original.sum() - overlap) >= DUPLICATE] = 1
    for index in order:
        if closest[index] >= threshold:
            continue
        kept.append(index)
        if len(kept) == limit:
            break
        for other in (small, flipped):
            overlap = other @ small[index]
            closest = np.maximum(closest, overlap / (area + area[index] - overlap))
    return kept


def camera_traps(full_root, limit, threshold):
    parts = [load(full_root, name) for name in SOURCES]
    meta = pd.concat([part[0] for part in parts], ignore_index=True)
    masks = np.concatenate([part[1] for part in parts])
    usable = meta[(meta.p_clean >= MIN_CLEAN) & ~meta.species.str.contains("|", regex=False)]
    # Take every species' cleanest outline, then every second cleanest, and so on. Sorting by
    # cleanliness alone fills the library with antelope.
    rank = usable.groupby("species").p_clean.rank(method="first", ascending=False)
    order = rank.sort_values(kind="stable").index.to_numpy()
    originals = np.load(ROOT / "space/library.npz")["masks"]
    entries = []
    for number, index in enumerate(varied(masks, order, limit, threshold, originals)):
        row, photo = meta.iloc[index], f"{number:04}.jpg"
        save_photo(row, photo)
        entries.append({"id": row.frame_id, "species": label(row.species), "source": SOURCES[row.library],
                        "photo": photo, "bits": pack(masks[index])})
    return entries


def original_fifty():
    records = json.loads((ROOT / "space/animals.json").read_text())
    masks = np.load(ROOT / "space/library.npz")["masks"]
    entries = []
    for record, mask in zip(records, masks):
        photo = f"original-{Path(record['path']).name}"
        shutil.copyfile(ROOT / "space" / record["path"], OUT / "photos" / photo)
        entries.append({"id": f"original-{record['id']}", "species": record["species"],
                        "source": SOURCES.get(record["source"].lower(), record["source"]),
                        "photo": photo, "bits": pack(mask)})
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("full_root", type=Path)
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--threshold", type=float, default=0.82, help="skip outlines overlapping a kept one by this much")
    args = parser.parse_args()
    (OUT / "photos").mkdir(exist_ok=True)
    for photo in (OUT / "photos").glob("*.jpg"):
        if not photo.name.startswith("puppet-"):
            photo.unlink()
    clean = original_fifty()
    original = clean + camera_traps(args.full_root, args.limit, args.threshold)
    for name, animals in (("clean", clean), ("original", original)):
        (OUT / f"{name}.json").write_text(json.dumps({"animals": animals}, ensure_ascii=False))
        print(name, len(animals))


if __name__ == "__main__":
    main()
