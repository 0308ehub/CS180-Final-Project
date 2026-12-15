"""Prepare the project's ENA24 frame index from LILA BC's public metadata."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from tcm.common import atomic_parquet


ROOT = Path("data/ena24")


def index_frames():
    source = json.loads((ROOT / "source/ena24_public.json").read_text())
    categories = {category["id"]: category["name"] for category in source["categories"]}
    annotations = defaultdict(list)
    for annotation in source["annotations"]:
        annotations[annotation["image_id"]].append(annotation)

    rows = []
    # LILA metadata also lists removed photos. Sample only from the public archive.
    with ZipFile(ROOT / "source/ena24.zip") as archive:
        available = set(archive.namelist())
    for image in source["images"]:
        if image["file_name"] not in available:
            continue
        image_annotations = annotations[image["id"]]
        species = [categories[annotation["category_id"]] for annotation in image_annotations]
        rows.append(
            {
                "frame_id": image["id"],
                "dataset": "ena24",
                "image_path": str(ROOT / "images" / image["file_name"]),
                "width": image["width"],
                "height": image["height"],
                "boxes": [annotation["bbox"] for annotation in image_annotations],
                "box_species": species,
                "species": "|".join(dict.fromkeys(species)),
                "location": image.get("location"),
                "datetime": image.get("datetime"),
                "seq_id": image.get("seq_id"),
                "n_person": species.count("Human"),
                "n_vehicle": species.count("Vehicle"),
            }
        )
    atomic_parquet(pd.DataFrame(rows), ROOT / "frames.parquet")
    print(f"Indexed {len(rows)} LILA BC images", flush=True)


def extract_images(index):
    image_root = ROOT / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    files = pd.read_parquet(index, columns=["image_path"])["image_path"].unique()
    with ZipFile(ROOT / "source/ena24.zip") as archive:
        for filename in files:
            path = Path(filename)
            if path.parent != image_root or path.suffix != ".jpg":
                raise ValueError(f"Unexpected ENA24 image path: {filename}")
            if not path.is_file():
                temporary = path.with_suffix(".extracting")
                temporary.write_bytes(archive.read(path.name))
                temporary.replace(path)
    print(f"Extracted or verified {len(files)} ENA24 photos from the LILA BC archive", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-index", type=Path)
    args = parser.parse_args()
    if args.extract_index is None:
        index_frames()
    else:
        extract_images(args.extract_index)


if __name__ == "__main__":
    main()
