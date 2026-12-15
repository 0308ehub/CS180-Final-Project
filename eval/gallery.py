"""Build the field guide to the replay sample, plus archived full-run comparisons."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hands import read_clip
from names import species_name
from panels import FIG, PAPER, grid, photo, silhouette, tile, overlay, video
from tcm.common import load_config
from tcm.database import OutlineDatabase
from tcm.person import center_box


def save(picture, name):
    for root in (FIG, Path("docs/replay")):
        root.mkdir(exist_ok=True, parents=True)
        picture.save(root / name, quality=91)


def pair(row):
    mask = np.asarray(Image.open(row.mask_path)) > 0
    original = Image.open(row.image_path).convert("RGB").crop(tuple(row.crop_xyxy))
    return grid([tile(original, 150, 150), tile(silhouette(mask), 150, 150)], 2, 1)


def quality_gallery(run):
    df = pd.concat(
        [pd.read_parquet(f"data/runs/{run}/{dataset}/quality.parquet") for dataset in ("ena24", "serengeti")],
        ignore_index=True,
    )
    df.loc[(df.reject_reason == "") & ~df.keep, "reject_reason"] = "classifier"
    df.loc[df.keep, "reject_reason"] = "kept"
    print(df.groupby(["reject_reason", "dataset"]).size().unstack(fill_value=0))
    tiles = []
    names = {
        "kept": "Kept",
        "largest_cc": "Fragments",
        "fill": "Box fill",
        "sam_score": "SAM score",
        "solidity": "Solidity",
        "flat_bottom": "Flat base",
        "straight_edge": "Straight side",
        "classifier": "Classifier",
    }
    for reason, label in names.items():
        group = df[df.reject_reason == reason]
        if not len(group):
            continue
        for _, row in group.sample(min(4, len(group)), random_state=2).iterrows():
            tiles.append(tile(pair(row), 301, 182, f"{label}   /   {row.dataset}", reason == "kept"))
        while len(tiles) % 4:
            tiles.append(Image.new("RGB", (301, 182), PAPER))
    save(grid(tiles, 4), "rules.jpg")
    candidates = df[df.reject_reason.isin(["kept", "classifier"])].sort_values("p_clean")
    confidence = []
    for _, row in pd.concat([candidates.tail(4).iloc[::-1], candidates.head(4)]).iterrows():
        confidence.append(tile(pair(row), 301, 182, f"Clean score   {row.p_clean:.2e}"))
    save(grid(confidence, 4), "confidence.jpg")
    examples = []
    for _, row in pd.concat(
        [df[df.keep].sample(3, random_state=3), df[df.reject_reason == "fill"].sample(3, random_state=4)]
    ).iterrows():
        frame = Image.open(row.image_path).convert("RGB")
        draw = ImageDraw.Draw(frame)
        draw.rectangle(row.box_xyxy.tolist(), outline="#ff6840", width=6)
        patch = Image.open(row.image_path).convert("RGB").crop(tuple(row.crop_xyxy))
        mask = np.asarray(Image.open(row.mask_path)) > 0
        from tcm.descriptors import normalize_mask

        for image, label in [
            (frame, row.dataset),
            (patch, "Box + margin"),
            (overlay(np.asarray(patch), mask), "SAM"),
            (silhouette(mask), row.reject_reason),
            (silhouette(normalize_mask(mask, 128, 2)), "128 px"),
        ]:
            examples.append(tile(image, 230, 196, label))
    save(grid(examples, 5), "segmentation.jpg")


def archive():
    for source in ("data_quality_grid", "label_tool_quality", "filter_funnel"):
        image = Image.open(f"figures/{source}.png").convert("RGB")
        image.thumbnail((1800, 1100))
        save(image, source + ".jpg")
    im = Image.open("results/full/descriptor_top1_silhouettes.png").convert("RGB")
    halves = [im.crop((0, y, 880, y + 1320)) for y in (0, 1320)]
    save(grid(halves, 2, 24), "poses.png")
    root = Path("docs/presentation_demo")
    # The recorder stretched the composite when the third tile changed width.
    # Undo that stretch, keeping only camera and silhouette in the public clip.
    frames, fps = read_clip(root / "presentation_demo.mp4")

    def classroom():
        for frame in frames:
            divider = np.flatnonzero((frame.min(2)[:, 400:730] > 225).mean(0) > 0.98)[0] + 400
            right = 852 if divider < 550 else 1085
            yield Image.fromarray(frame[:, :right]).resize((850, 360))

    video(Path("docs/replay/classroom.mp4"), classroom(), fps)
    photo = Image.open(root / "wall_capture_frame.jpg")
    saved = root / "saved_match_dog"
    strip = [
        tile(photo.crop((0, 0, 476, 360)), 432, 275, "Wall capture"),
        tile(photo.crop((488, 0, 851, 360)), 240, 275, "Wrong mask"),
        tile(Image.open(saved / "me_with_mask.jpg"), 432, 275, "Dog puppet"),
        tile(
            silhouette(np.asarray(Image.open(saved / "outline.png").convert("L")) < 127),
            240,
            275,
            "Saved mask",
        ),
    ]
    save(Image.fromarray(np.hstack([np.asarray(im) for im in strip])), "presentation.jpg")


def replay_gallery(run):
    cfg = load_config("config.yaml")
    out = Path("docs/replay")
    frames, fps = read_clip("control/hands.mp4")
    from hands import masks_for

    masks = masks_for("control/hands.mp4", frames, cfg)
    guide = center_box(frames[0].shape, cfg)
    ena = OutlineDatabase(cfg, run, ["ena24"])
    tiles = []
    for dataset in ("ena24", "serengeti"):
        library = OutlineDatabase(cfg, run, [dataset])
        for row in library.meta.sample(6, random_state=11).itertuples():
            m = library.arrays["masks"][row.Index]
            tiles.append(
                tile(
                    grid([tile(photo(row), 150, 150), tile(silhouette(m), 150, 150)], 2),
                    305,
                    182,
                    species_name(row.species),
                )
            )
    save(grid(tiles, 3), "outlines.jpg")
    four = OutlineDatabase(cfg, "shadows")
    tiles = []
    for row, mask in zip(four.meta.itertuples(), four.arrays["masks"]):
        tiles.append(tile(silhouette(mask), 220, 212, row.frame_id, True))
        for match in ena.search(mask, "iou", 3):
            tiles.append(
                tile(photo_with_mask(match), 340, 212, f"{match.meta['species']}   {match.similarity:.3f}")
            )
    lines = [
        Image.fromarray(np.hstack([np.asarray(t) for t in tiles[i : i + 4]])) for i in range(0, len(tiles), 4)
    ]
    save(grid(lines, 1), "four.jpg")
    holds = json.loads((out / "holds.json").read_text())
    selected = OutlineDatabase(cfg, f"mirror{holds['k']}")
    trace = pd.read_csv(out / "row6.csv")
    from tcm.descriptors import normalize_mask

    raw = pd.concat(
        [pd.read_parquet(f"data/runs/{run}/{ds}/quality.parquet") for ds in cfg["app"]["datasets"]],
        ignore_index=True,
    )
    raw = raw[raw.mask_area > 0].reset_index(drop=True)
    before = pd.read_csv(out / "row0.csv")
    after = pd.read_csv(out / "row1.csv")
    filtered = OutlineDatabase(cfg, run)
    tiles = []
    for frame in (34, 66, 23, 20):
        bad = raw.iloc[before["index"][frame]]
        good = filtered.meta.iloc[after["index"][frame]]
        assert not bad.keep
        tiles.extend(
            [
                tile(overlay(frames[frame], masks[frame, 0]), 320, 205, f"Frame {frame}"),
                tile(pair(bad), 320, 205, "Rejected   /   " + (bad.reject_reason or "classifier")),
                tile(
                    pair(good.rename({"mask_crop_path": "mask_path", "mask_crop_xyxy": "crop_xyxy"})),
                    320,
                    205,
                    "Kept   /   " + species_name(good.species),
                ),
            ]
        )
    save(grid(tiles, 3), "rejections.jpg")
    clips = []
    for i in (2, 6):
        df = pd.read_csv(out / f"row{i}.csv")
        db = filtered if i == 2 else selected
        for frame in range(69, 74):
            hit = df.iloc[frame]
            image = photo(db.meta.iloc[hit["index"]])
            if hit.mirrored:
                image = ImageOps.mirror(image)
            clips.append(tile(image, 240, 212, species_name(hit.species), i == 6))
    hands = [
        tile(silhouette(normalize_mask(masks[f, -1], 128, 2)), 240, 212, f"{f / fps:.1f} s")
        for f in range(69, 74)
    ]
    save(grid(hands + clips, 5), "flicker.jpg")
    cells = []
    for f in (23, 49, 73, 132):
        m = masks[f, -1]
        query = normalize_mask(m, 128, 2)
        j = int(trace.iloc[f]["index"])
        row = selected.meta.iloc[j]
        animal = silhouette(selected.arrays["masks"][j])
        result = photo(row)
        if trace.mirrored[f]:
            animal, result = ImageOps.mirror(animal), ImageOps.mirror(result)
        for im, label in [
            (overlay(frames[f], m, guide), f"{f / fps:.1f} s"),
            (silhouette(query), "Puppet"),
            (animal, f"IoU {trace.shown[f]:.3f}"),
            (result, species_name(row.species)),
        ]:
            cells.append(tile(im, 290, 228, str(label)))
    save(grid(cells, 4), "failures.jpg")
    cells = []
    for a, b in holds["inclusive"]:
        for f in np.linspace(a, b, 5, dtype=int):
            cells.append(tile(overlay(frames[f], masks[f, -1], guide), 240, 168, f"Frame {f}"))
    save(grid(cells, 5), "holds.jpg")
    for i in (0, 1, 2, 6):
        path = out / f"row{i}.mp4"
        import cv2

        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 49)
        ok, bgr = cap.read()
        if ok:
            save(Image.fromarray(bgr[:, :, ::-1]), f"poster{i}.jpg")
        cap.release()


def photo_with_mask(match):
    row = pd.Series(match.meta)
    original = Image.open(row.image_path).convert("RGB").crop(tuple(row.mask_crop_xyxy))
    mask = np.asarray(Image.open(row.mask_crop_path)) > 0
    if match.mirrored:
        original, mask = ImageOps.mirror(original), np.fliplr(mask)
    return grid([tile(original, 168, 180), tile(silhouette(mask), 168, 180)], 2, 1)


if __name__ == "__main__":
    archive()
    quality_gallery("replay")
    replay_gallery("replay")
