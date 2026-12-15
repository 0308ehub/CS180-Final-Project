"""A tour of the deployed library in nearest-neighbour order, allowing reflections."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from panels import FIG, INK, ORANGE, PAPER, font, video


def field(mask):
    # Negative inside the silhouette. Padding ensures objects that touch the crop
    # boundary have a well-defined distance to the background.
    padded = np.pad(mask, 6)
    return cv2.distanceTransform(1 - padded, cv2.DIST_L2, 5) - cv2.distanceTransform(padded, cv2.DIST_L2, 5)


def tour(masks, start):
    remaining = set(range(len(masks)))
    i, flip = start, False
    while remaining:
        remaining.remove(i)
        current = np.fliplr(masks[i]) if flip else masks[i]
        yield i, flip, current
        if not remaining:
            break
        indices = sorted(remaining)
        candidates = masks[indices]
        both = np.concatenate([candidates, candidates[:, :, ::-1]])
        overlap = (both & current).sum((1, 2)) / (both | current).sum((1, 2))
        best = int(overlap.argmax())
        i, flip = indices[best % len(indices)], best >= len(indices)


def slide(distance, image, entry, index, count):
    canvas = Image.new("RGB", (960, 500), INK)
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 22), "TRAIL CAM MIRROR    /    THE SHAPE WALK", font=font(16), fill=PAPER)
    draw.text((930, 22), f"{index + 1:02d}  /  {count}", font=font(16), anchor="ra", fill=PAPER)
    draw.line((30, 57, 930, 57), fill="#506762", width=2)
    draw.line((30, 57, 30 + 900 * (index + 1) / count, 57), fill=ORANGE, width=3)
    alpha = cv2.resize(distance, (346, 346), interpolation=cv2.INTER_CUBIC)
    matte = Image.fromarray(np.clip((0.5 - alpha * 1.6) * 255, 0, 255).astype(np.uint8))
    canvas.paste(PAPER, (39, 75, 385, 421), matte)
    canvas.paste(image, (420, 76))
    draw.text((30, 454), entry["species"], font=font(25), fill=PAPER, anchor="lm")
    draw.text((930, 454), entry["source"], font=font(18), fill=PAPER, anchor="rm")
    return canvas


def main():
    entries = json.loads(Path("space/animals.json").read_text())
    masks = np.load("space/library.npz")["masks"]
    start = next(i for i, e in enumerate(entries) if e["species"] == "Grey Fox")
    sequence = list(tour(masks, start))
    fields, photos = [], []
    for i, flip, mask in sequence:
        fields.append(field(mask))
        image = Image.open(Path("space") / entries[i]["path"]).convert("RGB")
        if flip:
            image = ImageOps.mirror(image)
        photos.append(ImageOps.pad(image, (510, 344), color="#0d201e"))
    out = Path("docs/replay")
    (out / "walk.json").write_text(
        json.dumps([dict(id=entries[i]["id"], mirrored=flip) for i, flip, _ in sequence], indent=2)
    )

    def frames():
        for j, (i, _, _) in enumerate(sequence):
            still = slide(fields[j], photos[j], entries[i], j, len(sequence))
            if j == 0:
                for root in (out, FIG):
                    still.save(root / "walk.jpg", quality=92)
            for _ in range(18):
                yield still
            if j == len(sequence) - 1:
                break
            for k in range(1, 13):
                t = k / 13
                t = t * t * (3 - 2 * t)
                mixed = (1 - t) * fields[j] + t * fields[j + 1]
                photo = Image.blend(photos[j], photos[j + 1], t)
                active = j + int(t > 0.5)
                yield slide(mixed, photo, entries[sequence[active][0]], active, len(sequence))

    video(out / "walk.mp4", frames(), 24)


if __name__ == "__main__":
    main()
