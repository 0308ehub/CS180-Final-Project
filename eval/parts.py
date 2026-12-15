"""One exploratory tiebreak. Compare deep concavities within .02 IoU of the leader."""

import json
import cv2
import numpy as np
import pandas as pd
from PIL import ImageDraw

from replay import OUT, scores, masks_for, read_clip, load_config, normalize
from panels import FIG, grid, tile, silhouette


def valleys(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 4:
        return []
    hull = cv2.convexHull(contour, returnPoints=False)
    # Use unique contour indices in boundary order for self-touching shapes.
    defects = cv2.convexityDefects(contour, np.unique(hull))
    if defects is None:
        return []
    return [
        tuple(map(int, contour.reshape(-1, 2)[far]))
        for _, _, far, depth in defects.reshape(-1, 4)
        if depth >= 8 * 256
    ]


def marked(mask, label):
    img = silhouette(mask)
    draw = ImageDraw.Draw(img)
    points = valleys(mask)
    for x, y in points:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#ff642d")
    return tile(img, 210, 208, f"{label}  /  {len(points)}")


def main():
    info = json.loads((OUT / "holds.json").read_text())
    cfg = load_config("config.yaml")
    frames, _ = read_clip(info["clip"])
    hands = masks_for(info["clip"], frames, cfg)[:, -1]
    queries = np.stack([normalize(m, cfg) for m in hands])
    masks = np.load("space/library.npz")["masks"]
    matrix = scores(queries, masks)
    counts = np.array([len(valleys(m)) for m in masks])
    base = pd.read_csv(OUT / "row5.csv")
    assert np.array_equal(matrix.argmax(1), base["index"])
    chosen = []
    for q, row in zip(queries, matrix):
        ids = np.flatnonzero(row >= row.max() - 0.02)
        distance = abs(counts[ids] - len(valleys(q)))
        chosen.append(ids[np.lexsort((-row[ids], distance))[0]])
    base["alternative"] = chosen
    base["alternative_iou"] = matrix[np.arange(len(chosen)), chosen]
    base["valleys"] = [len(valleys(q)) for q in queries]
    base["original_valleys"] = counts[base["index"]]
    base["alternative_valleys"] = counts[chosen]
    base.to_csv(OUT / "parts.csv", index=False)
    changed = base[base.hold & (base.alternative != base["index"])]
    switches = sum(int(np.count_nonzero(np.diff(chosen[a : b + 1]))) for a, b in info["inclusive"])
    print("changes", len(changed), "switches", switches, "shown", base[base.hold].alternative_iou.mean())
    examples = changed.drop_duplicates(["index", "alternative"]).head(4)
    images = []
    for f, r in examples.iterrows():
        images.append(marked(queries[f], f"Frame {f}"))
        for j, label in [(r["index"], "IoU"), (r.alternative, "Valleys")]:
            m = masks[j]
            if (queries[f] & m[:, ::-1]).sum() > (queries[f] & m).sum():
                m = m[:, ::-1].copy()
            images.append(marked(m, label))
    if images:
        for path in (OUT, FIG):
            grid(images, 3).save(path / "parts.png")


if __name__ == "__main__":
    main()
