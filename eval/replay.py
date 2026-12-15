"""Run from repository root after the sample and shadows builds. Requires ffmpeg."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from app import stabilize_matches
from consolidate import build
from hands import METHODS, masks_for, read_clip
from tcm.common import atomic_json, load_config, seed_all
from tcm.database import OutlineDatabase
from tcm.descriptors import normalize_mask

OUT = Path("docs/replay")
SIZES = (12, 25, 50, 100)


def normalize(mask, cfg):
    n = cfg["normalization"]
    return normalize_mask(mask, n["size"], n["crop_pad"], n["binary_threshold"])


def raw_library(cfg, run):
    records = pd.concat(
        [
            pd.read_parquet(Path(cfg["paths"]["data"]) / "runs" / run / dataset / "quality.parquet")
            for dataset in cfg["app"]["datasets"]
        ],
        ignore_index=True,
    )
    records = records[records.mask_area > 0].reset_index(drop=True)
    print(f"Searchable raw masks: {len(records)}", flush=True)
    masks = np.stack([normalize(np.asarray(Image.open(path)), cfg) for path in records.mask_path])
    return records.rename(columns={"crop_xyxy": "mask_crop_xyxy"}), masks


def holds(masks, fps, threshold=0.80):
    a, b = masks[:-1].astype(bool), masks[1:].astype(bool)
    overlaps = (a & b).sum((1, 2)) / np.maximum((a | b).sum((1, 2)), 1)
    breaks = np.flatnonzero(overlaps < threshold) + 1
    return [(int(w[0]), int(w[-1])) for w in np.split(np.arange(len(masks)), breaks) if len(w) >= fps]


def scores(queries, masks):
    q = queries.reshape(len(queries), -1).astype(np.float32)
    m = masks.reshape(len(masks), -1).astype(np.float32)
    inter = np.maximum(q @ m.T, queries[:, :, ::-1].reshape(q.shape).astype(np.float32) @ m.T)
    return inter / np.maximum(q.sum(1)[:, None] + m.sum(1) - inter, 1)


def evaluate(matrix, windows, gain=0):
    ranks = np.argsort(-matrix, axis=1, kind="stable")[:, :3]
    choices, previous = [], None
    for row, indices in zip(matrix, ranks):
        if not row[indices[0]]:
            previous = None
            choices.append(-1)
            continue
        hits = [dict(index=int(i), score=float(row[i])) for i in indices]
        previous = stabilize_matches(hits, previous, gain)[0]["index"] if gain else hits[0]["index"]
        choices.append(previous)
    held = np.zeros(len(choices), bool)
    comparisons = np.zeros_like(held)
    for a, b in windows:
        held[a : b + 1] = True
        comparisons[a + 1 : b + 1] = True
    winner = np.array(choices)
    valid = winner >= 0
    selected = valid & held
    comparisons &= valid & np.roll(valid, 1)
    idx = np.arange(len(choices))
    top = matrix[idx, ranks[:, 0]]
    gap = top - matrix[idx, ranks[:, 1]] if ranks.shape[1] > 1 else top
    shown = matrix[idx, winner]

    def avg(values):
        return round(float(values[selected].mean()), 5) if selected.any() else None

    metrics = dict(
        size=matrix.shape[1],
        returned=int(valid.sum()),
        held=int(selected.sum()),
        pairs=int(comparisons.sum()),
        switches=int(((winner != np.roll(winner, 1)) & comparisons).sum()),
        top_iou=avg(top),
        shown_iou=avg(shown),
        gap=avg(gap),
    )
    ranks = np.pad(ranks, ((0, 0), (0, 3 - ranks.shape[1])), constant_values=-1)
    ranks[~valid] = -1
    return metrics, pd.DataFrame(
        dict(
            frame=idx,
            hold=held,
            index=winner,
            shown=shown,
            top=top,
            gap=gap,
            first=ranks[:, 0],
            second=ranks[:, 1],
            third=ranks[:, 2],
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=Path("control/hands.mp4"))
    parser.add_argument("--run", default="replay")
    parser.add_argument("--k", type=int, choices=SIZES, default=50)
    args = parser.parse_args()
    cfg = load_config("config.yaml")
    seed_all(cfg["seed"])
    OUT.mkdir(exist_ok=True, parents=True)
    frames, fps = read_clip(args.clip)
    masks = masks_for(args.clip, frames, cfg)
    windows = holds(masks[:, -1], fps)
    atomic_json(
        dict(
            clip=str(args.clip), frames=len(frames), fps=fps, inclusive=windows, iou_threshold=0.80, k=args.k
        ),
        OUT / "holds.json",
    )
    if not windows:
        raise ValueError("No one-second holds. Inspect the clip before interpreting switch counts.")
    queries = np.array(
        [
            [normalize(m, cfg) if m.any() else np.zeros((128, 128), np.uint8) for m in method]
            for method in masks.transpose(1, 0, 2, 3)
        ]
    )
    db = OutlineDatabase(cfg, args.run)
    clusters = build(db, sizes=SIZES)
    raw = raw_library(cfg, args.run)
    path = Path(cfg["paths"]["data"]) / "runs" / f"mirror{args.k}" / "selection.json"
    atomic_json(json.loads(path.read_text()), OUT / "selection.json")
    db.meta[["dataset", "frame_id", "species", "p_clean"]].to_csv(OUT / "candidates.csv", index_label="index")
    libraries = {"Raw": raw}
    for name, run in [
        ("Filtered", args.run),
        ("Four", "shadows"),
        ("Distinct", "dedup"),
        *((f"K{k}", f"mirror{k}") for k in SIZES),
    ]:
        library = OutlineDatabase(cfg, run)
        libraries[name] = library.meta, library.arrays["masks"]
    detection = []
    for method, query in zip(METHODS, queries):
        metric, series = evaluate(scores(query, db.arrays["masks"]), windows)
        detection.append(dict(method=method, **metric))
        series.to_csv(OUT / f"hand-{method.replace(' ', '-')}.csv", index=False)
    pd.DataFrame(detection).to_csv(OUT / "detection.csv", index=False)
    rows = [
        ("Raw", 0),
        ("Filtered", 0),
        ("Filtered", -1),
        ("Four", -1),
        ("Distinct", -1),
        (f"K{args.k}", -1),
        (f"K{args.k}", -1),
    ]
    rows += [(f"K{k}", -1) for k in SIZES if k != args.k]
    metrics, series = [], []
    for i, (name, method) in enumerate(rows):
        meta, animals = libraries[name]
        gain = cfg["app"]["live"]["min_score_gain"] if i == 6 else 0
        result, trace = evaluate(scores(queries[method], animals), windows, gain)
        trace["mirrored"] = [
            bool(j >= 0 and (q & animals[j, :, ::-1]).sum() > (q & animals[j]).sum())
            for q, j in zip(queries[method], trace["index"])
        ]
        trace["id"] = [meta.iloc[j].frame_id if j >= 0 else "" for j in trace["index"]]
        trace["species"] = [meta.iloc[j].species if j >= 0 else "" for j in trace["index"]]
        if name == "Raw":
            rejected = np.array([j >= 0 and not meta.iloc[j].keep for j in trace["index"]])
            trace["rejected"] = rejected
            result["rejected"] = int(rejected.sum())
            result["held_rejected"] = int((rejected & trace.hold).sum())
        trace.to_csv(OUT / f"row{i}.csv", index=False)
        metrics.append(dict(row=i, library=name, mask=METHODS[method], gain=gain, **result))
        series.append(trace)
    table = pd.DataFrame(metrics)
    table.to_csv(OUT / "metrics.csv", index=False)
    print(windows, table.to_string(index=False), sep="\n", flush=True)
    from panels import render

    render(OUT, frames, fps, masks, queries, windows, rows, libraries, series, table, clusters, cfg)


if __name__ == "__main__":
    main()
