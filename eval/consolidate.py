"""Select real photographs, retaining every descriptor needed by the original app."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tcm.common import atomic_json, atomic_npy, atomic_parquet, load_config
from tcm.database import OutlineDatabase


def similarities(masks):
    """Exact mirrored IoU for the replay subset. Memory is quadratic in library size."""
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    mirror = masks[:, :, ::-1].reshape(flat.shape).astype(np.float32)
    area = flat.sum(1)
    inter = np.maximum(flat @ flat.T, flat @ mirror.T)
    return inter / np.maximum(area[:, None] + area - inter, 1)


def groups(scores, quality, threshold):
    # Greedy stars avoid merging two distant silhouettes along a chain of neighbours.
    available = np.ones(len(scores), bool)
    clusters = {}
    for i in np.argsort(-np.asarray(quality), kind="stable"):
        if available[i]:
            members = np.flatnonzero(available & (scores[i] >= threshold))
            clusters[int(i)] = members.tolist()
            available[members] = False
    return clusters


def medoids(scores, k):
    """Farthest-first initialisation, then alternate assignment and exact cluster medoids."""
    if not 1 <= k <= len(scores):
        raise ValueError(f"Choose K from 1 to {len(scores)}")
    ids = [int(scores.mean(axis=0).argmax())]
    best = scores[ids[0]].copy()
    while len(ids) < k:
        best[ids] = np.inf
        ids.append(int(best.argmin()))
        best = np.maximum(best, scores[ids[-1]])
    for _ in range(30):
        assignment = scores[:, ids].argmax(axis=1)
        assignment[ids] = np.arange(k)
        new = []
        for j in range(k):
            members = np.flatnonzero(assignment == j)
            new.append(int(members[scores[np.ix_(members, members)].sum(1).argmax()]))
        if new == ids:
            break
        ids = new
    return np.array(ids)


def write_run(db, ids, name, details):
    if not name or "/" in name or name in (".", "..", db.run, "full", "shadows"):
        raise ValueError("Choose a new output name")
    root = Path(db.cfg["paths"]["data"]) / "runs" / name
    if root.exists() and not (root / "selection.json").exists():
        raise ValueError(f"Refusing to replace an unrelated run at {root}")
    ids = np.sort(ids)
    atomic_json(dict(details, source=db.run, indices=ids.tolist()), root / "selection.json")
    for dataset in db.datasets:
        out = root / dataset / "outlines"
        selected = ids[db.meta.iloc[ids].dataset.to_numpy() == dataset]
        atomic_parquet(db.meta.iloc[selected], out / "meta.parquet")
        for key, values in db.arrays.items():
            atomic_npy(values[selected], out / f"{key}.npy")


def build(db, threshold=0.82, sizes=(12, 25, 50, 100)):
    if not 0 < threshold <= 1:
        raise ValueError("Expected 0 < threshold <= 1")
    sim = similarities(db.arrays["masks"])
    clusters = groups(sim, db.meta.p_clean, threshold)
    ids = np.array(list(clusters))
    cut = sim[np.ix_(ids, ids)]
    details = dict(
        quality_pass=len(db.meta),
        threshold=threshold,
        groups=clusters,
        removed_duplicates=len(sim) - len(ids),
        representatives=len(ids),
    )
    source = Path(db.cfg["paths"]["data"]) / "runs" / db.run
    files = [source / name / "quality.parquet" for name in db.meta.dataset.unique()]
    if files and all(path.is_file() for path in files):
        total = sum(int((pd.read_parquet(path, columns=["mask_area"]).mask_area > 0).sum()) for path in files)
        details.update(searchable_raw=total, removed_quality=total - len(db.meta))
    write_run(db, ids, "dedup", dict(details, k=None, removed_by_k=0))
    for k in sizes:
        chosen = ids[medoids(cut, k)]
        write_run(db, chosen, f"mirror{k}", dict(details, k=k, removed_by_k=len(ids) - k))
    return clusters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="replay")
    parser.add_argument("--threshold", type=float, default=0.82)
    parser.add_argument("--k", type=int, nargs="+", default=[12, 25, 50, 100])
    args = parser.parse_args()
    database = OutlineDatabase(load_config("config.yaml"), args.run)
    clusters = build(database, args.threshold, args.k)
    print(f"{len(database.meta)} filtered → {len(clusters)} distinct → {args.k}")
