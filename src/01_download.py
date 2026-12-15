#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import urllib.request

import requests
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from tcm.common import atomic_json, atomic_parquet, load_config, run_dir, seed_all, setup_logging

LOG = logging.getLogger("download")


def fetch(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    LOG.info("downloading %s", url)
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)


def ena_files(cfg: dict) -> list[Path]:
    base = Path(cfg["paths"]["data"]) / "ena24" / "hf"
    out = [base / cfg["datasets"]["ena24"]["hf_pattern"].format(index=i) for i in range(10)]
    missing = [p for p in out if not p.exists()]
    if missing:
        from huggingface_hub import hf_hub_download
        for path in missing:
            hf_hub_download(cfg["datasets"]["ena24"]["hf_repo"], filename=str(path.relative_to(base)),
                            repo_type="dataset", local_dir=base)
    return out


def ena24(args, cfg: dict) -> None:
    out = run_dir(cfg, args.run, "ena24") / "frames.parquet"
    if out.exists():
        LOG.info("resume: %s exists", out)
        return
    files, refs = ena_files(cfg), []
    for shard_i, path in enumerate(files):
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            ids = pf.read_row_group(rg, columns=["image_id"])["image_id"].to_pylist()
            refs.extend((shard_i, rg, row_i, int(image_id)) for row_i, image_id in enumerate(ids))
    if args.limit and args.limit < len(refs):
        import numpy as np
        idx = np.random.default_rng(cfg["seed"]).choice(len(refs), args.limit, replace=False)
        refs = [refs[i] for i in sorted(idx)]
    wanted = {(s, r): [] for s, r, _, _ in refs}
    for s, r, i, image_id in refs: wanted[(s, r)].append((i, image_id))
    categories = cfg["datasets"]["ena24"]["categories"]
    image_root = Path(cfg["paths"]["data"]) / "ena24" / "images"
    rows = []
    for (s, rg), entries in wanted.items():
        table = pq.ParquetFile(files[s]).read_row_group(rg)
        for i, image_id in entries:
            row = table.slice(i, 1).to_pylist()[0]
            path = image_root / f"{image_id}.jpg"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".jpg.tmp")
                tmp.write_bytes(row["image"]["bytes"])
                os.replace(tmp, path)
            obj = row["objects"] or {}
            boxes = obj.get("bbox") or []
            names = [categories[x] for x in (obj.get("category") or [])]
            rows.append({"frame_id": str(image_id), "dataset": "ena24", "image_path": str(path),
                         "width": row["width"], "height": row["height"], "boxes": boxes,
                         "box_species": names, "species": "|".join(dict.fromkeys(names)),
                         "location": None, "datetime": None, "seq_id": None,
                         "n_person": 0, "n_vehicle": 0})
    atomic_parquet(pd.DataFrame(rows), out)
    if args.run == "full" and not args.limit:
        atomic_parquet(pd.DataFrame(rows), Path(cfg["paths"]["data"]) / "ena24" / "frames.parquet")
    LOG.info("wrote %d ENA24 frames", len(rows))


def md_meta(args, cfg: dict) -> None:
    try: import ijson
    except ImportError as exc: raise RuntimeError("ijson is required: install from requirements.txt") from exc
    root = Path(cfg["paths"]["data"]) / "serengeti" / "meta"
    name = "snapshot-serengeti-2025-03-22-v1000.0.0-redwood_detections.threshold.json.zip"
    zpath = root / name
    fetch(cfg["datasets"]["serengeti"]["md_url"], zpath)
    if args.max_md_images:
        md_out = run_dir(cfg, args.run, "serengeti") / "md_frames_debug.parquet"
        totals_out = run_dir(cfg, args.run, "serengeti") / "md_totals_debug.json"
    else:
        md_out = Path(cfg["paths"]["data"]) / "serengeti" / "md_frames.parquet"
        totals_out = root.parent / "md_totals.json"
    frames_out = root.parent / "frames.parquet"
    complete = md_out.exists() and totals_out.exists() and (args.max_md_images or frames_out.exists())
    if complete:
        LOG.info("resume: Serengeti metadata outputs already exist")
        return
    rows, total, conf = [], 0, cfg["stage_a"]["md_conf"]
    with zipfile.ZipFile(zpath) as zf, zf.open(zf.namelist()[0]) as stream:
        for item in ijson.items(stream, "images.item"):
            total += 1
            detections = item.get("detections") or []
            animals = [d for d in detections if d.get("category") == "1" and float(d.get("conf", 0)) >= conf]
            if animals:
                rows.append({"file": item["file"], "norm_boxes": [d["bbox"] for d in animals],
                             "box_conf": [float(d["conf"]) for d in animals],
                             "n_person": sum(d.get("category") == "2" and float(d.get("conf", 0)) >= conf for d in detections),
                             "n_vehicle": sum(d.get("category") == "3" and float(d.get("conf", 0)) >= conf for d in detections)})
            if args.max_md_images and total >= args.max_md_images:
                break
    atomic_parquet(pd.DataFrame(rows), md_out)
    atomic_json({"total_md_images": total, "images_with_animal": len(rows)}, totals_out)
    LOG.info("MD stream: %d total, %d animal frames", total, len(rows))
    if args.max_md_images:
        return
    join_seasons(cfg, pd.DataFrame(rows))


def join_seasons(cfg: dict, md: pd.DataFrame) -> None:
    root = Path(cfg["paths"]["data"]) / "serengeti"
    meta = root / "meta"
    by_file = {x["file"]: x for x in md.to_dict("records")}
    joined = []
    for season in range(1, 12):
        path = meta / f"SnapshotSerengetiS{season:02d}.json.zip"
        fetch(cfg["datasets"]["serengeti"]["season_url"].format(season=season), path)
        with zipfile.ZipFile(path) as zf, zf.open(zf.namelist()[0]) as handle: data = json.load(handle)
        cats = {x["id"]: x["name"] for x in data["categories"]}
        seq_species = {}
        for ann in data["annotations"]:
            seq_species.setdefault(ann.get("seq_id"), set()).add(cats.get(ann["category_id"], "unknown"))
        for image in data["images"]:
            key = image["file_name"]
            rec = by_file.get(key) or by_file.get(key.replace("SER_S11/", ""))
            if not rec:
                continue
            w, h = image["width"], image["height"]
            boxes = [[b[0]*w, b[1]*h, b[2]*w, b[3]*h] for b in rec["norm_boxes"]]
            joined.append({"frame_id": image["id"], "dataset": "serengeti", "image_path": str(root/"images"/key),
                           "file": key, "width": w, "height": h, "boxes": boxes,
                           "norm_boxes": rec["norm_boxes"], "box_species": ["animal"]*len(boxes),
                           "species": "|".join(sorted(seq_species.get(image.get("seq_id"), []))),
                           "location": image.get("location"), "datetime": image.get("datetime"),
                           "seq_id": image.get("seq_id"), "n_person": rec["n_person"], "n_vehicle": rec["n_vehicle"]})
    atomic_parquet(pd.DataFrame(joined), root / "frames.parquet")
    LOG.info("Serengeti metadata join rate %.3f (%d/%d)", len(joined)/max(len(md), 1), len(joined), len(md))


def download_one(row: dict, cfg: dict) -> bool:
    path = Path(row["image_path"])
    if path.exists():
        return True
    url = cfg["datasets"]["serengeti"]["image_url"].format(file=row["file"])
    retries = cfg["stage_a"]["serengeti"]["download_retries"]
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content)).convert("RGB")
            cap = cfg["stage_a"]["serengeti"]["save_max_side"]
            if max(image.size) > cap:
                image.thumbnail((cap, cap), Image.Resampling.LANCZOS)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            image.save(tmp, format="JPEG", quality=cfg["stage_a"]["serengeti"]["jpeg_quality"])
            os.replace(tmp, path)
            return True
        except Exception as exc:
            LOG.warning("download attempt %d failed for %s: %s", attempt+1, row["file"], exc)
    return False


def serengeti_images(args, cfg: dict) -> None:
    path = run_dir(cfg, args.run, "serengeti") / "stageA_selected.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    rows = pd.read_parquet(path).to_dict("records")
    failures = 0
    workers = cfg["stage_a"]["serengeti"]["download_workers"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, row, cfg) for row in rows]
        for future in as_completed(futures):
            failures += not future.result()
    LOG.info("Serengeti images: %d succeeded, %d failed", len(rows)-failures, failures)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["ena24", "serengeti-meta", "serengeti-images"]:
        parser_command = sub.add_parser(name)
        parser_command.add_argument("--limit", type=int)
        parser_command.add_argument("--run", default="full")
        parser_command.add_argument("--config", default="config.yaml")
        parser_command.add_argument("--max-md-images", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg)
    seed_all(cfg["seed"])
    {"ena24": ena24, "serengeti-meta": md_meta, "serengeti-images": serengeti_images}[args.command](args, cfg)


if __name__ == "__main__": main()
