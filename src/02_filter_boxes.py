#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tcm.common import add_common_args, atomic_parquet, load_config, run_dir, seed_all, setup_logging, write_funnel

LOG = logging.getLogger("stage_a")


def record(stages: list, name: str, frame: pd.DataFrame) -> None:
    stages.append({"stage": name, "count": int(len(frame))})


def filter_boxes(df: pd.DataFrame, args, cfg: dict) -> tuple[pd.DataFrame, list]:
    stages = []
    if args.limit and args.limit < len(df):
        df = df.sample(args.limit, random_state=cfg["seed"])
    if args.dataset == "serengeti":
        totals_path = Path(cfg["paths"]["data"]) / "serengeti" / "md_totals.json"
        sample = run_dir(cfg, args.run, args.dataset) / "candidates.parquet"
        if sample.exists():
            record(stages, "prefiltered_candidates", df)
        else:
            totals = json.loads(totals_path.read_text())
            stages.append({"stage": "total_md_images", "count": totals["total_md_images"]})
            stages.append({"stage": "animal_detection", "count": totals["images_with_animal"]})
    else:
        record(stages, "total_frames", df)
    excluded = {x.lower() for x in cfg["datasets"][args.dataset]["excluded_species"]}
    one = df["boxes"].map(len) == 1
    allowed = df["species"].fillna("").map(lambda x: not ({s.lower() for s in str(x).split("|")} & excluded))
    if args.dataset == "serengeti":
        allowed &= (df["n_person"] == 0) & (df["n_vehicle"] == 0)
    df = df[one & allowed].copy()
    record(stages, "single_allowed_box", df)
    min_frac = cfg["stage_a"]["min_box_height_frac"]
    df = df[df.apply(lambda r: float(r.boxes[0][3]) >= min_frac * r.height, axis=1)].copy()
    record(stages, "minimum_box_height", df)
    margin = cfg["stage_a"]["edge_margin_px"]

    def away(row):
        x, y, width, height = map(float, row.boxes[0])
        return x >= margin and y >= margin and x + width <= row.width - margin and y + height <= row.height - margin

    df = df[df.apply(away, axis=1)].copy()
    record(stages, "away_from_edges", df)
    return sample_serengeti(df, stages, args, cfg)


def sample_serengeti(df: pd.DataFrame, stages: list, args, cfg: dict) -> tuple[pd.DataFrame, list]:
    if args.dataset != "serengeti":
        record(stages, "selected", df)
        return df, stages
    sample_cfg = cfg["stage_a"]["serengeti"]
    if sample_cfg["one_frame_per_sequence"]:
        df = df.sample(frac=1, random_state=cfg["seed"]).drop_duplicates("seq_id")
        record(stages, "one_frame_per_sequence", df)
    df = df.groupby("species", group_keys=False).head(sample_cfg["max_per_species"])
    record(stages, "per_species_cap", df)
    if len(df) > sample_cfg["n_sample"]:
        df = df.sample(sample_cfg["n_sample"], random_state=cfg["seed"])
    record(stages, "selected", df)
    return df, stages


def source_path(cfg: dict, run: str, dataset: str) -> Path:
    source = run_dir(cfg, run, dataset) / "frames.parquet"
    if not source.exists():
        source = Path(cfg["paths"]["data"]) / dataset / "frames.parquet"
    if not source.exists():
        raise FileNotFoundError(source)
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    if not args.dataset:
        parser.error("--dataset is required")
    cfg = load_config(args.config)
    setup_logging(cfg)
    seed_all(cfg["seed"])
    out = run_dir(cfg, args.run, args.dataset) / "stageA_selected.parquet"
    if out.exists():
        LOG.info("resume: %s exists", out)
        return
    df, stages = filter_boxes(pd.read_parquet(source_path(cfg, args.run, args.dataset)), args, cfg)
    atomic_parquet(df.reset_index(drop=True), out)
    write_funnel(cfg, args.run, args.dataset, stages, "stageA")
    LOG.info("Stage A selected %d frames", len(df))


if __name__ == "__main__": main()
