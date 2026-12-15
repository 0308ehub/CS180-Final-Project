#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from tcm.common import add_common_args, atomic_json, atomic_npy, atomic_parquet
from tcm.common import device_name, load_config, result_dir, run_dir
from tcm.common import seed_all, setup_logging, write_funnel
from tcm.quality import shape_features
from tcm.quality_classifier import SHAPE_COLUMNS, combine_features
from tcm.quality_classifier import labeled_feature_matrix, train_and_report

LOG = logging.getLogger("quality")
RULE_FEATURES = "features/rule_features.parquet"


def cache_rule_features(df: pd.DataFrame, path: Path, cfg: dict) -> pd.DataFrame:
    if path.exists():
        cached = pd.read_parquet(path)
    else:
        cached = pd.DataFrame(columns=["frame_id", *SHAPE_COLUMNS])
    done = set(cached.frame_id.astype(str))
    rows = []
    for row in df.itertuples(index=False):
        if str(row.frame_id) in done:
            continue
        mask = np.asarray(Image.open(row.mask_path).convert("L")) > 0
        values = shape_features(mask, row.box_xywh, cfg)
        rows.append({"frame_id": str(row.frame_id), "sam_score": row.sam_score, **values})
    if rows:
        cached = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
        atomic_parquet(cached, path)
    return cached


def cache_dino_features(records: pd.DataFrame, cache: Path, cfg: dict) -> np.ndarray:
    cache.mkdir(parents=True, exist_ok=True)
    missing = [row for row in records.itertuples() if not (cache / f"{row.frame_id}.npy").exists()]
    if missing:
        embed_missing(missing, cache, cfg)
    return np.stack([np.load(cache / f"{frame_id}.npy") for frame_id in records.frame_id])


def embed_missing(rows: list, cache: Path, cfg: dict) -> None:
    from transformers import AutoImageProcessor, AutoModel

    model_id = cfg["descriptors"]["dino_model"]
    device = device_name()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    batch_size = cfg["descriptors"]["dino_batch_size"]
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        images = [crop_image(row) for row in batch]
        inputs = processor(images=images, return_tensors="pt")
        moved = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            vectors = model(**moved).last_hidden_state[:, 0].cpu().numpy()
        for row, vector in zip(batch, vectors):
            atomic_npy(vector.astype(np.float32), cache / f"{row.frame_id}.npy")


def crop_image(row) -> Image.Image:
    image = Image.open(row.image_path).convert("RGB")
    x, y, width, height = map(int, row.box_xywh)
    return image.crop((x, y, x + width, y + height))


def load_pooled_sources(cfg: dict, run: str) -> tuple[dict, dict]:
    tables = {}
    vectors = {}
    run_root = Path(cfg["paths"]["data"]) / "runs" / run
    for root in run_root.iterdir() if run_root.exists() else []:
        path = root / RULE_FEATURES
        if not path.exists():
            continue
        table = pd.read_parquet(path)
        tables[root.name] = table
        for frame_id in table.frame_id.astype(str):
            vector_path = root / "features" / "dino_rgb" / f"{frame_id}.npy"
            if vector_path.exists():
                vectors[(root.name, frame_id)] = np.load(vector_path)
    return tables, vectors


def pooled_classifier(cfg: dict, run: str):
    labels_path = Path(cfg["paths"]["labels"])
    if not labels_path.exists():
        LOG.info("learned filter skipped: labels file missing")
        return None
    labels = pd.read_csv(labels_path)
    labels = labels[labels.label.isin(["clean", "bad"])]
    labels = labels.drop_duplicates(["dataset", "frame_id"], keep="last")
    tables, vectors = load_pooled_sources(cfg, run)
    feature_set = cfg["quality"]["classifier_features"]
    features, targets, datasets, skipped = labeled_feature_matrix(labels, tables, vectors, feature_set)
    minimum = cfg["quality"]["min_labels_to_train"]
    if len(targets) < minimum or len(set(targets)) < 2 or np.bincount(targets).min() < 2:
        LOG.info("learned filter skipped: %d usable labels, %d missing features", len(targets), skipped)
        return None
    model, report = train_and_report(features, targets, datasets, skipped, cfg)
    atomic_json(report, result_dir(cfg, run) / "quality_classifier.json")
    model_path = result_dir(cfg, run) / "quality_classifier.joblib"
    temporary = model_path.with_suffix(".joblib.tmp")
    joblib.dump(model, temporary)
    temporary.replace(model_path)
    return model


def add_rule_results(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list]:
    quality = cfg["quality"]
    df["pass_largest_cc"] = df.largest_cc_frac >= quality["largest_cc_frac"]
    df["pass_fill"] = df.fill_frac.between(quality["fill_min"], quality["fill_max"])
    df["pass_sam_score"] = df.sam_score >= quality["sam_score_min"]
    df["pass_solidity"] = df.solidity >= quality["solidity_min"]
    df["pass_flat_bottom"] = df.flat_bottom_score < quality["flat_bottom_coverage"]
    df["pass_straight_edge"] = df.straight_edge_score < quality["straight_edge_max"]
    flags = [(name.removeprefix("pass_"), name) for name in df.columns if name.startswith("pass_")]
    df["reject_reason"] = df.apply(lambda row: next((name for name, flag in flags if not row[flag]), ""), axis=1)
    return df, flags


def write_results(df: pd.DataFrame, flags: list, cfg: dict, run: str, dataset: str) -> None:
    stages = []
    current = np.ones(len(df), dtype=bool)
    for name, flag in flags:
        current &= df[flag].to_numpy()
        stages.append({"stage": f"quality_{name}", "count": int(current.sum())})
    stages.append({"stage": "quality_classifier", "count": int(df.keep.sum())})
    atomic_parquet(df, run_dir(cfg, run, dataset) / "quality.parquet")
    write_funnel(cfg, run, dataset, stages, "quality")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", type=Path, help="Reuse a trusted fitted joblib classifier instead of refitting")
    add_common_args(parser)
    args = parser.parse_args()
    if not args.dataset:
        parser.error("--dataset is required")
    cfg = load_config(args.config)
    setup_logging(cfg)
    seed_all(cfg["seed"])
    root = run_dir(cfg, args.run, args.dataset)
    masks = pd.read_parquet(root / "masks.parquet")
    selected = pd.read_parquet(root / "stageA_selected.parquet")
    df = masks.merge(selected, on="frame_id", how="left", suffixes=("", "_frame"))
    rules = cache_rule_features(df, root / RULE_FEATURES, cfg)
    df = df.merge(rules, on="frame_id", how="left", suffixes=("", "_feature"))
    df, flags = add_rule_results(df, cfg)
    dino = cache_dino_features(df, root / "features" / "dino_rgb", cfg)
    shape = df[SHAPE_COLUMNS].to_numpy(dtype=np.float32)
    features = combine_features(dino, shape, cfg["quality"]["classifier_features"])
    model = joblib.load(args.classifier) if args.classifier else pooled_classifier(cfg, args.run)
    df["p_clean"] = np.nan if model is None else model.predict_proba(features)[:, 1]
    rules_pass = df[[flag for _, flag in flags]].all(axis=1)
    threshold = cfg["quality"]["classifier_prob_threshold"]
    df["keep"] = rules_pass & (df.p_clean.isna() | (df.p_clean >= threshold))
    write_results(df, flags, cfg, args.run, args.dataset)
    LOG.info("quality kept %d/%d", df.keep.sum(), len(df))


if __name__ == "__main__":
    main()
