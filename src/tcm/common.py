from __future__ import annotations

import json
import logging
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_logging(cfg: dict) -> None:
    logging.basicConfig(level=cfg["logging"]["level"], format=cfg["logging"]["format"])


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_dir(cfg: dict, run: str, dataset: str) -> Path:
    return Path(cfg["paths"]["data"]) / "runs" / run / dataset


def result_dir(cfg: dict, run: str) -> Path:
    return Path(cfg["paths"]["results"]) / run


def atomic_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=True)
    os.replace(tmp, path)


def atomic_npy(value: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as handle:
        np.save(handle, value)
        name = handle.name
    os.replace(name, path)


def write_funnel(cfg: dict, run: str, dataset: str, stages: list[dict], stage: str = "") -> None:
    out = result_dir(cfg, run)
    name = f"funnel_{dataset}{'_' + stage if stage else ''}.json"
    atomic_json(stages, out / name)
    if stage:
        merged = out / f"funnel_{dataset}.json"
        old = json.loads(merged.read_text()) if merged.exists() else []
        names = {x["stage"] for x in stages}
        atomic_json([x for x in old if x["stage"] not in names] + stages, merged)


def add_common_args(parser, include_max_md: bool = False) -> None:
    parser.add_argument("--dataset", choices=["ena24", "serengeti"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run", default="full")
    parser.add_argument("--config", default="config.yaml")
    if include_max_md:
        parser.add_argument("--max-md-images", type=int)


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.seconds = time.perf_counter() - self.start
