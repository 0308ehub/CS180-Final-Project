from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from tcm.common import load_config
from tcm.database import OutlineDatabase
from tcm.descriptors import normalize_mask
from tcm.dino import DinoEmbedder
from tcm.person import person_mask
from tcm.render import overlay_outline


@lru_cache(maxsize=4)
def _resources(config_path: str, run: str):
    cfg = load_config(config_path)
    database = OutlineDatabase(cfg, run)
    return cfg, database, DinoEmbedder(cfg)


@lru_cache(maxsize=8)
def _photo_loader(cache_size: int):
    @lru_cache(maxsize=cache_size)
    def load(path: str, max_side: int | None) -> tuple[np.ndarray, float]:
        image = Image.open(path).convert("RGB")
        scale = 1.0
        if max_side and max(image.size) > max_side:
            scale = max_side / max(image.size)
            size = tuple(max(1, round(value * scale)) for value in image.size)
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image), scale

    return load


def _render_matches(matches, normalized: np.ndarray, cfg: dict, max_side: int | None) -> list[dict]:
    rendered = []
    loader = _photo_loader(cfg["render"]["photo_cache_size"])
    for match in matches:
        meta = match.meta
        photo, scale = loader(meta["image_path"], max_side)
        box = np.asarray(meta["box_xywh"], dtype=float) * scale
        style = cfg["render"]
        overlay = overlay_outline(photo, normalized, box, match.mirrored,
                                  tuple(style["outline_color"]), style["fill_alpha"], style["contour_width"])
        rendered.append({"index": match.index, "score": match.similarity,
                         "mirrored": match.mirrored, "meta": meta, "image": np.asarray(overlay)})
    return rendered


def match_image(
    rgb_array: np.ndarray,
    kind: str,
    run: str | None = None,
    config_path: str = "config.yaml",
    person_method: str | None = None,
    render_max_side: int | None = None,
) -> dict:
    cfg = load_config(config_path)
    active_run = run or cfg["app"]["run"]
    cfg, database, embedder = _resources(config_path, active_run)
    if person_method is None:
        raw_mask, method = person_mask(np.asarray(rgb_array), cfg)
    else:
        raw_mask, method = person_mask(np.asarray(rgb_array), cfg, person_method)
    ncfg = cfg["normalization"]
    normalized = normalize_mask(raw_mask, ncfg["size"], ncfg["crop_pad"], ncfg["binary_threshold"])
    query = database.query_descriptor(normalized, kind, embedder)
    matches = database.search_descriptor(query, kind, cfg["app"]["top_k"])
    rendered = _render_matches(matches, normalized, cfg, render_max_side)
    return {
        "mask": normalized,
        "raw_mask": raw_mask,
        "method": method,
        "kind": kind,
        "matches": rendered,
        "query_descriptor": query,
    }


def caption(match: dict) -> str:
    meta = match["meta"]
    location = meta.get("location") or "not available"
    timestamp = meta.get("datetime") or "not available"
    return (
        f"{meta.get('species', 'unknown')} · {meta.get('dataset', 'unknown')} · "
        f"location: {location} · time: {timestamp} · score: {match['score']:.3f} · "
        f"mirrored: {match['mirrored']}"
    )


def score_result_index(result: dict, index: int, run: str, config_path: str) -> float:
    _, database, _ = _resources(config_path, run)
    return database.score_descriptor(result["query_descriptor"], result["kind"], index)
