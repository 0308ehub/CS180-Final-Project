from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tcm.descriptors import hu_descriptor, similarity

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    index: int
    similarity: float
    mirrored: bool
    meta: dict


class OutlineDatabase:
    def __init__(self, cfg: dict, run: str, datasets: list[str] | None = None) -> None:
        self.cfg = cfg
        self.run = run
        self.datasets = datasets or list(cfg["app"]["datasets"])
        self.meta, self.arrays = self._load()
        self._packed_masks = {
            name: np.packbits(self.arrays[name].reshape(len(self.meta), -1), axis=1)
            for name in ("masks", "masks_mirror")
        }
        self._mask_areas = {
            name: self.arrays[name].sum(axis=(-2, -1), dtype=np.int32)
            for name in ("masks", "masks_mirror")
        }
        combined_hu = np.concatenate([self.arrays["hu"], self.arrays["hu_mirror"]])
        eps = cfg["descriptors"]["hu_epsilon"]
        std = combined_hu.std(axis=0)
        self.hu_stats = {
            "mean": combined_hu.mean(axis=0),
            "std": np.where(std > eps, std, 1.0),
        }

    def _load(self) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        roots = []
        for dataset in self.datasets:
            root = Path(self.cfg["paths"]["data"]) / "runs" / self.run / dataset / "outlines"
            if not (root / "meta.parquet").exists():
                LOG.info("skipping missing outline dataset: %s", dataset)
                continue
            roots.append(root)
        if not roots:
            raise FileNotFoundError(f"no outline datasets found for run {self.run!r}")
        meta = pd.concat([pd.read_parquet(root / "meta.parquet") for root in roots], ignore_index=True)
        names = ["masks", "masks_mirror", "hu", "hu_mirror", "dino", "dino_mirror"]
        arrays = {
            name: np.concatenate([np.load(root / f"{name}.npy") for root in roots])
            for name in names
        }
        return meta, arrays

    def search_descriptor(self, query: np.ndarray, kind: str, k: int = 3) -> list[SearchResult]:
        array_name = "masks" if kind == "iou" else kind
        normal = self._similarities(query, array_name, kind)
        mirror = self._similarities(query, f"{array_name}_mirror", kind)
        use_mirror = mirror > normal
        scores = np.maximum(normal, mirror)
        count = min(k, len(scores))
        if count == 0:
            return []
        indices = np.argpartition(scores, -count)[-count:]
        indices = indices[np.argsort(scores[indices], kind="stable")[::-1]]
        return [
            SearchResult(int(index), float(scores[index]), bool(use_mirror[index]), self.meta.iloc[index].to_dict())
            for index in indices
        ]

    def _similarities(self, query: np.ndarray, name: str, kind: str) -> np.ndarray:
        if kind != "iou":
            return similarity(query, self.arrays[name], kind, self.hu_stats)
        if not hasattr(self, "_packed_masks"):
            self._packed_masks = {}
            self._mask_areas = {}
        if name not in self._packed_masks:
            masks = self.arrays[name]
            self._packed_masks[name] = np.packbits(masks.reshape(len(masks), -1), axis=1)
            self._mask_areas[name] = masks.sum(axis=(-2, -1), dtype=np.int32)
        packed_query = np.packbits(np.asarray(query, dtype=np.uint8).ravel())
        intersection = np.bitwise_count(self._packed_masks[name] & packed_query).sum(axis=1)
        query_area = int(np.asarray(query, dtype=bool).sum())
        union = self._mask_areas[name] + query_area - intersection
        return np.divide(intersection, union, out=np.zeros(len(union), dtype=float), where=union > 0)

    def score_descriptor(self, query: np.ndarray, kind: str, index: int) -> float:
        array_name = "masks" if kind == "iou" else kind
        normal = self._similarities(query, array_name, kind)[index]
        mirror = self._similarities(query, f"{array_name}_mirror", kind)[index]
        return float(max(normal, mirror))

    def search(self, query_mask_128: np.ndarray, kind: str, k: int = 3, embedder=None) -> list[SearchResult]:
        query = self.query_descriptor(query_mask_128, kind, embedder)
        return self.search_descriptor(query, kind, k)

    def query_descriptor(self, query_mask_128: np.ndarray, kind: str, embedder=None) -> np.ndarray:
        if kind == "iou":
            return query_mask_128
        elif kind == "hu":
            return hu_descriptor(query_mask_128, self.cfg["descriptors"]["hu_epsilon"])
        elif kind == "dino":
            if embedder is None:
                from tcm.dino import DinoEmbedder

                embedder = DinoEmbedder(self.cfg)
            return embedder.embed(query_mask_128)[0]
        raise ValueError(f"unknown descriptor kind: {kind}")
