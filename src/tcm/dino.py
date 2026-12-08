from __future__ import annotations

import numpy as np
import torch

from tcm.common import device_name
from tcm.descriptors import silhouette_rgb


class DinoEmbedder:
    """Lazily load DINOv2 once and reproduce stage 05 silhouette embeddings."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.device = device_name()
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        model_id = self.cfg["descriptors"]["dino_model"]
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def embed(self, masks: np.ndarray) -> np.ndarray:
        self._load()
        values = np.asarray(masks)
        if values.ndim == 2:
            values = values[None]
        size = self.cfg["descriptors"]["input_size"]
        images = [silhouette_rgb(mask, size) for mask in values]
        inputs = self._processor(images=images, return_tensors="pt")
        moved = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            vectors = self._model(**moved).last_hidden_state[:, 0].cpu().numpy()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        eps = np.finfo(np.float32).eps
        return (vectors / np.maximum(norms, eps)).astype(np.float32)
