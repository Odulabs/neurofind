from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class TextEncoder(Protocol):
    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        ...


class FastEmbedEncoder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        logger.info("Loading ONNX embedding model: %s", model_name)
        self._model = TextEmbedding(model_name=model_name)

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        gen = (
            self._model.query_embed(texts)
            if is_query
            else self._model.passage_embed(texts)
        )
        arr = np.asarray(list(gen), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)