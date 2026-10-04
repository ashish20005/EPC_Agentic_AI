"""
Real embedding adapter: a SentenceTransformer model (plan step 2.2).

The model is loaded on first use, never on import. The encode options are
exactly the ones value retrieval always used.
"""

from __future__ import annotations

import threading

import numpy as np

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._get_model().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def warm_up(self) -> None:
        # One minimal inference initialises the tokenizer / Torch path, so the
        # first real retrieval does not pay that cold-start cost.
        self.embed(["value retrieval warmup"])
