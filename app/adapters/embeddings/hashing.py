"""
Deterministic stand-in for the SentenceTransformer model (plan step 0.4).

Used only in tests (plan step 0.4; moved here in step 2.2). Each text becomes a bag of hashed word and character
trigram features, L2-normalised, so similar strings get similar vectors and
results are identical on every machine and every run.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

_DIMENSIONS = 256


def _features(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    features = [f"w:{word}" for word in words]
    for word in words:
        padded = f"#{word}#"
        features.extend(f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))
    return features


def _bucket(feature: str) -> int:
    digest = hashlib.md5(feature.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % _DIMENSIONS


class HashingEmbedder:
    """Implements the subset of ``SentenceTransformer.encode`` the app uses."""

    def encode(
        self,
        sentences,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
        show_progress_bar: bool = False,
        **_ignored,
    ) -> np.ndarray:
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)
        matrix = np.zeros((len(texts), _DIMENSIONS), dtype=np.float32)

        for row, text in enumerate(texts):
            for feature in _features(text):
                matrix[row, _bucket(feature)] += 1.0

        if normalize_embeddings:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix = matrix / norms

        return matrix[0] if single else matrix

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.encode(list(texts), normalize_embeddings=True)

    def warm_up(self) -> None:
        return None
