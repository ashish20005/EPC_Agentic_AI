"""
The embedding port (plan step 2.2).

Value retrieval needs sentence embeddings to compare question phrases with
database values. It depends on this interface; ``app.container`` chooses the
real MiniLM model in the backend and a deterministic hashing embedder in tests.
"""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """One L2-normalised row per text."""
        ...

    def warm_up(self) -> None:
        """Load the model and run one tiny inference (called at startup)."""
        ...
