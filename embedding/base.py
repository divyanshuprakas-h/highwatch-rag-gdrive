from abc import ABC, abstractmethod
import numpy as np


class BaseEmbedder(ABC):
    """Abstract embedding interface supporting batched document & query encoding."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding vector dimension."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts into an L2-normalized float32 ndarray of shape (N, D)."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into a 1D L2-normalized float32 ndarray of shape (D,)."""
        vecs = self.embed_texts([query])
        return vecs[0]
