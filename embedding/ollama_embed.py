import httpx
import numpy as np

from embedding.base import BaseEmbedder


class OllamaEmbedder(BaseEmbedder):
    """Optional Ollama /api/embed batch embedder."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self._dim: int | None = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed_texts(["dimension probe"])
            self._dim = int(vec.shape[1])
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        all_vecs: list[list[float]] = []
        with httpx.Client(timeout=60.0) as client:
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model_name, "input": batch},
                )
                resp.raise_for_status()
                data = resp.json()
                all_vecs.extend(data["embeddings"])

        arr = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
        self._dim = int(arr.shape[1])
        return arr
