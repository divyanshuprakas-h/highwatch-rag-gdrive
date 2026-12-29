from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
import numpy as np

from processing.chunker import DocumentChunk


@dataclass(slots=True)
class MetadataFilter:
    """Metadata filters applied during vector retrieval."""

    folder: str | None = None
    exclude_folders: list[str] | None = None
    file_name: str | None = None
    doc_id: str | None = None
    source: str | None = None
    mime_type: str | None = None

    def to_cache_key(self) -> tuple[Any, ...]:
        return (
            self.folder,
            tuple(sorted(self.exclude_folders)) if self.exclude_folders else None,
            self.file_name,
            self.doc_id,
            self.source,
            self.mime_type,
        )


@dataclass(slots=True)
class SearchResult:
    """A retrieved chunk with its similarity score and metadata."""

    chunk_id: str
    chunk_text: str
    score: float
    metadata: dict[str, Any]


class BaseVectorStore(ABC):
    """Abstract storage layer for chunk_text, embeddings, and metadata."""

    @abstractmethod
    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        """Insert or replace chunks and their embeddings."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks belonging to doc_id and return the number removed."""

    @abstractmethod
    def update_doc_metadata(
        self,
        doc_id: str,
        file_name: str | None = None,
        folder: str | None = None,
        modified_time: str | None = None,
    ) -> int:
        """Update metadata fields for all chunks of doc_id without re-embedding."""

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
        query_text: str | None = None,
    ) -> list[SearchResult]:
        """Return top_k matching chunks ordered by descending similarity score."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of indexed chunks."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all chunks from the store."""
