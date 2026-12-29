import hashlib
from pathlib import Path
import numpy as np
import pytest

from connectors.local_drive import LocalDriveConnector
from embedding.base import BaseEmbedder
from processing.chunker import chunk_text
from search.base import MetadataFilter
from search.cache import QueryCache
from search.faiss_store import FAISSVectorStore
from search.llm import ExtractiveLLMClient
from search.rag import RAGService
from search.sync_state import SyncStateStore


class DeterministicMockEmbedder(BaseEmbedder):
    """Fast deterministic bag-of-hash embedder for unit tests (no model download)."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
                mat[i, h % self._dim] += 1.0
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat


def test_faiss_store_crud_and_filters(tmp_path: Path):
    embedder = DeterministicMockEmbedder(dim=64)
    store = FAISSVectorStore(index_path=tmp_path / "faiss.index", dimension=64)

    c1 = chunk_text("Refund window is 30 days for all retail orders.", doc_id="d1", file_name="Refund.pdf", folder="Policies")
    c2 = chunk_text("Old refund window was 15 days in 2024.", doc_id="d2", file_name="Refund_2024.pdf", folder="Archive")
    all_chunks = c1 + c2
    vecs = embedder.embed_texts([c.chunk_text for c in all_chunks])
    store.upsert_chunks(all_chunks, vecs)

    assert store.count() == 2

    q_vec = embedder.embed_query("refund window days")
    res_filtered = store.search(q_vec, top_k=5, filters=MetadataFilter(exclude_folders=["Archive"]))
    assert len(res_filtered) == 1
    assert res_filtered[0].metadata["file_name"] == "Refund.pdf"

    # Rename metadata without re-embedding
    updated = store.update_doc_metadata("d1", file_name="Refund_Updated.pdf")
    assert updated == 1
    res_renamed = store.search(q_vec, top_k=5, filters=MetadataFilter(folder="Policies"))
    assert res_renamed[0].metadata["file_name"] == "Refund_Updated.pdf"

    # Delete
    deleted = store.delete_by_doc_id("d2")
    assert deleted == 1
    assert store.count() == 1


def test_query_cache_ttl_and_invalidation():
    cache: QueryCache[str] = QueryCache(max_size=2, ttl_seconds=60)
    cache.set(("q1",), "a1")
    assert cache.get(("q1",)) == "a1"
    cache.invalidate()
    assert cache.get(("q1",)) is None


@pytest.mark.asyncio
async def test_incremental_sync_edit_rename_delete(tmp_path: Path):
    drive_dir = tmp_path / "drive"
    (drive_dir / "Policies").mkdir(parents=True)
    (drive_dir / "HR").mkdir(parents=True)
    (drive_dir / "SOPs").mkdir(parents=True)

    refund_file = drive_dir / "Policies" / "Refund.txt"
    refund_file.write_text("Refunds are allowed within 30 days.", encoding="utf-8")
    leave_file = drive_dir / "HR" / "Leave.txt"
    leave_file.write_text("Interns get 12 earned leaves per year.", encoding="utf-8")
    sop_file = drive_dir / "SOPs" / "IT_Security.txt"
    sop_file.write_text("Report lost laptop within 2 hours.", encoding="utf-8")

    # Stable doc_ids so rename & edit keep the same doc_id
    id_map = {
        "Policies/Refund.txt": "doc_refund",
        "HR/Leave.txt": "doc_leave",
        "SOPs/IT_Security.txt": "doc_sop",
        "SOPs/SOP-SEC-014.txt": "doc_sop",
    }
    connector = LocalDriveConnector(root_dir=drive_dir, id_overrides=id_map)
    embedder = DeterministicMockEmbedder(dim=64)
    store = FAISSVectorStore(index_path=tmp_path / "faiss.index", dimension=64)
    sync_state = SyncStateStore(db_path=tmp_path / "sync.db")

    rag = RAGService(
        connector=connector,
        embedder=embedder,
        vector_store=store,
        sync_state=sync_state,
        llm=ExtractiveLLMClient(),
        downloads_dir=tmp_path / "downloads",
        score_threshold=0.0,
    )

    # Initial sync
    s1 = await rag.sync_drive()
    assert s1.added == 3
    assert s1.deleted == 0

    # Re-sync with no changes
    s2 = await rag.sync_drive()
    assert s2.unchanged == 3
    assert s2.added == 0

    # Edit Refund.txt, Rename IT_Security.txt -> SOP-SEC-014.txt, Delete Leave.txt
    refund_file.write_text("Refunds are now allowed within 45 days.", encoding="utf-8")
    sop_file.rename(drive_dir / "SOPs" / "SOP-SEC-014.txt")
    leave_file.unlink()

    s3 = await rag.sync_drive()
    assert s3.updated == 1
    assert s3.renamed == 1
    assert s3.deleted == 1

    ans = await rag.ask("What is the refund window?")
    assert "45 days" in ans.answer
    assert "Refund.txt" in ans.sources
