import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

# Prevent macOS ARM64 OpenMP thread-pool segfaults when called from worker threads
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import faiss
import numpy as np

try:
    faiss.omp_set_num_threads(1)
except Exception:
    pass

from processing.chunker import DocumentChunk
from search.base import BaseVectorStore, MetadataFilter, SearchResult


class FAISSVectorStore(BaseVectorStore):
    """Persistent FAISS IndexIDMap2(IndexFlatIP) + SQLite metadata & chunk_text store."""

    def __init__(self, index_path: Path, dimension: int) -> None:
        self.index_path = Path(index_path)
        self.meta_db_path = self.index_path.with_suffix(".meta.db")
        self.dimension = dimension
        self._lock = threading.RLock()

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.meta_db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        self._index = self._load_or_create_index()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    vector_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    doc_id TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    folder TEXT NOT NULL DEFAULT '',
                    file_name TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'gdrive',
                    mime_type TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_folder ON chunks(folder)"
            )

    def _load_or_create_index(self) -> faiss.IndexIDMap2:
        if self.index_path.exists():
            idx = faiss.read_index(str(self.index_path))
            if idx.d == self.dimension:
                return idx
        base = faiss.IndexFlatIP(self.dimension)
        return faiss.IndexIDMap2(base)

    def _save_index(self) -> None:
        faiss.write_index(self._index, str(self.index_path))

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks and embeddings length mismatch")

        with self._lock:
            doc_ids = {c.doc_id for c in chunks}
            for doc_id in doc_ids:
                self.delete_by_doc_id(doc_id)

            vector_ids: list[int] = []
            with self._conn:
                for chunk in chunks:
                    meta = chunk.to_metadata()
                    cur = self._conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, chunk_text, metadata_json,
                            folder, file_name, source, mime_type
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.chunk_text,
                            json.dumps(meta),
                            chunk.folder,
                            chunk.file_name,
                            chunk.source,
                            chunk.mime_type,
                        ),
                    )
                    vector_ids.append(int(cur.lastrowid))

            ids_arr = np.asarray(vector_ids, dtype=np.int64)
            vecs_arr = np.asarray(embeddings, dtype=np.float32)
            self._index.add_with_ids(vecs_arr, ids_arr)
            self._save_index()

    def delete_by_doc_id(self, doc_id: str) -> int:
        with self._lock:
            rows = self._conn.execute(
                "SELECT vector_id FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchall()
            if not rows:
                return 0
            vids = np.asarray([r["vector_id"] for r in rows], dtype=np.int64)
            self._index.remove_ids(vids)
            with self._conn:
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._save_index()
            return len(vids)

    def update_doc_metadata(
        self,
        doc_id: str,
        file_name: str | None = None,
        folder: str | None = None,
        modified_time: str | None = None,
    ) -> int:
        with self._lock:
            rows = self._conn.execute(
                "SELECT vector_id, metadata_json FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchall()
            if not rows:
                return 0

            with self._conn:
                for row in rows:
                    meta: dict[str, Any] = json.loads(row["metadata_json"])
                    if file_name is not None:
                        meta["file_name"] = file_name
                    if folder is not None:
                        meta["folder"] = folder
                    if modified_time is not None:
                        meta["modified_time"] = modified_time
                    self._conn.execute(
                        """
                        UPDATE chunks
                        SET metadata_json = ?,
                            file_name = COALESCE(?, file_name),
                            folder = COALESCE(?, folder)
                        WHERE vector_id = ?
                        """,
                        (json.dumps(meta), file_name, folder, row["vector_id"]),
                    )
            return len(rows)

    def _build_filter_sql(self, filters: MetadataFilter | None) -> tuple[str, list[Any]]:
        if filters is None:
            return "", []
        clauses: list[str] = []
        params: list[Any] = []
        if filters.folder is not None:
            clauses.append("folder = ?")
            params.append(filters.folder)
        if filters.exclude_folders:
            placeholders = ", ".join("?" for _ in filters.exclude_folders)
            clauses.append(f"folder NOT IN ({placeholders})")
            params.extend(filters.exclude_folders)
        if filters.file_name is not None:
            clauses.append("file_name = ?")
            params.append(filters.file_name)
        if filters.doc_id is not None:
            clauses.append("doc_id = ?")
            params.append(filters.doc_id)
        if filters.source is not None:
            clauses.append("source = ?")
            params.append(filters.source)
        if filters.mime_type is not None:
            clauses.append("mime_type = ?")
            params.append(filters.mime_type)
        if not clauses:
            return "", []
        return " WHERE " + " AND ".join(clauses), params

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
        query_text: str | None = None,
    ) -> list[SearchResult]:
        with self._lock:
            total = self._index.ntotal
            if total == 0:
                return []

            where_sql, params = self._build_filter_sql(filters)
            allowed_ids: set[int] | None = None
            if where_sql:
                rows = self._conn.execute(
                    f"SELECT vector_id FROM chunks{where_sql}", params
                ).fetchall()
                allowed_ids = {int(r["vector_id"]) for r in rows}
                if not allowed_ids:
                    return []

            q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
            fetch_k = total if allowed_ids is not None else min(top_k, total)
            scores, ids = self._index.search(q, fetch_k)

            matched_pairs: list[tuple[int, float]] = []
            for vid, score in zip(ids[0].tolist(), scores[0].tolist()):
                if vid == -1:
                    continue
                if allowed_ids is not None and vid not in allowed_ids:
                    continue
                matched_pairs.append((vid, float(score)))
                if len(matched_pairs) >= top_k:
                    break

            if not matched_pairs:
                return []

            placeholders = ", ".join("?" for _ in matched_pairs)
            rows = self._conn.execute(
                f"SELECT vector_id, chunk_id, chunk_text, metadata_json FROM chunks WHERE vector_id IN ({placeholders})",
                [vid for vid, _ in matched_pairs],
            ).fetchall()
            row_map = {int(r["vector_id"]): r for r in rows}

            results: list[SearchResult] = []
            for vid, score in matched_pairs:
                row = row_map.get(vid)
                if row is None:
                    continue
                results.append(
                    SearchResult(
                        chunk_id=row["chunk_id"],
                        chunk_text=row["chunk_text"],
                        score=score,
                        metadata=json.loads(row["metadata_json"]),
                    )
                )
            return results

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"]) if row else 0

    def clear(self) -> None:
        with self._lock:
            base = faiss.IndexFlatIP(self.dimension)
            self._index = faiss.IndexIDMap2(base)
            self._save_index()
            with self._conn:
                self._conn.execute("DELETE FROM chunks")
