from typing import Any
import numpy as np
from opensearchpy import OpenSearch, helpers

from processing.chunker import DocumentChunk
from search.base import BaseVectorStore, MetadataFilter, SearchResult


class OpenSearchVectorStore(BaseVectorStore):
    """OpenSearch k-NN + metadata-filtered vector store."""

    def __init__(
        self,
        url: str = "http://localhost:9200",
        index_name: str = "gdrive_rag_chunks",
        dimension: int = 384,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        self.index_name = index_name
        self.dimension = dimension
        http_auth = (username, password) if username and password else None
        self.client = OpenSearch(
            hosts=[url],
            http_auth=http_auth,
            use_ssl=url.startswith("https"),
            verify_certs=False,
        )
        self._ensure_index()

    def _ensure_index(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            return
        body = {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "file_name": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "folder": {"type": "keyword"},
                    "mime_type": {"type": "keyword"},
                    "modified_time": {"type": "keyword"},
                    "content_hash": {"type": "keyword"},
                    "chunk_index": {"type": "integer"},
                    "total_chunks": {"type": "integer"},
                    "chunk_text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                        },
                    },
                }
            },
        }
        self.client.indices.create(index=self.index_name, body=body)

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        for doc_id in {c.doc_id for c in chunks}:
            self.delete_by_doc_id(doc_id)

        actions = []
        for chunk, vec in zip(chunks, embeddings):
            doc = {
                **chunk.to_metadata(),
                "chunk_text": chunk.chunk_text,
                "embedding": vec.tolist(),
            }
            actions.append(
                {
                    "_index": self.index_name,
                    "_id": chunk.chunk_id,
                    "_source": doc,
                }
            )
        helpers.bulk(self.client, actions, refresh=True)

    def delete_by_doc_id(self, doc_id: str) -> int:
        resp = self.client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
            refresh=True,
        )
        return int(resp.get("deleted", 0))

    def update_doc_metadata(
        self,
        doc_id: str,
        file_name: str | None = None,
        folder: str | None = None,
        modified_time: str | None = None,
    ) -> int:
        script_parts: list[str] = []
        params: dict[str, Any] = {}
        if file_name is not None:
            script_parts.append("ctx._source.file_name = params.file_name;")
            params["file_name"] = file_name
        if folder is not None:
            script_parts.append("ctx._source.folder = params.folder;")
            params["folder"] = folder
        if modified_time is not None:
            script_parts.append("ctx._source.modified_time = params.modified_time;")
            params["modified_time"] = modified_time

        if not script_parts:
            return 0

        resp = self.client.update_by_query(
            index=self.index_name,
            body={
                "script": {"source": " ".join(script_parts), "params": params},
                "query": {"term": {"doc_id": doc_id}},
            },
            refresh=True,
        )
        return int(resp.get("updated", 0))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
        query_text: str | None = None,
    ) -> list[SearchResult]:
        filter_clauses: list[dict[str, Any]] = []
        must_not_clauses: list[dict[str, Any]] = []

        if filters:
            if filters.folder is not None:
                filter_clauses.append({"term": {"folder": filters.folder}})
            if filters.file_name is not None:
                filter_clauses.append({"term": {"file_name": filters.file_name}})
            if filters.doc_id is not None:
                filter_clauses.append({"term": {"doc_id": filters.doc_id}})
            if filters.source is not None:
                filter_clauses.append({"term": {"source": filters.source}})
            if filters.mime_type is not None:
                filter_clauses.append({"term": {"mime_type": filters.mime_type}})
            if filters.exclude_folders:
                must_not_clauses.append({"terms": {"folder": filters.exclude_folders}})

        knn_query: dict[str, Any] = {
            "embedding": {
                "vector": query_embedding.tolist(),
                "k": top_k,
            }
        }
        if filter_clauses or must_not_clauses:
            knn_query["embedding"]["filter"] = {
                "bool": {
                    "filter": filter_clauses,
                    "must_not": must_not_clauses,
                }
            }

        body = {
            "size": top_k,
            "query": {"knn": knn_query},
            "_source": {"excludes": ["embedding"]},
        }
        resp = self.client.search(index=self.index_name, body=body)
        results: list[SearchResult] = []
        for hit in resp.get("hits", {}).get("hits", []):
            src = hit["_source"]
            text = src.pop("chunk_text", "")
            results.append(
                SearchResult(
                    chunk_id=src.get("chunk_id", hit["_id"]),
                    chunk_text=text,
                    score=float(hit.get("_score", 0.0)),
                    metadata=src,
                )
            )
        return results

    def count(self) -> int:
        resp = self.client.count(index=self.index_name)
        return int(resp.get("count", 0))

    def clear(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)
        self._ensure_index()
