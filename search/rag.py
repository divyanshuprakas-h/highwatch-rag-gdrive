import asyncio
from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path
from typing import Any

from connectors.base import BaseDriveConnector, DriveFile
from embedding.base import BaseEmbedder
from processing.chunker import DocumentChunk, chunk_text
from processing.cleaner import clean_text
from processing.parser import (
    DocumentParseError,
    EmptyDocumentError,
    UnsupportedFileError,
    extract_text,
)
from search.base import BaseVectorStore, MetadataFilter, SearchResult
from search.cache import QueryCache
from search.llm import BaseLLMClient
from search.sync_state import SyncStateStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SyncSummary:
    total_discovered: int = 0
    added: int = 0
    updated: int = 0
    renamed: int = 0
    deleted: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    chunks_indexed: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class AskResult:
    answer: str
    sources: list[str]
    chunks: list[SearchResult]
    cached: bool = False


class RAGService:
    """End-to-end async Google Drive sync and RAG query orchestrator."""

    def __init__(
        self,
        connector: BaseDriveConnector,
        embedder: BaseEmbedder,
        vector_store: BaseVectorStore,
        sync_state: SyncStateStore,
        llm: BaseLLMClient,
        downloads_dir: Path,
        cache: QueryCache[AskResult] | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        min_chunk_chars: int = 30,
        enable_ocr: bool = True,
        default_top_k: int = 6,
        score_threshold: float = 0.20,
        exclude_folders_default: list[str] | None = None,
    ) -> None:
        self.connector = connector
        self.embedder = embedder
        self.vector_store = vector_store
        self.sync_state = sync_state
        self.llm = llm
        self.downloads_dir = Path(downloads_dir)
        self.cache = cache or QueryCache()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self.enable_ocr = enable_ocr
        self.default_top_k = default_top_k
        self.score_threshold = score_threshold
        self.exclude_folders_default = exclude_folders_default or ["Archive"]

    async def sync_drive(
        self, folder_id: str | None = None, force_full: bool = False
    ) -> SyncSummary:
        summary = SyncSummary()
        if force_full:
            self.vector_store.clear()
            self.sync_state.clear()

        remote_files = await self.connector.list_files(folder_id=folder_id)
        active_files = [f for f in remote_files if not f.trashed]
        summary.total_discovered = len(active_files)

        existing = self.sync_state.get_all()
        active_ids = {f.doc_id for f in active_files}

        # 1. Handle deletions / trashed files
        mutated = False
        for doc_id, rec in existing.items():
            if doc_id not in active_ids:
                self.vector_store.delete_by_doc_id(doc_id)
                self.sync_state.delete(doc_id)
                summary.deleted += 1
                mutated = True
                summary.details.append(
                    {"doc_id": doc_id, "file_name": rec.file_name, "action": "deleted"}
                )

        # 2. Classify incoming files: unchanged vs renamed vs new/updated
        to_process: list[tuple[DriveFile, str]] = []
        for f in active_files:
            prev = existing.get(f.doc_id)
            if prev is None:
                to_process.append((f, "added"))
                continue

            same_content = (
                f.md5_checksum is not None
                and prev.md5_checksum is not None
                and f.md5_checksum == prev.md5_checksum
            ) or (
                f.md5_checksum is None
                and f.modified_time == prev.modified_time
            )

            if same_content and prev.status == "indexed":
                if f.file_name != prev.file_name or f.folder != prev.folder:
                    self.vector_store.update_doc_metadata(
                        doc_id=f.doc_id,
                        file_name=f.file_name,
                        folder=f.folder,
                        modified_time=f.modified_time,
                    )
                    self.sync_state.upsert(
                        doc_id=f.doc_id,
                        file_name=f.file_name,
                        folder=f.folder,
                        mime_type=f.mime_type,
                        modified_time=f.modified_time,
                        md5_checksum=f.md5_checksum,
                        content_hash=prev.content_hash,
                        status="indexed",
                        chunk_count=prev.chunk_count,
                    )
                    summary.renamed += 1
                    mutated = True
                    summary.details.append(
                        {"doc_id": f.doc_id, "file_name": f.file_name, "action": "renamed"}
                    )
                else:
                    summary.unchanged += 1
                continue

            if same_content and prev.status in ("skipped_empty", "skipped_unsupported"):
                summary.skipped += 1
                continue

            to_process.append((f, "updated"))

        # 3. Async bounded-concurrency download + parse + chunk
        sem = asyncio.Semaphore(4)
        all_new_chunks: list[DocumentChunk] = []

        async def _process_one(drive_file: DriveFile, action: str) -> None:
            async with sem:
                try:
                    local_path = await self.connector.download_file(
                        drive_file, self.downloads_dir
                    )
                    raw_text = await asyncio.to_thread(
                        extract_text, local_path, self.enable_ocr
                    )
                    cleaned = clean_text(raw_text)
                    if not cleaned:
                        raise EmptyDocumentError(f"{drive_file.file_name} produced empty text")

                    content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
                    chunks = chunk_text(
                        text=cleaned,
                        doc_id=drive_file.doc_id,
                        file_name=drive_file.file_name,
                        chunk_size=self.chunk_size,
                        chunk_overlap=self.chunk_overlap,
                        min_chunk_chars=self.min_chunk_chars,
                        source="gdrive",
                        folder=drive_file.folder,
                        mime_type=drive_file.mime_type,
                        modified_time=drive_file.modified_time,
                        content_hash=content_hash,
                    )
                    if not chunks:
                        raise EmptyDocumentError(f"{drive_file.file_name} produced 0 chunks")

                    all_new_chunks.extend(chunks)
                    self.sync_state.upsert(
                        doc_id=drive_file.doc_id,
                        file_name=drive_file.file_name,
                        folder=drive_file.folder,
                        mime_type=drive_file.mime_type,
                        modified_time=drive_file.modified_time,
                        md5_checksum=drive_file.md5_checksum,
                        content_hash=content_hash,
                        status="indexed",
                        chunk_count=len(chunks),
                    )
                    if action == "added":
                        summary.added += 1
                    else:
                        summary.updated += 1
                    summary.details.append(
                        {
                            "doc_id": drive_file.doc_id,
                            "file_name": drive_file.file_name,
                            "folder": drive_file.folder,
                            "action": action,
                            "chunks": len(chunks),
                        }
                    )
                except (UnsupportedFileError, EmptyDocumentError) as exc:
                    self.vector_store.delete_by_doc_id(drive_file.doc_id)
                    self.sync_state.upsert(
                        doc_id=drive_file.doc_id,
                        file_name=drive_file.file_name,
                        folder=drive_file.folder,
                        mime_type=drive_file.mime_type,
                        modified_time=drive_file.modified_time,
                        md5_checksum=drive_file.md5_checksum,
                        content_hash="",
                        status="skipped_" + exc.reason.replace("unsupported_file_type", "unsupported").replace("empty_document", "empty"),
                        chunk_count=0,
                        error_message=str(exc),
                    )
                    summary.skipped += 1
                    summary.details.append(
                        {
                            "doc_id": drive_file.doc_id,
                            "file_name": drive_file.file_name,
                            "action": "skipped",
                            "reason": exc.reason,
                        }
                    )
                except DocumentParseError as exc:
                    self.vector_store.delete_by_doc_id(drive_file.doc_id)
                    self.sync_state.upsert(
                        doc_id=drive_file.doc_id,
                        file_name=drive_file.file_name,
                        folder=drive_file.folder,
                        mime_type=drive_file.mime_type,
                        modified_time=drive_file.modified_time,
                        md5_checksum=drive_file.md5_checksum,
                        content_hash="",
                        status="failed",
                        chunk_count=0,
                        error_message=str(exc),
                    )
                    summary.failed += 1
                    summary.details.append(
                        {
                            "doc_id": drive_file.doc_id,
                            "file_name": drive_file.file_name,
                            "action": "failed",
                            "reason": exc.reason,
                        }
                    )
                except Exception as exc:
                    logger.exception("Unexpected error processing %s", drive_file.file_name)
                    summary.failed += 1
                    summary.details.append(
                        {
                            "doc_id": drive_file.doc_id,
                            "file_name": drive_file.file_name,
                            "action": "failed",
                            "reason": str(exc),
                        }
                    )

        await asyncio.gather(*(_process_one(df, act) for df, act in to_process))

        # 4. Batch embed and upsert all new/updated chunks
        if all_new_chunks:
            texts = [c.chunk_text for c in all_new_chunks]
            embeddings = await asyncio.to_thread(self.embedder.embed_texts, texts)
            self.vector_store.upsert_chunks(all_new_chunks, embeddings)
            summary.chunks_indexed = len(all_new_chunks)
            mutated = True

        if mutated or force_full:
            self.cache.invalidate()

        return summary

    async def ask(
        self,
        query: str,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
        use_cache: bool = True,
    ) -> AskResult:
        k = top_k or self.default_top_k
        effective_filters = filters
        if effective_filters is None and self.exclude_folders_default:
            effective_filters = MetadataFilter(
                exclude_folders=list(self.exclude_folders_default)
            )
        elif (
            effective_filters is not None
            and effective_filters.folder is None
            and effective_filters.exclude_folders is None
            and self.exclude_folders_default
        ):
            effective_filters = MetadataFilter(
                folder=effective_filters.folder,
                exclude_folders=list(self.exclude_folders_default),
                file_name=effective_filters.file_name,
                doc_id=effective_filters.doc_id,
                source=effective_filters.source,
                mime_type=effective_filters.mime_type,
            )

        cache_key = (
            query.strip().lower(),
            k,
            effective_filters.to_cache_key() if effective_filters else None,
        )
        if use_cache:
            cached_res = self.cache.get(cache_key)
            if cached_res is not None:
                return AskResult(
                    answer=cached_res.answer,
                    sources=cached_res.sources,
                    chunks=cached_res.chunks,
                    cached=True,
                )

        query_vec = await asyncio.to_thread(self.embedder.embed_query, query)
        raw_results = self.vector_store.search(
            query_embedding=query_vec,
            top_k=k,
            filters=effective_filters,
            query_text=query,
        )
        relevant = [r for r in raw_results if r.score >= self.score_threshold]

        answer = await self.llm.generate_answer(query, relevant)

        # Deduplicate sources in order of relevance
        seen: set[str] = set()
        sources: list[str] = []
        if not answer.strip().lower().startswith("i could not find information"):
            for r in relevant:
                fname = r.metadata.get("file_name")
                if fname and fname not in seen:
                    seen.add(fname)
                    sources.append(fname)

        result = AskResult(
            answer=answer,
            sources=sources,
            chunks=relevant,
            cached=False,
        )
        if use_cache:
            self.cache.set(cache_key, result)
        return result
