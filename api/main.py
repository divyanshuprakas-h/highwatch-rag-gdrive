from contextlib import asynccontextmanager
import logging
from fastapi import Body, Depends, FastAPI, HTTPException

from api.schemas import (
    AskRequest,
    AskResponse,
    DocumentStatusSchema,
    RetrievedChunkSchema,
    SyncDriveRequest,
    SyncDriveResponse,
)
from config import Settings, get_settings
from connectors.base import BaseDriveConnector
from connectors.gdrive import GoogleDriveConnector
from connectors.local_drive import LocalDriveConnector
from embedding.base import BaseEmbedder
from embedding.ollama_embed import OllamaEmbedder
from embedding.sentence_tf import SentenceTransformersEmbedder
from search.base import BaseVectorStore, MetadataFilter
from search.cache import QueryCache
from search.faiss_store import FAISSVectorStore
from search.llm import (
    BaseLLMClient,
    ExtractiveLLMClient,
    GeminiLLMClient,
    OllamaLLMClient,
    OpenAILLMClient,
)
from search.opensearch_store import OpenSearchVectorStore
from search.rag import RAGService
from search.sync_state import SyncStateStore

logger = logging.getLogger(__name__)


def _build_connector(settings: Settings) -> BaseDriveConnector:
    if settings.drive_connector_mode == "local":
        return LocalDriveConnector(root_dir=settings.local_drive_root)
    return GoogleDriveConnector(
        auth_mode=settings.drive_connector_mode,
        service_account_file=settings.google_service_account_file,
        oauth_credentials_file=settings.google_oauth_credentials_file,
        oauth_token_file=settings.google_oauth_token_file,
        default_folder_id=settings.gdrive_folder_id,
        default_folder_name=settings.gdrive_folder_name,
    )


def _build_embedder(settings: Settings) -> BaseEmbedder:
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            model_name=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
            batch_size=settings.embedding_batch_size,
        )
    return SentenceTransformersEmbedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )


def _build_vector_store(settings: Settings, dimension: int) -> BaseVectorStore:
    if settings.vector_store_backend == "opensearch":
        return OpenSearchVectorStore(
            url=settings.opensearch_url,
            index_name=settings.opensearch_index,
            dimension=dimension,
            username=settings.opensearch_username,
            password=settings.opensearch_password,
        )
    return FAISSVectorStore(
        index_path=settings.faiss_index_path,
        dimension=dimension,
    )


def _build_llm(settings: Settings) -> BaseLLMClient:
    if settings.llm_provider == "openai" and settings.openai_api_key:
        return OpenAILLMClient(
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            base_url=settings.openai_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if settings.llm_provider == "gemini" and settings.gemini_api_key:
        return GeminiLLMClient(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if settings.llm_provider == "ollama":
        return OllamaLLMClient(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    return ExtractiveLLMClient()


def build_rag_service(settings: Settings | None = None) -> RAGService:
    cfg = settings or get_settings()
    connector = _build_connector(cfg)
    embedder = _build_embedder(cfg)
    vector_store = _build_vector_store(cfg, dimension=embedder.dimension)
    sync_state = SyncStateStore(db_path=cfg.sync_db_path)
    llm = _build_llm(cfg)
    cache = QueryCache(
        max_size=cfg.cache_max_size,
        ttl_seconds=cfg.cache_ttl_seconds,
    )
    return RAGService(
        connector=connector,
        embedder=embedder,
        vector_store=vector_store,
        sync_state=sync_state,
        llm=llm,
        downloads_dir=cfg.downloads_dir,
        cache=cache,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        min_chunk_chars=cfg.min_chunk_chars,
        enable_ocr=cfg.enable_ocr,
        default_top_k=cfg.top_k,
        score_threshold=cfg.score_threshold,
        exclude_folders_default=cfg.exclude_folders_default,
    )


def create_app(rag_service: RAGService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "rag_service") or app.state.rag_service is None:
            app.state.rag_service = rag_service or build_rag_service()
        yield

    app = FastAPI(
        title="Highwatch AI - Google Drive RAG",
        version="1.0.0",
        description="Sync documents from Google Drive, chunk & embed them, and answer grounded questions.",
        lifespan=lifespan,
    )
    if rag_service is not None:
        app.state.rag_service = rag_service

    def get_rag() -> RAGService:
        svc = getattr(app.state, "rag_service", None)
        if svc is None:
            raise HTTPException(status_code=503, detail="RAG service not initialized")
        return svc

    @app.get("/health")
    async def health(rag: RAGService = Depends(get_rag)) -> dict:
        return {
            "status": "ok",
            "chunks_indexed": rag.vector_store.count(),
            "documents_tracked": len(rag.sync_state.get_all()),
            "cache": rag.cache.stats(),
        }

    @app.post("/sync-drive", response_model=SyncDriveResponse)
    async def sync_drive(
        payload: SyncDriveRequest = Body(default_factory=SyncDriveRequest),
        rag: RAGService = Depends(get_rag),
    ) -> SyncDriveResponse:
        summary = await rag.sync_drive(
            folder_id=payload.folder_id,
            force_full=payload.force_full,
        )
        return SyncDriveResponse(
            total_discovered=summary.total_discovered,
            added=summary.added,
            updated=summary.updated,
            renamed=summary.renamed,
            deleted=summary.deleted,
            unchanged=summary.unchanged,
            skipped=summary.skipped,
            failed=summary.failed,
            chunks_indexed=summary.chunks_indexed,
            details=summary.details,
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(
        payload: AskRequest,
        rag: RAGService = Depends(get_rag),
    ) -> AskResponse:
        meta_filter = None
        if payload.filters is not None:
            meta_filter = MetadataFilter(
                folder=payload.filters.folder,
                exclude_folders=payload.filters.exclude_folders,
                file_name=payload.filters.file_name,
                doc_id=payload.filters.doc_id,
                source=payload.filters.source,
                mime_type=payload.filters.mime_type,
            )

        res = await rag.ask(
            query=payload.query,
            top_k=payload.top_k,
            filters=meta_filter,
            use_cache=payload.use_cache,
        )
        return AskResponse(
            answer=res.answer,
            sources=res.sources,
            cached=res.cached,
            retrieved_chunks=[
                RetrievedChunkSchema(
                    chunk_id=c.chunk_id,
                    score=round(c.score, 4),
                    file_name=c.metadata.get("file_name", ""),
                    folder=c.metadata.get("folder", ""),
                    chunk_text=c.chunk_text,
                )
                for c in res.chunks
            ],
        )

    @app.get("/documents", response_model=list[DocumentStatusSchema])
    async def list_documents(rag: RAGService = Depends(get_rag)) -> list[DocumentStatusSchema]:
        records = rag.sync_state.get_all().values()
        return [
            DocumentStatusSchema(
                doc_id=r.doc_id,
                file_name=r.file_name,
                folder=r.folder,
                mime_type=r.mime_type,
                modified_time=r.modified_time,
                status=r.status,
                chunk_count=r.chunk_count,
                error_message=r.error_message,
                synced_at=r.synced_at,
            )
            for r in sorted(records, key=lambda x: (x.folder, x.file_name))
        ]

    return app


app = create_app()
