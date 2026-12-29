from typing import Any
from pydantic import BaseModel, Field


class SyncDriveRequest(BaseModel):
    folder_id: str | None = Field(
        default=None, description="Optional Google Drive folder ID (or local subfolder) to sync."
    )
    force_full: bool = Field(
        default=False, description="Clear existing index and re-sync all documents from scratch."
    )


class SyncDriveResponse(BaseModel):
    total_discovered: int
    added: int
    updated: int
    renamed: int
    deleted: int
    unchanged: int
    skipped: int
    failed: int
    chunks_indexed: int
    details: list[dict[str, Any]] = Field(default_factory=list)


class AskFilters(BaseModel):
    folder: str | None = None
    exclude_folders: list[str] | None = None
    file_name: str | None = None
    doc_id: str | None = None
    source: str | None = None
    mime_type: str | None = None


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language question to ask.")
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: AskFilters | None = None
    use_cache: bool = True


class RetrievedChunkSchema(BaseModel):
    chunk_id: str
    score: float
    file_name: str
    folder: str
    chunk_text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    cached: bool = False
    retrieved_chunks: list[RetrievedChunkSchema] = Field(default_factory=list)


class DocumentStatusSchema(BaseModel):
    doc_id: str
    file_name: str
    folder: str
    mime_type: str
    modified_time: str
    status: str
    chunk_count: int
    error_message: str | None = None
    synced_at: str
