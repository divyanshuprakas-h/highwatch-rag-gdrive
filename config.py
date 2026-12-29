from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Highwatch AI - Google Drive RAG"
    debug: bool = False

    # Storage paths
    data_dir: Path = Path("./data")
    downloads_dir: Path = Path("./data/downloads")
    sync_db_path: Path = Path("./data/sync_state.db")
    faiss_index_path: Path = Path("./data/faiss.index")

    # Connector settings
    drive_connector_mode: Literal["local", "oauth", "service_account"] = "local"
    local_drive_root: Path = Path("./sample_data/nimbus_sample_data/drive_upload")
    gdrive_folder_id: str | None = None
    gdrive_folder_name: str | None = "Nimbus_RAG_Test"
    google_service_account_file: str | None = None
    google_oauth_credentials_file: str = "./credentials.json"
    google_oauth_token_file: str = "./token.json"

    # Processing & Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150
    min_chunk_chars: int = 30
    enable_ocr: bool = True

    # Embedding settings
    embedding_provider: Literal["sentence_transformers", "ollama", "openai"] = "sentence_transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"

    # Vector store settings
    vector_store_backend: Literal["faiss", "opensearch"] = "faiss"
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "gdrive_rag_chunks"
    opensearch_username: str | None = None
    opensearch_password: str | None = None

    # Retrieval & RAG settings
    top_k: int = 6
    score_threshold: float = 0.20
    exclude_folders_default: list[str] = ["Archive"]
    cache_ttl_seconds: int = 300
    cache_max_size: int = 256

    # LLM settings
    llm_provider: Literal["ollama", "openai", "gemini", "extractive"] = "ollama"
    llm_model: str = "llama3.2:3b"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: str | None = None
    llm_temperature: float = 0.1
    llm_max_tokens: int = 600


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.downloads_dir.mkdir(parents=True, exist_ok=True)
    return settings
