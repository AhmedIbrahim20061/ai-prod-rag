"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the baseline RAG pipeline and API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(..., alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    embedding_model: str = Field(default="gemini-embedding-001", alias="EMBEDDING_MODEL")
    eval_judge_model: str = Field(default="gemini-3.6-flash", alias="EVAL_JUDGE_MODEL")
    embedding_batch_size: int = Field(default=50, ge=1)
    chunk_size: int = Field(default=500, ge=1)
    chunk_overlap: int = Field(default=50, ge=0)
    top_k: int = Field(default=3, ge=1, le=20)
    raw_data_dir: Path = Path("data/raw")
    chroma_dir: Path = Path("data/chroma_db")
    chroma_collection: str = "rag_docs"
    enable_tracing: bool = Field(default=True, alias="ENABLE_TRACING")
    phoenix_project_name: str = Field(default="ai-prod-rag", alias="PHOENIX_PROJECT_NAME")
    phoenix_collector_endpoint: str = Field(
        default="http://localhost:6006/v1/traces",
        alias="PHOENIX_COLLECTOR_ENDPOINT",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from `.env`."""
    return Settings()  # type: ignore[call-arg]
