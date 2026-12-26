"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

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
    llm_provider: Literal["gemini", "openai_compatible"] = Field(
        default="gemini",
        alias="LLM_PROVIDER",
    )
    openai_base_url: str = Field(
        default="http://localhost:11434/v1",
        alias="OPENAI_BASE_URL",
    )
    openai_api_key: str = Field(default="not-needed", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="qwen3.5:4b", alias="OPENAI_MODEL")
    llm_timeout_seconds: float = Field(default=120.0, gt=0, alias="LLM_TIMEOUT_SECONDS")
    embedding_model: str = Field(default="gemini-embedding-001", alias="EMBEDDING_MODEL")
    embedder_provider: Literal["fastembed", "gemini"] = Field(
        default="fastembed",
        alias="EMBEDDER_PROVIDER",
    )
    fastembed_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        alias="FASTEMBED_MODEL",
    )
    fastembed_cache_dir: Path = Field(
        default=Path("data/fastembed_cache"),
        alias="FASTEMBED_CACHE_DIR",
    )
    eval_judge_model: str = Field(default="gemini-3.6-flash", alias="EVAL_JUDGE_MODEL")
    embedding_batch_size: int = Field(default=50, ge=1)
    chunk_size: int = Field(default=500, ge=1)
    chunk_overlap: int = Field(default=50, ge=0)
    chunker_strategy: Literal["markdown", "fixed"] = Field(
        default="markdown",
        alias="CHUNKER_STRATEGY",
    )
    markdown_chunk_size: int = Field(default=1200, ge=100, alias="MARKDOWN_CHUNK_SIZE")
    markdown_chunk_overlap: int = Field(default=150, ge=0, alias="MARKDOWN_CHUNK_OVERLAP")
    markdown_merge_siblings: bool = Field(default=True, alias="MARKDOWN_MERGE_SIBLINGS")
    retrieval_mode: Literal["hybrid", "dense"] = Field(
        default="hybrid",
        alias="RETRIEVAL_MODE",
    )
    hybrid_candidate_k: int = Field(default=15, ge=1, le=100, alias="HYBRID_CANDIDATE_K")
    rrf_k: int = Field(default=60, ge=1, alias="RRF_K")
    enable_reranker: bool = Field(default=True, alias="ENABLE_RERANKER")
    reranker_model: str = Field(
        default="ms-marco-MiniLM-L-12-v2",
        alias="RERANKER_MODEL",
    )
    top_k: int = Field(default=5, ge=1, le=20, alias="TOP_K")
    raw_data_dir: Path = Path("data/raw")
    chroma_dir: Path = Path("data/chroma_db")
    chroma_collection: str = "rag_docs"
    bm25_dir: Path = Field(default=Path("data/bm25_index"), alias="BM25_DIR")
    flashrank_cache_dir: Path = Field(
        default=Path("data/flashrank_cache"),
        alias="FLASHRANK_CACHE_DIR",
    )
    enable_guardrails: bool = Field(default=True, alias="ENABLE_GUARDRAILS")
    max_query_chars: int = Field(default=2000, ge=1, alias="MAX_QUERY_CHARS")
    max_top_k: int = Field(default=10, ge=1, alias="MAX_TOP_K")
    redact_pii_in_input: bool = Field(default=True, alias="REDACT_PII_IN_INPUT")
    redact_pii_in_output: bool = Field(default=True, alias="REDACT_PII_IN_OUTPUT")
    block_indirect_injection: bool = Field(default=True, alias="BLOCK_INDIRECT_INJECTION")
    strip_markdown_images: bool = Field(default=True, alias="STRIP_MARKDOWN_IMAGES")
    enable_rate_limit: bool = Field(default=True, alias="ENABLE_RATE_LIMIT")
    rate_limit_requests: int = Field(default=30, ge=1, alias="RATE_LIMIT_REQUESTS")
    rate_limit_window_seconds: int = Field(
        default=60,
        ge=1,
        alias="RATE_LIMIT_WINDOW_SECONDS",
    )
    trust_proxy_headers: bool = Field(default=False, alias="TRUST_PROXY_HEADERS")
    enable_response_cache: bool = Field(default=True, alias="ENABLE_RESPONSE_CACHE")
    cache_ttl_seconds: int = Field(default=300, ge=1, alias="CACHE_TTL_SECONDS")
    cache_max_entries: int = Field(default=256, ge=1, alias="CACHE_MAX_ENTRIES")
    enable_cost_tracking: bool = Field(default=True, alias="ENABLE_COST_TRACKING")
    enable_tracing: bool = Field(default=True, alias="ENABLE_TRACING")
    phoenix_project_name: str = Field(default="ai-prod-rag", alias="PHOENIX_PROJECT_NAME")
    phoenix_collector_endpoint: str = Field(
        default="http://localhost:6006/v1/traces",
        alias="PHOENIX_COLLECTOR_ENDPOINT",
    )

    @property
    def active_embedding_model(self) -> str:
        """Return the model name for the currently active embedder provider."""
        if self.embedder_provider == "fastembed":
            return self.fastembed_model
        return self.embedding_model

    @property
    def active_llm_model(self) -> str:
        """Return the model name for the currently active LLM provider."""
        if self.llm_provider == "openai_compatible":
            return self.openai_model
        return self.gemini_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from `.env`."""
    return Settings()  # type: ignore[call-arg]
