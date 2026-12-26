"""Swappable module protocols and shared typed data models for the RAG pipeline."""

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

GuardrailAction = Literal["allow", "redact", "block", "quarantine", "replace"]


class DocumentChunk(BaseModel):
    """A single chunk produced from a source document prior to embedding."""

    id: str
    text: str
    metadata: dict[str, str | int] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval with distance and optional ranking score."""

    id: str
    text: str
    metadata: dict[str, str | int | float] = Field(default_factory=dict)
    distance: float
    score: float | None = None


class LLMResponse(BaseModel):
    """Generated text paired with optional token usage metadata from the provider."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class RateLimitDecision(BaseModel):
    """Outcome of checking a client request against a rate limiter window."""

    allowed: bool
    remaining: int
    retry_after_seconds: float
    limit: int


class RAGResult(BaseModel):
    """Output of a single RAG query execution."""

    question: str
    answer: str
    chunks: list[RetrievedChunk]
    latency_ms: float
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    guardrail_redactions: list[str] = Field(default_factory=list)
    quarantined_chunk_ids: list[str] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None
    cache_hit: bool = False


class InputGuardrailResult(BaseModel):
    """Outcome of running input validation, injection checks, and PII redaction."""

    text: str
    top_k: int
    action: GuardrailAction
    redactions: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class ContextGuardrailResult(BaseModel):
    """Outcome of scanning retrieved context chunks for indirect prompt injection."""

    chunks: list[RetrievedChunk]
    quarantined_chunk_ids: list[str] = Field(default_factory=list)
    action: GuardrailAction
    findings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class OutputGuardrailResult(BaseModel):
    """Outcome of sanitizing the generated answer prior to returning it."""

    text: str
    action: GuardrailAction
    redactions: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class IngestResult(BaseModel):
    """Summary returned after ingesting documents into the vector store."""

    files_processed: int
    chunks_upserted: int
    total_chunks_in_store: int
    sources: list[str]
    latency_ms: float


@runtime_checkable
class Chunker(Protocol):
    """Splits raw document text into deterministic chunks."""

    def chunk(self, text: str, source: str) -> list[DocumentChunk]:
        """Split document text and tag each chunk with its source identifier."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Converts document chunks and user queries into dense vectors."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    """Persists and queries embedded document chunks."""

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Insert or update chunks with their precomputed embeddings."""
        ...

    def query(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the top_k closest chunks to the query embedding."""
        ...

    def count(self) -> int:
        """Return the total number of chunks currently stored."""
        ...

    def reset(self) -> None:
        """Clear all stored chunks so re-ingestion starts cleanly."""
        ...


@runtime_checkable
class LexicalStore(Protocol):
    """Persists and searches chunks using lexical (e.g., BM25) matching."""

    def build(self, chunks: list[DocumentChunk]) -> int:
        """Rebuild the lexical index from the provided document chunks."""
        ...

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to top_k lexically matching chunks with positive scores."""
        ...

    def count(self) -> int:
        """Return the total number of indexed lexical chunks."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Re-scores candidate chunks jointly against a query."""

    model_name: str

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Return the top_k candidate chunks ordered by descending relevance score."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Generates grounded answers from retrieved context chunks."""

    def generate(self, question: str, context_chunks: list[RetrievedChunk]) -> str:
        """Answer a question using only the provided context chunks."""
        ...


@runtime_checkable
class InputGuardrail(Protocol):
    """Validates and sanitizes user queries before embedding, retrieval, and tracing."""

    def check(self, text: str, top_k: int) -> InputGuardrailResult:
        """Validate/clamp request inputs, block attacks, and redact PII/secrets."""
        ...


@runtime_checkable
class ContextGuardrail(Protocol):
    """Scans and quarantines poisoned retrieved chunks prior to prompt assembly."""

    def check(self, chunks: list[RetrievedChunk]) -> ContextGuardrailResult:
        """Filter indirect prompt injection payloads from retrieved context chunks."""
        ...


@runtime_checkable
class OutputGuardrail(Protocol):
    """Sanitizes LLM responses before returning them to the caller."""

    def check(self, text: str) -> OutputGuardrailResult:
        """Redact PII/secrets, block prompt leakage, and neutralize exfiltration links."""
        ...


@runtime_checkable
class RateLimiter(Protocol):
    """Enforces per-client request quotas over a time window."""

    def check(self, client_key: str) -> RateLimitDecision:
        """Record an attempt for `client_key` if allowed and return quota decision."""
        ...

    def reset(self) -> None:
        """Clear all tracked client request windows."""
        ...


@runtime_checkable
class ResponseCache(Protocol):
    """Stores and retrieves config-aware cached RAG responses."""

    def make_key(
        self,
        *,
        question: str,
        top_k: int,
        embedder_id: str,
        llm_id: str,
        retrieval_mode: str,
        reranker_model: str,
        corpus_version: int,
    ) -> str:
        """Compute a deterministic cache key scoped to query and active pipeline config."""
        ...

    def get(self, key: str) -> RAGResult | None:
        """Return a fresh copy of the cached result if present and unexpired."""
        ...

    def set(self, key: str, value: RAGResult) -> None:
        """Insert or update a cached result for `key`."""
        ...

    def clear(self) -> None:
        """Evict all cached entries."""
        ...

    def size(self) -> int:
        """Return the number of live cached entries."""
        ...
