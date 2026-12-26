"""FastAPI HTTP interface for the RAG system (v1 dense and v2 hybrid+rerank)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.embedder import build_embedder
from src.guardrails import GuardrailViolation, build_guardrails
from src.ingest import build_chunker, ingest_documents
from src.interfaces import Embedder, LLMClient
from src.llm import build_llm_client
from src.observability import init_tracing
from src.rag import RAGPipeline
from src.reranker import FlashRankReranker
from src.store import BM25Index, ChromaVectorStore


class HealthResponse(BaseModel):
    """Service status and active model/retrieval configuration metadata."""

    status: str
    llm_provider: str
    model: str
    embedder_provider: str
    embedding_model: str
    chunker_strategy: str
    retrieval_mode: str
    enable_reranker: bool
    guardrails_enabled: bool
    indexed_chunks: int


class IngestRequest(BaseModel):
    """Optional override for the directory to ingest."""

    raw_dir: str | None = None


class IngestResponse(BaseModel):
    """Result summary for an ingestion run."""

    files_processed: int
    chunks_upserted: int
    total_chunks_in_store: int
    sources: list[str]
    latency_ms: float


class QueryRequest(BaseModel):
    """Request body for RAG querying (bounds enforced by InputGuardrail)."""

    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1)


class ChunkResponse(BaseModel):
    """Retrieved chunk payload returned alongside the generated answer."""

    id: str
    text: str
    metadata: dict[str, str | int | float]
    distance: float
    score: float | None = None


class QueryResponse(BaseModel):
    """Response body for RAG querying."""

    question: str
    answer: str
    chunks: list[ChunkResponse]
    latency_ms: float
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    guardrail_redactions: list[str] = Field(default_factory=list)
    quarantined_chunk_ids: list[str] = Field(default_factory=list)


@lru_cache(maxsize=1)
def get_vector_store() -> ChromaVectorStore:
    """Return the process-cached persistent ChromaDB store."""
    cfg = get_settings()
    return ChromaVectorStore(
        persist_directory=cfg.chroma_dir,
        collection_name=cfg.chroma_collection,
    )


@lru_cache(maxsize=1)
def get_lexical_store() -> BM25Index:
    """Return the process-cached persistent BM25S lexical index."""
    cfg = get_settings()
    return BM25Index(persist_directory=cfg.bm25_dir)


@lru_cache(maxsize=1)
def get_reranker() -> FlashRankReranker | None:
    """Return the process-cached FlashRank reranker when enabled."""
    cfg = get_settings()
    if not cfg.enable_reranker:
        return None
    return FlashRankReranker(
        model_name=cfg.reranker_model,
        cache_dir=cfg.flashrank_cache_dir,
    )


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Return the process-cached embedder (`fastembed` or `gemini`)."""
    return build_embedder(get_settings())


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    """Return the process-cached LLM client (`gemini` or `openai_compatible`)."""
    return build_llm_client(get_settings())


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    """Return the process-cached RAG pipeline."""
    cfg = get_settings()
    input_guard, context_guard, output_guard = build_guardrails(cfg)
    return RAGPipeline(
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        llm_client=get_llm_client(),
        default_top_k=cfg.top_k,
        lexical_store=get_lexical_store() if cfg.retrieval_mode == "hybrid" else None,
        reranker=get_reranker(),
        retrieval_mode=cfg.retrieval_mode,
        hybrid_candidate_k=cfg.hybrid_candidate_k,
        rrf_k=cfg.rrf_k,
        input_guardrail=input_guard,
        context_guardrail=context_guard,
        output_guardrail=output_guard,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize tracing before handling requests and flush/close resources on shutdown."""
    tracer_provider = init_tracing(get_settings())
    try:
        yield
    finally:
        if get_llm_client.cache_info().currsize > 0:
            client = get_llm_client()
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()
        if tracer_provider is not None:
            tracer_provider.force_flush()


app = FastAPI(
    title="Production AI Engineering Lab — RAG API v2",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_settings),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Return service health, configured models/retrieval strategy, and chunk count."""
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        model=settings.active_llm_model,
        embedder_provider=settings.embedder_provider,
        embedding_model=settings.active_embedding_model,
        chunker_strategy=settings.chunker_strategy,
        retrieval_mode=settings.retrieval_mode,
        enable_reranker=settings.enable_reranker,
        guardrails_enabled=settings.enable_guardrails,
        indexed_chunks=vector_store.count(),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    request: IngestRequest | None = None,
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(get_embedder),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    lexical_store: BM25Index = Depends(get_lexical_store),
) -> IngestResponse:
    """Reset and re-ingest `.pdf`, `.md`, and `.txt` documents into ChromaDB and BM25S."""
    target_dir = Path(request.raw_dir) if (request and request.raw_dir) else settings.raw_data_dir
    chunker = build_chunker(settings)
    try:
        result = ingest_documents(
            raw_dir=target_dir,
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
            lexical_store=lexical_store,
            reset_store=True,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestResponse(**result.model_dump())


@app.post("/query", response_model=QueryResponse)
def query(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Retrieve top-k chunks and generate a grounded answer."""
    try:
        result = pipeline.query(question=request.question, top_k=request.top_k)
    except GuardrailViolation as exc:
        raise HTTPException(status_code=400, detail=exc.safe_message) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        chunks=[ChunkResponse(**c.model_dump()) for c in result.chunks],
        latency_ms=result.latency_ms,
        retrieval_latency_ms=result.retrieval_latency_ms,
        generation_latency_ms=result.generation_latency_ms,
        guardrail_redactions=result.guardrail_redactions,
        quarantined_chunk_ids=result.quarantined_chunk_ids,
    )
