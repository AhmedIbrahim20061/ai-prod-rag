"""FastAPI HTTP interface for the baseline RAG system."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.ingest import FixedSizeChunker, ingest_documents
from src.llm import GeminiLLMClient
from src.observability import init_tracing
from src.rag import RAGPipeline
from src.store import ChromaVectorStore, GeminiEmbedder


class HealthResponse(BaseModel):
    """Service status and active model metadata."""

    status: str
    model: str
    embedding_model: str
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
    """Request body for RAG querying."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


class ChunkResponse(BaseModel):
    """Retrieved chunk payload returned alongside the generated answer."""

    id: str
    text: str
    metadata: dict[str, str | int | float]
    distance: float


class QueryResponse(BaseModel):
    """Response body for RAG querying."""

    question: str
    answer: str
    chunks: list[ChunkResponse]
    latency_ms: float


@lru_cache(maxsize=1)
def get_vector_store() -> ChromaVectorStore:
    """Return the process-cached persistent ChromaDB store."""
    cfg = get_settings()
    return ChromaVectorStore(
        persist_directory=cfg.chroma_dir,
        collection_name=cfg.chroma_collection,
    )


@lru_cache(maxsize=1)
def get_embedder() -> GeminiEmbedder:
    """Return the process-cached Gemini embedder."""
    cfg = get_settings()
    return GeminiEmbedder(
        api_key=cfg.gemini_api_key,
        model=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
    )


@lru_cache(maxsize=1)
def get_llm_client() -> GeminiLLMClient:
    """Return the process-cached Gemini LLM client."""
    cfg = get_settings()
    return GeminiLLMClient(
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_model,
    )


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    """Return the process-cached RAG pipeline."""
    cfg = get_settings()
    return RAGPipeline(
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        llm_client=get_llm_client(),
        default_top_k=cfg.top_k,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize tracing before handling requests and flush spans on shutdown."""
    tracer_provider = init_tracing(get_settings())
    try:
        yield
    finally:
        if tracer_provider is not None:
            tracer_provider.force_flush()


app = FastAPI(
    title="Production AI Engineering Lab — Baseline RAG v1",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_settings),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Return service health, configured models, and indexed chunk count."""
    return HealthResponse(
        status="ok",
        model=settings.gemini_model,
        embedding_model=settings.embedding_model,
        indexed_chunks=vector_store.count(),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    request: IngestRequest | None = None,
    settings: Settings = Depends(get_settings),
    embedder: GeminiEmbedder = Depends(get_embedder),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> IngestResponse:
    """Ingest `.pdf`, `.md`, and `.txt` documents from `raw_dir` into ChromaDB."""
    target_dir = Path(request.raw_dir) if (request and request.raw_dir) else settings.raw_data_dir
    chunker = FixedSizeChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    try:
        result = ingest_documents(
            raw_dir=target_dir,
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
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
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        chunks=[ChunkResponse(**c.model_dump()) for c in result.chunks],
        latency_ms=result.latency_ms,
    )
