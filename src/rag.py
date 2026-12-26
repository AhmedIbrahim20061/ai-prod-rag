"""Core RAG pipeline orchestrating embedding, retrieval, and generation."""

import json
import time

from src.config import Settings, get_settings
from src.interfaces import Embedder, LLMClient, RAGResult, VectorStore
from src.llm import GeminiLLMClient
from src.observability import get_tracer
from src.store import ChromaVectorStore, GeminiEmbedder


class RAGPipeline:
    """Coordinates query embedding, top-k retrieval, and grounded LLM generation."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        llm_client: LLMClient,
        default_top_k: int = 3,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm_client = llm_client
        self._default_top_k = default_top_k

    def query(self, question: str, top_k: int | None = None) -> RAGResult:
        """Retrieve relevant chunks and generate an answer while measuring latency."""
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self._default_top_k
        tracer = get_tracer(__name__)

        with tracer.start_as_current_span("rag.query") as query_span:
            query_span.set_attribute("openinference.span.kind", "CHAIN")
            query_span.set_attribute("input.value", question)
            query_span.set_attribute("rag.question", question)
            query_span.set_attribute("rag.top_k", k)

            with tracer.start_as_current_span("rag.retrieve") as retrieve_span:
                retrieve_span.set_attribute("openinference.span.kind", "RETRIEVER")
                retrieve_span.set_attribute("input.value", question)
                retrieve_span.set_attribute("rag.top_k", k)

                t_ret = time.perf_counter()
                query_embedding = self._embedder.embed_query(question)
                chunks = self._vector_store.query(query_embedding, top_k=k)
                retrieval_latency_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

                retrieve_span.set_attribute("rag.retrieved_count", len(chunks))
                retrieve_span.set_attribute("rag.chunk_ids", [chunk.id for chunk in chunks])
                retrieve_span.set_attribute(
                    "rag.sources",
                    [str(chunk.metadata.get("source", "unknown")) for chunk in chunks],
                )
                retrieve_span.set_attribute(
                    "rag.distances",
                    [float(chunk.distance) for chunk in chunks],
                )
                retrieve_span.set_attribute("rag.retrieval_latency_ms", retrieval_latency_ms)

                for i, chunk in enumerate(chunks):
                    retrieve_span.set_attribute(f"retrieval.documents.{i}.document.id", chunk.id)
                    retrieve_span.set_attribute(
                        f"retrieval.documents.{i}.document.content",
                        chunk.text,
                    )
                    retrieve_span.set_attribute(
                        f"retrieval.documents.{i}.document.score",
                        round(1.0 - float(chunk.distance), 6),
                    )
                    retrieve_span.set_attribute(
                        f"retrieval.documents.{i}.document.metadata",
                        json.dumps(chunk.metadata),
                    )

            if not chunks:
                raise ValueError("No documents indexed. Call POST /ingest first.")

            answer = self._llm_client.generate(question=question, context_chunks=chunks)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            query_span.set_attribute("output.value", answer)
            query_span.set_attribute("rag.answer_length", len(answer))
            query_span.set_attribute("rag.latency_ms", latency_ms)

            return RAGResult(
                question=question,
                answer=answer,
                chunks=chunks,
                latency_ms=latency_ms,
            )


def build_rag_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Construct the default Gemini + ChromaDB RAG pipeline."""
    cfg = settings or get_settings()
    embedder = GeminiEmbedder(
        api_key=cfg.gemini_api_key,
        model=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
    )
    vector_store = ChromaVectorStore(
        persist_directory=cfg.chroma_dir,
        collection_name=cfg.chroma_collection,
    )
    llm_client = GeminiLLMClient(
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_model,
    )
    return RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=llm_client,
        default_top_k=cfg.top_k,
    )
