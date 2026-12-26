"""Core RAG pipeline orchestrating dense/hybrid retrieval, reranking, and generation."""

import json
import time

from src.config import Settings, get_settings
from src.embedder import build_embedder
from src.interfaces import (
    Embedder,
    LexicalStore,
    LLMClient,
    RAGResult,
    Reranker,
    RetrievedChunk,
    VectorStore,
)
from src.llm import build_llm_client
from src.observability import get_tracer
from src.reranker import FlashRankReranker
from src.store import BM25Index, ChromaVectorStore, reciprocal_rank_fusion


class RAGPipeline:
    """Coordinates retrieval (dense or hybrid+RRF), optional reranking, and LLM generation."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        llm_client: LLMClient,
        default_top_k: int = 5,
        lexical_store: LexicalStore | None = None,
        reranker: Reranker | None = None,
        retrieval_mode: str = "hybrid",
        hybrid_candidate_k: int = 15,
        rrf_k: int = 60,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm_client = llm_client
        self._default_top_k = default_top_k
        self._lexical_store = lexical_store
        self._reranker = reranker
        self._retrieval_mode = retrieval_mode
        self._hybrid_candidate_k = hybrid_candidate_k
        self._rrf_k = rrf_k

    def query(self, question: str, top_k: int | None = None) -> RAGResult:
        """Retrieve relevant chunks and generate an answer while measuring latency."""
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self._default_top_k
        tracer = get_tracer(__name__)

        use_hybrid = self._retrieval_mode == "hybrid" and self._lexical_store is not None
        candidate_k = max(self._hybrid_candidate_k, k) if (use_hybrid or self._reranker) else k

        with tracer.start_as_current_span("rag.query") as query_span:
            query_span.set_attribute("openinference.span.kind", "CHAIN")
            query_span.set_attribute("input.value", question)
            query_span.set_attribute("rag.question", question)
            query_span.set_attribute("rag.top_k", k)
            query_span.set_attribute("rag.retrieval_mode", "hybrid" if use_hybrid else "dense")
            query_span.set_attribute("rag.reranker_enabled", self._reranker is not None)

            with tracer.start_as_current_span("rag.retrieve") as retrieve_span:
                retrieve_span.set_attribute("openinference.span.kind", "RETRIEVER")
                retrieve_span.set_attribute("input.value", question)
                retrieve_span.set_attribute("rag.top_k", k)
                retrieve_span.set_attribute("rag.candidate_k", candidate_k)
                retrieve_span.set_attribute(
                    "rag.retrieval_mode",
                    "hybrid" if use_hybrid else "dense",
                )
                retrieve_span.set_attribute("rag.reranker_enabled", self._reranker is not None)

                t_ret = time.perf_counter()
                query_embedding = self._embedder.embed_query(question)
                if isinstance(self._vector_store, ChromaVectorStore):
                    dense_chunks = self._vector_store.query(
                        query_embedding,
                        top_k=candidate_k,
                        embedder_model=getattr(self._embedder, "model_name", None),
                    )
                else:
                    dense_chunks = self._vector_store.query(query_embedding, top_k=candidate_k)

                candidates: list[RetrievedChunk]
                if use_hybrid and self._lexical_store is not None:
                    with tracer.start_as_current_span("rag.bm25_search") as bm25_span:
                        t_bm25 = time.perf_counter()
                        bm25_chunks = self._lexical_store.search(question, top_k=candidate_k)
                        bm25_latency_ms = round((time.perf_counter() - t_bm25) * 1000.0, 2)
                        bm25_span.set_attribute("rag.bm25_candidate_count", len(bm25_chunks))
                        bm25_span.set_attribute(
                            "rag.bm25_chunk_ids",
                            [c.id for c in bm25_chunks],
                        )
                        bm25_span.set_attribute("rag.bm25_latency_ms", bm25_latency_ms)

                    with tracer.start_as_current_span("rag.rrf_fusion") as rrf_span:
                        fusion_top_k = candidate_k if self._reranker is not None else k
                        ranked_lists: list[list[RetrievedChunk]] = [dense_chunks]
                        if bm25_chunks:
                            ranked_lists.append(bm25_chunks)
                        candidates = reciprocal_rank_fusion(
                            ranked_lists,
                            rrf_k=self._rrf_k,
                            top_k=fusion_top_k,
                        )
                        rrf_span.set_attribute("rag.rrf_k", self._rrf_k)
                        rrf_span.set_attribute("rag.fused_count", len(candidates))
                        rrf_span.set_attribute(
                            "rag.fused_chunk_ids",
                            [c.id for c in candidates],
                        )
                        rrf_span.set_attribute(
                            "rag.rrf_top_scores",
                            [float(c.score or 0.0) for c in candidates],
                        )
                else:
                    candidates = dense_chunks[: (candidate_k if self._reranker is not None else k)]

                if self._reranker is not None and candidates:
                    with tracer.start_as_current_span("rag.rerank") as rerank_span:
                        t_rerank = time.perf_counter()
                        chunks = self._reranker.rerank(question, candidates, top_k=k)
                        rerank_latency_ms = round((time.perf_counter() - t_rerank) * 1000.0, 2)
                        rerank_span.set_attribute("rag.reranker_model", self._reranker.model_name)
                        rerank_span.set_attribute("rag.rerank_input_count", len(candidates))
                        rerank_span.set_attribute("rag.rerank_output_count", len(chunks))
                        rerank_span.set_attribute("rag.rerank_chunk_ids", [c.id for c in chunks])
                        rerank_span.set_attribute(
                            "rag.rerank_scores",
                            [float(c.score or 0.0) for c in chunks],
                        )
                        rerank_span.set_attribute("rag.rerank_latency_ms", rerank_latency_ms)
                else:
                    chunks = candidates[:k]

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
                    doc_score = (
                        round(float(chunk.score), 6)
                        if chunk.score is not None
                        else round(1.0 - float(chunk.distance), 6)
                    )
                    retrieve_span.set_attribute(f"retrieval.documents.{i}.document.id", chunk.id)
                    retrieve_span.set_attribute(
                        f"retrieval.documents.{i}.document.content",
                        chunk.text,
                    )
                    retrieve_span.set_attribute(
                        f"retrieval.documents.{i}.document.score",
                        doc_score,
                    )
                    retrieve_span.set_attribute(
                        f"retrieval.documents.{i}.document.metadata",
                        json.dumps(chunk.metadata),
                    )

            if not chunks:
                raise ValueError("No documents indexed. Call POST /ingest first.")

            t_gen = time.perf_counter()
            answer = self._llm_client.generate(question=question, context_chunks=chunks)
            generation_latency_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            query_span.set_attribute("output.value", answer)
            query_span.set_attribute("rag.answer_length", len(answer))
            query_span.set_attribute("rag.generation_latency_ms", generation_latency_ms)
            query_span.set_attribute("rag.latency_ms", latency_ms)

            return RAGResult(
                question=question,
                answer=answer,
                chunks=chunks,
                latency_ms=latency_ms,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=generation_latency_ms,
            )


def build_rag_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Construct the configured RAG pipeline (swappable embedder, retriever, reranker, LLM)."""
    cfg = settings or get_settings()
    embedder = build_embedder(cfg)
    vector_store = ChromaVectorStore(
        persist_directory=cfg.chroma_dir,
        collection_name=cfg.chroma_collection,
    )
    llm_client = build_llm_client(cfg)
    lexical_store = (
        BM25Index(persist_directory=cfg.bm25_dir) if cfg.retrieval_mode == "hybrid" else None
    )
    reranker = (
        FlashRankReranker(
            model_name=cfg.reranker_model,
            cache_dir=cfg.flashrank_cache_dir,
        )
        if cfg.enable_reranker
        else None
    )
    return RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=llm_client,
        default_top_k=cfg.top_k,
        lexical_store=lexical_store,
        reranker=reranker,
        retrieval_mode=cfg.retrieval_mode,
        hybrid_candidate_k=cfg.hybrid_candidate_k,
        rrf_k=cfg.rrf_k,
    )
