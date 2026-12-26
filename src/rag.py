"""Core RAG pipeline orchestrating guardrails, hybrid retrieval, reranking, and generation."""

import json
import time
from collections.abc import Callable

from src.config import Settings, get_settings
from src.embedder import build_embedder
from src.finops import CostEstimator, MetricsRegistry, build_response_cache
from src.guardrails import ALL_QUARANTINED_REFUSAL, GuardrailViolation, build_guardrails
from src.interfaces import (
    ContextGuardrail,
    Embedder,
    InputGuardrail,
    LexicalStore,
    LLMClient,
    OutputGuardrail,
    RAGResult,
    Reranker,
    ResponseCache,
    RetrievedChunk,
    VectorStore,
)
from src.llm import build_llm_client
from src.observability import get_tracer
from src.reranker import FlashRankReranker
from src.store import BM25Index, ChromaVectorStore, reciprocal_rank_fusion


class RAGPipeline:
    """Coordinates guardrails, retrieval (dense or hybrid+RRF), reranking, and generation."""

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
        input_guardrail: InputGuardrail | None = None,
        context_guardrail: ContextGuardrail | None = None,
        output_guardrail: OutputGuardrail | None = None,
        response_cache: ResponseCache | None = None,
        cost_estimator: CostEstimator | None = None,
        metrics_registry: MetricsRegistry | None = None,
        corpus_version_fn: Callable[[], int] | None = None,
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
        self._input_guardrail = input_guardrail
        self._context_guardrail = context_guardrail
        self._output_guardrail = output_guardrail
        self._response_cache = response_cache
        self._cost_estimator = cost_estimator
        self._metrics_registry = metrics_registry
        self._corpus_version_fn = corpus_version_fn

    def query(self, question: str, top_k: int | None = None) -> RAGResult:
        """Run input guardrail, retrieve, run context guardrail, generate, and sanitize output."""
        t0 = time.perf_counter()
        requested_k = top_k if top_k is not None else self._default_top_k
        tracer = get_tracer(__name__)

        use_hybrid = self._retrieval_mode == "hybrid" and self._lexical_store is not None
        input_redactions: list[str] = []
        output_redactions: list[str] = []
        all_redactions: list[str] = []
        quarantined_ids: list[str] = []

        with tracer.start_as_current_span("rag.query") as query_span:
            query_span.set_attribute("openinference.span.kind", "CHAIN")
            query_span.set_attribute("rag.retrieval_mode", "hybrid" if use_hybrid else "dense")
            query_span.set_attribute("rag.reranker_enabled", self._reranker is not None)

            # 1. Input guardrail runs BEFORE setting input.value, cache lookup, embedding, or retrieval.
            safe_question = question
            k = requested_k
            if self._input_guardrail is not None:
                with tracer.start_as_current_span("rag.guardrail_input") as inp_span:
                    try:
                        inp_res = self._input_guardrail.check(question, requested_k)
                    except GuardrailViolation as exc:
                        inp_span.set_attribute("guardrail.action", "block")
                        inp_span.set_attribute("guardrail.category", exc.category)
                        inp_span.set_attribute("guardrail.findings", exc.findings)
                        query_span.set_attribute("guardrail.blocked", True)
                        query_span.set_attribute("guardrail.block_stage", "input")
                        if self._metrics_registry is not None:
                            self._metrics_registry.record_guardrail_block()
                        raise
                    safe_question = inp_res.text
                    k = inp_res.top_k
                    input_redactions = list(inp_res.redactions)
                    all_redactions.extend(input_redactions)
                    inp_span.set_attribute("guardrail.action", inp_res.action)
                    inp_span.set_attribute("guardrail.findings", inp_res.findings)
                    inp_span.set_attribute("guardrail.redactions", inp_res.redactions)
                    inp_span.set_attribute("guardrail.clamped_top_k", k)
                    inp_span.set_attribute("guardrail.latency_ms", inp_res.latency_ms)

            # Only log post-guardrail redacted question into OTel trace attributes.
            query_span.set_attribute("input.value", safe_question)
            query_span.set_attribute("rag.question", safe_question)
            query_span.set_attribute("rag.top_k", k)

            # 1b. Config-aware TTL cache lookup runs AFTER input guardrails and BEFORE retrieval/LLM.
            cache_key: str | None = None
            if self._response_cache is not None:
                embedder_id = (
                    f"{getattr(self._embedder, 'provider', 'unknown')}:"
                    f"{getattr(self._embedder, 'model_name', type(self._embedder).__name__)}"
                )
                llm_id = (
                    f"{getattr(self._llm_client, 'provider', 'unknown')}:"
                    f"{getattr(self._llm_client, 'model_name', type(self._llm_client).__name__)}"
                )
                corpus_version = (
                    self._corpus_version_fn() if self._corpus_version_fn is not None else 1
                )
                cache_key = self._response_cache.make_key(
                    question=safe_question,
                    top_k=k,
                    embedder_id=embedder_id,
                    llm_id=llm_id,
                    retrieval_mode="hybrid" if use_hybrid else "dense",
                    reranker_model=self._reranker.model_name if self._reranker is not None else "none",
                    corpus_version=corpus_version,
                )
                cached = self._response_cache.get(cache_key)
                if cached is not None:
                    merged_redactions = list(input_redactions)
                    for item in cached.guardrail_redactions:
                        if item not in merged_redactions:
                            merged_redactions.append(item)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    hit_result = cached.model_copy(
                        deep=True,
                        update={
                            "question": safe_question,
                            "latency_ms": latency_ms,
                            "retrieval_latency_ms": 0.0,
                            "generation_latency_ms": 0.0,
                            "guardrail_redactions": merged_redactions,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "estimated_cost_usd": 0.0,
                            "cache_hit": True,
                        },
                    )
                    query_span.set_attribute("cache.hit", True)
                    query_span.set_attribute("finops.prompt_tokens", 0)
                    query_span.set_attribute("finops.completion_tokens", 0)
                    query_span.set_attribute("finops.estimated_cost_usd", 0.0)
                    query_span.set_attribute("output.value", hit_result.answer)
                    query_span.set_attribute("rag.answer_length", len(hit_result.answer))
                    query_span.set_attribute("rag.retrieval_latency_ms", 0.0)
                    query_span.set_attribute("rag.generation_latency_ms", 0.0)
                    query_span.set_attribute("rag.latency_ms", latency_ms)
                    if self._metrics_registry is not None:
                        self._metrics_registry.record_query(
                            cache_hit=True,
                            prompt_tokens=0,
                            completion_tokens=0,
                            estimated_cost_usd=0.0,
                            quarantined_count=0,
                            redaction_count=len(merged_redactions),
                            output_replaced=False,
                        )
                    return hit_result

            query_span.set_attribute("cache.hit", False)

            candidate_k = max(self._hybrid_candidate_k, k) if (use_hybrid or self._reranker) else k

            # 2. Retrieval (dense or hybrid + RRF) and optional reranking.
            with tracer.start_as_current_span("rag.retrieve") as retrieve_span:
                retrieve_span.set_attribute("openinference.span.kind", "RETRIEVER")
                retrieve_span.set_attribute("input.value", safe_question)
                retrieve_span.set_attribute("rag.top_k", k)
                retrieve_span.set_attribute("rag.candidate_k", candidate_k)
                retrieve_span.set_attribute(
                    "rag.retrieval_mode",
                    "hybrid" if use_hybrid else "dense",
                )
                retrieve_span.set_attribute("rag.reranker_enabled", self._reranker is not None)

                t_ret = time.perf_counter()
                query_embedding = self._embedder.embed_query(safe_question)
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
                        bm25_chunks = self._lexical_store.search(safe_question, top_k=candidate_k)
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
                        chunks = self._reranker.rerank(safe_question, candidates, top_k=k)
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

            # 3. Context guardrail quarantines poisoned chunks before prompt assembly.
            if self._context_guardrail is not None:
                with tracer.start_as_current_span("rag.guardrail_context") as ctx_span:
                    ctx_res = self._context_guardrail.check(chunks)
                    chunks = ctx_res.chunks
                    quarantined_ids = ctx_res.quarantined_chunk_ids
                    ctx_span.set_attribute("guardrail.action", ctx_res.action)
                    ctx_span.set_attribute("guardrail.findings", ctx_res.findings)
                    ctx_span.set_attribute("guardrail.quarantined_count", len(quarantined_ids))
                    ctx_span.set_attribute("guardrail.quarantined_chunk_ids", quarantined_ids)
                    ctx_span.set_attribute("guardrail.latency_ms", ctx_res.latency_ms)

                # Short-circuit without invoking the LLM if all retrieved chunks were quarantined.
                if not chunks:
                    answer = ALL_QUARANTINED_REFUSAL
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    query_span.set_attribute("output.value", answer)
                    query_span.set_attribute("rag.answer_length", len(answer))
                    query_span.set_attribute("rag.generation_latency_ms", 0.0)
                    query_span.set_attribute("rag.latency_ms", latency_ms)
                    query_span.set_attribute("finops.prompt_tokens", 0)
                    query_span.set_attribute("finops.completion_tokens", 0)
                    query_span.set_attribute("finops.estimated_cost_usd", 0.0)
                    if self._metrics_registry is not None:
                        self._metrics_registry.record_query(
                            cache_hit=False,
                            prompt_tokens=0,
                            completion_tokens=0,
                            estimated_cost_usd=0.0,
                            quarantined_count=len(quarantined_ids),
                            redaction_count=len(all_redactions),
                            output_replaced=False,
                        )
                    return RAGResult(
                        question=safe_question,
                        answer=answer,
                        chunks=[],
                        latency_ms=latency_ms,
                        retrieval_latency_ms=retrieval_latency_ms,
                        generation_latency_ms=0.0,
                        guardrail_redactions=all_redactions,
                        quarantined_chunk_ids=quarantined_ids,
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        cache_hit=False,
                    )

            # 4. LLM generation with structurally isolated <retrieved_context> blocks.
            t_gen = time.perf_counter()
            prompt_tokens: int | None = None
            completion_tokens: int | None = None
            gen_with_usage = getattr(self._llm_client, "generate_with_usage", None)
            if callable(gen_with_usage):
                llm_resp = gen_with_usage(question=safe_question, context_chunks=chunks)
                raw_answer = llm_resp.text
                prompt_tokens = llm_resp.prompt_tokens
                completion_tokens = llm_resp.completion_tokens
            else:
                raw_answer = self._llm_client.generate(question=safe_question, context_chunks=chunks)
            generation_latency_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

            # 5. Output guardrail sanitizes PII/secrets, strips external images, blocks prompt leaks.
            answer = raw_answer
            output_action = "allow"
            if self._output_guardrail is not None:
                with tracer.start_as_current_span("rag.guardrail_output") as out_span:
                    out_res = self._output_guardrail.check(raw_answer)
                    answer = out_res.text
                    output_action = out_res.action
                    output_redactions = list(out_res.redactions)
                    for item in output_redactions:
                        if item not in all_redactions:
                            all_redactions.append(item)
                    out_span.set_attribute("guardrail.action", out_res.action)
                    out_span.set_attribute("guardrail.findings", out_res.findings)
                    out_span.set_attribute("guardrail.redactions", out_res.redactions)
                    out_span.set_attribute("guardrail.latency_ms", out_res.latency_ms)

            estimated_cost_usd: float | None = None
            if self._cost_estimator is not None:
                llm_provider = str(getattr(self._llm_client, "provider", "unknown"))
                llm_model = str(
                    getattr(self._llm_client, "model_name", type(self._llm_client).__name__)
                )
                estimated_cost_usd = self._cost_estimator.estimate(
                    provider=llm_provider,
                    model=llm_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    base_url=getattr(self._llm_client, "base_url", None),
                )

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # Only log post-guardrail sanitized answer into OTel trace attributes.
            query_span.set_attribute("output.value", answer)
            query_span.set_attribute("rag.answer_length", len(answer))
            query_span.set_attribute("rag.generation_latency_ms", generation_latency_ms)
            query_span.set_attribute("rag.latency_ms", latency_ms)
            if prompt_tokens is not None:
                query_span.set_attribute("finops.prompt_tokens", prompt_tokens)
            if completion_tokens is not None:
                query_span.set_attribute("finops.completion_tokens", completion_tokens)
            if estimated_cost_usd is not None:
                query_span.set_attribute("finops.estimated_cost_usd", estimated_cost_usd)

            result = RAGResult(
                question=safe_question,
                answer=answer,
                chunks=chunks,
                latency_ms=latency_ms,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=generation_latency_ms,
                guardrail_redactions=all_redactions,
                quarantined_chunk_ids=quarantined_ids,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_usd=estimated_cost_usd,
                cache_hit=False,
            )

            # Never cache security refusals (quarantined chunks or replaced prompt leaks).
            # Store only output_redactions in cached entry so prior callers' input redactions never leak.
            if (
                self._response_cache is not None
                and cache_key is not None
                and not quarantined_ids
                and output_action != "replace"
            ):
                cacheable = result.model_copy(
                    deep=True,
                    update={"guardrail_redactions": list(output_redactions)},
                )
                self._response_cache.set(cache_key, cacheable)

            if self._metrics_registry is not None:
                self._metrics_registry.record_query(
                    cache_hit=False,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    estimated_cost_usd=estimated_cost_usd,
                    quarantined_count=len(quarantined_ids),
                    redaction_count=len(all_redactions),
                    output_replaced=output_action == "replace",
                )

            return result


def build_rag_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Construct the configured RAG pipeline (swappable guardrails, embedder, retriever, LLM)."""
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
    input_guard, context_guard, output_guard = build_guardrails(cfg)
    response_cache = build_response_cache(cfg)
    cost_estimator = CostEstimator() if cfg.enable_cost_tracking else None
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
        input_guardrail=input_guard,
        context_guardrail=context_guard,
        output_guardrail=output_guard,
        response_cache=response_cache,
        cost_estimator=cost_estimator,
    )
