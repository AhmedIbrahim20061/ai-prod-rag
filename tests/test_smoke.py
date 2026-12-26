"""Smoke tests for chunking, batching, observability toggles, evals helpers, and FastAPI."""

from collections import Counter
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import Settings, get_settings
from src.embedder import FastEmbedder, build_embedder
from src.evals import (
    CaseEvalResult,
    EvalReport,
    compute_source_hit,
    format_comparison_markdown,
    load_golden_dataset,
    run_with_backoff,
    summarize_by_category,
    summarize_results,
)
from src.ingest import FixedSizeChunker, MarkdownHeaderChunker, build_chunker
from src.interfaces import DocumentChunk, RetrievedChunk
from src.llm import GeminiLLMClient, OpenAICompatibleLLMClient, build_llm_client
from src.observability import get_tracer, init_tracing
from src.store import BM25Index, ChromaVectorStore, GeminiEmbedder, iter_batches, reciprocal_rank_fusion


@pytest.fixture(autouse=True)
def _disable_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests isolated from external Phoenix collectors."""
    monkeypatch.setenv("ENABLE_TRACING", "false")
    get_settings.cache_clear()


def test_fixed_size_chunker_windows_and_overlap() -> None:
    text = "".join(chr(ord("a") + (i % 26)) for i in range(1200))
    chunker = FixedSizeChunker(chunk_size=500, chunk_overlap=50)

    chunks = chunker.chunk(text, source="docs\\sample.md")

    assert len(chunks) == 3
    assert len(chunks[0].text) == 500
    assert len(chunks[1].text) == 500
    assert len(chunks[2].text) == 300
    # Adjacent windows share exactly 50 overlapping characters.
    assert chunks[0].text[-50:] == chunks[1].text[:50]
    assert chunks[1].text[-50:] == chunks[2].text[:50]
    # IDs are deterministic and use forward slashes.
    assert [c.id for c in chunks] == [
        "docs/sample.md::chunk_0",
        "docs/sample.md::chunk_1",
        "docs/sample.md::chunk_2",
    ]
    assert chunks == chunker.chunk(text, source="docs/sample.md")


def test_fixed_size_chunker_short_document_single_chunk() -> None:
    chunker = FixedSizeChunker(chunk_size=500, chunk_overlap=50)
    chunks = chunker.chunk("Short technical note.", source="note.txt")

    assert len(chunks) == 1
    assert chunks[0].metadata == {
        "source": "note.txt",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": len("Short technical note."),
        "char_count": len("Short technical note."),
    }


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, -1), (100, 100), (100, 150)])
def test_fixed_size_chunker_rejects_invalid_params(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=size, chunk_overlap=overlap)


def test_iter_batches_splits_evenly_and_keeps_remainder() -> None:
    items = list(range(120))
    batches = list(iter_batches(items, batch_size=50))
    assert [len(b) for b in batches] == [50, 50, 20]
    assert [x for b in batches for x in b] == items


def test_query_endpoint_rejects_empty_question() -> None:
    with TestClient(app) as client:
        response = client.post("/query", json={"question": ""})
        assert response.status_code == 422


def test_init_tracing_disabled_returns_none() -> None:
    settings = Settings(GEMINI_API_KEY="test-key", ENABLE_TRACING=False)
    assert init_tracing(settings) is None


def test_get_tracer_works_when_tracing_disabled() -> None:
    tracer = get_tracer("test-tracer")
    with tracer.start_as_current_span("test.noop") as span:
        span.set_attribute("example.key", "value")


def test_golden_dataset_schema_and_distribution() -> None:
    raw_dir = Path("data/raw")
    raw_files = {p.name for p in raw_dir.iterdir() if p.is_file()}
    cases = load_golden_dataset(Path("data/eval/golden_dataset.json"))

    assert len(cases) == 10
    assert len({c.id for c in cases}) == 10
    assert Counter(c.category for c in cases) == {
        "factual": 4,
        "multi_detail": 4,
        "unanswerable": 2,
    }
    for case in cases:
        assert case.input.strip()
        assert case.expected_output.strip()
        if case.category == "unanswerable":
            assert case.expected_sources == []
        else:
            assert case.expected_sources
            assert set(case.expected_sources).issubset(raw_files)


def test_compute_source_hit() -> None:
    assert compute_source_hit(["a.md"], ["a.md", "b.md"]) is True
    assert compute_source_hit(["a.md", "b.md"], ["a.md", "c.md"]) is False
    assert compute_source_hit(["a.md", "b.md"], ["b.md", "a.md"]) is True
    assert compute_source_hit([], ["a.md"]) is None


def test_summarize_results_excludes_none_values() -> None:
    cases = [
        CaseEvalResult(
            id="c1",
            category="factual",
            input="q1",
            expected_output="e1",
            actual_output="a1",
            expected_sources=["a.md"],
            retrieved_sources=["a.md"],
            retrieved_chunk_ids=["a.md::chunk_0"],
            retrieved_distances=[0.2],
            latency_ms=1000.0,
            source_hit=True,
            faithfulness=1.0,
            answer_relevancy=0.8,
            contextual_recall=0.9,
        ),
        CaseEvalResult(
            id="c2",
            category="multi_detail",
            input="q2",
            expected_output="e2",
            actual_output="a2",
            expected_sources=["b.md"],
            retrieved_sources=["c.md"],
            retrieved_chunk_ids=["c.md::chunk_1"],
            retrieved_distances=[0.3],
            latency_ms=2000.0,
            source_hit=False,
            faithfulness=0.5,
            answer_relevancy=0.6,
            contextual_recall=0.5,
        ),
        CaseEvalResult(
            id="c3",
            category="unanswerable",
            input="q3",
            expected_output="e3",
            actual_output="a3",
            expected_sources=[],
            retrieved_sources=["a.md"],
            retrieved_chunk_ids=["a.md::chunk_2"],
            retrieved_distances=[0.4],
            latency_ms=1500.0,
            source_hit=None,
            faithfulness=1.0,
            answer_relevancy=1.0,
            contextual_recall=None,
        ),
    ]

    summary = summarize_results(cases)
    assert summary.count == 3
    assert summary.avg_latency_ms == 1500.0
    assert summary.source_hit_rate == 0.5
    assert summary.avg_faithfulness == round(2.5 / 3, 4)
    assert summary.avg_answer_relevancy == round(2.4 / 3, 4)
    assert summary.avg_contextual_recall == 0.7

    by_cat = summarize_by_category(cases)
    assert list(by_cat.keys()) == ["factual", "multi_detail", "unanswerable"]
    assert by_cat["unanswerable"].avg_contextual_recall is None
    assert by_cat["unanswerable"].source_hit_rate is None
    assert summary.avg_answerable_relevancy == 0.7


def test_markdown_header_chunker_breadcrumbs_and_code_blocks() -> None:
    md_text = (
        "# Security { #security }\n\n"
        "Overview paragraph.\n\n"
        "## JWT Tokens { #jwt-tokens }\n\n"
        "Use signed tokens.\n\n"
        "```python\n"
        "# this comment is not a heading\n"
        "def verify():\n"
        "    return True\n"
        "```\n\n"
        "### Expiration\n\n"
        + ("Always expire access tokens quickly. " * 40)
    )
    chunker = MarkdownHeaderChunker(chunk_size=400, chunk_overlap=50)
    chunks = chunker.chunk(md_text, source="docs/auth.md")

    assert len(chunks) >= 3
    assert chunks[0].id == "docs/auth.md::md_chunk_0"
    assert chunks[0].text.startswith("[docs/auth.md | Security]")
    assert "{ #security }" not in chunks[0].text

    jwt_chunks = [c for c in chunks if "Security > JWT Tokens" == c.metadata["heading_path"]]
    assert jwt_chunks
    assert "# this comment is not a heading" in jwt_chunks[0].text
    assert "def verify():" in jwt_chunks[0].text

    # Oversized section splits cleanly and retains breadcrumb prefix on every chunk.
    exp_chunks = [c for c in chunks if c.metadata["heading_path"] == "Security > JWT Tokens > Expiration"]
    assert len(exp_chunks) >= 2
    assert all(c.text.startswith("[docs/auth.md | Security > JWT Tokens > Expiration]") for c in exp_chunks)

    # Non-Markdown files fall back cleanly to FixedSizeChunker.
    txt_chunks = chunker.chunk("Plain text document " * 30, source="notes.txt")
    assert txt_chunks
    assert txt_chunks[0].id == "notes.txt::chunk_0"


def test_reciprocal_rank_fusion_math_and_deduplication() -> None:
    c_a = RetrievedChunk(id="a", text="alpha", metadata={"source": "s1.md"}, distance=0.1, score=0.9)
    c_b = RetrievedChunk(id="b", text="beta", metadata={"source": "s1.md"}, distance=0.2, score=0.8)
    c_c = RetrievedChunk(
        id="c",
        text="gamma",
        metadata={"source": "s2.md", "bm25_score": 2.5},
        distance=1.0,
        score=2.5,
    )
    c_b_bm25 = RetrievedChunk(
        id="b",
        text="beta",
        metadata={"source": "s1.md", "bm25_score": 3.1},
        distance=1.0,
        score=3.1,
    )

    fused = reciprocal_rank_fusion([[c_a, c_b], [c_c, c_b_bm25]], rrf_k=60, top_k=2)

    assert len(fused) == 2
    assert [c.id for c in fused] == ["b", "a"]
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 62, abs=1e-6)
    assert fused[0].distance == 0.2  # Preserved real dense distance
    assert fused[0].metadata["bm25_score"] == 3.1
    assert fused[1].score == pytest.approx(1.0 / 61, abs=1e-6)


def test_bm25_index_filters_zero_scores_and_clamps_k(tmp_path: Path) -> None:
    index = BM25Index(persist_directory=tmp_path / "bm25")
    docs = [
        DocumentChunk(id="d1", text="FastAPI uses Depends for dependency injection", metadata={"source": "a.md"}),
        DocumentChunk(id="d2", text="JWT tokens are signed with HS256 using PyJWT", metadata={"source": "b.md"}),
        DocumentChunk(id="d3", text="Indirect prompt injection comes from external files", metadata={"source": "c.md"}),
    ]
    assert index.build(docs) == 3

    reloaded = BM25Index(persist_directory=tmp_path / "bm25")
    assert reloaded.count() == 3

    hits = reloaded.search("PyJWT HS256 tokens", top_k=10)
    assert hits
    assert hits[0].id == "d2"
    assert all(isinstance(h.score, float) and h.score > 0.0 for h in hits)

    # Zero-match query must clamp k and return [] with no fake padding.
    assert reloaded.search("xylophone quantum banana", top_k=10) == []


def test_v2_config_toggles() -> None:
    v2_settings = Settings(GEMINI_API_KEY="test-key")
    assert v2_settings.chunker_strategy == "markdown"
    assert v2_settings.markdown_merge_siblings is True
    assert v2_settings.retrieval_mode == "hybrid"
    assert v2_settings.enable_reranker is True
    v2_chunker = build_chunker(v2_settings)
    assert isinstance(v2_chunker, MarkdownHeaderChunker)
    assert v2_chunker.merge_siblings is True

    no_merge_settings = Settings(GEMINI_API_KEY="test-key", MARKDOWN_MERGE_SIBLINGS=False)
    no_merge_chunker = build_chunker(no_merge_settings)
    assert isinstance(no_merge_chunker, MarkdownHeaderChunker)
    assert no_merge_chunker.merge_siblings is False

    v1_settings = Settings(
        GEMINI_API_KEY="test-key",
        CHUNKER_STRATEGY="fixed",
        RETRIEVAL_MODE="dense",
        ENABLE_RERANKER=False,
    )
    assert isinstance(build_chunker(v1_settings), FixedSizeChunker)


def test_markdown_chunker_coalesces_intro_and_multiple_siblings() -> None:
    md_text = (
        "# Security Guide\n\n"
        "## Mitigations\n\n"
        "Short intro paragraph.\n\n"
        "### 1. Input Filtering\n\n"
        "Apply semantic checks.\n\n"
        "### 2. Code Guardrails\n\n"
        "```python\n"
        "# keep intact\n"
        "allow = False\n"
        "```\n\n"
        "### 3. Least Privilege\n\n"
        "Restrict tool tokens strictly.\n\n"
        "### 4. Overflow Item\n\n"
        + ("Long detail sentence about testing boundaries. " * 10)
        + "\n\n## Separate Topic\n\nDistinct top-level section must never merge."
    )

    merged_chunker = MarkdownHeaderChunker(chunk_size=600, chunk_overlap=50, merge_siblings=True)
    merged_chunks = merged_chunker.chunk(md_text, source="owasp.md")

    # Intro + first 3 siblings coalesce into one chunk under parent breadcrumb.
    assert merged_chunks[0].text.startswith("[owasp.md | Security Guide > Mitigations]")
    assert "Short intro paragraph." in merged_chunks[0].text
    assert "### 1. Input Filtering" in merged_chunks[0].text
    assert "### 2. Code Guardrails" in merged_chunks[0].text
    assert "```python\n# keep intact\nallow = False\n```" in merged_chunks[0].text
    assert "### 3. Least Privilege" in merged_chunks[0].text
    assert len(merged_chunks[0].text) <= 600

    # Overflow sibling stays under the same parent section.
    overflow_chunks = [c for c in merged_chunks if "4. Overflow Item" in c.text]
    assert overflow_chunks
    assert overflow_chunks[0].metadata["heading_path"] == "Security Guide > Mitigations > 4. Overflow Item"

    # Distinct top-level ## section stays separate even though both are short.
    assert merged_chunks[-1].metadata["heading_path"] == "Security Guide > Separate Topic"
    assert "Separate Topic" not in overflow_chunks[0].text

    # Disabling merge_siblings keeps every heading in its own chunk.
    split_chunker = MarkdownHeaderChunker(chunk_size=600, chunk_overlap=50, merge_siblings=False)
    split_chunks = split_chunker.chunk(md_text, source="owasp.md")
    assert len(split_chunks) > len(merged_chunks)
    assert split_chunks[0].metadata["heading_path"] == "Security Guide > Mitigations"
    assert "### 1. Input Filtering" not in split_chunks[0].text


def test_format_comparison_markdown_and_answerable_relevancy() -> None:
    base_case = CaseEvalResult(
        id="q1",
        category="factual",
        input="q1",
        expected_output="e1",
        actual_output="a1",
        expected_sources=["a.md"],
        retrieved_sources=["a.md"],
        retrieved_chunk_ids=["a.md::chunk_0"],
        retrieved_distances=[0.2],
        latency_ms=1000.0,
        source_hit=True,
        faithfulness=1.0,
        answer_relevancy=0.8,
        contextual_recall=0.5,
    )
    unans_case = CaseEvalResult(
        id="q2",
        category="unanswerable",
        input="q2",
        expected_output="e2",
        actual_output="cannot answer",
        expected_sources=[],
        retrieved_sources=["a.md"],
        retrieved_chunk_ids=["a.md::chunk_1"],
        retrieved_distances=[0.5],
        latency_ms=800.0,
        source_hit=None,
        faithfulness=1.0,
        answer_relevancy=0.0,
        contextual_recall=None,
    )
    improved_case = base_case.model_copy(update={"answer_relevancy": 1.0, "contextual_recall": 1.0})

    before = EvalReport(
        label="v1",
        timestamp_utc="2026-01-01T00:00:00Z",
        generator_model="gen",
        embedding_model="emb",
        judge_model="judge",
        top_k=3,
        chunk_size=500,
        chunk_overlap=50,
        dataset_path="ds.json",
        aggregate=summarize_results([base_case, unans_case]),
        by_category=summarize_by_category([base_case, unans_case]),
        cases=[base_case, unans_case],
    )
    after = before.model_copy(
        update={
            "label": "v2",
            "chunker_strategy": "markdown",
            "retrieval_mode": "hybrid",
            "enable_reranker": True,
            "reranker_model": "ms-marco-MiniLM-L-12-v2",
            "top_k": 5,
            "aggregate": summarize_results([improved_case, unans_case]),
            "by_category": summarize_by_category([improved_case, unans_case]),
            "cases": [improved_case, unans_case],
        }
    )

    md = format_comparison_markdown(before, after)
    assert "Benchmark Comparison: `v1` vs `v2`" in md
    assert "AnswerableRelevancy" in md
    assert "+0.2000" in md
    assert "+0.5000" in md


def test_build_embedder_config_toggles() -> None:
    fast_settings = Settings(GEMINI_API_KEY="test-key")
    assert fast_settings.embedder_provider == "fastembed"
    assert fast_settings.active_embedding_model == "BAAI/bge-small-en-v1.5"
    fast_emb = build_embedder(fast_settings)
    assert isinstance(fast_emb, FastEmbedder)
    # Short-circuit empty input without loading ONNX model weights.
    assert fast_emb.embed_documents([]) == []
    assert fast_emb._model is None

    gem_settings = Settings(GEMINI_API_KEY="test-key", EMBEDDER_PROVIDER="gemini")
    assert gem_settings.active_embedding_model == "gemini-embedding-001"
    gem_emb = build_embedder(gem_settings)
    assert isinstance(gem_emb, GeminiEmbedder)


def test_chroma_dimension_and_model_mismatch_guard(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma", collection_name="guard_test")
    chunk = DocumentChunk(id="c1", text="Sample doc", metadata={"source": "a.md"})

    store.upsert(
        [chunk],
        [[0.1, 0.2, 0.3, 0.4]],
        embedder_model="model-a",
        embedder_provider="fastembed",
    )

    with pytest.raises(ValueError, match="Vector dimension mismatch"):
        store.query([0.1] * 8, top_k=1, embedder_model="model-a")

    with pytest.raises(ValueError, match="Embedder model mismatch"):
        store.query([0.1, 0.2, 0.3, 0.4], top_k=1, embedder_model="model-b")

    # Clean reset lets a new model/dimension populate safely.
    store.reset()
    store.upsert(
        [chunk],
        [[0.1] * 8],
        embedder_model="model-b",
        embedder_provider="fastembed",
    )
    hits = store.query([0.1] * 8, top_k=1, embedder_model="model-b")
    assert len(hits) == 1
    assert hits[0].id == "c1"


def test_fastembedder_local_output_shape_and_native_floats() -> None:
    cache_dir = Path("data/fastembed_cache")
    if not cache_dir.exists() or not any(cache_dir.iterdir()):
        pytest.skip("data/fastembed_cache/ is not populated yet (run python -m src.ingest first).")

    embedder = FastEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=cache_dir,
        local_files_only=True,
    )
    doc_vecs = embedder.embed_documents(["FastAPI uses Starlette.", "JWT tokens are signed."])
    query_vec = embedder.embed_query("What class does FastAPI inherit from?")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 384
    assert len(query_vec) == 384
    assert all(type(x) is float for x in doc_vecs[0])
    assert all(type(x) is float for x in query_vec)


def test_build_llm_client_config_toggles() -> None:
    gem_settings = Settings(GEMINI_API_KEY="test-key")
    assert gem_settings.llm_provider == "gemini"
    assert gem_settings.active_llm_model == "gemini-3.5-flash-lite"
    assert isinstance(build_llm_client(gem_settings), GeminiLLMClient)

    oa_settings = Settings(
        GEMINI_API_KEY="test-key",
        LLM_PROVIDER="openai_compatible",
        OPENAI_BASE_URL="http://localhost:8080/v1/",
        OPENAI_MODEL="qwen3.5:4b",
    )
    assert oa_settings.active_llm_model == "qwen3.5:4b"
    oa_client = build_llm_client(oa_settings)
    assert isinstance(oa_client, OpenAICompatibleLLMClient)
    oa_client.close()


def test_openai_compatible_llm_client_request_and_usage() -> None:
    captured: list[httpx.Request] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        captured.append(request)
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "  Starlette [a.md]  "}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135},
                },
            )
        # Second call omits `usage` completely to verify defensive span handling.
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "No usage field"}}]},
        )

    chunk = RetrievedChunk(id="a.md::0", text="FastAPI inherits from Starlette.", metadata={"source": "a.md", "chunk_index": 0}, distance=0.1)
    with OpenAICompatibleLLMClient(
        base_url="http://local-llm:11434/v1/",
        api_key="super-secret-token",
        model="qwen3.5:4b",
        transport=httpx.MockTransport(handler),
    ) as client:
        ans1 = client.generate("What class?", [chunk])
        ans2 = client.generate("Again?", [chunk])

    assert ans1 == "Starlette [a.md]"
    assert ans2 == "No usage field"
    assert str(captured[0].url) == "http://local-llm:11434/v1/chat/completions"
    assert captured[0].headers["authorization"] == "Bearer super-secret-token"
    body = json.loads(captured[0].content.decode("utf-8"))
    assert body["model"] == "qwen3.5:4b"
    assert body["messages"][0]["role"] == "system"
    assert "FastAPI inherits from Starlette." in body["messages"][1]["content"]


@pytest.mark.parametrize(
    "mode",
    ["connect_error", "http_500", "empty_choices", "null_content"],
)
def test_openai_compatible_llm_client_errors_and_empty_choices(mode: str) -> None:
    secret = "never-leak-this-key"

    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "connect_error":
            raise httpx.ConnectError("refused", request=request)
        if mode == "http_500":
            return httpx.Response(500, json={"error": "boom"})
        if mode == "empty_choices":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None}}]})

    chunk = RetrievedChunk(id="a.md::0", text="Ctx", metadata={"source": "a.md", "chunk_index": 0}, distance=0.1)
    with OpenAICompatibleLLMClient(
        base_url="http://local-llm:11434/v1",
        api_key=secret,
        model="qwen3.5:4b",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(RuntimeError) as exc_info:
            client.generate("Hello?", [chunk])
        assert secret not in str(exc_info.value)


def test_run_with_backoff_fails_fast_on_daily_quota() -> None:
    attempts = 0

    def always_daily_429() -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '65932s' PerDay limit exceeded")

    with pytest.raises(RuntimeError, match="Daily API quota exhausted"):
        run_with_backoff(always_daily_429, max_retries=5, max_delay_s=90.0)
    assert attempts == 1
