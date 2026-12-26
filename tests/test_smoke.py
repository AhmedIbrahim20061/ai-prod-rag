"""Smoke tests for chunking, batching, observability toggles, evals helpers, and FastAPI."""

from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import Settings, get_settings
from src.evals import (
    CaseEvalResult,
    compute_source_hit,
    load_golden_dataset,
    summarize_by_category,
    summarize_results,
)
from src.ingest import FixedSizeChunker
from src.observability import get_tracer, init_tracing
from src.store import iter_batches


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
