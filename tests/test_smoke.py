"""Smoke tests for chunking, batching, observability toggles, and FastAPI validation."""

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import Settings, get_settings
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
