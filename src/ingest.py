"""Document loading, naive fixed-size chunking, and ingestion CLI."""

import json
import time
from pathlib import Path

from pypdf import PdfReader

from src.config import Settings, get_settings
from src.interfaces import Chunker, DocumentChunk, Embedder, IngestResult, VectorStore
from src.store import ChromaVectorStore, GeminiEmbedder

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md", ".txt"})


class FixedSizeChunker:
    """Naive fixed-size character chunker with configurable sliding overlap."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, source: str) -> list[DocumentChunk]:
        """Split `text` into overlapping fixed-size character windows."""
        if not text or not text.strip():
            return []

        normalized_source = source.replace("\\", "/")
        step = self.chunk_size - self.chunk_overlap
        chunks: list[DocumentChunk] = []
        start = 0
        idx = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            slice_text = text[start:end]
            if slice_text.strip():
                chunks.append(
                    DocumentChunk(
                        id=f"{normalized_source}::chunk_{idx}",
                        text=slice_text,
                        metadata={
                            "source": normalized_source,
                            "chunk_index": idx,
                            "start_char": start,
                            "end_char": end,
                            "char_count": len(slice_text),
                        },
                    )
                )
                idx += 1
            if end >= text_len:
                break
            start += step

        return chunks


def load_document(path: Path) -> str:
    """Read text content from a `.md`, `.txt`, or `.pdf` file."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Unsupported file extension: {suffix}")


def ingest_documents(
    raw_dir: Path,
    chunker: Chunker,
    embedder: Embedder,
    vector_store: VectorStore,
) -> IngestResult:
    """Load, chunk, embed, and upsert all supported documents under `raw_dir`."""
    t0 = time.perf_counter()
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {raw_dir}")

    all_chunks: list[DocumentChunk] = []
    sources: list[str] = []
    for file_path in files:
        rel_source = file_path.relative_to(raw_dir).as_posix()
        text = load_document(file_path)
        doc_chunks = chunker.chunk(text=text, source=rel_source)
        if doc_chunks:
            all_chunks.extend(doc_chunks)
            sources.append(rel_source)

    embeddings = embedder.embed_documents([chunk.text for chunk in all_chunks])
    upserted = vector_store.upsert(all_chunks, embeddings)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return IngestResult(
        files_processed=len(sources),
        chunks_upserted=upserted,
        total_chunks_in_store=vector_store.count(),
        sources=sources,
        latency_ms=latency_ms,
    )


def run_default_ingestion(
    raw_dir: Path | None = None,
    settings: Settings | None = None,
) -> IngestResult:
    """Run ingestion using configured defaults and persistent ChromaDB."""
    cfg = settings or get_settings()
    target_dir = raw_dir or cfg.raw_data_dir
    chunker = FixedSizeChunker(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    embedder = GeminiEmbedder(
        api_key=cfg.gemini_api_key,
        model=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
    )
    vector_store = ChromaVectorStore(
        persist_directory=cfg.chroma_dir,
        collection_name=cfg.chroma_collection,
    )
    return ingest_documents(
        raw_dir=target_dir,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
    )


if __name__ == "__main__":
    result = run_default_ingestion()
    print(json.dumps(result.model_dump(), indent=2))
