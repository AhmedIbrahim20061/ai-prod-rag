"""Document loading, v1 fixed-size & v2 Markdown-aware chunking, and ingestion CLI."""

import json
import re
import time
from pathlib import Path

from pypdf import PdfReader

from src.config import Settings, get_settings
from src.embedder import build_embedder
from src.interfaces import (
    Chunker,
    DocumentChunk,
    Embedder,
    IngestResult,
    LexicalStore,
    VectorStore,
)
from src.store import BM25Index, ChromaVectorStore

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md", ".txt"})
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_ANCHOR_RE = re.compile(r"\s*\{#?[^}]+\}\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class FixedSizeChunker:
    """Naive fixed-size character chunker with configurable sliding overlap (v1 baseline)."""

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


class MarkdownHeaderChunker:
    """Structure-aware chunker splitting Markdown by headings while keeping code blocks intact."""

    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
        merge_siblings: bool = True,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.merge_siblings = merge_siblings
        self._fallback = FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def _split_into_sections(self, text: str) -> list[tuple[list[tuple[int, str]], str]]:
        """Parse Markdown into `(heading_stack, section_body)` pairs outside code fences."""
        heading_stack: list[tuple[int, str]] = []
        sections: list[tuple[list[tuple[int, str]], str]] = []
        current_lines: list[str] = []
        in_fence = False
        fence_char = ""
        fence_len = 0

        def flush() -> None:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((list(heading_stack), body))
            current_lines.clear()

        for line in text.splitlines():
            fence_match = _FENCE_RE.match(line.lstrip())
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len:
                    in_fence = False
                current_lines.append(line)
                continue

            if not in_fence:
                heading_match = _HEADING_RE.match(line)
                if heading_match:
                    flush()
                    level = len(heading_match.group(1))
                    raw_title = heading_match.group(2).strip()
                    clean_title = _ANCHOR_RE.sub("", raw_title).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, clean_title))
                    continue

            current_lines.append(line)

        flush()
        return sections

    def _format_breadcrumb(self, normalized_source: str, stack: list[tuple[int, str]]) -> str:
        titles = [title for _, title in stack]
        heading_path = " > ".join(titles)
        return (
            f"[{normalized_source} | {heading_path}]\n"
            if heading_path
            else f"[{normalized_source}]\n"
        )

    def _coalesce_sections(
        self,
        sections: list[tuple[list[tuple[int, str]], str]],
        normalized_source: str,
    ) -> list[tuple[list[tuple[int, str]], str]]:
        """Merge consecutive small child/sibling sections under one parent within `chunk_size`.

        - A depth >= 2 parent intro may absorb its immediate child (depth = parent + 1).
          Once merged, `active_parent_key` remains `parent.stack` so subsequent siblings
          continue coalescing into that same chunk until hitting `chunk_size`.
        - Consecutive depth >= 3 siblings sharing the same immediate parent path merge
          under that parent breadcrumb, preserving original child headings in the body.
        - Distinct top-level topics (depth <= 2 siblings) never merge together.
        """
        if not sections:
            return []

        merged: list[tuple[list[tuple[int, str]], str]] = []
        active_stack, active_body = sections[0]
        active_is_merged = False
        active_parent_key: list[tuple[int, str]] | None = (
            active_stack[:-1] if len(active_stack) >= 3 else None
        )

        def render_child(stack: list[tuple[int, str]], body: str) -> str:
            level, title = stack[-1]
            return f"{'#' * level} {title}\n\n{body}"

        for curr_stack, curr_body in sections[1:]:
            is_child_of_intro = (
                not active_is_merged
                and len(active_stack) >= 2
                and len(curr_stack) == len(active_stack) + 1
                and curr_stack[:-1] == active_stack
            )
            is_sibling_in_group = (
                len(curr_stack) >= 3
                and active_parent_key is not None
                and curr_stack[:-1] == active_parent_key
            )

            can_merge = is_child_of_intro or is_sibling_in_group
            if can_merge:
                target_stack = active_stack if is_child_of_intro else active_parent_key  # type: ignore[assignment]
                if active_is_merged or is_child_of_intro:
                    base_body = active_body
                else:
                    base_body = render_child(active_stack, active_body)
                candidate_body = f"{base_body}\n\n{render_child(curr_stack, curr_body)}"
                breadcrumb = self._format_breadcrumb(normalized_source, target_stack)

                if len(breadcrumb) + len(candidate_body) <= self.chunk_size:
                    active_stack = target_stack
                    active_body = candidate_body
                    active_parent_key = target_stack
                    active_is_merged = True
                    continue

            merged.append((active_stack, active_body))
            active_stack = curr_stack
            active_body = curr_body
            active_is_merged = False
            active_parent_key = curr_stack[:-1] if len(curr_stack) >= 3 else None

        merged.append((active_stack, active_body))
        return merged

    def _split_into_blocks(self, body: str) -> list[str]:
        """Split a section body into paragraphs while keeping fenced code blocks atomic."""
        blocks: list[str] = []
        buffer: list[str] = []
        in_fence = False
        fence_char = ""
        fence_len = 0

        def flush() -> None:
            block = "\n".join(buffer).strip()
            if block:
                blocks.append(block)
            buffer.clear()

        for line in body.splitlines():
            fence_match = _FENCE_RE.match(line.lstrip())
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence:
                    flush()
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    buffer.append(line)
                elif marker[0] == fence_char and len(marker) >= fence_len:
                    buffer.append(line)
                    in_fence = False
                    flush()
                else:
                    buffer.append(line)
                continue

            if in_fence:
                buffer.append(line)
            elif not line.strip():
                flush()
            else:
                buffer.append(line)

        flush()
        return blocks

    def _split_oversized_block(self, block: str, budget: int) -> list[str]:
        """Split a single oversized block on sentence boundaries, then hard slices."""
        if len(block) <= budget:
            return [block]

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
        if len(sentences) <= 1:
            return self._hard_slice(block, budget)

        parts: list[str] = []
        current = ""
        for sentence in sentences:
            if len(sentence) > budget:
                if current:
                    parts.append(current)
                    current = ""
                parts.extend(self._hard_slice(sentence, budget))
                continue
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= budget:
                current = candidate
            else:
                if current:
                    parts.append(current)
                current = sentence
        if current:
            parts.append(current)
        return parts

    def _hard_slice(self, text: str, budget: int) -> list[str]:
        overlap = min(self.chunk_overlap, max(0, budget // 4))
        step = max(1, budget - overlap)
        slices: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + budget, len(text))
            part = text[start:end].strip()
            if part:
                slices.append(part)
            if end >= len(text):
                break
            start += step
        return slices

    def _pack_blocks(self, blocks: list[str], budget: int) -> list[str]:
        """Pack atomic blocks into bounded chunks with trailing section overlap."""
        expanded: list[str] = []
        for block in blocks:
            if len(block) <= budget:
                expanded.append(block)
            else:
                expanded.extend(self._split_oversized_block(block, budget))

        packed: list[str] = []
        current = ""
        for block in expanded:
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) <= budget:
                current = candidate
            else:
                if current:
                    packed.append(current)
                if self.chunk_overlap > 0 and current:
                    tail = current[-self.chunk_overlap :].lstrip()
                    with_overlap = f"{tail}\n\n{block}" if tail else block
                    current = with_overlap if len(with_overlap) <= budget else block
                else:
                    current = block
        if current:
            packed.append(current)
        return packed

    def chunk(self, text: str, source: str) -> list[DocumentChunk]:
        """Split Markdown by headings with breadcrumbs; fall back to fixed-size for other files."""
        if not text or not text.strip():
            return []

        normalized_source = source.replace("\\", "/")
        if not normalized_source.lower().endswith(".md"):
            return self._fallback.chunk(text, normalized_source)

        sections = self._split_into_sections(text)
        if not sections:
            return self._fallback.chunk(text, normalized_source)

        if self.merge_siblings:
            sections = self._coalesce_sections(sections, normalized_source)

        chunks: list[DocumentChunk] = []
        idx = 0
        for stack, body in sections:
            heading_path = " > ".join(title for _, title in stack)
            breadcrumb = self._format_breadcrumb(normalized_source, stack)
            body_budget = max(120, self.chunk_size - len(breadcrumb))
            blocks = self._split_into_blocks(body)
            bodies = self._pack_blocks(blocks, body_budget)

            for chunk_body in bodies:
                full_text = f"{breadcrumb}{chunk_body}"
                chunks.append(
                    DocumentChunk(
                        id=f"{normalized_source}::md_chunk_{idx}",
                        text=full_text,
                        metadata={
                            "source": normalized_source,
                            "chunk_index": idx,
                            "heading_path": heading_path,
                            "char_count": len(full_text),
                        },
                    )
                )
                idx += 1

        return chunks


def build_chunker(settings: Settings) -> Chunker:
    """Instantiate the configured chunker (`markdown` or `fixed`)."""
    if settings.chunker_strategy == "markdown":
        return MarkdownHeaderChunker(
            chunk_size=settings.markdown_chunk_size,
            chunk_overlap=settings.markdown_chunk_overlap,
            merge_siblings=settings.markdown_merge_siblings,
        )
    return FixedSizeChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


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
    lexical_store: LexicalStore | None = None,
    reset_store: bool = True,
) -> IngestResult:
    """Load, chunk, embed, and index all supported documents into ChromaDB and BM25S."""
    t0 = time.perf_counter()
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(
            f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {raw_dir}"
        )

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
    if reset_store:
        vector_store.reset()
    if isinstance(vector_store, ChromaVectorStore):
        upserted = vector_store.upsert(
            all_chunks,
            embeddings,
            embedder_model=getattr(embedder, "model_name", None),
            embedder_provider=getattr(embedder, "provider", None),
        )
    else:
        upserted = vector_store.upsert(all_chunks, embeddings)

    if lexical_store is not None:
        lexical_store.build(all_chunks)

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
    """Run ingestion using configured defaults for chunker, ChromaDB, and BM25S."""
    cfg = settings or get_settings()
    target_dir = raw_dir or cfg.raw_data_dir
    chunker = build_chunker(cfg)
    embedder = build_embedder(cfg)
    vector_store = ChromaVectorStore(
        persist_directory=cfg.chroma_dir,
        collection_name=cfg.chroma_collection,
    )
    lexical_store = BM25Index(persist_directory=cfg.bm25_dir)
    return ingest_documents(
        raw_dir=target_dir,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        lexical_store=lexical_store,
        reset_store=True,
    )


if __name__ == "__main__":
    result = run_default_ingestion()
    print(json.dumps(result.model_dump(), indent=2))
