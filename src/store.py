"""Embedding and vector store implementations using Gemini and persistent ChromaDB."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TypeVar

import chromadb
from chromadb.config import Settings as ChromaSettings
from google import genai
from google.genai import types

from src.interfaces import DocumentChunk, RetrievedChunk

T = TypeVar("T")


def iter_batches(items: Sequence[T], batch_size: int) -> Iterator[list[T]]:
    """Yield consecutive slices of size up to `batch_size`."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


class GeminiEmbedder:
    """Embedder backed by the official `google-genai` SDK using `gemini-embedding-001`."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = 50,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts in batches using default 3072-dimensional vectors."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        config = types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
        for batch in iter_batches(texts, self._batch_size):
            response = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config=config,
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embed_content returned no embeddings for batch.")
            for emb in response.embeddings:
                all_embeddings.append(list(emb.values))
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string for asymmetric retrieval."""
        response = self._client.models.embed_content(
            model=self._model,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        if not response.embeddings:
            raise RuntimeError("Gemini embed_content returned no embedding for query.")
        return list(response.embeddings[0].values)


class ChromaVectorStore:
    """Persistent local ChromaDB vector store with idempotent upserts."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "rag_docs",
        upsert_batch_size: int = 100,
    ) -> None:
        if upsert_batch_size <= 0:
            raise ValueError("upsert_batch_size must be greater than 0")
        persist_directory.mkdir(parents=True, exist_ok=True)
        self._upsert_batch_size = upsert_batch_size
        self._client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Idempotently insert or update chunks using their deterministic IDs."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatched chunks ({len(chunks)}) and embeddings ({len(embeddings)}) counts."
            )
        if not chunks:
            return 0

        for chunk_batch, emb_batch in zip(
            iter_batches(chunks, self._upsert_batch_size),
            iter_batches(embeddings, self._upsert_batch_size),
            strict=True,
        ):
            self._collection.upsert(
                ids=[c.id for c in chunk_batch],
                documents=[c.text for c in chunk_batch],
                metadatas=[c.metadata for c in chunk_batch],
                embeddings=emb_batch,
            )
        return len(chunks)

    def query(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to `top_k` closest chunks ordered by cosine distance."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        raw = self._collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw["ids"][0] if raw.get("ids") else []
        docs = raw["documents"][0] if raw.get("documents") else []
        metas = raw["metadatas"][0] if raw.get("metadatas") else []
        dists = raw["distances"][0] if raw.get("distances") else []

        results: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists, strict=True):
            results.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=doc_text,
                    metadata=dict(meta or {}),
                    distance=round(float(dist), 6),
                )
            )
        return results

    def count(self) -> int:
        """Return the number of indexed chunks currently in the collection."""
        return int(self._collection.count())
