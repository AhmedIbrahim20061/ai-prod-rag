"""Embedding, vector store, BM25 lexical index, and RRF fusion implementations."""

import json
import shutil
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

    provider: str = "gemini"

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
        self.model_name = model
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
    """Persistent local ChromaDB vector store with idempotent upserts and embedder guard."""

    _META_FILENAME = "embedder_meta.json"

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "rag_docs",
        upsert_batch_size: int = 100,
    ) -> None:
        if upsert_batch_size <= 0:
            raise ValueError("upsert_batch_size must be greater than 0")
        persist_directory.mkdir(parents=True, exist_ok=True)
        self._persist_directory = persist_directory
        self._meta_path = persist_directory / self._META_FILENAME
        self._stored_meta: dict[str, str | int | None] | None = None
        self._upsert_batch_size = upsert_batch_size
        self._collection_name = collection_name
        self._client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _load_stored_meta(self) -> dict[str, str | int | None]:
        if self._stored_meta is not None:
            return self._stored_meta
        if self._meta_path.exists():
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._stored_meta = {
                "embedding_dim": int(raw["embedding_dim"]) if raw.get("embedding_dim") is not None else None,
                "embedder_model": str(raw["embedder_model"]) if raw.get("embedder_model") else None,
                "embedder_provider": str(raw["embedder_provider"]) if raw.get("embedder_provider") else None,
            }
            return self._stored_meta

        # Legacy collection fallback: infer vector dimension via peek(limit=1).
        inferred_dim: int | None = None
        if self.count() > 0:
            sample = self._collection.peek(limit=1)
            sample_embs = sample.get("embeddings")
            if sample_embs is not None and len(sample_embs) > 0:
                inferred_dim = len(sample_embs[0])
        self._stored_meta = {
            "embedding_dim": inferred_dim,
            "embedder_model": None,
            "embedder_provider": None,
        }
        return self._stored_meta

    def reset(self) -> None:
        """Delete and recreate the collection by name (no `allow_reset=True` required)."""
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:
            # Collection may not exist yet on a fresh directory.
            pass
        if self._meta_path.exists():
            self._meta_path.unlink()
        self._stored_meta = None
        self._collection = self._get_or_create_collection()

    def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        *,
        embedder_model: str | None = None,
        embedder_provider: str | None = None,
    ) -> int:
        """Idempotently insert or update chunks and persist embedder dimension/model metadata."""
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

        meta: dict[str, str | int | None] = {
            "embedding_dim": int(len(embeddings[0])),
            "embedder_model": embedder_model,
            "embedder_provider": embedder_provider,
        }
        self._meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._stored_meta = meta
        return len(chunks)

    def query(
        self,
        embedding: list[float],
        top_k: int,
        *,
        embedder_model: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` closest chunks after validating dimension and embedder model."""
        total = self.count()
        if total == 0 or top_k <= 0:
            return []

        stored = self._load_stored_meta()
        stored_dim = stored.get("embedding_dim")
        stored_model = stored.get("embedder_model")
        if isinstance(stored_dim, int) and len(embedding) != stored_dim:
            raise ValueError(
                f"Vector dimension mismatch: query embedding has {len(embedding)} dims, "
                f"but ChromaDB collection '{self._collection_name}' stores {stored_dim}-dim "
                f"vectors (model={stored_model or 'unknown'}). "
                f"Run 'python -m src.ingest' or POST /ingest to rebuild."
            )
        if isinstance(stored_model, str) and embedder_model and stored_model != embedder_model:
            raise ValueError(
                f"Embedder model mismatch: active embedder is '{embedder_model}', "
                f"but ChromaDB collection '{self._collection_name}' was indexed with "
                f"'{stored_model}'. Run 'python -m src.ingest' or POST /ingest to rebuild."
            )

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
            dist_val = round(float(dist), 6)
            results.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=doc_text,
                    metadata=dict(meta or {}),
                    distance=dist_val,
                    score=round(1.0 - dist_val, 6),
                )
            )
        return results

    def count(self) -> int:
        """Return the number of indexed chunks currently in the collection."""
        return int(self._collection.count())


class BM25Index:
    """Persistent lightweight lexical index backed by `bm25s` and a JSON chunk sidecar."""

    _CHUNKS_FILENAME = "chunks.json"

    def __init__(self, persist_directory: Path) -> None:
        self._persist_directory = persist_directory
        self._retriever: object | None = None
        self._chunks: list[DocumentChunk] = []
        self._loaded = False

    def build(self, chunks: list[DocumentChunk]) -> int:
        """Rebuild and persist the BM25 index cleanly from `chunks`."""
        import bm25s

        if self._persist_directory.exists():
            shutil.rmtree(self._persist_directory)
        self._persist_directory.mkdir(parents=True, exist_ok=True)

        self._chunks = list(chunks)
        chunks_path = self._persist_directory / self._CHUNKS_FILENAME
        chunks_path.write_text(
            json.dumps([c.model_dump() for c in self._chunks], indent=2),
            encoding="utf-8",
        )

        if not self._chunks:
            self._retriever = None
            self._loaded = True
            return 0

        corpus_tokens = bm25s.tokenize(
            [c.text for c in self._chunks],
            stopwords="en",
            show_progress=False,
        )
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=False)
        retriever.save(str(self._persist_directory))

        self._retriever = retriever
        self._loaded = True
        return len(self._chunks)

    def reload(self) -> None:
        """Load the persisted BM25 index and chunk sidecar into memory."""
        import bm25s

        chunks_path = self._persist_directory / self._CHUNKS_FILENAME
        if not chunks_path.exists():
            self._retriever = None
            self._chunks = []
            self._loaded = True
            return

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self._chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
        if not self._chunks:
            self._retriever = None
            self._loaded = True
            return

        # Keep mmap=False on Windows to avoid file-lock conflicts on re-ingestion.
        self._retriever = bm25s.BM25.load(
            str(self._persist_directory),
            load_corpus=False,
            mmap=False,
        )
        self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.reload()

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to `top_k` positive-scoring BM25 matches (no zero-score padding)."""
        import bm25s

        self._ensure_loaded()
        corpus_size = len(self._chunks)
        if self._retriever is None or corpus_size == 0 or top_k <= 0 or not query.strip():
            return []

        k = min(top_k, corpus_size)
        query_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        token_ids = query_tokens.ids[0] if hasattr(query_tokens, "ids") else query_tokens[0]
        if len(token_ids) == 0:
            return []

        indices, scores = self._retriever.retrieve(  # type: ignore[attr-defined]
            query_tokens,
            k=k,
            show_progress=False,
        )

        results: list[RetrievedChunk] = []
        for raw_idx, raw_score in zip(indices[0], scores[0], strict=True):
            bm25_score = float(raw_score)
            if bm25_score <= 0.0:
                continue
            chunk = self._chunks[int(raw_idx)]
            rounded_score = round(bm25_score, 6)
            metadata = dict(chunk.metadata)
            metadata["bm25_score"] = rounded_score
            results.append(
                RetrievedChunk(
                    id=chunk.id,
                    text=chunk.text,
                    metadata=metadata,
                    distance=1.0,
                    score=rounded_score,
                )
            )
        return results

    def count(self) -> int:
        """Return the number of chunks in the BM25 index."""
        self._ensure_loaded()
        return len(self._chunks)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Merge ranked retrieval lists using Reciprocal Rank Fusion (RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than 0")

    rrf_scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    best_chunks: dict[str, RetrievedChunk] = {}
    has_real_distance: dict[str, bool] = {}
    counter = 0

    for ranked in ranked_lists:
        for rank_idx, chunk in enumerate(ranked, start=1):
            cid = chunk.id
            if cid not in first_seen:
                first_seen[cid] = counter
                counter += 1
                rrf_scores[cid] = 0.0
                best_chunks[cid] = chunk.model_copy(deep=True)
                has_real_distance[cid] = chunk.distance < 1.0 or "bm25_score" not in chunk.metadata
            else:
                merged_meta = dict(best_chunks[cid].metadata)
                merged_meta.update(chunk.metadata)
                best_chunks[cid].metadata = merged_meta
                if not has_real_distance[cid] and "bm25_score" not in chunk.metadata:
                    best_chunks[cid].distance = float(chunk.distance)
                    has_real_distance[cid] = True

            rrf_scores[cid] += 1.0 / (rrf_k + rank_idx)

    ordered_ids = sorted(
        rrf_scores.keys(),
        key=lambda cid: (-rrf_scores[cid], first_seen[cid]),
    )
    if top_k is not None:
        ordered_ids = ordered_ids[: max(0, top_k)]

    fused: list[RetrievedChunk] = []
    for cid in ordered_ids:
        score = round(float(rrf_scores[cid]), 6)
        chunk = best_chunks[cid]
        chunk.metadata["rrf_score"] = score
        fused.append(
            RetrievedChunk(
                id=chunk.id,
                text=chunk.text,
                metadata=chunk.metadata,
                distance=float(chunk.distance),
                score=score,
            )
        )
    return fused
