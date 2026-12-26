"""Swappable embedding providers (local ONNX FastEmbed and cloud Gemini API)."""

import time
from pathlib import Path

from src.config import Settings
from src.interfaces import Embedder
from src.observability import get_tracer
from src.store import GeminiEmbedder


class FastEmbedder:
    """Local CPU ONNX embedder backed by `fastembed.TextEmbedding` (zero PyTorch)."""

    provider: str = "fastembed"

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path = Path("data/fastembed_cache"),
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._local_files_only = local_files_only
        self._model: object | None = None

    def _get_model(self) -> object:
        if self._model is None:
            from fastembed import TextEmbedding

            if not self._local_files_only:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self._cache_dir),
                local_files_only=self._local_files_only,
            )
        return self._model

    @staticmethod
    def _to_native_floats(vector: object) -> list[float]:
        raw = vector.tolist() if hasattr(vector, "tolist") else list(vector)  # type: ignore[arg-type]
        return [float(x) for x in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages locally using asymmetric `passage_embed`."""
        if not texts:
            return []

        tracer = get_tracer(__name__)
        with tracer.start_as_current_span("rag.local_embed") as span:
            span.set_attribute("openinference.span.kind", "EMBEDDING")
            span.set_attribute("embedding.model_name", self.model_name)
            span.set_attribute("embed.provider", self.provider)
            span.set_attribute("embed.operation", "passage_embed")
            span.set_attribute("embed.batch_size", len(texts))

            t0 = time.perf_counter()
            model = self._get_model()
            raw_vectors = list(model.passage_embed(texts))  # type: ignore[attr-defined]
            vectors = [self._to_native_floats(vec) for vec in raw_vectors]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if vectors:
                span.set_attribute("embed.dimensions", len(vectors[0]))
            span.set_attribute("embed.latency_ms", latency_ms)
            return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query locally using asymmetric `query_embed`."""
        tracer = get_tracer(__name__)
        with tracer.start_as_current_span("rag.local_embed") as span:
            span.set_attribute("openinference.span.kind", "EMBEDDING")
            span.set_attribute("embedding.model_name", self.model_name)
            span.set_attribute("embed.provider", self.provider)
            span.set_attribute("embed.operation", "query_embed")
            span.set_attribute("embed.batch_size", 1)

            t0 = time.perf_counter()
            model = self._get_model()
            raw_vectors = list(model.query_embed([text]))  # type: ignore[attr-defined]
            if not raw_vectors:
                raise RuntimeError(f"FastEmbedder ({self.model_name}) returned no query embedding.")
            vector = self._to_native_floats(raw_vectors[0])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            span.set_attribute("embed.dimensions", len(vector))
            span.set_attribute("embed.latency_ms", latency_ms)
            return vector


def build_embedder(settings: Settings) -> Embedder:
    """Instantiate the configured embedder provider (`fastembed` or `gemini`)."""
    if settings.embedder_provider == "fastembed":
        return FastEmbedder(
            model_name=settings.fastembed_model,
            cache_dir=settings.fastembed_cache_dir,
        )
    return GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )
