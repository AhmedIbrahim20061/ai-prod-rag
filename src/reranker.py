"""Local CPU cross-encoder reranker backed by FlashRank (ONNX Runtime)."""

from pathlib import Path

from src.interfaces import RetrievedChunk


class FlashRankReranker:
    """Re-scores candidate chunks locally using a lightweight FlashRank ONNX model."""

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: Path = Path("data/flashrank_cache"),
    ) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._ranker: object | None = None

    def _get_ranker(self) -> object:
        if self._ranker is None:
            from flashrank import Ranker

            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(
                model_name=self.model_name,
                cache_dir=str(self._cache_dir),
            )
        return self._ranker

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score each (query, chunk) pair jointly and return the top_k native-typed chunks."""
        if not chunks or top_k <= 0:
            return []

        from flashrank import RerankRequest

        passages = [{"id": idx, "text": chunk.text} for idx, chunk in enumerate(chunks)]
        request = RerankRequest(query=query, passages=passages)
        raw_results = self._get_ranker().rerank(request)  # type: ignore[attr-defined]

        reranked: list[RetrievedChunk] = []
        for item in raw_results[:top_k]:
            orig = chunks[int(item["id"])]
            rerank_score = round(float(item["score"]), 6)
            metadata = dict(orig.metadata)
            metadata["rerank_score"] = rerank_score
            reranked.append(
                RetrievedChunk(
                    id=orig.id,
                    text=orig.text,
                    metadata=metadata,
                    distance=float(orig.distance),
                    score=rerank_score,
                )
            )
        return reranked
