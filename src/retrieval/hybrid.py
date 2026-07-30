from __future__ import annotations

from src.core.models import Chunk, SearchResult
from src.retrieval.base import Retriever


class HybridRetriever:
    """Weighted reciprocal-rank fusion. Scores are heuristic, not probabilities."""

    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        dense_weight: float = 0.6,
        lexical_weight: float = 0.4,
        rank_constant: int = 60,
    ) -> None:
        if dense_weight < 0 or lexical_weight < 0 or dense_weight + lexical_weight == 0:
            raise ValueError("retrieval weights must be non-negative and not both zero")
        total = dense_weight + lexical_weight
        self.dense, self.lexical = dense, lexical
        self.dw, self.lw, self.rank_constant = dense_weight / total, lexical_weight / total, rank_constant

    def search(self, query: str, k: int) -> list[SearchResult]:
        lexical_results = self.lexical.search(query, k)
        # Lexical overlap is a conservative evidence gate for the deterministic
        # hashing embedder, whose collisions must not turn unrelated text into evidence.
        if not lexical_results:
            return []
        lexical_ids = {result.chunk.chunk_id for result in lexical_results}
        dense_results = [result for result in self.dense.search(query, k) if result.chunk.chunk_id in lexical_ids]
        fused: dict[str, tuple[Chunk, float]] = {}
        for weight, results in ((self.dw, dense_results), (self.lw, lexical_results)):
            for result in results:
                old = fused.get(result.chunk.chunk_id, (result.chunk, 0.0))[1]
                fused[result.chunk.chunk_id] = (result.chunk, old + weight / (self.rank_constant + result.rank))
        ordered = sorted(fused.values(), key=lambda item: item[1], reverse=True)[:k]
        ceiling = 1 / (self.rank_constant + 1)
        return [SearchResult(chunk, min(1.0, score / ceiling), rank + 1) for rank, (chunk, score) in enumerate(ordered)]


class PassthroughReranker:
    """Extension point for a cross-encoder; local default keeps fusion order."""

    def rerank(self, query: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        return results[:k]
