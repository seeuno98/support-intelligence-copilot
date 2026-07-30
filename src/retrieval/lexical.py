from __future__ import annotations

import math
from collections import Counter

from src.core.models import Chunk, SearchResult
from src.retrieval.dense import TOKEN_RE

STOP_WORDS = {
    "a",
    "an",
    "and",
    "do",
    "for",
    "how",
    "i",
    "in",
    "is",
    "of",
    "the",
    "to",
    "what",
}


class LexicalRetriever:
    """Dependency-free BM25 implementation for a local support corpus."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tokens = [TOKEN_RE.findall(c.text.lower()) for c in chunks]
        self.avgdl = sum(map(len, self.tokens)) / len(self.tokens) if self.tokens else 0.0
        self.df = Counter(token for doc in self.tokens for token in set(doc))

    def search(self, query: str, k: int) -> list[SearchResult]:
        terms = [term for term in TOKEN_RE.findall(query.lower()) if term not in STOP_WORDS]
        scored: list[tuple[float, int]] = []
        for index, doc in enumerate(self.tokens):
            tf = Counter(doc)
            score = 0.0
            for term in terms:
                if not tf[term]:
                    continue
                idf = math.log(1 + (len(self.tokens) - self.df[term] + 0.5) / (self.df[term] + 0.5))
                denom = tf[term] + self.k1 * (1 - self.b + self.b * len(doc) / (self.avgdl or 1))
                score += idf * tf[term] * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, index))
        scored.sort(reverse=True)
        max_score = scored[0][0] if scored else 1.0
        return [SearchResult(self.chunks[i], score / max_score, rank + 1) for rank, (score, i) in enumerate(scored[:k])]
