from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import faiss  # type: ignore
import numpy as np

from src.core.models import Chunk, SearchResult

TOKEN_RE = re.compile(r"[a-z0-9]+")
# A single thread avoids OpenMP oversubscription and fork/thread deadlocks in
# small API workers. Scale with API replicas; production adapters may override.
faiss.omp_set_num_threads(1)


class HashingEmbedder:
    """Deterministic local embedder for tests/dev; replaceable with a model adapter."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def encode(self, texts: list[str]) -> np.ndarray:
        output = np.zeros((len(texts), self.dimensions), dtype="float32")
        for row, text in enumerate(texts):
            for token in TOKEN_RE.findall(text.lower()):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                output[row, value % self.dimensions] += 1.0 if value & 1 else -1.0
        faiss.normalize_L2(output)
        return output


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embedder: HashingEmbedder | None = None) -> None:
        self.chunks = chunks
        self.embedder = embedder or HashingEmbedder()
        self.index = faiss.IndexFlatIP(self.embedder.dimensions)
        if chunks:
            self.index.add(self.embedder.encode([c.text for c in chunks]))

    def search(self, query: str, k: int) -> list[SearchResult]:
        if not query.strip() or not self.chunks:
            return []
        scores, ids = self.index.search(self.embedder.encode([query]), min(k, len(self.chunks)))
        return [
            SearchResult(self.chunks[int(idx)], max(0.0, float(score)), rank + 1)
            for rank, (score, idx) in enumerate(zip(scores[0], ids[0]))
            if idx >= 0
        ]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "dense.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "DenseRetriever":
        chunks = [Chunk(**item) for item in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        result = cls(chunks)
        result.index = faiss.read_index(str(directory / "dense.faiss"))
        return result
