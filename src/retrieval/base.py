from typing import Protocol

from src.core.models import SearchResult


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[SearchResult]: ...
