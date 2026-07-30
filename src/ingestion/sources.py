from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from src.core.models import Document
from src.utils.clean import clean_text


class DocumentSource(Protocol):
    def load(self) -> list[Document]: ...


def _safe_id(value: str) -> str:
    result = "".join(c.lower() if c.isalnum() else "-" for c in value).strip("-")
    return "-".join(filter(None, result.split("-"))) or "document"


class LocalTextSource:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()

    def load(self) -> list[Document]:
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        files = (
            [self.path]
            if self.path.is_file()
            else sorted(p for p in self.path.rglob("*") if p.suffix.lower() in {".md", ".txt"})
        )
        return [
            Document(
                document_id=_safe_id(p.stem),
                title=p.stem.replace("-", " ").title(),
                content=clean_text(p.read_text(encoding="utf-8")),
                source_type="local_file",
                metadata={"path": str(p)},
            )
            for p in files
            if p.stat().st_size <= 2_000_000
        ]


class JsonSource:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()

    def load(self) -> list[Document]:
        raw: Any = json.loads(self.path.read_text(encoding="utf-8"))
        records = raw if isinstance(raw, list) else raw.get("documents", [raw])
        documents: list[Document] = []
        for index, item in enumerate(records):
            content = item.get("content") or item.get("answer") or item.get("text")
            if not content:
                continue
            title = str(item.get("title") or item.get("question") or f"Record {index + 1}")
            documents.append(
                Document(
                    document_id=str(item.get("document_id") or item.get("id") or _safe_id(title)),
                    title=title,
                    content=clean_text(str(content)),
                    source_type=str(item.get("source_type", "support_json")),
                    source_url=item.get("source_url"),
                    metadata=dict(item.get("metadata") or {}),
                )
            )
        return documents
