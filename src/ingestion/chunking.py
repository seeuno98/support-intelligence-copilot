from __future__ import annotations

from src.core.models import Chunk, Document


def chunk_documents(documents: list[Document], chunk_size: int = 900, overlap: int = 120) -> list[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap smaller than chunk_size")
    chunks: list[Chunk] = []
    for document in documents:
        start = 0
        position = 0
        while start < len(document.content):
            end = min(start + chunk_size, len(document.content))
            if end < len(document.content):
                boundary = document.content.rfind(" ", start + chunk_size // 2, end)
                end = boundary if boundary > start else end
            text = document.content[start:end].strip()
            if text:
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.document_id}-{position:04d}",
                        document_id=document.document_id,
                        title=document.title,
                        text=text,
                        position=position,
                        source_type=document.source_type,
                        source_url=document.source_url,
                        metadata=document.metadata,
                    )
                )
                position += 1
            if end >= len(document.content):
                break
            start = end - overlap
    return chunks
