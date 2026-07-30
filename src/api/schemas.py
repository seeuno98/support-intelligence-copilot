from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    document_id: str
    chunk_id: str
    title: str
    source_url: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)


class QueryResponse(BaseModel):
    answer: str
    answered: bool
    confidence: float = Field(ge=0, le=1)
    citations: list[Citation]
    retrieval_mode: str
    reason: str | None = None
    query_id: str
    request_id: str


class IngestRequest(BaseModel):
    path: str = Field(min_length=1)
    format: Literal["text", "json"] = "text"


class FeedbackRequest(BaseModel):
    query_id: str = Field(min_length=1)
    helpful: bool
    corrected_answer: str | None = Field(None, max_length=8000)
    comment: str | None = Field(None, max_length=2000)


class EvaluateRequest(BaseModel):
    dataset_path: str = Field(min_length=1)


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str
