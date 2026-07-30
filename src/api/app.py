from __future__ import annotations

import logging
from pathlib import Path
from time import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import EvaluateRequest, FeedbackRequest, IngestRequest, QueryRequest, QueryResponse
from src.core.config import Settings
from src.core.service import QueryService
from src.evaluation.metrics import evaluate_dataset
from src.feedback.store import JsonlFeedbackStore
from src.generation.client import DeterministicClient, LLMError, OpenAICompatibleClient
from src.ingestion import JsonSource, LocalTextSource, chunk_documents
from src.retrieval import DenseRetriever, HybridRetriever, LexicalRetriever

logger = logging.getLogger(__name__)


def build_service(settings: Settings) -> QueryService:
    if not (settings.index_dir / "chunks.json").exists():
        docs = LocalTextSource(settings.corpus_path).load()
        dense = DenseRetriever(chunk_documents(docs))
        dense.save(settings.index_dir)
    else:
        dense = DenseRetriever.load(settings.index_dir)
    lexical = LexicalRetriever(dense.chunks)
    retriever = (
        dense
        if settings.retrieval_mode == "dense"
        else lexical
        if settings.retrieval_mode == "lexical"
        else HybridRetriever(dense, lexical, settings.dense_weight, settings.lexical_weight)
    )
    llm = (
        DeterministicClient()
        if settings.llm_base_url.startswith("mock://")
        else OpenAICompatibleClient(
            settings.llm_base_url,
            settings.llm_api_key,
            settings.llm_model,
            settings.llm_timeout_seconds,
            settings.llm_max_tokens,
        )
    )
    return QueryService(
        retriever,
        llm,
        settings.retrieval_mode,
        settings.top_k_retrieval,
        settings.top_k_context,
        settings.min_evidence_score,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    app = FastAPI(title="Support Intelligence Copilot", version="1.0.0")
    app.state.settings, app.state.feedback = cfg, JsonlFeedbackStore(cfg.feedback_path)
    app.state.service = None

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID", str(uuid4()))
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "support-intelligence-copilot"}

    @app.post("/v1/ingest")
    async def ingest(body: IngestRequest, request: Request):
        path = Path(body.path).resolve()
        allowed = cfg.corpus_path.resolve().parent
        if path != allowed and allowed not in path.parents:
            raise HTTPException(400, "path must be inside the configured corpus directory")
        source = JsonSource(path) if body.format == "json" else LocalTextSource(path)
        chunks = chunk_documents(source.load())
        dense = DenseRetriever(chunks)
        dense.save(cfg.index_dir)
        app.state.service = None
        return {
            "documents_indexed": len({c.document_id for c in chunks}),
            "chunks_indexed": len(chunks),
            "request_id": request.state.request_id,
        }

    @app.post("/v1/query", response_model=QueryResponse)
    async def query(body: QueryRequest, request: Request):
        try:
            service = app.state.service or build_service(cfg)
            app.state.service = service
            result = service.query(body.question)
            query_id = str(uuid4())
            return {**result, "query_id": query_id, "request_id": request.state.request_id}
        except LLMError as exc:
            logger.warning("LLM failure request_id=%s: %s", request.state.request_id, exc)
            raise HTTPException(502, "generation service unavailable") from exc

    @app.post("/v1/feedback", status_code=202)
    async def feedback(body: FeedbackRequest, request: Request):
        app.state.feedback.append({**body.model_dump(), "received_at": time()})
        return {"accepted": True, "request_id": request.state.request_id}

    @app.post("/v1/evaluate")
    async def evaluate(body: EvaluateRequest, request: Request):
        path = Path(body.dataset_path).resolve()
        allowed = Path("datasets/evaluation").resolve()
        if allowed not in path.parents:
            raise HTTPException(400, "dataset must be under datasets/evaluation")
        service = app.state.service or build_service(cfg)
        app.state.service = service
        return {**evaluate_dataset(path, service), "request_id": request.state.request_id}

    return app


app = create_app()
