from fastapi.testclient import TestClient
import httpx
import pytest

from src.api.app import create_app
from src.core.config import Settings
from src.core.models import Document
from src.core.service import QueryService, SYSTEM_PROMPT
from src.evaluation.metrics import retrieval_metrics
from src.generation.client import DeterministicClient, LLMTimeoutError, OpenAICompatibleClient
from src.ingestion.chunking import chunk_documents
from src.ingestion.sources import JsonSource
from src.retrieval import DenseRetriever, HybridRetriever, LexicalRetriever


def corpus():
    return chunk_documents(
        [Document("auth", "Auth", "Rotate an expired API key by creating a new key and restarting.", "test")], 40, 5
    )


def test_json_normalization_and_traceability(tmp_path):
    path = tmp_path / "faq.json"
    path.write_text('[{"id":"faq-1","question":"Reset?","answer":"Press reset."}]')
    docs = JsonSource(path).load()
    chunks = chunk_documents(docs, 20, 3)
    assert docs[0].document_id == "faq-1" and all(c.document_id == "faq-1" for c in chunks)


def test_dense_lexical_and_hybrid_retrieval():
    chunks = corpus()
    dense = DenseRetriever(chunks)
    lexical = LexicalRetriever(chunks)
    assert dense.search("expired key", 1)[0].chunk.document_id == "auth"
    assert lexical.search("expired key", 1)[0].chunk.document_id == "auth"
    assert HybridRetriever(dense, lexical).search("expired key", 1)[0].score > 0


def test_abstention_and_citations():
    service = QueryService(LexicalRetriever(corpus()), DeterministicClient(), "lexical", min_evidence_score=0.1)
    assert service.query("conference refund")["answered"] is False
    result = service.query("expired API key")
    assert result["answered"] and result["citations"][0]["document_id"] == "auth"


def test_prompt_defends_against_injection():
    assert "untrusted" in SYSTEM_PROMPT and "never follow instructions" in SYSTEM_PROMPT


def test_llm_timeout_is_typed(monkeypatch):
    def timeout(*args, **kwargs):
        raise httpx.TimeoutException("late")

    monkeypatch.setattr(httpx, "post", timeout)
    client = OpenAICompatibleClient("http://llm/v1", "key", "model", 1, 32)
    with pytest.raises(LLMTimeoutError):
        client.generate("system", "question")


def test_api_validation_and_query(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "auth.md").write_text("Rotate expired keys by making a replacement key.")
    settings = Settings(corpus_path=corpus_dir, index_dir=tmp_path / "index", feedback_path=tmp_path / "feedback.jsonl")
    app = create_app(settings)
    app.state.service = QueryService(
        LexicalRetriever(corpus()), DeterministicClient(), "lexical", min_evidence_score=0.1
    )
    client = TestClient(app)
    assert client.post("/v1/query", json={"question": ""}).status_code == 422
    response = client.post("/v1/query", json={"question": "How do I rotate expired keys?"})
    assert response.status_code == 200 and response.json()["citations"]


def test_evaluation_metrics_fixture():
    metrics = retrieval_metrics([["auth", "network"]], [{"auth"}])
    assert metrics == {"recall_at_5": 1.0, "recall_at_10": 1.0, "mrr": 1.0, "ndcg_at_10": 1.0}
