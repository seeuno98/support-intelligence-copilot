"""Deterministic tests for the retrieval benchmark harness."""

from __future__ import annotations

import json

import pytest

from src.core.models import Chunk, Document, SearchResult
from src.evaluation.benchmark import (
    evaluate_mode,
    load_records,
    ranked_document_ids,
    run_benchmark,
    validate_dataset,
)
from src.ingestion.chunking import chunk_documents
from src.retrieval import DenseRetriever, HybridRetriever, LexicalRetriever

CORPUS_IDS = {"alpha", "beta", "gamma"}


def write_corpus(tmp_path, docs):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps({"name": "unit_corpus", "documents": docs}), encoding="utf-8")
    return path


def write_dataset(tmp_path, records):
    path = tmp_path / "eval.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


class StubRetriever:
    """Returns a fixed document ordering, one chunk per id (with optional dups)."""

    def __init__(self, order):
        self.order = order

    def search(self, query, k):
        return [
            SearchResult(Chunk(f"{d}-0", d, d.title(), "text", 0, "test"), 1.0 - i * 0.01, i + 1)
            for i, d in enumerate(self.order)
        ][:k]


# --- Schema validation -----------------------------------------------------


def test_valid_dataset_passes():
    records = [
        {"query_id": "q1", "question": "how", "relevant_document_ids": ["alpha"], "answerable": True},
        {"query_id": "q2", "question": "nope", "relevant_document_ids": [], "answerable": False},
    ]
    assert validate_dataset(records, CORPUS_IDS) == []


def test_missing_question_is_reported():
    errors = validate_dataset([{"query_id": "q1", "relevant_document_ids": ["alpha"]}], CORPUS_IDS)
    assert any("question" in e for e in errors)


def test_unknown_relevant_id_is_reported():
    records = [{"query_id": "q1", "question": "x", "relevant_document_ids": ["missing"], "answerable": True}]
    errors = validate_dataset(records, CORPUS_IDS)
    assert any("not present in corpus" in e for e in errors)


def test_answerable_without_relevant_ids_is_reported():
    records = [{"query_id": "q1", "question": "x", "relevant_document_ids": [], "answerable": True}]
    errors = validate_dataset(records, CORPUS_IDS)
    assert any("at least one relevant" in e for e in errors)


def test_unsupported_with_relevant_ids_is_reported():
    records = [{"query_id": "q1", "question": "x", "relevant_document_ids": ["alpha"], "answerable": False}]
    errors = validate_dataset(records, CORPUS_IDS)
    assert any("must have no relevant" in e for e in errors)


def test_relevant_must_be_list_of_strings():
    records = [{"query_id": "q1", "question": "x", "relevant_document_ids": "alpha", "answerable": True}]
    errors = validate_dataset(records, CORPUS_IDS)
    assert any("list of strings" in e for e in errors)


def test_duplicate_query_id_is_reported():
    records = [
        {"query_id": "dup", "question": "a", "relevant_document_ids": ["alpha"], "answerable": True},
        {"query_id": "dup", "question": "b", "relevant_document_ids": ["beta"], "answerable": True},
    ]
    errors = validate_dataset(records, CORPUS_IDS)
    assert any("duplicate query_id" in e for e in errors)


def test_shipped_dataset_validates_against_shipped_corpus():
    from pathlib import Path

    from src.evaluation.benchmark import load_corpus

    corpus_ids = {d.document_id for d in load_corpus(Path("datasets/corpus/support_corpus_v2.json"))}
    records = load_records(Path("datasets/evaluation/support_eval_v2.jsonl"))
    assert validate_dataset(records, corpus_ids) == []


# --- Metric correctness ----------------------------------------------------


def test_ranked_document_ids_dedupes_preserving_order():
    stub = StubRetriever(["alpha", "beta", "beta", "gamma"])
    assert ranked_document_ids(stub, "q", 20) == ["alpha", "beta", "gamma"]


def test_metric_values_on_small_fixture():
    # Relevant doc "beta" sits at rank 2 after dedup.
    stub = StubRetriever(["alpha", "beta", "beta", "gamma"])
    records = [
        {"question": "q", "relevant_document_ids": ["beta"], "answerable": True},
        {"question": "u", "relevant_document_ids": [], "answerable": False},
    ]
    m = evaluate_mode(stub, records, 20)
    assert m["recall_at_5"] == 1.0
    assert m["mrr"] == pytest.approx(0.5)
    assert m["ndcg_at_10"] == pytest.approx(1 / __import__("math").log2(3))


def test_unsupported_queries_excluded_from_ranking_metrics():
    # A retriever that never returns the relevant doc; only the answerable query counts.
    stub = StubRetriever(["gamma"])
    records = [
        {"question": "q", "relevant_document_ids": ["alpha"], "answerable": True},
        {"question": "u", "relevant_document_ids": [], "answerable": False},
    ]
    m = evaluate_mode(stub, records, 20)
    # Missed the single answerable query -> zero, not inflated by the unsupported one.
    assert m["recall_at_5"] == 0.0
    assert m["mrr"] == 0.0


# --- End-to-end benchmark over the three real modes ------------------------


def sample_docs():
    return [
        {"document_id": "alpha", "title": "Reset a password", "content": "Reset your password from the login page."},
        {"document_id": "beta", "title": "Rotate an API key", "content": "Rotate an expired API key in the console."},
        {"document_id": "gamma", "title": "Network timeout", "content": "Fix a connection timeout by checking DNS."},
    ]


def test_run_benchmark_produces_all_modes_and_serializes(tmp_path):
    corpus = write_corpus(tmp_path, sample_docs())
    dataset = write_dataset(
        tmp_path,
        [
            {
                "query_id": "a",
                "question": "rotate expired api key",
                "relevant_document_ids": ["beta"],
                "answerable": True,
            },
            {
                "query_id": "b",
                "question": "connection timeout dns",
                "relevant_document_ids": ["gamma"],
                "answerable": True,
            },
            {
                "query_id": "c",
                "question": "unrelated question about nothing",
                "relevant_document_ids": [],
                "answerable": False,
            },
        ],
    )
    report = run_benchmark(corpus, dataset, top_k=10)
    assert set(report["results"]) == {"dense", "lexical", "hybrid"}
    assert report["corpus_documents"] == 3
    assert report["queries"] == 3 and report["answerable_queries"] == 2 and report["unsupported_queries"] == 1
    for mode in ("dense", "lexical", "hybrid"):
        for key in (
            "recall_at_5",
            "recall_at_10",
            "mrr",
            "ndcg_at_10",
            "retrieval_latency_ms_p50",
            "retrieval_latency_ms_p95",
        ):
            assert key in report["results"][mode]
    # Serializes and round-trips cleanly.
    assert json.loads(json.dumps(report)) == report


def test_benchmark_ranking_metrics_are_reproducible(tmp_path):
    corpus = write_corpus(tmp_path, sample_docs())
    dataset = write_dataset(
        tmp_path,
        [
            {
                "query_id": "a",
                "question": "rotate expired api key",
                "relevant_document_ids": ["beta"],
                "answerable": True,
            }
        ],
    )
    rank_keys = ("recall_at_5", "recall_at_10", "mrr", "ndcg_at_10")
    first = run_benchmark(corpus, dataset, top_k=10)
    second = run_benchmark(corpus, dataset, top_k=10)
    for mode in ("dense", "lexical", "hybrid"):
        assert {k: first["results"][mode][k] for k in rank_keys} == {k: second["results"][mode][k] for k in rank_keys}


def test_run_benchmark_rejects_invalid_dataset(tmp_path):
    corpus = write_corpus(tmp_path, sample_docs())
    dataset = write_dataset(
        tmp_path,
        [{"query_id": "a", "question": "x", "relevant_document_ids": ["does-not-exist"], "answerable": True}],
    )
    with pytest.raises(ValueError, match="validation failed"):
        run_benchmark(corpus, dataset, top_k=10)


def test_document_traceability_matches_corpus_ids():
    docs = [Document(**{**d, "source_type": "test"}) for d in sample_docs()]
    chunks = chunk_documents(docs)
    dense = DenseRetriever(chunks)
    lexical = LexicalRetriever(chunks)
    hybrid = HybridRetriever(dense, lexical)
    corpus_ids = {d.document_id for d in docs}
    for retriever in (dense, lexical, hybrid):
        for doc_id in ranked_document_ids(retriever, "rotate expired api key", 10):
            assert doc_id in corpus_ids
