"""Reproducible retrieval benchmark comparing dense, lexical, and hybrid modes.

This benchmark is intentionally retrieval-only: it never calls a generation
model, so it runs fully offline with no credentials or GPU. Ranking metrics
(Recall@k, MRR, nDCG) are computed at the *document* level over the answerable
queries only (queries that carry at least one relevant document id), because
unsupported queries have no ground-truth ranking. Latency is measured over
every query, since query cost is incurred regardless of answerability.

All three modes are built on the exact same chunk set and evaluated with the
same query set and top-k, so their scores are directly comparable.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.models import Chunk, Document
from src.evaluation.metrics import percentile, retrieval_metrics
from src.ingestion.chunking import chunk_documents
from src.ingestion.sources import JsonSource, LocalTextSource
from src.retrieval import DenseRetriever, HybridRetriever, LexicalRetriever
from src.retrieval.base import Retriever

MODES = ("dense", "lexical", "hybrid")


def load_corpus(path: Path) -> list[Document]:
    """Load corpus documents; JSON files use JsonSource, everything else text."""
    source = JsonSource(path) if path.suffix.lower() == ".json" else LocalTextSource(path)
    return source.load()


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load evaluation records from a JSONL file (blank lines skipped)."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_dataset(records: list[dict[str, Any]], corpus_ids: set[str]) -> list[str]:
    """Return a list of human-readable schema errors; empty list means valid.

    Checks required fields, field types, answerable/relevant consistency,
    that every relevant document id exists in the corpus, and unique query ids.
    """
    errors: list[str] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(records):
        label = record.get("query_id", f"index {index}") if isinstance(record, dict) else f"index {index}"
        if not isinstance(record, dict):
            errors.append(f"{label}: record is not a JSON object")
            continue

        qid = record.get("query_id")
        if qid is not None:
            if not isinstance(qid, str) or not qid.strip():
                errors.append(f"{label}: query_id must be a non-empty string when present")
            elif qid in seen_ids:
                errors.append(f"{label}: duplicate query_id")
            else:
                seen_ids.add(qid)

        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            errors.append(f"{label}: 'question' must be a non-empty string")

        answerable = record.get("answerable", True)
        if not isinstance(answerable, bool):
            errors.append(f"{label}: 'answerable' must be a boolean")

        relevant = record.get("relevant_document_ids", [])
        if not isinstance(relevant, list) or not all(isinstance(item, str) for item in relevant):
            errors.append(f"{label}: 'relevant_document_ids' must be a list of strings")
            continue

        unknown = [doc_id for doc_id in relevant if doc_id not in corpus_ids]
        if unknown:
            errors.append(f"{label}: relevant_document_ids not present in corpus: {unknown}")

        if answerable is True and not relevant:
            errors.append(f"{label}: answerable record must have at least one relevant_document_id")
        if answerable is False and relevant:
            errors.append(f"{label}: unsupported record must have no relevant_document_ids")

    return errors


def build_retrievers(
    chunks: list[Chunk], dense_weight: float = 0.6, lexical_weight: float = 0.4
) -> dict[str, Retriever]:
    """Build all three retrievers on one shared chunk set for fair comparison."""
    dense = DenseRetriever(chunks)
    lexical = LexicalRetriever(chunks)
    hybrid = HybridRetriever(dense, lexical, dense_weight, lexical_weight)
    return {"dense": dense, "lexical": lexical, "hybrid": hybrid}


def ranked_document_ids(retriever: Retriever, question: str, top_k: int) -> list[str]:
    """Return retrieved document ids in rank order, de-duplicated to unique docs.

    Retrieval returns chunks and a document may contribute several chunks;
    document-level relevance labels require collapsing to unique documents
    while preserving the first (best-ranked) occurrence of each.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for hit in retriever.search(question, top_k):
        doc_id = hit.chunk.document_id
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def evaluate_mode(retriever: Retriever, records: list[dict[str, Any]], top_k: int) -> dict[str, float]:
    """Compute ranking metrics (answerable only) and latency (all queries)."""
    ranked: list[list[str]] = []
    relevant: list[set[str]] = []
    latencies_ms: list[float] = []
    for record in records:
        start = perf_counter()
        doc_ids = ranked_document_ids(retriever, record["question"], top_k)
        latencies_ms.append((perf_counter() - start) * 1000)
        expected = set(record.get("relevant_document_ids", []))
        if expected:  # answerable queries only carry ground-truth rankings
            ranked.append(doc_ids)
            relevant.append(expected)
    metrics = retrieval_metrics(ranked, relevant)
    metrics["retrieval_latency_ms_p50"] = percentile(latencies_ms, 0.5)
    metrics["retrieval_latency_ms_p95"] = percentile(latencies_ms, 0.95)
    return metrics


def run_benchmark(
    corpus_path: Path,
    dataset_path: Path,
    top_k: int = 20,
    dense_weight: float = 0.6,
    lexical_weight: float = 0.4,
) -> dict[str, Any]:
    """Run the full dense/lexical/hybrid benchmark and return the result dict."""
    documents = load_corpus(corpus_path)
    corpus_ids = {doc.document_id for doc in documents}
    records = load_records(dataset_path)

    errors = validate_dataset(records, corpus_ids)
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors))

    chunks = chunk_documents(documents)
    retrievers = build_retrievers(chunks, dense_weight, lexical_weight)
    results = {mode: evaluate_mode(retrievers[mode], records, top_k) for mode in MODES}

    answerable = sum(1 for r in records if r.get("answerable", True))
    corpus_name = _corpus_name(corpus_path, documents)
    return {
        "dataset": dataset_path.stem,
        "corpus": corpus_name,
        "corpus_documents": len(documents),
        "corpus_chunks": len(chunks),
        "queries": len(records),
        "answerable_queries": answerable,
        "unsupported_queries": len(records) - answerable,
        "top_k_retrieval": top_k,
        "config": {"dense_weight": dense_weight, "lexical_weight": lexical_weight},
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": results,
    }


def _corpus_name(corpus_path: Path, documents: list[Document]) -> str:
    """Prefer the corpus file's declared name for a stable identifier."""
    if corpus_path.suffix.lower() == ".json":
        try:
            raw = json.loads(corpus_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("name"), str):
                return raw["name"]
        except (json.JSONDecodeError, OSError):
            pass
    return corpus_path.stem


def _default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("reports") / f"benchmark_{stamp}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare dense, lexical, and hybrid retrieval on a support dataset.")
    parser.add_argument("--corpus", type=Path, default=Path("datasets/corpus/support_corpus_v2.json"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/evaluation/support_eval_v2.jsonl"))
    parser.add_argument("--top-k", type=int, default=20, help="Candidates retrieved per query for every mode.")
    parser.add_argument("--dense-weight", type=float, default=0.6)
    parser.add_argument("--lexical-weight", type=float, default=0.4)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Result JSON path. Defaults to reports/benchmark_<UTC timestamp>.json.",
    )
    parser.add_argument("--validate-only", action="store_true", help="Validate the dataset and exit without running.")
    args = parser.parse_args()

    if args.validate_only:
        documents = load_corpus(args.corpus)
        corpus_ids = {doc.document_id for doc in documents}
        errors = validate_dataset(load_records(args.dataset), corpus_ids)
        if errors:
            print("INVALID:\n" + "\n".join(errors))
            raise SystemExit(1)
        print("VALID")
        return

    report = run_benchmark(args.corpus, args.dataset, args.top_k, args.dense_weight, args.lexical_weight)
    rendered = json.dumps(report, indent=2)
    output = args.output or _default_output_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
