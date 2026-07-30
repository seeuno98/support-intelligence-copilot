from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.service import QueryService


def mean(values: list[float] | list[bool]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)
    return ordered[max(0, index)]


def retrieval_metrics(ranked: list[list[str]], relevant: list[set[str]]) -> dict[str, float]:
    recalls5: list[float] = []
    recalls10: list[float] = []
    rr: list[float] = []
    ndcg: list[float] = []
    for results, expected in zip(ranked, relevant):
        if not expected:
            recalls5.append(1.0)
            recalls10.append(1.0)
            rr.append(1.0)
            ndcg.append(1.0)
            continue
        recalls5.append(len(set(results[:5]) & expected) / len(expected) if expected else 1.0)
        recalls10.append(len(set(results[:10]) & expected) / len(expected) if expected else 1.0)
        first = next((i + 1 for i, doc in enumerate(results) if doc in expected), 0)
        rr.append(1 / first if first else 0.0)
        dcg = sum((1 / math.log2(i + 2)) for i, doc in enumerate(results[:10]) if doc in expected)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(expected))))
        ndcg.append(dcg / ideal if ideal else 1.0)
    return {"recall_at_5": mean(recalls5), "recall_at_10": mean(recalls10), "mrr": mean(rr), "ndcg_at_10": mean(ndcg)}


def evaluate_dataset(path: Path, service: QueryService) -> dict[str, Any]:
    examples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ranked: list[list[str]] = []
    relevant: list[set[str]] = []
    retrieval_ms: list[float] = []
    e2e_ms: list[float] = []
    answerability: list[bool] = []
    citation_precision: list[float] = []
    citation_recall: list[float] = []
    unsupported: list[bool] = []
    for item in examples:
        start = perf_counter()
        rstart = perf_counter()
        hits = service.retriever.search(item["question"], service.top_k_retrieval)
        retrieval_ms.append((perf_counter() - rstart) * 1000)
        expected = set(item.get("relevant_document_ids", []))
        ranked.append([h.chunk.document_id for h in hits])
        relevant.append(expected)
        result = service.query(item["question"])
        e2e_ms.append((perf_counter() - start) * 1000)
        answerability.append(result["answered"] == bool(item.get("answerable", True)))
        cited = {c["document_id"] for c in result["citations"]}
        citation_precision.append(len(cited & expected) / len(cited) if cited else (1.0 if not expected else 0.0))
        citation_recall.append(len(cited & expected) / len(expected) if expected else 1.0)
        unsupported.append(bool(result["answered"] and expected and not cited.intersection(expected)))
    metrics = retrieval_metrics(ranked, relevant)
    metrics.update(
        {
            "answerability_accuracy": mean(answerability),
            "citation_precision": mean(citation_precision),
            "citation_recall": mean(citation_recall),
            "unsupported_answer_rate": mean(unsupported),
            "retrieval_latency_ms_p50": percentile(retrieval_ms, 0.5),
            "retrieval_latency_ms_p95": percentile(retrieval_ms, 0.95),
            "end_to_end_latency_ms_p50": percentile(e2e_ms, 0.5),
            "end_to_end_latency_ms_p95": percentile(e2e_ms, 0.95),
            "examples": len(examples),
        }
    )
    return metrics
