from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    retrieval_mode: str = "hybrid"
    top_k_retrieval: int = 20
    top_k_context: int = 5
    dense_weight: float = 0.6
    lexical_weight: float = 0.4
    min_evidence_score: float = 0.08
    index_dir: Path = Path("indexes/support")
    corpus_path: Path = Path("data/example_support")
    feedback_path: Path = Path("data/feedback.jsonl")
    llm_base_url: str = "mock://local"
    llm_api_key: str = ""
    llm_model: str = "support-model"
    llm_timeout_seconds: float = 30.0
    llm_max_tokens: int = 512
    max_query_chars: int = 4000

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("RETRIEVAL_MODE", "hybrid")
        if mode not in {"dense", "lexical", "hybrid", "hybrid_rerank"}:
            raise ValueError(f"Invalid RETRIEVAL_MODE: {mode}")
        return cls(
            retrieval_mode=mode,
            top_k_retrieval=int(os.getenv("TOP_K_RETRIEVAL", "20")),
            top_k_context=int(os.getenv("TOP_K_CONTEXT", "5")),
            dense_weight=float(os.getenv("DENSE_WEIGHT", "0.6")),
            lexical_weight=float(os.getenv("LEXICAL_WEIGHT", "0.4")),
            min_evidence_score=float(os.getenv("MIN_EVIDENCE_SCORE", "0.08")),
            index_dir=Path(os.getenv("INDEX_DIR", "indexes/support")),
            corpus_path=Path(os.getenv("CORPUS_PATH", "data/example_support")),
            feedback_path=Path(os.getenv("FEEDBACK_PATH", "data/feedback.jsonl")),
            llm_base_url=os.getenv("LLM_BASE_URL", "mock://local"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", "support-model"),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
            llm_max_tokens=min(int(os.getenv("LLM_MAX_TOKENS", "512")), 4096),
            max_query_chars=int(os.getenv("MAX_QUERY_CHARS", "4000")),
        )
