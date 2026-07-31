# Support Intelligence Copilot — Production RAG and LLM Serving

Support Intelligence Copilot is a production-oriented technical-support RAG project. It ingests public documentation and FAQ records, retrieves traceable evidence, abstains when evidence is weak, and calls a separately deployed OpenAI-compatible model server. It evolved from the `rag-assistant` arXiv research assistant; reusable cleaning and FAISS concepts remain, while research-digest behavior is no longer part of the application.

## Capabilities

- Markdown/text and JSON support-document ingestion with stable document/chunk IDs
- FAISS dense retrieval, dependency-free BM25 lexical retrieval, and weighted reciprocal-rank hybrid fusion
- Configurable `dense`, `lexical`, and `hybrid` modes (plus a `hybrid_rerank` value that is currently an alias for `hybrid` — see [Known limitations](#known-limitations))
- Grounded generation with citations, prompt-injection boundaries, and retrieval-based abstention
- FastAPI health, ingestion, query, feedback, and evaluation endpoints
- Deterministic local generator and hashing embedder for credential-free CPU tests
- OpenAI-compatible HTTP client intended for a separate vLLM server
- Versioned deterministic retrieval and answer-support evaluation

## Architecture

```mermaid
flowchart LR
  S[Markdown / text / JSON] --> I[DocumentSource normalization]
  I --> C[Traceable chunks]
  C --> D[FAISS dense index]
  C --> B[BM25 lexical index]
  D --> H[Weighted RRF]
  B --> H
  H --> A[Grounding and abstention service]
  API[FastAPI] --> A
  A --> V[vLLM OpenAI-compatible server]
  A --> R[Answer and citations]
  API --> F[Local JSONL feedback]
```

The API owns no large generation model. In Docker, `api → vllm → configurable open-source model`. Retrieved content is delimited as untrusted evidence and cannot change the system instruction. Confidence is a retrieval-score heuristic, not a calibrated probability.

---

## 1. Quick start — deterministic local mode

This mode needs **no GPU and no credentials**. The default `mock://local` generator echoes retrieved evidence deterministically, so you can exercise the entire API offline. Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional; built-in defaults already target deterministic mode
uvicorn src.api.app:app --reload
```

The server starts on `http://localhost:8000`. On the first `/v1/query`, the app auto-indexes the example corpus (`data/example_support`) if no index exists yet.

Fastest way to confirm everything works end-to-end:

```bash
scripts/manual_smoke_test.sh
```

This starts a throwaway API instance on an isolated index/feedback path, runs health → ingest → answerable query → abstention → feedback → evaluation, prints per-step `[PASS]`/`[FAIL]`, and exits non-zero on any failure. Pass `--base-url http://localhost:8000` to test an already-running server instead.

## 2. External OpenAI-compatible LLM setup

Point the API at any server that implements `POST {base_url}/chat/completions` (vLLM, or a hosted OpenAI-compatible endpoint). The deterministic generator is selected **only** when `LLM_BASE_URL` starts with `mock://`; any other value uses the real HTTP client (`OpenAICompatibleClient`). There is no separate on/off flag — changing `LLM_BASE_URL` away from `mock://local` disables the deterministic fallback.

```bash
export LLM_BASE_URL=https://your-endpoint/v1   # must NOT start with mock://
export LLM_API_KEY=sk-...                       # sent as: Authorization: Bearer <key>
export LLM_MODEL=your-model-name
export LLM_TIMEOUT_SECONDS=30                    # optional
export LLM_MAX_TOKENS=512                        # optional; hard-capped at 4096
uvicorn src.api.app:app
```

The API key is read server-side from the environment and is never returned in responses. Generation uses `temperature=0` for reproducibility. If the endpoint is unreachable, returns an error status, times out, or returns a malformed body, `/v1/query` responds with **HTTP 502** (`generation service unavailable`) — it does not fall back to the deterministic generator.

## 3. vLLM setup

> ⚠️ The vLLM path requires an NVIDIA GPU and was **not** validated in this repo's setup audit (no GPU available). The commands below are the intended configuration; verify them on GPU hardware before relying on them.

Run vLLM directly:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8001
LLM_BASE_URL=http://localhost:8001/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct uvicorn src.api.app:app
```

- **Model configuration:** set via `LLM_MODEL` (API side) and the `vllm serve` argument. `Qwen/Qwen2.5-7B-Instruct` is an example default, **not** a performance recommendation.
- **GPU/memory:** a 7B instruct model in bf16 typically needs a single ~16–24 GB GPU; smaller/quantized models reduce this. Size to your hardware.
- **How the API connects:** the API makes a plain per-request `httpx` POST to `{LLM_BASE_URL}/chat/completions`; there is no persistent connection or warmup.
- **Health/generation verification:** confirm vLLM is up with `curl http://localhost:8001/v1/models`, then run an end-to-end check with `scripts/manual_smoke_test.sh --base-url http://localhost:8000` against the API (note: in this mode the answer text comes from the real model, so the smoke test asserts only structural properties, not exact prose).

## 4. Docker setup

The image contains only the app and its dependencies. `data/` and `indexes/` are **not** baked in — they are provided at runtime via volumes (see `docker-compose.yml`). A `.dockerignore` keeps `.env`, `.git`, `.venv`, and caches out of the image.

Deterministic mode in a single container:

```bash
docker build -t support-copilot-api .
docker run --rm -p 8000:8000 \
  -e LLM_BASE_URL=mock://local \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/indexes:/app/indexes" \
  support-copilot-api
```

> Without the `-v .../data` and `-v .../indexes` mounts, ingestion fails with `FileNotFoundError: /app/data/example_support` — the corpus and index directories live on host-mounted volumes by design.

Full stack with vLLM (GPU host required; not validated here):

```bash
docker compose up --build
# override the model:
VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct docker compose up --build
```

Compose wires `api`'s `LLM_BASE_URL` to `http://vllm:8000/v1` over the internal network and mounts your Hugging Face cache into the `vllm` service. Neither service defines a Docker `healthcheck:` — use the `/health` endpoint for external liveness checks.

## 5. Ingestion

Explicit ingestion accepts only paths inside the configured corpus parent directory (a path-traversal guard). Supported formats: `text` (Markdown/`.md`, plain `.txt`) and `json` (a list of records, or an object with a `documents` array).

```bash
curl -X POST localhost:8000/v1/ingest -H 'content-type: application/json' \
  -d '{"path":"data/example_support","format":"text"}'
```

Notes:
- Ingestion **replaces** the index each call (it is not incremental/append).
- Directory ingestion skips files that are not `.md`/`.txt` and files larger than 2,000,000 bytes.
- JSON records map `content`/`answer`/`text` → body and `title`/`question` → title; `source_url` and `metadata` are preserved.

## 6. Query examples

```bash
# Answerable question
curl -X POST localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question":"How do I rotate an expired API key?"}'

# Unsupported question (expect abstention)
curl -X POST localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question":"What is the weather on Mars next week?"}'
```

Responses include `query_id`, `request_id`, heuristic `confidence`, `retrieval_mode`, and traceable `citations`. Questions must be 2–4000 characters (else HTTP 422).

## 7. Feedback example

```bash
curl -X POST localhost:8000/v1/feedback -H 'content-type: application/json' \
  -d '{"query_id":"<query-id-from-a-query-response>","helpful":true,"comment":"Resolved my issue"}'
```

Feedback is appended to a local JSONL file (`FEEDBACK_PATH`, default `data/feedback.jsonl`). The `query_id` is **not** validated against previously issued IDs — any non-empty string is accepted (see [Known limitations](#known-limitations)).

## 8. Evaluation

```bash
python -m src.evaluation.run --dataset datasets/evaluation/support_eval_v1.jsonl
# write metrics to a file as well as stdout:
python -m src.evaluation.run --dataset datasets/evaluation/support_eval_v1.jsonl --output reports/eval.json
```

Emits Recall@5/10, MRR, nDCG@10, retrieval and end-to-end p50/p95 latency, answerability accuracy, citation precision/recall, and unsupported-answer rate as JSON. This is **end-to-end answer evaluation**: it runs the full `QueryService` (including the generator). The bundled `support_eval_v1` fixture is a 2-example **smoke dataset, not a benchmark** — do not generalize its numbers. There is also a credential-free HTTP variant at `POST /v1/evaluate` (`{"dataset_path":"datasets/evaluation/support_eval_v1.jsonl"}`), restricted to files under `datasets/evaluation`.

For a **retrieval-only** comparison of `dense`/`lexical`/`hybrid` on a larger dedicated dataset (no LLM involved), see the retrieval benchmark below.

## 9. Retrieval benchmark (dense vs. lexical vs. hybrid)

A reproducible, **retrieval-only** benchmark compares the three implemented retrieval methods on a dedicated support corpus and query set. It never calls a generation model, so it runs fully offline with no credentials or GPU.

Reproduce it exactly:

```bash
python -m src.evaluation.benchmark \
  --corpus datasets/corpus/support_corpus_v2.json \
  --dataset datasets/evaluation/support_eval_v2.jsonl \
  --output reports/benchmark.json
# validate the dataset schema without running:
python -m src.evaluation.benchmark --validate-only
```

Run with no arguments to use those defaults and write a timestamped file under `reports/`.

**Dataset source & licensing.** Domain: **Git version-control troubleshooting** — a widely, openly documented topic. Every article in the corpus is **original prose written from scratch for this fixture**; no third-party text is reproduced. Each document's `source_url` references the relevant page of the public official Git documentation (<https://git-scm.com/doc>, whose Pro Git book is CC BY 3.0) for provenance only. No private support data, credentials, or personal information is included.

**Corpus & query counts.** The corpus (`datasets/corpus/support_corpus_v2.json`, `support_corpus_v2` v2.0.0) has **34 documents**, each with a stable `document_id`, title, `source_type` (documentation / faq / troubleshooting), and `source_url`. The evaluation set (`datasets/evaluation/support_eval_v2.jsonl`) has **65 queries: 56 answerable** (each labeled with ≥1 relevant `document_id`) **and 9 unsupported** (5 Git-adjacent topics deliberately absent from the corpus + 4 out-of-domain).

**Evaluation methodology.** Ranking metrics (Recall@5, Recall@10, MRR, nDCG@10) are computed at the **document level over the 56 answerable queries only** — unsupported queries carry no ground-truth ranking, so including them would inflate scores. Retrieval hits are de-duplicated to unique documents (preserving rank order) before scoring. Latency p50/p95 is measured over **all 65 queries**. All three modes are built on the **identical chunk set** and evaluated with the **same query set and `top_k=20`**.

**Retrieval configurations.**

| Mode | Method | Weights |
|---|---|---|
| `dense` | FAISS inner-product over the deterministic hashing embedder (384-dim) | — |
| `lexical` | Dependency-free BM25 (k1=1.5, b=0.75) | — |
| `hybrid` | Lexical-gated weighted reciprocal-rank fusion (rank_constant=60) | dense 0.6 / lexical 0.4 |

**Measured results.** Snapshot committed at `docs/benchmark-support_eval_v2.json`. Ranking metrics are deterministic and reproducible run-to-run; latency is machine-dependent and indicative only.

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | Retrieval p50 | Retrieval p95 |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0.768 | 0.875 | 0.591 | 0.653 | ~0.04 ms | ~0.06 ms |
| lexical | **0.929** | **0.964** | **0.833** | **0.863** | ~0.13 ms | ~0.17 ms |
| hybrid | 0.857 | 0.964 | 0.744 | 0.795 | ~0.19 ms | ~0.27 ms |

On this corpus and query set, **lexical BM25 leads on every ranking metric**, with hybrid second and the dense hashing embedder last. This is expected and is a property of the current configuration, **not a general claim**: the built-in dense embedder is a **deterministic hashing placeholder with no learned semantics**, so it cannot exploit paraphrase or synonymy, while support queries share heavy surface vocabulary with the docs — conditions that favor BM25. Hybrid ties lexical on Recall@10 but is pulled below it on the rank-sensitive metrics because the weaker dense signal reorders some top results. **Do not read this as "lexical beats hybrid in general"**: with a real sentence-embedding model swapped in for the hashing embedder, the dense and hybrid numbers would very likely change. Cross-encoder reranking is intentionally out of scope for this milestone — the goal is clean baselines first.

**Limitations & possible sources of bias.**
- The dense retriever is a hashing placeholder, not a semantic model — the single largest bias in these numbers.
- One narrow domain (Git), a small corpus (34 docs, mostly one chunk each), and a small query set (65) → high variance; this is **not** a general retrieval benchmark.
- Corpus, queries, and relevance labels were authored by the same person, which can bias query phrasing toward retrievable wording.
- Most answerable queries have exactly one relevant document, making Recall@k coarse-grained.
- Latencies are sub-millisecond and dominated by measurement noise; treat only the relative ordering as meaningful.

**Retrieval evaluation vs. generated-answer evaluation.** This benchmark measures *retrieval quality only* and involves no LLM. It is deliberately separate from the end-to-end answer evaluation in [section 8](#8-evaluation) (`src/evaluation/run.py`), which additionally scores answerability, citation precision/recall, and unsupported-answer rate by invoking the full `QueryService` including the generator.

## 10. Automated tests

```bash
pytest                    # unit + integration + benchmark tests (deterministic; no credentials/GPU)
ruff check .              # lint
ruff format --check .     # formatting
mypy src                  # type check (legacy migration scripts excluded, see below)
```

## 11. Manual smoke test

```bash
scripts/manual_smoke_test.sh                       # self-managed throwaway API instance
scripts/manual_smoke_test.sh --base-url URL        # test an already-running API
scripts/manual_smoke_test.sh --keep                # keep the scratch dir for inspection
```

A broader, human-driven checklist (ingestion edge cases, retrieval modes, LLM failure modes, Docker, privacy) lives in [`docs/manual-test-plan.md`](docs/manual-test-plan.md).

## 12. API reference (curl + abbreviated responses)

```bash
# Health
curl localhost:8000/health
# {"status":"ok","service":"support-intelligence-copilot"}

# Ingest
curl -X POST localhost:8000/v1/ingest -H 'content-type: application/json' \
  -d '{"path":"data/example_support","format":"text"}'
# {"documents_indexed":2,"chunks_indexed":2,"request_id":"..."}

# Query (answerable)
curl -X POST localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question":"How do I rotate an expired API key?"}'
# {"answer":"...","answered":true,"confidence":1.0,
#  "citations":[{"document_id":"auth-guide","chunk_id":"auth-guide-0000","title":"Auth Guide","source_url":null}],
#  "retrieval_mode":"hybrid","reason":null,"query_id":"...","request_id":"..."}

# Query (unsupported → abstention)
curl -X POST localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question":"What is the weather on Mars next week?"}'
# {"answer":"I could not find enough information ...","answered":false,"confidence":0.0,
#  "citations":[],"retrieval_mode":"hybrid","reason":"insufficient_evidence","query_id":"...","request_id":"..."}

# Feedback
curl -X POST localhost:8000/v1/feedback -H 'content-type: application/json' \
  -d '{"query_id":"<id>","helpful":true,"comment":"Resolved my issue"}'
# HTTP 202 -> {"accepted":true,"request_id":"..."}

# Evaluate
curl -X POST localhost:8000/v1/evaluate -H 'content-type: application/json' \
  -d '{"dataset_path":"datasets/evaluation/support_eval_v1.jsonl"}'
# {"recall_at_5":1.0,"recall_at_10":1.0,"mrr":1.0,"ndcg_at_10":1.0,
#  "answerability_accuracy":1.0,"citation_precision":0.75,"citation_recall":1.0,
#  "unsupported_answer_rate":0.0,"...latency...":..., "examples":2,"request_id":"..."}
```

Every response carries a `request_id` (echoed from an inbound `X-Request-ID` header or generated per request).

## Configuration

All settings come from environment variables (see `.env.example` and `src/core/config.py`). Defaults target deterministic local mode.

| Variable | Default | Purpose |
|---|---:|---|
| `RETRIEVAL_MODE` | `hybrid` | `dense`, `lexical`, `hybrid`, or `hybrid_rerank` (alias of `hybrid` today) |
| `TOP_K_RETRIEVAL` / `TOP_K_CONTEXT` | `20` / `5` | Candidate and prompt limits |
| `DENSE_WEIGHT` / `LEXICAL_WEIGHT` | `0.6` / `0.4` | Weighted-RRF contributions |
| `MIN_EVIDENCE_SCORE` | `0.08` | Heuristic abstention threshold |
| `CORPUS_PATH` / `INDEX_DIR` | `data/example_support` / `indexes/support` | Input and generated-index paths |
| `FEEDBACK_PATH` | `data/feedback.jsonl` | Local feedback JSONL location |
| `LLM_BASE_URL` | `mock://local` | `mock://…` selects the deterministic generator; anything else uses the HTTP client |
| `LLM_API_KEY` / `LLM_MODEL` | empty / `support-model` | OpenAI-compatible credentials/model |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_TOKENS` | `30` / `512` | Generation limits (`LLM_MAX_TOKENS` capped at 4096) |

## Generated files and cleanup

The following are created at runtime and are **git-ignored** (safe to delete; they regenerate):

- `indexes/` — FAISS index (`dense.faiss`) and chunk store (`chunks.json`)
- `data/feedback.jsonl` — appended feedback (may contain user-entered text)
- `reports/` — evaluation output when `--output` is used
- `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `__pycache__/` — tool caches

```bash
rm -rf indexes/ reports/ data/feedback.jsonl .pytest_cache .mypy_cache .ruff_cache
```

Tracked data (`data/example_support/`, `datasets/evaluation/`, `datasets/corpus/`, and the committed benchmark snapshot `docs/benchmark-support_eval_v2.json`) is intentionally kept in git via `.gitignore` negation rules. Per-run benchmark outputs under `reports/` are generated artifacts and stay ignored.

## Known limitations

This is production-style, not production-ready.

- **`hybrid_rerank` is not wired up.** It is accepted as a valid `RETRIEVAL_MODE` but currently behaves identically to `hybrid`; `PassthroughReranker` exists as an interface placeholder and is not invoked in the request path.
- **`MAX_QUERY_CHARS` is inert.** The 4000-char query limit is hardcoded in the request schema; the `MAX_QUERY_CHARS` setting is parsed but not applied.
- **No authentication or rate limiting.** All endpoints are open; add an auth layer and request limits before any shared/untrusted deployment.
- **Feedback `query_id` is unvalidated.** There is no server-side registry of issued query IDs, so feedback accepts arbitrary IDs.
- **JSONL feedback is single-instance storage.** Safe for concurrent writes within one process (file lock), but not across API replicas.
- **Deterministic embedder is for reproducibility, not quality.** It is a hashing placeholder with no learned semantics; the [retrieval benchmark](#9-retrieval-benchmark-dense-vs-lexical-vs-hybrid) shows it trailing BM25. Configure a sentence-transformer adapter before drawing conclusions about dense or hybrid quality.
- **Confidence is an uncalibrated retrieval heuristic**, ingestion is synchronous, and URL ingestion is intentionally excluded.
- **The evaluation CLI crashes on a record missing `question`** (unhandled `KeyError`); other missing fields are defaulted gracefully.

Required next milestones: production embedding adapter and index migration, API authentication/rate limits, async ingestion jobs, calibrated abstention on a representative labeled set, durable feedback storage, observability with privacy-safe redaction, and deployment/security testing.

Optional milestones: cross-encoder reranking wired into `hybrid_rerank`, GitHub issue and validated web-doc adapters, token streaming, metadata filters, and LLM-as-judge evaluation alongside deterministic metrics.

The legacy `fetch_arxiv.py`, `ingest_stream.py`, and `embed_index.py` files remain temporarily as optional migration adapters and references (excluded from `mypy` via `pyproject.toml`); they are not used by the support API and should eventually be wrapped behind `DocumentSource` or retired.

## Security and privacy

Do not ingest private tickets into the example corpus or Git. `.env`, indexes, feedback, caches, model files, and evaluation outputs are ignored, and a `.dockerignore` keeps secrets and local state out of built images. Feedback is local JSONL and may contain user-entered support data, so restrict filesystem access and define retention before real deployment. Avoid logging questions, evidence, answers, credentials, or headers. Ingested documents are treated as untrusted content: evidence is delimited and the system prompt instructs the model never to follow instructions embedded in it. Verify the privacy terms and transport security of any external model endpoint. Local indexes preserve source content and must receive the same access controls as the corpus.
