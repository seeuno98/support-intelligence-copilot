#!/usr/bin/env bash
# Reproducible smoke test for the deterministic (mock://local) local mode.
# No GPU, no external LLM credentials, no Docker required.
#
# Usage:
#   scripts/manual_smoke_test.sh                 # start a scratch API instance and test it
#   scripts/manual_smoke_test.sh --base-url URL   # test an already-running API instead
#   scripts/manual_smoke_test.sh --keep           # keep the scratch working directory for inspection
#
# Exit code is 0 only if every check passes.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PORT="${SMOKE_PORT:-8099}"
BASE_URL=""
KEEP=0
START_SERVER=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      BASE_URL="$2"
      START_SERVER=0
      shift 2
      ;;
    --keep)
      KEEP=1
      shift
      ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$BASE_URL" ]]; then
  BASE_URL="http://127.0.0.1:${PORT}"
fi

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
  UVICORN="$REPO_ROOT/.venv/bin/uvicorn"
else
  PYTHON="python3"
  UVICORN="uvicorn"
fi

WORKDIR="$(mktemp -d -t support-copilot-smoke.XXXXXX)"
SERVER_PID=""
PASS=0
FAIL=0

log() { printf '%s\n' "$1"; }
pass() { log "[PASS] $1"; PASS=$((PASS + 1)); }
fail() { log "[FAIL] $1"; FAIL=$((FAIL + 1)); }

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [[ "$KEEP" -eq 1 ]]; then
    log "Scratch working directory kept at: $WORKDIR"
  else
    rm -rf "$WORKDIR"
  fi
}
trap cleanup EXIT

# Reads a JSON response body from a file so we never interpolate untrusted
# response text through the shell. Usage: json_get <file> <dotted.path>
json_get() {
  "$PYTHON" - "$1" "$2" <<'PYEOF'
import json, sys
path_file, dotted = sys.argv[1], sys.argv[2]
with open(path_file, encoding="utf-8") as handle:
    node = json.load(handle)
for key in dotted.split("."):
    node = node[key]
print(json.dumps(node))
PYEOF
}

assert_eq() {
  local file="$1" path="$2" expected_json="$3" desc="$4"
  local actual
  if ! actual="$(json_get "$file" "$path" 2>/dev/null)"; then
    fail "$desc (field '$path' missing or response not valid JSON)"
    return
  fi
  if [[ "$actual" == "$expected_json" ]]; then
    pass "$desc"
  else
    fail "$desc (expected $expected_json, got $actual)"
  fi
}

assert_nonempty() {
  local file="$1" path="$2" desc="$3"
  local actual
  if ! actual="$(json_get "$file" "$path" 2>/dev/null)"; then
    fail "$desc (field '$path' missing or response not valid JSON)"
    return
  fi
  if [[ "$actual" != "null" && "$actual" != '""' && "$actual" != "[]" && "$actual" != "0" ]]; then
    pass "$desc"
  else
    fail "$desc (got $actual)"
  fi
}

if [[ "$START_SERVER" -eq 1 ]]; then
  log "Starting scratch API instance on $BASE_URL (deterministic mock:// generator, isolated index/feedback paths)"
  export LLM_BASE_URL="mock://local"
  export INDEX_DIR="$WORKDIR/indexes"
  export FEEDBACK_PATH="$WORKDIR/feedback.jsonl"
  export CORPUS_PATH="data/example_support"
  "$UVICORN" src.api.app:app --host 127.0.0.1 --port "$PORT" >"$WORKDIR/server.log" 2>&1 &
  SERVER_PID=$!

  ready=0
  for _ in $(seq 1 30); do
    if curl -s -o /dev/null "$BASE_URL/health"; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "$ready" -ne 1 ]]; then
    fail "API did not become ready within 15s"
    log "--- server.log ---"
    cat "$WORKDIR/server.log" || true
    exit 1
  fi
else
  log "Using already-running API at $BASE_URL (feedback-file check will be skipped: path unknown)"
fi

# 1. Health check
curl -s -o "$WORKDIR/health.json" "$BASE_URL/health"
assert_eq "$WORKDIR/health.json" "status" '"ok"' "GET /health returns status=ok"

# 2. Ingest the included example corpus
curl -s -o "$WORKDIR/ingest.json" -X POST "$BASE_URL/v1/ingest" -H 'content-type: application/json' \
  -d '{"path":"data/example_support","format":"text"}'
assert_nonempty "$WORKDIR/ingest.json" "documents_indexed" "POST /v1/ingest indexes documents"

# 3. Answerable question
curl -s -o "$WORKDIR/query_ok.json" -X POST "$BASE_URL/v1/query" -H 'content-type: application/json' \
  -d '{"question":"How do I rotate an expired API key?"}'
assert_eq "$WORKDIR/query_ok.json" "answered" "true" "Answerable question returns answered=true"
assert_nonempty "$WORKDIR/query_ok.json" "answer" "Answerable question returns a non-empty answer"
assert_nonempty "$WORKDIR/query_ok.json" "citations" "Answerable question returns at least one citation"
assert_nonempty "$WORKDIR/query_ok.json" "retrieval_mode" "Answerable question reports a retrieval_mode"
QUERY_ID="$(json_get "$WORKDIR/query_ok.json" "query_id" | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin))')"

# 4. Unsupported question -> abstention
curl -s -o "$WORKDIR/query_abstain.json" -X POST "$BASE_URL/v1/query" -H 'content-type: application/json' \
  -d '{"question":"What is the weather forecast for Mars colonies next week?"}'
assert_eq "$WORKDIR/query_abstain.json" "answered" "false" "Unsupported question returns answered=false"
assert_eq "$WORKDIR/query_abstain.json" "reason" '"insufficient_evidence"' "Unsupported question reports reason=insufficient_evidence"

# 5. Feedback submission
status="$(curl -s -o "$WORKDIR/feedback.json" -w '%{http_code}' -X POST "$BASE_URL/v1/feedback" \
  -H 'content-type: application/json' \
  --data-binary @<("$PYTHON" -c "import json; print(json.dumps({'query_id': '$QUERY_ID', 'helpful': True, 'comment': 'smoke test'}))"))"
if [[ "$status" == "202" ]]; then
  pass "POST /v1/feedback accepted (202)"
else
  fail "POST /v1/feedback expected 202, got $status"
fi

# 6. Verify feedback landed in the configured local store
if [[ "$START_SERVER" -eq 1 ]]; then
  if [[ -s "$FEEDBACK_PATH" ]] && grep -q "$QUERY_ID" "$FEEDBACK_PATH"; then
    pass "Feedback record persisted to $FEEDBACK_PATH"
  else
    fail "Feedback record not found in $FEEDBACK_PATH"
  fi
else
  log "[SKIP] Feedback file check (unknown FEEDBACK_PATH for an externally-started API; inspect manually)"
fi

# 7. Deterministic evaluation over the fixture dataset
log "Running deterministic evaluation over datasets/evaluation/support_eval_v1.jsonl"
eval_env_index="${INDEX_DIR:-indexes/support}"
eval_env_corpus="${CORPUS_PATH:-data/example_support}"
eval_env_feedback="${FEEDBACK_PATH:-data/feedback.jsonl}"
if LLM_BASE_URL="mock://local" INDEX_DIR="$eval_env_index" CORPUS_PATH="$eval_env_corpus" FEEDBACK_PATH="$eval_env_feedback" \
  "$PYTHON" -m src.evaluation.run --dataset datasets/evaluation/support_eval_v1.jsonl >"$WORKDIR/eval.json" 2>"$WORKDIR/eval.err"; then
  if "$PYTHON" -c "import json; json.load(open('$WORKDIR/eval.json'))" >/dev/null 2>&1; then
    pass "Evaluation run produced valid JSON metrics"
  else
    fail "Evaluation run output was not valid JSON"
  fi
else
  fail "Evaluation run exited non-zero: $(cat "$WORKDIR/eval.err")"
fi

log ""
log "================================"
log "Smoke test summary: $PASS passed, $FAIL failed"
log "================================"

if [[ "$FAIL" -gt 0 ]]; then
  exit 1
fi
