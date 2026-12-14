#!/usr/bin/env bash
# Launch the V1002x2 Unified OpenAI Gateway in front of a local 1Cat-vLLM engine.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UVICORN_BIN="${UVICORN_BIN:-uvicorn}"

export DAILY_UPSTREAM="${DAILY_UPSTREAM:-http://127.0.0.1:8001}"
export DEFAULT_MODEL="${DEFAULT_MODEL:-Qwen4-35B-A3B-Heretic-NVFP4}"
export GATEWAY_MAX_CONTEXT="${GATEWAY_MAX_CONTEXT:-262144}"

HOST="${GATEWAY_HOST:-0.0.0.0}"
PORT="${GATEWAY_PORT:-8000}"

exec "$UVICORN_BIN" gateway:app \
  --app-dir "$ROOT_DIR/gateway" \
  --host "$HOST" \
  --port "$PORT" \
  --http h11 \
  "$@"
