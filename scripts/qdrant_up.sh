#!/usr/bin/env bash
# Start a local Qdrant and wait until it answers. Safe to run repeatedly.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QDRANT_BIN="${QDRANT_BIN:-$HOME/.local/qdrant/qdrant}"
STORAGE="${QDRANT_STORAGE:-$ROOT/data/qdrant}"
HTTP_PORT="${QDRANT_HTTP_PORT:-6333}"
GRPC_PORT="${QDRANT_GRPC_PORT:-6334}"
LOG="$ROOT/data/qdrant.log"

if curl -sf "http://127.0.0.1:${HTTP_PORT}/healthz" >/dev/null 2>&1; then
  echo "qdrant already running on ${HTTP_PORT}"
  exit 0
fi
if [ ! -x "$QDRANT_BIN" ]; then
  echo "qdrant binary not found at $QDRANT_BIN" >&2
  echo "download it from https://github.com/qdrant/qdrant/releases and set QDRANT_BIN" >&2
  exit 1
fi
mkdir -p "$STORAGE" "$(dirname "$LOG")"
QDRANT__STORAGE__STORAGE_PATH="$STORAGE" \
QDRANT__SERVICE__HTTP_PORT="$HTTP_PORT" \
QDRANT__SERVICE__GRPC_PORT="$GRPC_PORT" \
QDRANT__TELEMETRY_DISABLED=true \
  nohup "$QDRANT_BIN" >>"$LOG" 2>&1 &
echo $! > "$ROOT/data/qdrant.pid"
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${HTTP_PORT}/healthz" >/dev/null 2>&1; then
    echo "qdrant ready on ${HTTP_PORT} (storage: $STORAGE)"
    exit 0
  fi
  sleep 0.5
done
echo "qdrant did not become ready; last log lines:" >&2
tail -20 "$LOG" >&2
exit 1
