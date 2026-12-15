#!/usr/bin/env bash
# Stop the local Qdrant started by qdrant_up.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$ROOT/data/qdrant.pid"
if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    echo "stopped qdrant pid $PID"
  else
    echo "pid $PID is not running"
  fi
  rm -f "$PID_FILE"
else
  echo "no pid file; nothing to stop"
fi
