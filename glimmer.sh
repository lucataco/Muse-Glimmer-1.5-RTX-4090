#!/usr/bin/env bash
# Muse Glimmer 1.5 (30B, INT4) inference server on the RTX 4090, served by llama.cpp.
# OpenAI-compatible API at http://$HOST:$PORT/v1  (model name: muse-glimmer-1.5)
#
#   ./glimmer.sh start | stop | restart | status | logs | bench [bench.py options] | smoke
#
# Settings (environment variables, all optional):
#   CTX=655360     tokens of KV cache in total; one pool shared by all sessions, so a single
#                  session can use all of it and four sessions share it (use 524288 if desktop
#                  apps hold >2.5 GB of VRAM; 786432 fits on headless / light-desktop 24 GB cards)
#   SLOTS=4        concurrent sessions (1-4; more requests queue)
#   HOST=127.0.0.1 listen address (use 0.0.0.0 or a Tailscale IP to expose on the network)
#   PORT=8888
#   API_KEY=       require this bearer token (recommended if exposing beyond localhost)
#   EFFORT=        default reasoning effort when a request sets none: low|medium|high|xhigh
#                  (unset = the model's own default, xhigh)
#   VISION=0       1 = accept images, encoder on the GPU (2-6 s an image; needs ~2.3 GB of VRAM, so
#                  CTX then defaults to 196608);  cpu = encoder on the CPU (CTX unchanged, 12-120 s an image)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8888}"
SLOTS="${SLOTS:-4}"
VISION="${VISION:-0}"
if [ "$VISION" = 1 ]; then CTX="${CTX:-196608}"; else CTX="${CTX:-655360}"; fi

BIN="$DIR/llama.cpp/bin/llama-server"
MODEL="$DIR/weights/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT="$DIR/weights/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
MMPROJ="$DIR/weights/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
PIDFILE="$DIR/logs/server.pid"
LOG="$DIR/logs/server.log"
if [ -d "$DIR/llama.cpp/lib" ]; then
  export LD_LIBRARY_PATH="$DIR/llama.cpp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Address to reach the server from this machine.
if [ "$HOST" = 0.0.0.0 ]; then LOCAL=127.0.0.1; else LOCAL="$HOST"; fi
URL="http://$LOCAL:$PORT"

server_pid() {
  # Prints the PID if our llama-server is alive; the comm check guards against a stale PID file.
  [ -f "$PIDFILE" ] || return 1
  local pid; pid="$(cat "$PIDFILE")"
  [ -n "$pid" ] && [ "$(cat "/proc/$pid/comm" 2>/dev/null)" = llama-server ] || return 1
  echo "$pid"
}

health() { curl -s -o /dev/null -m 3 -w '%{http_code}' "$URL/health" 2>/dev/null || true; }

start() {
  if pid="$(server_pid)"; then echo "already running (pid $pid) at $URL"; return 0; fi
  for f in "$BIN" "$MODEL" "$DRAFT"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
  done
  mkdir -p "$DIR/logs"
  [ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"

  local args=(
    -m "$MODEL" -ngl 999 -fa on --jinja --alias muse-glimmer-1.5
    # DFlash-2 speculative decoding: the 2.8B drafter proposes 15 tokens a step, the model verifies them
    --model-draft "$DRAFT" -ngld 999 --spec-type draft-dflash
    --spec-draft-n-max 15 --spec-draft-sampling probabilistic
    # 4-bit KV cache on the 13 global-attention layers, FP16 on the 39 sliding-window layers
    -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
    # one KV pool shared by all sessions; idle conversations are parked in host RAM
    -c "$CTX" -np "$SLOTS" --kv-unified --cache-ram 16384
    # GPU-only compute: 2 CPU threads without spin-polling avoids idle worker overhead
    -t 2 --poll 0
    # sampling defaults recommended in the model card (requests can override)
    --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0
    --host "$HOST" --port "$PORT"
  )
  if [ "$VISION" != 0 ]; then
    [ -e "$MMPROJ" ] || { echo "missing: $MMPROJ" >&2; exit 1; }
    args+=(--mmproj "$MMPROJ" --image-max-tokens 4096)
    [ "$VISION" = cpu ] && args+=(--no-mmproj-offload)
  fi
  [ -n "${EFFORT:-}" ] && args+=(--reasoning-effort "$EFFORT")
  [ -n "${API_KEY:-}" ] && args+=(--api-key "$API_KEY")

  nohup "$BIN" "${args[@]}" > "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  printf 'starting (pid %s), loading model' "$(cat "$PIDFILE")"
  for _ in $(seq 1 150); do
    if [ "$(health)" = 200 ]; then
      echo
      echo "ready: $URL/v1   model: muse-glimmer-1.5   context pool: $CTX tokens, $SLOTS sessions"
      return 0
    fi
    server_pid >/dev/null || break
    printf '.'; sleep 2
  done
  echo
  echo "server failed to start; last log lines:" >&2
  tail -n 25 "$LOG" >&2
  rm -f "$PIDFILE"
  exit 1
}

stop() {
  local pid
  if ! pid="$(server_pid)"; then echo "not running"; rm -f "$PIDFILE"; return 0; fi
  kill "$pid"
  for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  if kill -0 "$pid" 2>/dev/null; then kill -9 "$pid"; sleep 1; fi
  rm -f "$PIDFILE"
  echo "stopped"
}

status() {
  local pid
  if ! pid="$(server_pid)"; then echo "not running"; return 1; fi
  echo "running (pid $pid) at $URL, health $(health)"
  curl -s -m 3 ${API_KEY:+-H "Authorization: Bearer $API_KEY"} "$URL/slots" 2>/dev/null | python3 -c '
import json, sys
try:
    slots = json.load(sys.stdin)
    busy = sum(1 for s in slots if s.get("is_processing"))
    n_ctx = slots[0].get("n_ctx")
    print(f"sessions: {busy} busy of {len(slots)}, context per session up to {n_ctx} tokens")
except Exception:
    pass' || true
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/GPU: /'
}

case "${1:-}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; start ;;
  status)  status ;;
  logs)    exec tail -n 50 -f "$LOG" ;;
  bench)   shift; API_KEY="${API_KEY:-}" exec python3 "$DIR/bench.py" --url "$URL" "$@" ;;
  smoke)   shift; API_KEY="${API_KEY:-}" exec python3 "$DIR/smoke.py" --url "$URL" "$@" ;;
  *)       sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
