#!/usr/bin/env bash
# Poll for a fully-free local GPU, then launch a command on it (GPU env var set).
# Conservative: only grabs a card that is essentially empty (>= MIN_FREE_MEM MiB
# free and < 10% util) so we never disturb another user's running job.
#
# Usage: [POLL=180] [MIN_FREE_MEM=38000] bash wait_for_free_gpu.sh <label> <cmd...>
set -uo pipefail

LABEL="${1:-job}"; shift
POLL="${POLL:-180}"
MIN_FREE_MEM="${MIN_FREE_MEM:-38000}"
MAX_WAIT="${MAX_WAIT:-0}"   # 0 = wait forever
start=$(date +%s)

echo "[$(date)] $LABEL: waiting for a free GPU (>= ${MIN_FREE_MEM} MiB free, <10% util); poll ${POLL}s"
while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu \
        --format=csv,noheader,nounits 2>/dev/null \
        | awk -v m="$MIN_FREE_MEM" '($2+0)>=m && ($3+0)<10 {print $1; exit}')
  if [[ -n "${GPU:-}" ]]; then
    echo "[$(date)] $LABEL: acquired GPU $GPU"
    GPU="$GPU" exec "$@"
  fi
  if [[ "$MAX_WAIT" -gt 0 ]]; then
    now=$(date +%s); [[ $((now-start)) -ge "$MAX_WAIT" ]] && { echo "[$(date)] $LABEL: timed out"; exit 2; }
  fi
  sleep "$POLL"
done
