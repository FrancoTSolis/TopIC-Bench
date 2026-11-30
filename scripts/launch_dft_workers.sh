#!/usr/bin/env bash
# Spawn N persistent dft_worker.sh workers on the current node.
# Usage: N=6 SWEEP=... SNPSLMD_LICENSE_FILE=... OMP_NUM_THREADS=8 bash launch_dft_workers.sh
set -uo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
N="${N:-4}"
SWEEP="${SWEEP:?set SWEEP}"
LIC="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE}"
TH="${OMP_NUM_THREADS:-8}"
H=$(hostname -s)
cd "$PROJ"
mkdir -p baseline_models/outputs/logs/dft_workers
for i in $(seq 1 "$N"); do
  SWEEP="$SWEEP" SNPSLMD_LICENSE_FILE="$LIC" OMP_NUM_THREADS="$TH" WID="${H}-w${i}" \
    setsid nohup bash "$PROJ/dft_worker.sh" \
      > "baseline_models/outputs/logs/dft_workers/${H}_w${i}.log" 2>&1 < /dev/null &
  disown 2>/dev/null || true
done
sleep 3
echo "[$(date '+%F %T')] $H: requested $N workers; now running=$(pgrep -f dft_worker.sh | grep -v $$ | wc -l)"
