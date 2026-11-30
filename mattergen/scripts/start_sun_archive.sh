#!/usr/bin/env bash
# Detached S.U.N./E_hull evaluation of a prepared archive (prepare_sun_archive.py), followed
# by the per-structure table (sun_per_structure.py). One lock, PID and log per RUN_DIR;
# a finished run (per_structure_metrics.csv present) is skipped.
#
# Usage: GPU=4 scripts/start_sun_archive.sh outputs/benchmark_stability/M0
set -euo pipefail
RUN_DIR="$(realpath "${1:?Usage: GPU=<idx> $0 RUN_DIR}")"
GPU="${GPU:?Set GPU to one free physical CUDA device index.}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[[ -f "$RUN_DIR/generated_crystals_cif.zip" ]] || { echo "missing archive in $RUN_DIR"; exit 2; }
[[ -f "$RUN_DIR/per_structure_metrics.csv" ]] && { echo "already done: $RUN_DIR"; exit 0; }
mkdir "$RUN_DIR/.lock" 2>/dev/null || { echo "running already (pid $(cat "$RUN_DIR/sun.pid" 2>/dev/null))"; exit 1; }

cd "$REPO_DIR"
setsid nohup bash -c "trap 'rmdir \"$RUN_DIR/.lock\"' EXIT; \
  GPU=$GPU bash scripts/evaluate_sun_archive.sh \"$RUN_DIR\" && \
  .venv/bin/python scripts/sun_per_structure.py \"$RUN_DIR\"" > "$RUN_DIR/sun.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/sun.pid"
echo "launched pid $(cat "$RUN_DIR/sun.pid") on $(hostname) GPU $GPU for $RUN_DIR"
