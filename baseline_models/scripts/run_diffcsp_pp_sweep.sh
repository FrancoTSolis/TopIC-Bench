#!/usr/bin/env bash
# DiffCSP++ composable-guidance sweep (space-group templates) -> extxyz per grid point.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=$ROOT/DiffCSP-PP
PY="${PYTHON:-python}"
GPU="${GPU:-0}"
LOGDIR=$ROOT/outputs/logs
mkdir -p "$LOGDIR"
cd "$REPO"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$REPO"
export USE_WANDB_LOGGING=0

CKPT=$(ls -t "$ROOT/outputs/diffcsp_pp_hydra/singlerun/"*/topoconnect_diffcsppp_stage3/last.ckpt 2>/dev/null | head -1)
[[ -f "$CKPT" ]] || { echo "no pp stage3 ckpt" >&2; exit 1; }
echo "[$(date)] DiffCSP++ sweep (GPU $GPU); checkpoint $CKPT"

$PY "$ROOT/scripts/generate_sweep.py" \
  --backbone diffcsp_pp \
  --checkpoint "$CKPT" \
  --output-dir "$ROOT/outputs/sweep_diffcsppp" \
  --gammas 0.5,1.0,2.0,4.0 \
  --ecoh-target -6.0 \
  --rho-target 5e-16 \
  --batch-size 64 \
  --train-csv "$ROOT/data/topoconnect_stage3/train.csv" \
  2>&1 | tee "$LOGDIR/diffcsppp_sweep.log"

echo "[$(date)] DiffCSP++ sweep done -> $ROOT/outputs/sweep_diffcsppp"
