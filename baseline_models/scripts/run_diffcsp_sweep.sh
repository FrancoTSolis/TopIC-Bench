#!/usr/bin/env bash
# DiffCSP composable-guidance (gamma_E, gamma_rho) sweep -> generated_crystals.extxyz
# per grid point, ready for the model-agnostic evaluator + QuantumATK.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=$ROOT/DiffCSP
PY="${PYTHON:-python}"
GPU="${GPU:-0}"
LOGDIR=$ROOT/outputs/logs
mkdir -p "$LOGDIR"
cd "$REPO"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$REPO"

S3DIR=$(ls -td "$ROOT/outputs/diffcsp_hydra/singlerun/"*/topoconnect_diffcsp_stage3 2>/dev/null | head -1)
CKPT=$(ls "$S3DIR"/epoch=*.ckpt 2>/dev/null | head -1)
[[ -f "$CKPT" ]] || CKPT="$S3DIR/last.ckpt"
echo "[$(date)] DiffCSP sweep (GPU $GPU); checkpoint $CKPT"

$PY "$ROOT/scripts/generate_sweep.py" \
  --backbone diffcsp \
  --checkpoint "$CKPT" \
  --output-dir "$ROOT/outputs/sweep_diffcsp" \
  --gammas 0.5,1.0,2.0,4.0 \
  --ecoh-target -6.0 \
  --rho-target 5e-16 \
  --batch-size 64 \
  --train-csv "$ROOT/data/topoconnect_stage3/train.csv" \
  2>&1 | tee "$LOGDIR/diffcsp_sweep.log"

echo "[$(date)] DiffCSP sweep done -> $ROOT/outputs/sweep_diffcsp"
