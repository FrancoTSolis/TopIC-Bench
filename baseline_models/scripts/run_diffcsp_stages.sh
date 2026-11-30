#!/usr/bin/env bash
# DiffCSP TopoConnect stages 1 -> 2 on a single GPU.
# Stage 3 (property finetune) waits for rho0*lambda backfill.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=$ROOT/DiffCSP
PY="${PYTHON:-python}"
GPU="${GPU:-5}"
# Genuine general-corpus pretraining budget (Alex-MP-20, 607k structures).
# DiffCSP's official MP-20 recipe is ~1000 epochs over 27k structures
# (~1e5 optimiser steps); 150 epochs here is ~3.5e5 steps, i.e. a full
# from-scratch stage-1 pretraining, not a warm start.
STAGE1_EPOCHS="${STAGE1_EPOCHS:-150}"
LOGDIR=$ROOT/outputs/logs
mkdir -p "$LOGDIR"
cd "$REPO"

export CUDA_VISIBLE_DEVICES="$GPU"
export WANDB_MODE="${WANDB_MODE:-offline}"

echo "[$(date)] DiffCSP preprocess stage1+2 (graph_method=none)"
$PY "$ROOT/scripts/preprocess_diffcsp_caches.py" --backend diffcsp --stage 1 --workers 32 \
  2>&1 | tee -a "$LOGDIR/diffcsp_preprocess.log"
$PY "$ROOT/scripts/preprocess_diffcsp_caches.py" --backend diffcsp --stage 2 --workers 32 \
  2>&1 | tee -a "$LOGDIR/diffcsp_preprocess.log"

echo "[$(date)] DiffCSP stage 1 start (GPU $GPU)"
$PY diffcsp/run.py \
  data=topoconnect_stage1 \
  model=diffusion_w_type \
  expname=topoconnect_diffcsp_stage1 \
  data.train_max_epochs=$STAGE1_EPOCHS \
  logging.wandb.mode=offline \
  logging.wandb.log_model=False \
  train.pl_trainer.devices=1 \
  train.pl_trainer.accelerator=gpu \
  train.model_checkpoints.save_last=True \
  logging.val_check_interval=1 \
  2>&1 | tee "$LOGDIR/diffcsp_stage1.log"

STAGE1_DIR=$(ls -td "$ROOT/outputs/diffcsp_hydra/singlerun/"*/topoconnect_diffcsp_stage1 | head -1)
CKPT=$(ls -t "$STAGE1_DIR"/*.ckpt | head -1)
if [[ -z "${CKPT:-}" ]]; then
  echo "ERROR: no stage-1 checkpoint in $STAGE1_DIR" >&2
  exit 1
fi
echo "[$(date)] DiffCSP stage 2 start from $CKPT"

$PY diffcsp/run.py \
  data=topoconnect_stage2 \
  model=diffusion_w_type \
  expname=topoconnect_diffcsp_stage2 \
  +init_ckpt="$CKPT" \
  optim.optimizer.lr=5e-6 \
  optim.use_lr_scheduler=False \
  logging.wandb.mode=offline \
  logging.wandb.log_model=False \
  train.pl_trainer.devices=1 \
  train.pl_trainer.accelerator=gpu \
  train.model_checkpoints.save_last=True \
  logging.val_check_interval=1 \
  2>&1 | tee "$LOGDIR/diffcsp_stage2.log"

echo "[$(date)] DiffCSP stages 1+2 finished. Stage 3 deferred until rho0*lambda backfill."
