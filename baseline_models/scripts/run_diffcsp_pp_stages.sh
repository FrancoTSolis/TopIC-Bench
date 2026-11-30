#!/usr/bin/env bash
# DiffCSP++ TopoConnect stages 1 -> 2 on a single GPU.
# Stage 3 (property finetune) waits for rho0*lambda backfill.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=$ROOT/DiffCSP-PP
PY="${PYTHON:-python}"
GPU="${GPU:-6}"
# Genuine from-scratch stage-1 pretraining budget (see run_diffcsp_stages.sh).
STAGE1_EPOCHS="${STAGE1_EPOCHS:-150}"
LOGDIR=$ROOT/outputs/logs
mkdir -p "$LOGDIR"
cd "$REPO"

export CUDA_VISIBLE_DEVICES="$GPU"
export USE_WANDB_LOGGING=0
export WANDB_MODE=offline

echo "[$(date)] DiffCSP++ preprocess stage1+2 (space-group + graph_method=none)"
$PY "$ROOT/scripts/preprocess_diffcsp_caches.py" --backend diffcsp_pp --stage 1 --workers 32 \
  2>&1 | tee -a "$LOGDIR/diffcsp_pp_preprocess.log"
$PY "$ROOT/scripts/preprocess_diffcsp_caches.py" --backend diffcsp_pp --stage 2 --workers 32 \
  2>&1 | tee -a "$LOGDIR/diffcsp_pp_preprocess.log"

echo "[$(date)] DiffCSP++ stage 1 start (GPU $GPU)"
$PY diffcsp/run.py \
  data=topoconnect_stage1 \
  model=diffusion_w_type \
  expname=topoconnect_diffcsppp_stage1 \
  data.train_max_epochs=$STAGE1_EPOCHS \
  data.datamodule.batch_size.train=256 \
  data.datamodule.batch_size.val=128 \
  train.pl_trainer.devices=1 \
  train.pl_trainer.accelerator=gpu \
  train.model_checkpoints.save_last=True \
  train.model_checkpoints.every_n_epochs=25 \
  logging.val_check_interval=1 \
  2>&1 | tee "$LOGDIR/diffcsp_pp_stage1.log"

STAGE1_DIR=$(ls -td "$ROOT/outputs/diffcsp_pp_hydra/singlerun/"*/topoconnect_diffcsppp_stage1 | head -1)
CKPT=$(ls -t "$STAGE1_DIR"/*.ckpt | head -1)
if [[ -z "${CKPT:-}" ]]; then
  echo "ERROR: no stage-1 checkpoint in $STAGE1_DIR" >&2
  exit 1
fi
echo "[$(date)] DiffCSP++ stage 2 start from $CKPT"

$PY diffcsp/run.py \
  data=topoconnect_stage2 \
  model=diffusion_w_type \
  expname=topoconnect_diffcsppp_stage2 \
  +init_ckpt="$CKPT" \
  optim.optimizer.lr=5e-6 \
  optim.use_lr_scheduler=False \
  data.datamodule.batch_size.train=256 \
  data.datamodule.batch_size.val=128 \
  train.pl_trainer.devices=1 \
  train.pl_trainer.accelerator=gpu \
  train.model_checkpoints.save_last=True \
  train.model_checkpoints.every_n_epochs=10 \
  logging.val_check_interval=1 \
  2>&1 | tee "$LOGDIR/diffcsp_pp_stage2.log"

echo "[$(date)] DiffCSP++ stages 1+2 finished. Stage 3 deferred until rho0*lambda backfill."
