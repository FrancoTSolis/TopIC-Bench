#!/usr/bin/env bash
# DiffCSP++ stage 3: FOM property-conditioning finetune (space-group constrained)
# with independent per-field dropout + composable classifier-free guidance.
# Resumes (strict=False) from the pp stage-2 checkpoint; zero-init prop_embs
# start the conditional model at the unconditional stage-2 prior.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=$ROOT/DiffCSP-PP
PY="${PYTHON:-python}"
GPU="${GPU:-0}"
EPOCHS="${STAGE3_EPOCHS:-300}"
LOGDIR=$ROOT/outputs/logs
mkdir -p "$LOGDIR"
cd "$REPO"

export CUDA_VISIBLE_DEVICES="$GPU"
export USE_WANDB_LOGGING=0
export WANDB_MODE=offline

STAGE2_DIR=$(ls -td "$ROOT/outputs/diffcsp_pp_hydra/singlerun/"*/topoconnect_diffcsppp_stage2 2>/dev/null | head -1)
CKPT="$STAGE2_DIR/last.ckpt"
if [[ ! -f "$CKPT" ]]; then
  echo "ERROR: no pp stage-2 checkpoint found ($CKPT)" >&2
  exit 1
fi
echo "[$(date)] DiffCSP++ stage 3 finetune (GPU $GPU); init from $CKPT"

$PY diffcsp/run.py \
  data=topoconnect_stage3 \
  model=diffusion_w_type_prop \
  expname=topoconnect_diffcsppp_stage3 \
  +init_ckpt="$CKPT" \
  data.train_max_epochs=$EPOCHS \
  optim.optimizer.lr=5e-6 \
  optim.use_lr_scheduler=False \
  train.pl_trainer.devices=1 \
  train.pl_trainer.accelerator=gpu \
  train.model_checkpoints.save_last=True \
  train.model_checkpoints.every_n_epochs=50 \
  logging.val_check_interval=1 \
  2>&1 | tee "$LOGDIR/diffcsp_pp_stage3.log"

echo "[$(date)] DiffCSP++ stage 3 finished; best-val checkpoint in the run dir."
