#!/usr/bin/env bash
# DiffCSP stage 3: FOM property-conditioning finetune (E_coh + log10 rho0*lambda)
# with independent per-field dropout + composable classifier-free guidance.
# Resumes (strict=False) from the stage-2 checkpoint; the zero-init prop_embs
# start the conditional model at the unconditional stage-2 prior.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=$ROOT/DiffCSP
PY="${PYTHON:-python}"
GPU="${GPU:-0}"
EPOCHS="${STAGE3_EPOCHS:-500}"
LOGDIR=$ROOT/outputs/logs
mkdir -p "$LOGDIR"
cd "$REPO"

export CUDA_VISIBLE_DEVICES="$GPU"
export WANDB_MODE=offline

STAGE2_DIR=$(ls -td "$ROOT/outputs/diffcsp_hydra/singlerun/"*/topoconnect_diffcsp_stage2 2>/dev/null | head -1)
CKPT="$STAGE2_DIR/last.ckpt"
if [[ ! -f "$CKPT" ]]; then
  echo "ERROR: no stage-2 checkpoint found ($CKPT)" >&2
  exit 1
fi
echo "[$(date)] DiffCSP stage 3 finetune (GPU $GPU); init from $CKPT"

$PY diffcsp/run.py \
  data=topoconnect_stage3 \
  model=diffusion_w_type_prop \
  expname=topoconnect_diffcsp_stage3 \
  +init_ckpt="$CKPT" \
  data.train_max_epochs=$EPOCHS \
  optim.optimizer.lr=5e-6 \
  optim.use_lr_scheduler=False \
  logging.wandb.mode=offline \
  logging.wandb.log_model=False \
  train.pl_trainer.devices=1 \
  train.pl_trainer.accelerator=gpu \
  train.model_checkpoints.save_last=True \
  logging.val_check_interval=1 \
  2>&1 | tee "$LOGDIR/diffcsp_stage3.log"

echo "[$(date)] DiffCSP stage 3 finished; best-val checkpoint in the run dir."
