#!/bin/bash
# 2nd pretraining of MatterGen on TSM-mixed dataset
set -euo pipefail

MATTERGEN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="$MATTERGEN_DIR/checkpoints/mattergen_base/checkpoints/last.ckpt"

export PROJECT_ROOT="$MATTERGEN_DIR/mattergen"
export OUTPUT_DIR="$MATTERGEN_DIR/outputs/tsm_2nd_pretrain"

source activate mattergen
cd "$MATTERGEN_DIR"

echo "=== Starting 2nd pretraining at $(date) ==="
export CUDA_VISIBLE_DEVICES=0

python -m mattergen.scripts.run \
    data_module=tsm_mixed \
    ~trainer.logger \
    trainer.devices=1 \
    trainer.num_nodes=1 \
    trainer.accumulate_grad_batches=4 \
    trainer.max_epochs=300 \
    lightning_module.optimizer_partial.lr=5e-6 \
    checkpoint_path="$CKPT" \
    auto_resume=false

echo "=== Completed at $(date) ==="
