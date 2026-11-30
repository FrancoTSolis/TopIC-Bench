#!/bin/bash
# Property-guided fine-tuning with classifier-free guidance (default settings)
# Uses the best Run C checkpoint as base, fine-tunes with adapter layers for
# cohesive_energy and rho0_lambda.
#
# Default: dropout_fields_iid=false (joint conditioning only: p(x) and p(x|E_coh,rho0_lambda))
# Single guidance_scale at sampling time.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"

export PROJECT_ROOT="$MATTERGEN_ROOT/mattergen"

CKPT="$MATTERGEN_ROOT/outputs/tsm_mixed_100x_pretrain/lightning_logs/version_0/checkpoints/epoch=2204-loss_val=0.27.ckpt"

if [ ! -f "$CKPT" ]; then
    echo "ERROR: Run C checkpoint not found at $CKPT"
    exit 1
fi

echo "=== Property-guided fine-tuning (default) ==="
echo "Base checkpoint: $CKPT"
echo "Properties: cohesive_energy, rho0_lambda"
echo "dropout_fields_iid: false (joint conditioning only)"
echo ""

export OUTPUT_DIR="$MATTERGEN_ROOT/outputs/finetune_default"

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m mattergen.scripts.finetune \
    adapter.model_path="$MATTERGEN_ROOT/outputs/tsm_mixed_100x_pretrain" \
    adapter.load_epoch=best \
    adapter.full_finetuning=true \
    data_module=tsm_finetune \
    "+lightning_module/diffusion_module/model/property_embeddings@adapter.adapter.property_embeddings_adapt.cohesive_energy=cohesive_energy" \
    "+lightning_module/diffusion_module/model/property_embeddings@adapter.adapter.property_embeddings_adapt.rho0_lambda=rho0_lambda" \
    "data_module.properties=[cohesive_energy,rho0_lambda]" \
    ~trainer.logger \
    trainer.devices=1 \
    trainer.num_nodes=1 \
    trainer.accumulate_grad_batches=32 \
    trainer.max_epochs=200 \
    lightning_module.optimizer_partial.lr=5e-6
