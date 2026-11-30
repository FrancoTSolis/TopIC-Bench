#!/bin/bash
# Generate structures from the default fine-tuned model with property conditioning.
#
# Usage:
#   bash scripts/generate_conditioned.sh [GUIDANCE_SCALE]
#
# Default guidance_scale=2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"

GUIDANCE=${1:-2.0}
MODEL_PATH="${MATTERGEN_ROOT}/outputs/finetune_default"

if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Default fine-tuned model not found at $MODEL_PATH"
    echo "Run scripts/run_finetune_default.sh first."
    exit 1
fi

OUTPUT="${MATTERGEN_ROOT}/outputs/conditioned_samples_g${GUIDANCE}"

echo "=== Conditioned generation ==="
echo "Model: $MODEL_PATH"
echo "Guidance scale: $GUIDANCE"
echo "Target: E_coh=-6.0 eV/atom, rho0_lambda=5e-16 Ohm*m^2"
echo "Output: $OUTPUT"
echo ""

python -m mattergen.scripts.generate \
    --model_path "$MODEL_PATH" \
    --output_path "$OUTPUT" \
    --batch_size 128 \
    --num_batches 1 \
    --checkpoint_epoch best \
    --diffusion_guidance_factor "$GUIDANCE" \
    --properties_to_condition_on "{cohesive_energy:-6.0,rho0_lambda:5e-16}"

echo ""
echo "Generated structures saved to $OUTPUT"
