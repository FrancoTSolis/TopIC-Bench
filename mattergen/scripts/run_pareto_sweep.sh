#!/usr/bin/env bash
#
# Pareto Sweep: Generate structures with different per-property guidance scales.
#
# Uses the Pareto-finetuned model with composable guidance to explore the
# E_coh vs rho0_lambda tradeoff space. For each (gamma_ecoh, gamma_rho) pair,
# generates a batch of structures.
#
# After this sweep, run evaluate_generated.py on each output, then DFT, then
# collect_pareto_results.py to produce the Pareto front plot.
#
# Usage:
#   bash scripts/run_pareto_sweep.sh
#   bash scripts/run_pareto_sweep.sh --gpu 0 --batch-size 64
#
set -euo pipefail

# ---- Configuration ----
GPU="${GPU:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_BATCHES="${NUM_BATCHES:-1}"
ECOH_TARGET="${ECOH_TARGET:--6.0}"
RHO_TARGET="${RHO_TARGET:-5e-16}"
MODEL_PATH="${MODEL_PATH:-outputs/finetune_pareto}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/pareto_sweep}"
CHECKPOINT="${CHECKPOINT:-best}"

# Guidance scales to sweep (edit these for finer/coarser grid)
GAMMAS=(0.5 1.0 2.0 4.0)

# ---- Setup ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$MATTERGEN_ROOT"

if [[ -n "${CONDA_SH:-}" && -f "$CONDA_SH" ]]; then source "$CONDA_SH"; fi
if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV:-}" ]]; then conda activate "$CONDA_ENV"; fi

# Parse optional args
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)       GPU="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --num-batches) NUM_BATCHES="$2"; shift 2 ;;
        --gammas)    IFS=',' read -ra GAMMAS <<< "$2"; shift 2 ;;
        --ecoh)      ECOH_TARGET="$2"; shift 2 ;;
        --rho)       RHO_TARGET="$2"; shift 2 ;;
        --model)     MODEL_PATH="$2"; shift 2 ;;
        --output)    OUTPUT_BASE="$2"; shift 2 ;;
        *)           echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "$OUTPUT_BASE"

echo "=============================================="
echo "  Pareto Sweep Generation"
echo "  Model: $MODEL_PATH"
echo "  Targets: E_coh=$ECOH_TARGET, rho0_lambda=$RHO_TARGET"
echo "  Gammas: ${GAMMAS[*]}"
echo "  Batch size: $BATCH_SIZE x $NUM_BATCHES"
echo "  GPU: $GPU"
echo "=============================================="

TOTAL=0
SUCCESS=0
FAILED=0
MANIFEST="$OUTPUT_BASE/sweep_manifest.json"

echo "{" > "$MANIFEST"
echo "  \"model_path\": \"$MODEL_PATH\"," >> "$MANIFEST"
echo "  \"ecoh_target\": $ECOH_TARGET," >> "$MANIFEST"
echo "  \"rho_target\": \"$RHO_TARGET\"," >> "$MANIFEST"
echo "  \"gammas\": [$(IFS=,; echo "${GAMMAS[*]}")]," >> "$MANIFEST"
echo "  \"runs\": [" >> "$MANIFEST"

FIRST_RUN=true

for gamma_ecoh in "${GAMMAS[@]}"; do
    for gamma_rho in "${GAMMAS[@]}"; do
        RUN_NAME="ecoh_${gamma_ecoh}_rho_${gamma_rho}"
        RUN_OUTPUT="$OUTPUT_BASE/$RUN_NAME"

        echo ""
        echo "======================================================"
        echo "  gamma_ecoh=$gamma_ecoh, gamma_rho=$gamma_rho"
        echo "  Output: $RUN_OUTPUT"
        echo "======================================================"

        if [ -f "$RUN_OUTPUT/generated_crystals.extxyz" ]; then
            echo "  Already exists, skipping."
            STATUS="skipped"
        else
            TOTAL=$((TOTAL + 1))
            mkdir -p "$RUN_OUTPUT"

            if CUDA_VISIBLE_DEVICES=$GPU python -m mattergen.scripts.generate \
                --model_path "$MODEL_PATH" \
                --output_path "$RUN_OUTPUT" \
                --batch_size "$BATCH_SIZE" \
                --num_batches "$NUM_BATCHES" \
                --checkpoint_epoch "$CHECKPOINT" \
                --record_trajectories False \
                --sampling_config_name composable \
                --sampling_config_overrides "[\"sampler_partial.per_property_guidance.cohesive_energy=$gamma_ecoh\",\"sampler_partial.per_property_guidance.rho0_lambda=$gamma_rho\"]" \
                "--properties_to_condition_on={cohesive_energy:${ECOH_TARGET},rho0_lambda:${RHO_TARGET}}" \
                2>"$RUN_OUTPUT/generate.log"; then
                echo "  SUCCESS"
                STATUS="success"
                SUCCESS=$((SUCCESS + 1))
            else
                echo "  FAILED (see $RUN_OUTPUT/generate.log)"
                STATUS="failed"
                FAILED=$((FAILED + 1))
            fi
        fi

        if [ "$FIRST_RUN" = true ]; then
            FIRST_RUN=false
        else
            echo "    ," >> "$MANIFEST"
        fi
        echo "    {\"gamma_ecoh\": $gamma_ecoh, \"gamma_rho\": $gamma_rho, \"output_dir\": \"$RUN_OUTPUT\", \"status\": \"$STATUS\"}" >> "$MANIFEST"
    done
done

echo "" >> "$MANIFEST"
echo "  ]" >> "$MANIFEST"
echo "}" >> "$MANIFEST"

echo ""
echo "=============================================="
echo "  Pareto Sweep Complete"
echo "  Total: $TOTAL, Success: $SUCCESS, Failed: $FAILED"
echo "  Manifest: $MANIFEST"
echo "=============================================="
echo ""
echo "Next steps:"
echo "  1. Evaluate structures: python scripts/evaluate_generated.py --input <output>/generated_crystals.extxyz --output-dir <output>/evaluation"
echo "  2. Run DFT: bash <output>/evaluation/run_dft_evaluation.sh"
echo "  3. Plot Pareto: python scripts/collect_pareto_results.py --sweep-dir $OUTPUT_BASE --output $OUTPUT_BASE/pareto_front.png"
