#!/usr/bin/env bash
# Generate the B2 and B3 baselines for the TopoConnect inverse-design benchmark.
#
#   B2 (prior, unconditional): sample the TSM-adapted prior with no property
#       control      -> outputs/tsm_mixed_100x_pretrain
#   B3 (joint conditioning, single guidance scale): sample the jointly
#       conditioned model at one guidance scale -> outputs/finetune_default
#
# Both write generated_crystals.extxyz into outputs/baselines/<name>/, matching
# the layout consumed by run_baselines_dft.sh (relaxation + QuantumATK DFT).
#
# GPU generation; B2 and B3 run in parallel on two GPUs. 1,024 structures each
# (128 x 8), matching B0/B1/B4.
#
# Usage:
#   bash scripts/generate_baselines_b2b3.sh                 # GPUs 0,1; g=2.0
#   B2_GPU=2 B3_GPU=3 GUIDANCE=2.0 bash scripts/generate_baselines_b2b3.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$MATTERGEN_ROOT"

if [[ -n "${CONDA_SH:-}" && -f "$CONDA_SH" ]]; then source "$CONDA_SH"; fi
if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV:-}" ]]; then conda activate "$CONDA_ENV"; fi
export PROJECT_ROOT="$MATTERGEN_ROOT/mattergen"

BATCH="${BATCH:-128}"
N_BATCHES="${N_BATCHES:-8}"       # 128 x 8 = 1024
GUIDANCE="${GUIDANCE:-2.0}"       # B3 single joint guidance scale (matches B4 gamma_rho optimum)
ECOH_TARGET="${ECOH_TARGET:--6.0}"
RHO_TARGET="${RHO_TARGET:-5e-16}"
B2_GPU="${B2_GPU:-0}"
B3_GPU="${B3_GPU:-1}"

mkdir -p outputs/baselines

echo "=== B2 (unconditional TSM-adapted prior) on GPU $B2_GPU ==="
CUDA_VISIBLE_DEVICES="$B2_GPU" python -m mattergen.scripts.generate \
    --model_path outputs/tsm_mixed_100x_pretrain \
    --output_path outputs/baselines/B2_prior \
    --batch_size "$BATCH" --num_batches "$N_BATCHES" \
    --checkpoint_epoch best \
    > outputs/baselines/B2_gen.log 2>&1 &
PID2=$!; echo "  B2 PID $PID2"

echo "=== B3 (joint conditioning, g=$GUIDANCE) on GPU $B3_GPU ==="
CUDA_VISIBLE_DEVICES="$B3_GPU" python -m mattergen.scripts.generate \
    --model_path outputs/finetune_default \
    --output_path outputs/baselines/B3_joint \
    --batch_size "$BATCH" --num_batches "$N_BATCHES" \
    --checkpoint_epoch best \
    --diffusion_guidance_factor "$GUIDANCE" \
    "--properties_to_condition_on={cohesive_energy:${ECOH_TARGET},rho0_lambda:${RHO_TARGET}}" \
    > outputs/baselines/B3_gen.log 2>&1 &
PID3=$!; echo "  B3 PID $PID3"

RC=0
wait "$PID2"; R2=$?; echo "B2 finished rc=$R2"; [ "$R2" -ne 0 ] && RC=1
wait "$PID3"; R3=$?; echo "B3 finished rc=$R3"; [ "$R3" -ne 0 ] && RC=1

echo "=== structural metrics (validity / uniqueness / novelty) ==="
for b in B2_prior B3_joint; do
    x="outputs/baselines/$b/generated_crystals.extxyz"
    [ -f "$x" ] && python scripts/baseline_metrics.py --input "$x" --name "$b" --out "outputs/baselines/$b" || \
        echo "  [$b] no generated_crystals.extxyz (see ${b%%_*}_gen.log)"
done

echo "Done. Next: bash scripts/run_baselines_dft.sh  (relax + QuantumATK DFT; skips finished work)"
exit "$RC"
