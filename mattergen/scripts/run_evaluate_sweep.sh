#!/usr/bin/env bash
#
# Run MatterSim relaxation + CIF export on all Pareto sweep outputs.
# This processes all 16 gamma combinations sequentially.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$MATTERGEN_ROOT"

if [[ -n "${CONDA_SH:-}" && -f "$CONDA_SH" ]]; then source "$CONDA_SH"; fi
if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV:-}" ]]; then conda activate "$CONDA_ENV"; fi

SWEEP_DIR="${1:-outputs/pareto_sweep}"
SKIP_RELAX="${SKIP_RELAX:-}"

echo "=============================================="
echo "  MatterSim Relaxation + CIF Export"
echo "  Sweep dir: $SWEEP_DIR"
echo "=============================================="

TOTAL=0
SUCCESS=0

for run_dir in "$SWEEP_DIR"/ecoh_*_rho_*/; do
    run_name=$(basename "$run_dir")
    extxyz="$run_dir/generated_crystals.extxyz"
    eval_dir="$run_dir/evaluation"

    if [ ! -f "$extxyz" ]; then
        echo "  SKIP $run_name (no extxyz)"
        continue
    fi

    if [ -f "$eval_dir/evaluation_summary.json" ]; then
        echo "  SKIP $run_name (already evaluated)"
        TOTAL=$((TOTAL + 1))
        SUCCESS=$((SUCCESS + 1))
        continue
    fi

    echo ""
    echo "=== $run_name ==="
    TOTAL=$((TOTAL + 1))

    RELAX_FLAG=""
    if [ -n "$SKIP_RELAX" ]; then
        RELAX_FLAG="--skip-relax"
    fi

    if python scripts/evaluate_generated.py \
        --input "$extxyz" \
        --output-dir "$eval_dir" \
        $RELAX_FLAG; then
        echo "  Done: $run_name"
        SUCCESS=$((SUCCESS + 1))
    else
        echo "  FAILED: $run_name"
    fi
done

echo ""
echo "=============================================="
echo "  Evaluation Complete"
echo "  Total: $TOTAL, Success: $SUCCESS"
echo "=============================================="
