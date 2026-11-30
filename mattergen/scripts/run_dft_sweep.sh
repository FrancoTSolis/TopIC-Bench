#!/usr/bin/env bash
#
# Master script to run DFT evaluation (compute_properties + compute_rho_lambda)
# on all Pareto sweep generated structures.
#
# Prerequisites:
#   - QuantumATK license tunnel running: bash qatk_tunnel_daemon.sh start
#
# Usage:
#   bash scripts/run_dft_sweep.sh
#   bash scripts/run_dft_sweep.sh --limit 2   # only first 2 structures per combo (testing)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$MATTERGEN_ROOT"

# Activate QuantumATK
if [[ -n "${QATK_HOME:-}" && -f "$QATK_HOME/atkpython/bin/activate_env" ]]; then source "$QATK_HOME/atkpython/bin/activate_env"; fi
export SNPSLMD_LICENSE_FILE="27000@localhost"

SWEEP_DIR="${1:-outputs/pareto_sweep}"
LIMIT="${LIMIT:-}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COMPUTE_SCRIPT="$PROJECT_DIR/scripts/compute_properties.py"
RHO_LAMBDA_SCRIPT="$PROJECT_DIR/scripts/compute_rho_lambda.py"

echo "=============================================="
echo "  DFT Evaluation - Pareto Sweep"
echo "  Sweep dir: $SWEEP_DIR"
echo "  Compute: $COMPUTE_SCRIPT"
echo "  Rho Lambda: $RHO_LAMBDA_SCRIPT"
echo "=============================================="

GRAND_TOTAL=0
GRAND_SUCCESS=0
GRAND_FAILED=0

for combo_dir in "$SWEEP_DIR"/ecoh_*_rho_*/; do
    combo_name=$(basename "$combo_dir")
    eval_dir="$combo_dir/evaluation"
    candidates_dir="$eval_dir/candidates"
    results_dir="$eval_dir/results"

    if [ ! -d "$candidates_dir" ]; then
        echo "SKIP $combo_name (no candidates dir)"
        continue
    fi

    mkdir -p "$results_dir"

    echo ""
    echo "======================================================"
    echo "  $combo_name"
    echo "======================================================"

    COUNT=0
    for cif in "$candidates_dir"/*.cif; do
        [ -f "$cif" ] || continue
        name=$(basename "$cif" .cif)

        if [ -n "$LIMIT" ] && [ "$COUNT" -ge "$LIMIT" ]; then
            break
        fi

        result_subdir="$results_dir/$name"

        if [ -f "$result_subdir/cohesive_energy.txt" ]; then
            echo "  $name: already done"
            COUNT=$((COUNT + 1))
            continue
        fi

        echo "  $name: computing..."
        GRAND_TOTAL=$((GRAND_TOTAL + 1))
        COUNT=$((COUNT + 1))

        mkdir -p "$result_subdir"

        # Phase 1: compute_properties (band structure + cohesive energy)
        if atkpython "$COMPUTE_SCRIPT" "$(realpath "$cif")" > "$result_subdir/compute.log" 2>&1; then
            # compute_properties.py puts results relative to the CIF path
            # Move them to our expected location if needed
            cif_results="$eval_dir/results/$name"
            if [ -f "$cif_results/cohesive_energy.txt" ]; then
                echo "    Phase 1 OK"

                # Phase 2a: compute_rho_lambda
                if atkpython "$RHO_LAMBDA_SCRIPT" "$cif_results/results.hdf5" > "$cif_results/rho_lambda_run.log" 2>&1; then
                    echo "    Phase 2a OK"
                    GRAND_SUCCESS=$((GRAND_SUCCESS + 1))
                else
                    echo "    Phase 2a FAILED"
                    GRAND_FAILED=$((GRAND_FAILED + 1))
                fi
            else
                echo "    Phase 1: no cohesive_energy.txt produced"
                GRAND_FAILED=$((GRAND_FAILED + 1))
            fi
        else
            echo "    Phase 1 FAILED"
            GRAND_FAILED=$((GRAND_FAILED + 1))
        fi
    done
done

echo ""
echo "=============================================="
echo "  DFT Evaluation Complete"
echo "  Total attempted: $GRAND_TOTAL"
echo "  Success: $GRAND_SUCCESS"
echo "  Failed: $GRAND_FAILED"
echo "=============================================="
