#!/usr/bin/env bash
#
# Batch-compute rho_0*lambda (resistivity-MFP product) for all materials
# that have completed Phase 1 DFT results.
#
# For each material with results/<MAT_ID>/results.hdf5, calls:
#   atkpython scripts/compute_rho_lambda.py results/<MAT_ID>/results.hdf5 [opts]
#
# Features:
#   - Skips materials that already have rho_lambda.txt (resume-safe)
#   - Skips materials without Phase 1 results (results.hdf5)
#   - Per-material log files in logs/rho_lambda/
#   - Timing info for each calculation
#   - Summary report + failed IDs list
#   - Dry-run mode
#
# Usage (from the project directory):
#   bash run_batch_rho_lambda.sh                        # run all
#   bash run_batch_rho_lambda.sh --dry-run              # preview commands
#   bash run_batch_rho_lambda.sh --limit 10             # first 10 only
#   bash run_batch_rho_lambda.sh --k-grid 15            # denser transport grid
#   bash run_batch_rho_lambda.sh --ids-file subset.txt  # custom ID list
#
# Prerequisites:
#   - QuantumATK environment activated:
#       if [[ -n "${QATK_HOME:-}" && -f "$QATK_HOME/atkpython/bin/activate_env" ]]; then source "$QATK_HOME/atkpython/bin/activate_env"; fi
#       export SNPSLMD_LICENSE_FILE="27000@localhost"
#   - Phase 1 results must exist (run_batch_compute.sh completed)
#
set -euo pipefail

# ---- Resolve paths relative to this script's location ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

RHO_LAMBDA_SCRIPT="${PROJECT_DIR}/scripts/compute_rho_lambda.py"
RESULTS_DIR="${PROJECT_DIR}/results"
LOG_DIR="${PROJECT_DIR}/logs/rho_lambda"
IDS_FILE="${PROJECT_DIR}/material_ids_list.txt"

# ---- Defaults ----
K_GRID=10
TEMPERATURE=300.0
ENERGY_WINDOW=0.5
DRY_RUN=false
LIMIT=""

# ---- Parse arguments ----
while [[ $# -gt 0 ]]; do
    case $1 in
        --ids-file)       IDS_FILE="$2";       shift 2 ;;
        --k-grid)         K_GRID="$2";         shift 2 ;;
        --temperature)    TEMPERATURE="$2";    shift 2 ;;
        --energy-window)  ENERGY_WINDOW="$2";  shift 2 ;;
        --dry-run)        DRY_RUN=true;        shift ;;
        --limit)          LIMIT="$2";          shift 2 ;;
        -h|--help)
            echo "Usage: bash run_batch_rho_lambda.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --ids-file FILE       Path to file with material IDs (one per line)"
            echo "  --k-grid N            Transport k-grid density NxNxN (default: 10)"
            echo "  --temperature T       Temperature in Kelvin (default: 300)"
            echo "  --energy-window W     Band selection window around E_F in eV (default: 0.5)"
            echo "  --limit N             Process only the first N materials"
            echo "  --dry-run             Print commands without executing"
            echo "  -h, --help            Show this help message"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ---- Validate ----
if [[ ! -f "$IDS_FILE" ]]; then
    echo "ERROR: IDs file not found: $IDS_FILE"
    echo "Run the extraction step first:"
    echo "  bash ${PROJECT_DIR}/run_batch_extract.sh"
    exit 1
fi

if [[ ! -f "$RHO_LAMBDA_SCRIPT" ]]; then
    echo "ERROR: compute_rho_lambda.py not found: $RHO_LAMBDA_SCRIPT"
    exit 1
fi

if ! command -v atkpython &> /dev/null; then
    echo "ERROR: atkpython not found in PATH."
    echo ""
    echo "Activate the QuantumATK environment first:"
    echo "  if [[ -n "${QATK_HOME:-}" && -f "$QATK_HOME/atkpython/bin/activate_env" ]]; then source "$QATK_HOME/atkpython/bin/activate_env"; fi"
    echo "  export SNPSLMD_LICENSE_FILE=\"27000@localhost\""
    exit 1
fi

# ---- Setup ----
mkdir -p "$LOG_DIR"

# Read IDs into array
mapfile -t ALL_IDS < <(grep -v '^\s*$\|^#' "$IDS_FILE")
TOTAL=${#ALL_IDS[@]}

# Apply limit if specified
if [[ -n "$LIMIT" ]]; then
    if (( LIMIT < TOTAL )); then
        ALL_IDS=("${ALL_IDS[@]:0:$LIMIT}")
        TOTAL=${#ALL_IDS[@]}
    fi
fi

# File to track failed IDs for easy re-running
FAILED_FILE="${LOG_DIR}/failed_ids.txt"
> "$FAILED_FILE"  # truncate

echo "============================================================="
echo "  TopoConnect - Batch rho_0*lambda Computation"
echo "============================================================="
echo "Project dir:       ${PROJECT_DIR}"
echo "IDs file:          ${IDS_FILE}"
echo "Total in list:     ${TOTAL}"
echo "Transport k-grid:  ${K_GRID}^3"
echo "Temperature:       ${TEMPERATURE} K"
echo "Energy window:     +/-${ENERGY_WINDOW} eV"
echo "Results dir:       ${RESULTS_DIR}"
echo "Log dir:           ${LOG_DIR}"
echo "Dry run:           ${DRY_RUN}"
echo "============================================================="
echo ""

COUNT=0
SKIPPED_NORESULT=0
SKIPPED_DONE=0
FAILED=0
SUCCEEDED=0
GLOBAL_START=$(date +%s)

for MAT_ID in "${ALL_IDS[@]}"; do
    COUNT=$((COUNT + 1))

    HDF5_PATH="${RESULTS_DIR}/${MAT_ID}/results.hdf5"
    RHO_FILE="${RESULTS_DIR}/${MAT_ID}/rho_lambda.txt"
    LOG_FILE="${LOG_DIR}/${MAT_ID}.log"

    # ---- Check if Phase 1 results exist ----
    if [[ ! -f "$HDF5_PATH" ]]; then
        SKIPPED_NORESULT=$((SKIPPED_NORESULT + 1))
        if (( COUNT % 2000 == 0 )); then
            echo "[${COUNT}/${TOTAL}] ... (skipping materials without Phase 1 results)"
        fi
        continue
    fi

    # ---- Check if rho_lambda already computed ----
    if [[ -f "$RHO_FILE" ]]; then
        SKIPPED_DONE=$((SKIPPED_DONE + 1))
        if (( COUNT % 1000 == 0 )); then
            echo "[${COUNT}/${TOTAL}] ... (skipping completed materials)"
        fi
        continue
    fi

    # ---- Build command ----
    CMD="atkpython ${RHO_LAMBDA_SCRIPT} ${HDF5_PATH}"
    CMD+=" --k-grid ${K_GRID}"
    CMD+=" --temperature ${TEMPERATURE}"
    CMD+=" --energy-window ${ENERGY_WINDOW}"

    # ---- Dry run ----
    if $DRY_RUN; then
        echo "[${COUNT}/${TOTAL}] DRY RUN: ${CMD}"
        continue
    fi

    # ---- Run calculation ----
    echo -n "[${COUNT}/${TOTAL}] ${MAT_ID} ... "

    START_TIME=$(date +%s)

    if eval "${CMD}" > "${LOG_FILE}" 2>&1; then
        END_TIME=$(date +%s)
        ELAPSED=$((END_TIME - START_TIME))
        # Extract the rho_lambda value from the output for a quick summary
        CMFP_VAL=""
        if [[ -f "$RHO_FILE" ]]; then
            CMFP_VAL=$(grep 'rho_lambda_CMFP' "$RHO_FILE" | head -1 | awk '{print $NF}')
        fi
        echo "OK (${ELAPSED}s) rho_0*lambda = ${CMFP_VAL:-?}"
        SUCCEEDED=$((SUCCEEDED + 1))
    else
        END_TIME=$(date +%s)
        ELAPSED=$((END_TIME - START_TIME))
        echo "FAILED (${ELAPSED}s) -> ${LOG_FILE}"
        FAILED=$((FAILED + 1))
        echo "$MAT_ID" >> "$FAILED_FILE"
    fi
done

GLOBAL_END=$(date +%s)
GLOBAL_ELAPSED=$((GLOBAL_END - GLOBAL_START))

echo ""
echo "============================================================="
echo "  rho_0*lambda Batch Summary"
echo "============================================================="
echo "Total in ID list:      ${TOTAL}"
echo "Succeeded:             ${SUCCEEDED}"
echo "Skipped (no Phase 1):  ${SKIPPED_NORESULT}"
echo "Skipped (already done):${SKIPPED_DONE}"
echo "Failed:                ${FAILED}"
echo "Wall time:             ${GLOBAL_ELAPSED}s (~$((GLOBAL_ELAPSED / 60))m)"
echo ""

if [[ $FAILED -gt 0 ]]; then
    echo "Failed material IDs saved to: ${FAILED_FILE}"
    echo "To retry failed materials:"
    echo "  bash ${PROJECT_DIR}/run_batch_rho_lambda.sh --ids-file ${FAILED_FILE}"
fi

echo "Results:  ${RESULTS_DIR}/<MAT_ID>/rho_lambda.txt"
echo "Logs:     ${LOG_DIR}/"
