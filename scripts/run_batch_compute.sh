#!/usr/bin/env bash
#
# Batch-run QuantumATK property calculations for all extracted CIF files.
#
# For each material, calls:
#   atkpython scripts/compute_properties.py candidates/<MAT_ID>.cif
#
# Features:
#   - Skips materials whose results already exist (resume-safe)
#   - Per-material log files in logs/compute/
#   - Timing info for each calculation
#   - Summary report at the end + failed IDs list
#   - Dry-run mode for previewing
#
# Usage (from the project directory):
#   bash run_batch_compute.sh                      # run all
#   bash run_batch_compute.sh --dry-run             # preview commands
#   bash run_batch_compute.sh --k-grid 6            # custom k-grid
#   bash run_batch_compute.sh --limit 10            # first 10 only
#   bash run_batch_compute.sh --ids-file subset.txt # custom ID list
#
# Or from the parent directory:
#   bash metallic_conductor_dataset_proposal/run_batch_compute.sh
#
# Prerequisites:
#   - QuantumATK environment activated:
#       if [[ -n "${QATK_HOME:-}" && -f "$QATK_HOME/atkpython/bin/activate_env" ]]; then source "$QATK_HOME/atkpython/bin/activate_env"; fi
#       export SNPSLMD_LICENSE_FILE="27000@localhost"
#
set -euo pipefail

# ---- Resolve paths relative to this script's location ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
PARENT_DIR="$(dirname "$PROJECT_DIR")"

COMPUTE_SCRIPT="${PROJECT_DIR}/scripts/compute_properties.py"
CANDIDATES_DIR="${PROJECT_DIR}/candidates"
RESULTS_DIR="${PROJECT_DIR}/results"
LOG_DIR="${PROJECT_DIR}/logs/compute"
IDS_FILE="${PROJECT_DIR}/material_ids_list.txt"

# ---- Defaults ----
K_GRID=8
DRY_RUN=false
LIMIT=""

# ---- Parse arguments ----
while [[ $# -gt 0 ]]; do
    case $1 in
        --ids-file)    IDS_FILE="$2"; shift 2 ;;
        --k-grid)      K_GRID="$2"; shift 2 ;;
        --dry-run)     DRY_RUN=true; shift ;;
        --limit)       LIMIT="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash run_batch_compute.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --ids-file FILE   Path to file with material IDs (one per line)"
            echo "  --k-grid N        K-point grid density (default: 8)"
            echo "  --limit N         Process only the first N materials"
            echo "  --dry-run         Print commands without executing"
            echo "  -h, --help        Show this help message"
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

if [[ ! -f "$COMPUTE_SCRIPT" ]]; then
    echo "ERROR: Compute script not found: $COMPUTE_SCRIPT"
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

if [[ ! -d "$CANDIDATES_DIR" ]]; then
    echo "ERROR: Candidates directory not found: $CANDIDATES_DIR"
    echo "Run the extraction step first:"
    echo "  bash ${PROJECT_DIR}/run_batch_extract.sh"
    exit 1
fi

# ---- Setup ----
mkdir -p "$RESULTS_DIR" "$LOG_DIR"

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
FAILED_FILE="${PROJECT_DIR}/logs/compute/failed_ids.txt"
> "$FAILED_FILE"  # truncate

echo "============================================="
echo "  TopoConnect - Batch Property Computation"
echo "============================================="
echo "Project dir:    ${PROJECT_DIR}"
echo "IDs file:       ${IDS_FILE}"
echo "Total to process: ${TOTAL}"
echo "K-grid density: ${K_GRID}"
echo "Results dir:    ${RESULTS_DIR}"
echo "Log dir:        ${LOG_DIR}"
echo "Dry run:        ${DRY_RUN}"
echo "============================================="
echo ""

COUNT=0
SKIPPED=0
FAILED=0
SUCCEEDED=0
GLOBAL_START=$(date +%s)

for MAT_ID in "${ALL_IDS[@]}"; do
    COUNT=$((COUNT + 1))

    CIF_PATH="${CANDIDATES_DIR}/${MAT_ID}.cif"
    RESULT_DIR="${RESULTS_DIR}/${MAT_ID}"
    LOG_FILE="${LOG_DIR}/${MAT_ID}.log"

    # ---- Check if CIF exists ----
    if [[ ! -f "$CIF_PATH" ]]; then
        echo "[${COUNT}/${TOTAL}] SKIP ${MAT_ID} - CIF not found"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # ---- Check if results already complete ----
    if [[ -f "${RESULT_DIR}/results.hdf5" && -f "${RESULT_DIR}/cohesive_energy.txt" ]]; then
        SKIPPED=$((SKIPPED + 1))
        # Quiet skip (only show every 1000th to avoid spam)
        if (( COUNT % 1000 == 0 )); then
            echo "[${COUNT}/${TOTAL}] ... (skipping completed materials)"
        fi
        continue
    fi

    # ---- Dry run ----
    if $DRY_RUN; then
        echo "[${COUNT}/${TOTAL}] DRY RUN: atkpython ${COMPUTE_SCRIPT} ${CIF_PATH} --k_grid ${K_GRID}"
        continue
    fi

    # ---- Run calculation ----
    echo -n "[${COUNT}/${TOTAL}] ${MAT_ID} ... "

    START_TIME=$(date +%s)

    if atkpython "${COMPUTE_SCRIPT}" "${CIF_PATH}" --k_grid "${K_GRID}" \
        > "${LOG_FILE}" 2>&1; then
        END_TIME=$(date +%s)
        ELAPSED=$((END_TIME - START_TIME))
        echo "OK (${ELAPSED}s)"
        SUCCEEDED=$((SUCCEEDED + 1))
    else
        END_TIME=$(date +%s)
        ELAPSED=$((END_TIME - START_TIME))
        EXIT_CODE=$?
        echo "FAILED [exit ${EXIT_CODE}] (${ELAPSED}s) -> ${LOG_FILE}"
        FAILED=$((FAILED + 1))
        echo "$MAT_ID" >> "$FAILED_FILE"
    fi
done

GLOBAL_END=$(date +%s)
GLOBAL_ELAPSED=$((GLOBAL_END - GLOBAL_START))

echo ""
echo "============================================="
echo "  Computation Summary"
echo "============================================="
echo "Total materials:   ${TOTAL}"
echo "Succeeded:         ${SUCCEEDED}"
echo "Skipped:           ${SKIPPED} (already done or no CIF)"
echo "Failed:            ${FAILED}"
echo "Wall time:         ${GLOBAL_ELAPSED}s (~$((GLOBAL_ELAPSED / 60))m)"
echo ""

if [[ $FAILED -gt 0 ]]; then
    echo "Failed material IDs saved to: ${FAILED_FILE}"
    echo "To retry failed materials:"
    echo "  bash ${PROJECT_DIR}/run_batch_compute.sh --ids-file ${FAILED_FILE}"
fi

echo "Results directory: ${RESULTS_DIR}"
echo "Log directory:     ${LOG_DIR}"
