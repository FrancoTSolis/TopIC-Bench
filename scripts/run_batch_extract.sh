#!/usr/bin/env bash
#
# Batch-extract CIF files for all candidate materials.
#
# This script:
#   1. Exports the material ID list (if not already done)
#   2. Extracts CIF + metadata files for all materials in one pass
#      (loads the ~110 MB dataset only once)
#
# Usage (from the project directory):
#   bash run_batch_extract.sh
#   bash run_batch_extract.sh --limit 100          # test with first 100
#   bash run_batch_extract.sh --no-skip-existing    # re-extract all
#
# Or from the parent directory:
#   bash metallic_conductor_dataset_proposal/run_batch_extract.sh
#
# Prerequisites:
#   - Python environment with pandas (the atkpython_venv has it)
#
set -euo pipefail

# ---- Resolve paths relative to this script's location ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

EXPORT_SCRIPT="${PROJECT_DIR}/scripts/export_ids.py"
BATCH_EXTRACT_SCRIPT="${PROJECT_DIR}/scripts/batch_extract_candidates.py"
IDS_LIST="${PROJECT_DIR}/material_ids_list.txt"

# Forward all arguments to the batch extract script
EXTRA_ARGS=("$@")

echo "============================================="
echo "  TopoConnect - Batch CIF Extraction"
echo "============================================="
echo "Project dir: ${PROJECT_DIR}"
echo ""

# ---- Step 1: Export IDs (if not already done) ----
if [[ ! -f "$IDS_LIST" ]]; then
    echo "--- Step 1: Exporting material IDs ---"
    python "$EXPORT_SCRIPT"
    echo ""
else
    TOTAL=$(wc -l < "$IDS_LIST")
    echo "--- Step 1: Material IDs already exported (${TOTAL} IDs) ---"
    echo ""
fi

# ---- Step 2: Batch extract CIFs ----
echo "--- Step 2: Extracting CIF files ---"
python "$BATCH_EXTRACT_SCRIPT" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

echo ""
echo "Done. CIF files are in: ${PROJECT_DIR}/candidates/"
echo "To proceed with DFT calculations, run:"
echo "  bash ${PROJECT_DIR}/run_batch_compute.sh"
