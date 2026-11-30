#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${1:?Usage: $0 RUN_DIR}"
GPU="${GPU:?Set GPU to one physical CUDA device index.}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$(realpath "$RUN_DIR")"
ARCHIVE="$RUN_DIR/generated_crystals_cif.zip"

[[ -f "$ARCHIVE" ]] || {
  echo "Missing generated archive: $ARCHIVE" >&2
  exit 2
}

cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
REFERENCE="${REFERENCE_DATASET_PATH:-$(
  "$PYTHON" -c \
    "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='jwchen25/MatInvent',filename='reference_MP2020correction.gz'))"
)}"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 "$PYTHON" \
  "$REPO_DIR/scripts/sun_evaluate_capped.py" \
  --structures_path="$ARCHIVE" \
  --relax=True \
  --structure_matcher=disordered \
  --potential_load_path=MatterSim-v1.0.0-5M.pth \
  --reference_dataset_path="$REFERENCE" \
  --save_as="$RUN_DIR/sun_evaluation/metrics.json" \
  --save_detailed_as="$RUN_DIR/sun_evaluation/detailed_metrics.json" \
  --structures_output_path="$RUN_DIR/relaxed_structures_sun.extxyz"
