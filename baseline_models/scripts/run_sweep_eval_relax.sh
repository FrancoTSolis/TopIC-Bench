#!/usr/bin/env bash
# Stage-3 sweep evaluation, part 1 (not license-gated):
# MatterSim-relax every generated structure in a sweep dir, export CIFs, and
# emit the per-grid-point QuantumATK DFT batch script (run_dft_evaluation.sh).
#
# Runs on CPU, one process per grid point, JOBS in parallel. CPU avoids the
# MatterSim GPU-memory accumulation that OOMs 16 GB cards, and keeps GPUs free.
# Part 2 (QuantumATK E_coh / rho0*lambda) runs on compute-node under licence.
set -uo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MG=$PROJ/mattergen
PY="${PYTHON:-python}"
SWEEP="${SWEEP:-$PROJ/baseline_models/outputs/sweep_diffcsp}"

# GPU mode when GPU is set (fast, single process, cached MatterSim model -> no
# OOM); otherwise CPU with JOBS-way parallelism.
if [[ -n "${GPU:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
  JOBS="${JOBS:-1}"
else
  export CUDA_VISIBLE_DEVICES=""
  JOBS="${JOBS:-6}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd "$MG"

run_one() {
  local run="$1"
  local xyz="${run}generated_crystals.extxyz"
  [[ -f "$xyz" ]] || return 0
  if [[ -f "${run}evaluation/run_dft_evaluation.sh" ]]; then
    echo "[skip] $(basename "$run") already evaluated"; return 0
  fi
  "$PY" scripts/evaluate_generated.py --input "$xyz" \
        --output-dir "${run}evaluation" > "${run}relax.log" 2>&1
  local n
  n=$(ls "${run}evaluation/candidates/"*.cif 2>/dev/null | wc -l)
  echo "[done] $(basename "$run"): ${n} CIFs"
}
export -f run_one
export PY MG

echo "[$(date)] CPU relax for $SWEEP ($JOBS parallel, $OMP_NUM_THREADS threads each)"
ls -d "$SWEEP"/ecoh_*/ | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}
echo "[$(date)] relax+CIF complete for $SWEEP"
