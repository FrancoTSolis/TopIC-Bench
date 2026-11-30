#!/usr/bin/env bash
# One parallel QuantumATK DFT worker for a sweep. Iterates every candidate CIF,
# atomically claims undone ones via mkdir (NFS-safe), and runs
# compute_properties.py (E_coh) + compute_rho_lambda.py. Many workers across
# compute-node/compute-node coordinate through the shared results/ dir on NFS.
#
# Env:
#   SWEEP                    sweep dir (contains ecoh_*/evaluation/candidates/*.cif)
#   SNPSLMD_LICENSE_FILE     e.g. 27000@license-server.example.edu (compute-node) or 27000@localhost (compute-node)
#   OMP_NUM_THREADS          per-worker thread cap (default 8)
set -uo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QATK_BASE=${QATK_HOME:-/opt/quantumatk/X-2025.06}
SWEEP="${SWEEP:?set SWEEP}"
export PATH="${QATK_BASE}/bin:${QATK_BASE}/atkpython/bin:${QATK_BASE}/mpi/bin:${PATH}"
export LD_LIBRARY_PATH="${QATK_BASE}/atkpython/lib:${QATK_BASE}/lib/pinned-libs:${QATK_BASE}/lib/mesa:${QATK_BASE}/lib:${QATK_BASE}/mpi/lib:${QATK_BASE}/mpi/libfabric/lib:${QATK_BASE}/cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:-27000@localhost}"

COMPUTE="$PROJ/scripts/compute_properties.py"
RHO="$PROJ/scripts/compute_rho_lambda.py"
WID="${WID:-$(hostname)-$$}"
cd "$PROJ"

done=0; claimed=0
for cif in "$SWEEP"/ecoh_*/evaluation/candidates/*.cif; do
  [[ -f "$cif" ]] || continue
  name=$(basename "$cif" .cif)
  evaldir=$(dirname "$(dirname "$cif")")      # .../evaluation
  rdir="$evaldir/results/$name"
  [[ -f "$rdir/cohesive_energy.txt" ]] && { done=$((done+1)); continue; }
  mkdir -p "$evaldir/results" 2>/dev/null
  # atomic claim (mkdir is atomic on NFS); skip if another worker holds it
  if ! mkdir "$evaldir/results/$name.claim" 2>/dev/null; then continue; fi
  claimed=$((claimed+1))
  echo "[$(date '+%F %T')] $WID -> $name"
  if atkpython "$COMPUTE" "$cif" > "$evaldir/results/${name}.compute.log" 2>&1; then
    atkpython "$RHO" "$rdir/results.hdf5" > "$evaldir/results/${name}.rho.log" 2>&1 || true
  fi
  rmdir "$evaldir/results/$name.claim" 2>/dev/null || true
done
echo "[$(date '+%F %T')] $WID finished: already_done_seen=$done claimed_and_ran=$claimed"
