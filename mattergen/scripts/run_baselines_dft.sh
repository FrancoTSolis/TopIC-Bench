#!/usr/bin/env bash
# End-to-end DFT evaluation for the B0/B1 baselines, mirroring the Pareto-sweep
# pipeline (MatterSim relaxation -> QuantumATK E_coh + rho0_lambda) but over the
# outputs/baselines/*/ layout instead of ecoh_*_rho_*/.
#
#   1. Relax each baseline's generated_crystals.extxyz with MatterSim, export CIFs
#      to outputs/baselines/<name>/evaluation/candidates/.
#   2. Ensure the QuantumATK license tunnel is up.
#   3. Run N_PARALLEL workers over the combined candidate list; compute_properties.py
#      writes results to evaluation/results/<name>/ (derived from the CIF path).
#
# Usage:
#   bash scripts/run_baselines_dft.sh                 # default 4 workers
#   N_PARALLEL=6 bash scripts/run_baselines_dft.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"
PROJECT_DIR="$(dirname "$MATTERGEN_ROOT")"
cd "$MATTERGEN_ROOT"

# Baselines to evaluate. B2/B3 are generative (see generate_baselines_b2b3.sh);
# override with e.g. BASELINES="B2_prior B3_joint" to (re)run a subset.
N_PARALLEL="${N_PARALLEL:-4}"
read -r -a BASELINES <<< "${BASELINES:-B0_random B1_substitution B2_prior B3_joint}"
COMPUTE_SCRIPT="$PROJECT_DIR/scripts/compute_properties.py"
RHO_LAMBDA_SCRIPT="$PROJECT_DIR/scripts/compute_rho_lambda.py"
LOG_DIR="${LOG_DIR:-$MATTERGEN_ROOT/outputs/baselines/dft_logs}"
mkdir -p "$LOG_DIR"

echo "=== Step 1: MatterSim relaxation + CIF export ==="
if [[ -n "${CONDA_SH:-}" && -f "$CONDA_SH" ]]; then source "$CONDA_SH"; fi
if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV:-}" ]]; then conda activate "$CONDA_ENV"; fi
for b in "${BASELINES[@]}"; do
    d="$MATTERGEN_ROOT/outputs/baselines/$b"
    if [ -d "$d/evaluation/candidates" ] && [ "$(ls -1 "$d/evaluation/candidates"/*.cif 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "  [$b] candidates already present, skipping relaxation"
        continue
    fi
    echo "  [$b] relaxing $d/generated_crystals.extxyz ..."
    python scripts/evaluate_generated.py \
        --input "$d/generated_crystals.extxyz" \
        --output-dir "$d/evaluation" > "$LOG_DIR/${b}_relax.log" 2>&1 || \
        echo "  [$b] WARNING: evaluate_generated.py returned non-zero (see log)"
done
conda deactivate 2>/dev/null || true

echo "=== Step 2: QuantumATK license tunnel ==="
bash "$PROJECT_DIR/qatk_tunnel_daemon.sh" start 2>&1 | head -5 || true
sleep 3

echo "=== Step 3: build work list ==="
export PATH="${QATK_HOME:-/opt/quantumatk/X-2025.06}/atkpython/bin:$PATH"
export SNPSLMD_LICENSE_FILE="27000@localhost"
WORK_LIST="$LOG_DIR/work_list.txt"; > "$WORK_LIST"
for b in "${BASELINES[@]}"; do
    cand="$MATTERGEN_ROOT/outputs/baselines/$b/evaluation/candidates"
    res="$MATTERGEN_ROOT/outputs/baselines/$b/evaluation/results"
    [ -d "$cand" ] || continue
    mkdir -p "$res"
    for cif in "$cand"/*.cif; do
        [ -f "$cif" ] || continue
        name=$(basename "$cif" .cif)
        [ -f "$res/$name/rho_lambda.txt" ] && continue
        echo "$(realpath "$cif")|$res/$name" >> "$WORK_LIST"
    done
done
TOTAL=$(wc -l < "$WORK_LIST")
echo "  structures to process: $TOTAL"
[ "$TOTAL" -eq 0 ] && { echo "Nothing to do."; exit 0; }

split -n l/$N_PARALLEL -d "$WORK_LIST" "$LOG_DIR/chunk_"

WORKER="$LOG_DIR/worker.sh"
cat > "$WORKER" << 'WEOF'
#!/usr/bin/env bash
set -uo pipefail
CHUNK_FILE="$1"; WORKER_ID="$2"; COMPUTE_SCRIPT="$3"; RHO_LAMBDA_SCRIPT="$4"
export PATH="${QATK_HOME:-/opt/quantumatk/X-2025.06}/atkpython/bin:$PATH"
export SNPSLMD_LICENSE_FILE="27000@localhost"
S=0; F=0
while IFS='|' read -r cif result_dir; do
    [ -z "$cif" ] && continue
    name=$(basename "$cif" .cif); mkdir -p "$result_dir"
    if [ ! -f "$result_dir/cohesive_energy.txt" ]; then
        if atkpython "$COMPUTE_SCRIPT" "$cif" > "$result_dir/compute.log" 2>&1; then
            echo "[W$WORKER_ID] P1 OK: $name"
        else echo "[W$WORKER_ID] P1 FAIL: $name"; F=$((F+1)); continue; fi
    fi
    if [ ! -f "$result_dir/rho_lambda.txt" ]; then
        if [ -f "$result_dir/results.hdf5" ]; then
            if atkpython "$RHO_LAMBDA_SCRIPT" "$result_dir/results.hdf5" > "$result_dir/rho_lambda_run.log" 2>&1; then
                echo "[W$WORKER_ID] P2 OK: $name"; S=$((S+1))
            else echo "[W$WORKER_ID] P2 FAIL: $name"; F=$((F+1)); fi
        else echo "[W$WORKER_ID] NO HDF5: $name"; F=$((F+1)); fi
    else S=$((S+1)); fi
done < "$CHUNK_FILE"
echo "[W$WORKER_ID] DONE: success=$S failed=$F"
WEOF
chmod +x "$WORKER"

echo "=== Step 4: launch $N_PARALLEL workers ==="
PIDS=()
for i in $(seq 0 $((N_PARALLEL - 1))); do
    cf="$LOG_DIR/chunk_$(printf '%02d' $i)"
    if [ -f "$cf" ] && [ -s "$cf" ]; then
        bash "$WORKER" "$cf" "$i" "$COMPUTE_SCRIPT" "$RHO_LAMBDA_SCRIPT" > "$LOG_DIR/worker_${i}.log" 2>&1 &
        PIDS+=($!); echo "  worker $i: PID $!, $(wc -l < "$cf") structures"
    fi
done
echo "Monitor: tail -f $LOG_DIR/worker_*.log"
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

DONE=0; TOT=0
for b in "${BASELINES[@]}"; do
    res="$MATTERGEN_ROOT/outputs/baselines/$b/evaluation/results"
    [ -d "$res" ] || continue
    for sub in "$res"/*/; do
        TOT=$((TOT+1)); [ -f "$sub/rho_lambda.txt" ] && DONE=$((DONE+1))
    done
done
echo "=== Done: rho_lambda computed for $DONE / $TOT ==="
