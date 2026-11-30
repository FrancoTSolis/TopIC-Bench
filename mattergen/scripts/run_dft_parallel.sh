#!/usr/bin/env bash
#
# Parallel DFT evaluation for Pareto sweep structures.
# Splits work across N_PARALLEL background workers.
#
# Usage:
#   bash scripts/run_dft_parallel.sh                     # default: 4 parallel
#   N_PARALLEL=8 bash scripts/run_dft_parallel.sh       # 8 parallel
#   LIMIT=4 bash scripts/run_dft_parallel.sh            # limit per combo (testing)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATTERGEN_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$MATTERGEN_ROOT"

N_PARALLEL="${N_PARALLEL:-4}"
SWEEP_DIR="${SWEEP_DIR:-outputs/pareto_sweep}"
LIMIT="${LIMIT:-}"

export PATH="${QATK_HOME:-/opt/quantumatk/X-2025.06}/atkpython/bin:$PATH"
export SNPSLMD_LICENSE_FILE="27000@localhost"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COMPUTE_SCRIPT="$PROJECT_DIR/scripts/compute_properties.py"
RHO_LAMBDA_SCRIPT="$PROJECT_DIR/scripts/compute_rho_lambda.py"

LOG_DIR="$SWEEP_DIR/dft_logs"
mkdir -p "$LOG_DIR"

echo "=============================================="
echo "  Parallel DFT Evaluation"
echo "  Workers: $N_PARALLEL"
echo "  Sweep dir: $SWEEP_DIR"
echo "  Limit per combo: ${LIMIT:-all}"
echo "=============================================="

# Build work list
WORK_LIST="$LOG_DIR/work_list.txt"
> "$WORK_LIST"

for combo_dir in "$SWEEP_DIR"/ecoh_*_rho_*/; do
    eval_dir="$combo_dir/evaluation"
    candidates_dir="$eval_dir/candidates"
    results_dir="$eval_dir/results"

    [ -d "$candidates_dir" ] || continue
    mkdir -p "$results_dir"

    count=0
    for cif in "$candidates_dir"/*.cif; do
        [ -f "$cif" ] || continue
        name=$(basename "$cif" .cif)
        result_subdir="$results_dir/$name"

        if [ -f "$result_subdir/rho_lambda.txt" ]; then
            continue
        fi

        if [ -n "$LIMIT" ] && [ "$count" -ge "$LIMIT" ]; then
            break
        fi

        echo "$(realpath "$cif")|$result_subdir" >> "$WORK_LIST"
        count=$((count + 1))
    done
done

TOTAL=$(wc -l < "$WORK_LIST")
echo "Total structures to process: $TOTAL"

if [ "$TOTAL" -eq 0 ]; then
    echo "Nothing to do - all structures already evaluated."
    exit 0
fi

# Split work list into N chunks
split -n l/$N_PARALLEL -d "$WORK_LIST" "$LOG_DIR/chunk_"

# Worker script
WORKER_SCRIPT="$LOG_DIR/worker.sh"
cat > "$WORKER_SCRIPT" << 'WORKER_EOF'
#!/usr/bin/env bash
set -uo pipefail
CHUNK_FILE="$1"
WORKER_ID="$2"
COMPUTE_SCRIPT="$3"
RHO_LAMBDA_SCRIPT="$4"

export PATH="${QATK_HOME:-/opt/quantumatk/X-2025.06}/atkpython/bin:$PATH"
export SNPSLMD_LICENSE_FILE="27000@localhost"

SUCCESS=0
FAILED=0

while IFS='|' read -r cif result_dir; do
    [ -z "$cif" ] && continue
    name=$(basename "$cif" .cif)
    mkdir -p "$result_dir"

    # Phase 1: compute_properties
    if [ ! -f "$result_dir/cohesive_energy.txt" ]; then
        if atkpython "$COMPUTE_SCRIPT" "$cif" > "$result_dir/compute.log" 2>&1; then
            echo "[W$WORKER_ID] P1 OK: $name"
        else
            echo "[W$WORKER_ID] P1 FAIL: $name"
            FAILED=$((FAILED + 1))
            continue
        fi
    fi

    # Phase 2a: compute_rho_lambda
    if [ ! -f "$result_dir/rho_lambda.txt" ]; then
        if [ -f "$result_dir/results.hdf5" ]; then
            if atkpython "$RHO_LAMBDA_SCRIPT" "$result_dir/results.hdf5" > "$result_dir/rho_lambda_run.log" 2>&1; then
                echo "[W$WORKER_ID] P2 OK: $name"
                SUCCESS=$((SUCCESS + 1))
            else
                echo "[W$WORKER_ID] P2 FAIL: $name"
                FAILED=$((FAILED + 1))
            fi
        else
            echo "[W$WORKER_ID] NO HDF5: $name"
            FAILED=$((FAILED + 1))
        fi
    else
        SUCCESS=$((SUCCESS + 1))
    fi
done < "$CHUNK_FILE"

echo "[W$WORKER_ID] DONE: success=$SUCCESS failed=$FAILED"
WORKER_EOF
chmod +x "$WORKER_SCRIPT"

# Launch workers
echo ""
echo "Launching $N_PARALLEL workers..."
PIDS=()
for i in $(seq 0 $((N_PARALLEL - 1))); do
    chunk_file="$LOG_DIR/chunk_$(printf '%02d' $i)"
    if [ -f "$chunk_file" ] && [ -s "$chunk_file" ]; then
        bash "$WORKER_SCRIPT" "$chunk_file" "$i" "$COMPUTE_SCRIPT" "$RHO_LAMBDA_SCRIPT" \
            > "$LOG_DIR/worker_${i}.log" 2>&1 &
        PIDS+=($!)
        chunk_size=$(wc -l < "$chunk_file")
        echo "  Worker $i: PID $!, $chunk_size structures"
    fi
done

echo ""
echo "All workers launched. Waiting for completion..."
echo "  Monitor: tail -f $LOG_DIR/worker_*.log"
echo ""

# Wait for all workers
OVERALL_EXIT=0
for pid in "${PIDS[@]}"; do
    wait $pid || OVERALL_EXIT=1
done

echo ""
echo "=============================================="
echo "  All workers finished"
echo "=============================================="

# Summary
DONE=0
TOTAL_POSSIBLE=0
for combo_dir in "$SWEEP_DIR"/ecoh_*_rho_*/; do
    eval_dir="$combo_dir/evaluation"
    candidates_dir="$eval_dir/candidates"
    results_dir="$eval_dir/results"
    [ -d "$candidates_dir" ] || continue
    for cif in "$candidates_dir"/*.cif; do
        [ -f "$cif" ] || continue
        name=$(basename "$cif" .cif)
        TOTAL_POSSIBLE=$((TOTAL_POSSIBLE + 1))
        [ -f "$results_dir/$name/rho_lambda.txt" ] && DONE=$((DONE + 1))
    done
done
echo "  Structures with rho_lambda: $DONE / $TOTAL_POSSIBLE"

exit $OVERALL_EXIT
