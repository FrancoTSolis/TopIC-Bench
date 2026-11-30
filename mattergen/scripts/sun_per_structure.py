#!/usr/bin/env python3
"""One row per structure from the detailed S.U.N. evaluation of evaluate_sun_archive.sh.

Writes <run_dir>/per_structure_metrics.csv with the columns of the composable-guidance
sweep (followup_20261118/ehull_sweep): energy above hull, novelty against the MP+Alexandria
reference, uniqueness, stability (within 0.1 eV/atom), S.U.N., and the RMSD between the
submitted and the MatterSim-relaxed structure.

Usage: python scripts/sun_per_structure.py outputs/benchmark_stability/M2
"""
import csv
import json
import sys
from pathlib import Path


def main():
    run = Path(sys.argv[1])
    path = run / "sun_evaluation" / "detailed_metrics.json"
    d = json.load(open(path if path.exists() else run / "detailed_metrics.json"))
    n = len(d["energy_above_hull_per_atom"])
    cols = ["energy_above_hull_per_atom", "is_novel", "is_unique", "stable", "novel_unique_stable",
            "rmsd_from_relaxation"]
    with open(run / "per_structure_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["index"])
        for i in range(n):
            w.writerow([d[c][i] for c in cols] + [i])
    print(f"{n} rows -> {run / 'per_structure_metrics.csv'}")


if __name__ == "__main__":
    main()
