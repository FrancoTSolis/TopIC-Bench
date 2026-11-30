#!/usr/bin/env python3
"""Topological and thermodynamic quality of each benchmark method's generated crystals.

Joins, per method, the TSM generation ratio (tsm_generation_ratio.py), the S.U.N. evaluation
against the MP+Alexandria reference (prepare_sun_archive.py + start_sun_archive.sh) and the
DFT labels, and reports: estimated TSM fraction and exact known-TSM matches; fractions stable
(E_hull <= 0.1 eV/atom), novel against MP+Alexandria, and S.U.N.; and the number of
candidates that are S.U.N. and below copper at once.

Usage: python scripts/benchmark_quality_table.py --method M0:outputs/tsm_generation_ratio/M0:outputs/benchmark_stability/M0 \
           ... --out outputs/benchmark_quality_table.json
       (the middle field is the prefix of <prefix>_summary.json and <prefix>_per_structure.csv)
"""
import argparse
import csv
import json
from pathlib import Path

CU, NONMETAL = 6.7e-16, 1e-10
MATTERGEN_ROOT = Path(__file__).resolve().parent.parent


def resolve(path):
    p = Path(path)
    return str((p if p.is_absolute() else MATTERGEN_ROOT / p).resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", action="append", required=True, help="name:tsm_prefix:sun_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    table = {}
    for spec in args.method:
        name, tsm_prefix, sun_dir = spec.split(":")
        tsm = json.load(open(f"{tsm_prefix}_summary.json"))
        sun_dir = Path(sun_dir)
        metrics_path = sun_dir / "sun_evaluation" / "metrics.json"
        if not metrics_path.exists():
            metrics_path = sun_dir / "metrics.json"
        m = {k: v["value"] for k, v in json.load(open(metrics_path)).items()}
        index = {int(r["index"]): resolve(r["cif_path"]) for r in csv.DictReader(open(sun_dir / "index.csv"))}
        sun = {index[int(r["index"])]: r["novel_unique_stable"] == "True"
               for r in csv.DictReader(open(sun_dir / "per_structure_metrics.csv"))}
        n_sun_subcu = 0
        for r in csv.DictReader(open(f"{tsm_prefix}_per_structure.csv")):
            if r["valid"] != "1" or not r["ecoh"] or not r["rho"] or r["formula"] == "C":
                continue
            rho = float(r["rho"])
            if 0 < rho < CU and sun.get(resolve(r["cif"]), False):
                n_sun_subcu += 1
        table[name] = {
            "n_valid": tsm["all"]["n"],
            "tsm_pct": 100 * tsm["all"]["tsm_fraction_estimate"],
            "known_tsm_pct": 100 * tsm["all"]["known_tsm_fraction"],
            "tsm_subcu_pct": 100 * tsm["sub_cu"]["tsm_fraction_estimate"] if tsm["sub_cu"]["n"] else None,
            "n_subcu": tsm["sub_cu"]["n"],
            "stable_pct": 100 * m["frac_stable_structures"],
            "novel_mp_alex_pct": 100 * m["frac_novel_structures"],
            "sun_pct": 100 * m["frac_novel_unique_stable_structures"],
            "n_sun_and_subcu": n_sun_subcu,
        }
        t = table[name]
        print(f"{name:10s} valid {t['n_valid']:5d} | TSM {t['tsm_pct']:5.1f}% (known {t['known_tsm_pct']:4.1f}%) | "
              f"stable {t['stable_pct']:5.1f}% novel {t['novel_mp_alex_pct']:5.1f}% S.U.N. {t['sun_pct']:5.1f}% | "
              f"sub-Cu {t['n_subcu']:4d} (TSM {t['tsm_subcu_pct'] if t['tsm_subcu_pct'] is None else round(t['tsm_subcu_pct'], 1)}%) "
              f"S.U.N.+sub-Cu {t['n_sun_and_subcu']}")
    json.dump(table, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
