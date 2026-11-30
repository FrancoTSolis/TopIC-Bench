#!/usr/bin/env python3
"""Re-score training-set novelty of the M4 sweep with the baseline_metrics.py definitions.

Novelty is a (reduced formula, space group at symprec 0.1) pair absent from the TSM
training reference of baseline_random.load_reference(). The as-generated structures
give the Table-4 style validity/uniqueness/novelty; the relaxed DFT-evaluated
structures of the frozen Pareto analysis give novelty of the metallic, sub-Cu and
Pareto subsets.

Usage:
    python scripts/recheck_novelty.py --sweep_dir outputs/pareto_sweep \
        --entries_json outputs/pareto_sweep/pareto_front.json --out outputs/novelty_recheck/M4.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_random import is_valid, load_reference  # noqa: E402

CU, RU, NONMETAL = 6.7e-16, 5.1e-16, 1e-10


def key(structure):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    try:
        return structure.composition.reduced_formula, SpacegroupAnalyzer(structure, symprec=0.1).get_space_group_number()
    except Exception:
        return structure.composition.formula, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep_dir", required=True)
    ap.add_argument("--entries_json", help="DFT entries of the relaxed structures (optional)")
    ap.add_argument("--pareto", nargs="*", default=["PdB2", "OsC", "ReIr2", "Re11Ir5"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import ase.io
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    ref_pairs, _, _ = load_reference()
    ref_formulas = {f for f, _ in ref_pairs}

    keys = []
    n_total = 0
    for path in sorted(Path(args.sweep_dir).glob("ecoh_*_rho_*/generated_crystals.extxyz")):
        for atoms in ase.io.read(path, index=":"):
            n_total += 1
            s = AseAtomsAdaptor.get_structure(atoms)
            if is_valid(s):
                keys.append(key(s))
    generated = {
        "n_generated": n_total,
        "validity_pct": round(100 * len(keys) / n_total, 1),
        "uniqueness_pct": round(100 * len(set(keys)) / len(keys), 1),
        "novelty_pct": round(100 * sum(k not in ref_pairs for k in keys) / len(keys), 1),
        "new_formula_pct": round(100 * sum(k[0] not in ref_formulas for k in keys) / len(keys), 1),
    }
    if not args.entries_json:
        out = {"generated": generated, "reference_pairs": len(ref_pairs)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        return

    entries = json.loads(Path(args.entries_json).read_text())
    entries = entries.get("all_results", entries) if isinstance(entries, dict) else entries
    root = Path(args.entries_json).resolve().parents[2]
    rows = []
    for e in entries:
        rho, ecoh = e.get("dft_rho0_lambda"), e.get("dft_cohesive_energy")
        if rho is None or ecoh is None:
            continue
        path = Path(e["cif_file"])
        path = path if path.is_absolute() else root / path
        s = Structure.from_file(path)
        k = key(s)
        rows.append({"formula": k[0], "sg": k[1], "rho": rho, "ecoh": ecoh,
                     "in_train_pair": k in ref_pairs, "in_train_formula": k[0] in ref_formulas})

    def summarize(sel):
        n = len(sel)
        return {"n": n,
                "novel_pair": sum(not r["in_train_pair"] for r in sel),
                "novel_pair_pct": round(100 * sum(not r["in_train_pair"] for r in sel) / max(n, 1), 1),
                "new_formula": sum(not r["in_train_formula"] for r in sel),
                "unique_pairs": len({(r["formula"], r["sg"]) for r in sel}),
                "unique_pairs_novel": len({(r["formula"], r["sg"]) for r in sel if not r["in_train_pair"]})}

    metallic = [r for r in rows if 0 < r["rho"] < NONMETAL and r["formula"] != "C"]
    sub_cu = [r for r in metallic if r["rho"] < CU]
    sub_ru = [r for r in metallic if r["rho"] < RU]
    pareto = {f: sorted({(r["sg"], r["in_train_pair"], r["in_train_formula"]) for r in sub_cu if r["formula"] == f})
              for f in args.pareto}
    in_train_sub_cu = sorted({(r["formula"], r["sg"]) for r in sub_cu if r["in_train_pair"]})
    out = {"generated": generated, "metallic": summarize(metallic), "sub_cu": summarize(sub_cu),
           "sub_ru": summarize(sub_ru), "pareto": pareto, "sub_cu_in_train_pairs": in_train_sub_cu,
           "reference_pairs": len(ref_pairs)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
