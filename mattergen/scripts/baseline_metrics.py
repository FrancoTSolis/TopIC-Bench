#!/usr/bin/env python3
"""Structural-quality metrics for a generated baseline (validity/uniqueness/novelty).

Scores an .extxyz of generated structures with the SAME definitions used by the
non-generative floors (baseline_random.py), so B2/B3 (generative) are directly
comparable to B0/B1 and B4 in the benchmark:

  * validity   -- fraction of structures that are geometrically reasonable
                  (no interatomic distance below 0.7 A)
  * uniqueness -- fraction of distinct (reduced formula, space group) among valid
  * novelty    -- fraction of valid structures whose (reduced formula, space
                  group) is absent from the TSM reference set

Usage:
    python scripts/baseline_metrics.py --input outputs/baselines/B2_prior/generated_crystals.extxyz \
        --name B2_prior --out outputs/baselines/B2_prior
"""
import argparse
import json
from pathlib import Path

# reuse the reference set + validity definition from the B0 sampler
from baseline_random import load_reference, is_valid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="generated_crystals.extxyz")
    ap.add_argument("--name", required=True, help="baseline id, e.g. B2_prior")
    ap.add_argument("--out", required=True, help="output directory for metrics.json")
    args = ap.parse_args()

    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    ref_pairs, _, _ = load_reference()
    atoms = ase.io.read(args.input, index=":")
    n_total = len(atoms)

    n_valid, seen, n_novel = 0, set(), 0
    for a in atoms:
        s = AseAtomsAdaptor.get_structure(a)
        if not is_valid(s):
            continue
        n_valid += 1
        try:
            reduced = s.composition.reduced_formula
            sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
        except Exception:
            reduced, sg = s.composition.formula, 1
        key = (reduced, sg)
        seen.add(key)
        if key not in ref_pairs:
            n_novel += 1

    metrics = {
        "baseline": args.name,
        "n_generated": n_total,
        "validity_pct": round(100.0 * n_valid / max(n_total, 1), 1),
        "uniqueness_pct": round(100.0 * len(seen) / max(n_valid, 1), 1),
        "novelty_pct": round(100.0 * n_novel / max(n_valid, 1), 1),
        "note": "DFT properties via shared evaluate_generated.py + run_baselines_dft.sh",
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
