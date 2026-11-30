"""Classify generated structures for topological semimetal likelihood.

Uses two approaches:
1. Space-group matching: checks if generated structures have space groups
   known to host TSMs, weighted by how common each SG is among real TSMs.
2. Composition-SG matching: checks if (reduced_formula, space_group) pairs
   exist among known TSMs in the dataset.
3. Symmetry indicator proxy: checks necessary (not sufficient) symmetry
   conditions for topological semimetals based on TQC theory.

TSMs require specific symmetry-enforced band crossings. The necessary
condition is that the space group must support such crossings. Space groups
with enforced semimetallicity include those with non-symmorphic symmetries
or high-order rotation axes at high-symmetry points.
"""
import argparse, gzip, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from ase.io import read as ase_read

EXCLUDED = {
    "Tc","Pm","Po","At","Rn","Fr","Ra","Ac","Th","Pa",
    "U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Ar","Xe",
}

# Space groups that can enforce semimetallicity (from TQC theory).
# These SGs have high-symmetry points where band crossings are enforced.
# Source: Bradlyn et al., Nature 547, 298 (2017); Vergniory et al., Science 376, (2022)
ESFD_CAPABLE_SGS = {
    # Cubic SGs with enforced Fermi degeneracies
    198, 199, 205, 212, 213, 214, 220,
    # Hexagonal/trigonal SGs commonly hosting TSMs
    152, 154, 169, 170, 178, 179, 191, 193, 194,
    # Other SGs frequently appearing in TSM databases
    62, 63, 127, 129, 139, 140, 189, 186, 221, 225, 227, 216, 223, 166, 167,
}

def load_extxyz(path):
    adaptor = AseAtomsAdaptor()
    atoms_list = ase_read(str(path), index=":")
    return [adaptor.get_structure(a) for a in atoms_list]

def load_tsm_catalog(path, max_atoms=20):
    """Build catalog of (reduced_formula, space_group) -> count from real TSMs."""
    with gzip.open(path, "rt") as f:
        df = pd.read_json(f)
    
    catalog = defaultdict(int)
    sg_counter = Counter()
    formula_counter = Counter()
    
    for _, row in df.iterrows():
        s = Structure.from_dict(row["structure"])
        elems = {str(sp) for sp in s.composition.elements}
        if elems & EXCLUDED:
            continue
        if s.num_sites > max_atoms:
            continue
        try:
            sga = SpacegroupAnalyzer(s, symprec=0.1)
            sg = sga.get_space_group_number()
        except:
            sg = 0
        formula = s.composition.reduced_formula
        catalog[(formula, sg)] += 1
        sg_counter[sg] += 1
        formula_counter[formula] += 1
    
    return catalog, sg_counter, formula_counter

def classify(structs, tsm_catalog, tsm_sg_counter, tsm_formula_counter, n_tsm_total):
    """Classify each structure with multiple TSM indicators."""
    results = []
    for s in structs:
        try:
            sga = SpacegroupAnalyzer(s, symprec=0.1)
            sg = sga.get_space_group_number()
            sg_symbol = sga.get_space_group_symbol()
            crys = sga.get_crystal_system()
        except:
            sg = 0; sg_symbol = "?"; crys = "unknown"
        
        formula = s.composition.reduced_formula
        n_elem = len(s.composition.elements)
        
        # Indicator 1: SG match - is this SG common among TSMs?
        sg_tsm_freq = tsm_sg_counter.get(sg, 0) / n_tsm_total if n_tsm_total > 0 else 0
        sg_in_tsm = sg in tsm_sg_counter
        
        # Indicator 2: Exact (formula, SG) match with known TSMs
        exact_match = (formula, sg) in tsm_catalog
        exact_count = tsm_catalog.get((formula, sg), 0)
        
        # Indicator 3: Formula exists in TSMs (any SG)
        formula_match = formula in tsm_formula_counter
        
        # Indicator 4: SG capable of enforcing semimetallicity (from TQC)
        sg_capable = sg in ESFD_CAPABLE_SGS
        
        # Combined score
        score = 0
        if sg_in_tsm: score += 1
        if sg_capable: score += 1
        if formula_match: score += 1
        if exact_match: score += 2  # strong signal
        
        results.append({
            "formula": formula,
            "space_group": sg,
            "sg_symbol": sg_symbol,
            "crystal_system": crys,
            "n_elements": n_elem,
            "n_atoms": s.num_sites,
            "sg_in_tsm_db": sg_in_tsm,
            "sg_tsm_frequency": round(sg_tsm_freq, 4),
            "sg_enforced_sm_capable": sg_capable,
            "formula_in_tsm_db": formula_match,
            "exact_match_tsm": exact_match,
            "exact_match_count": exact_count,
            "tsm_likelihood_score": score,
        })
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", required=True)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--tsm-path", required=True)
    parser.add_argument("--output-dir", default="outputs/topological_classification")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Building TSM catalog...")
    catalog, sg_counter, formula_counter = load_tsm_catalog(args.tsm_path)
    n_tsm = sum(sg_counter.values())
    print(f"  {n_tsm} TSMs, {len(catalog)} unique (formula, SG) pairs")
    print(f"  {len(sg_counter)} unique space groups, {len(formula_counter)} unique formulas")

    print("\nClassifying generated structures (Run B)...")
    gen = load_extxyz(args.generated)
    gen_results = classify(gen, catalog, sg_counter, formula_counter, n_tsm)

    if args.baseline:
        print("Classifying baseline structures...")
        base = load_extxyz(args.baseline)
        base_results = classify(base, catalog, sg_counter, formula_counter, n_tsm)
    else:
        base_results = None

    # Summary
    def summarize(results, label):
        n = len(results)
        n_sg_match = sum(1 for r in results if r["sg_in_tsm_db"])
        n_sg_capable = sum(1 for r in results if r["sg_enforced_sm_capable"])
        n_formula = sum(1 for r in results if r["formula_in_tsm_db"])
        n_exact = sum(1 for r in results if r["exact_match_tsm"])
        n_high = sum(1 for r in results if r["tsm_likelihood_score"] >= 3)
        n_med = sum(1 for r in results if 1 <= r["tsm_likelihood_score"] < 3)
        n_low = sum(1 for r in results if r["tsm_likelihood_score"] == 0)
        
        print(f"\n{'='*55}")
        print(f"  {label} ({n} structures)")
        print(f"{'='*55}")
        print(f"  SG found in TSM database:          {n_sg_match:>4}/{n} ({n_sg_match/n*100:.1f}%)")
        print(f"  SG capable of enforced SM (TQC):    {n_sg_capable:>4}/{n} ({n_sg_capable/n*100:.1f}%)")
        print(f"  Formula found in TSM database:      {n_formula:>4}/{n} ({n_formula/n*100:.1f}%)")
        print(f"  Exact (formula, SG) match:          {n_exact:>4}/{n} ({n_exact/n*100:.1f}%)")
        print(f"  ---")
        print(f"  High TSM likelihood (score>=3):     {n_high:>4}/{n} ({n_high/n*100:.1f}%)")
        print(f"  Medium TSM likelihood (score 1-2):  {n_med:>4}/{n} ({n_med/n*100:.1f}%)")
        print(f"  Low TSM likelihood (score 0):       {n_low:>4}/{n} ({n_low/n*100:.1f}%)")
        
        return {
            "n": n,
            "sg_in_tsm_db": n_sg_match,
            "sg_enforced_sm_capable": n_sg_capable,
            "formula_in_tsm_db": n_formula,
            "exact_formula_sg_match": n_exact,
            "high_likelihood": n_high,
            "medium_likelihood": n_med,
            "low_likelihood": n_low,
        }

    gen_summary = summarize(gen_results, "Run B (TSM-only)")
    
    if base_results:
        base_summary = summarize(base_results, "Baseline MatterGen")
    else:
        base_summary = None

    # Print exact matches
    exact = [r for r in gen_results if r["exact_match_tsm"]]
    if exact:
        print(f"\n--- Exact TSM matches from Run B ---")
        for r in exact:
            print(f"  {r['formula']} (SG {r['space_group']} {r['sg_symbol']}, {r['crystal_system']}, {r['n_atoms']} atoms)")

    # Save detailed results
    with open(out / "run_b_detailed.json", "w") as f:
        json.dump(gen_results, f, indent=2)
    
    summary = {"run_b": gen_summary}
    if base_summary:
        summary["baseline"] = base_summary
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to {out}")

if __name__ == "__main__":
    main()
