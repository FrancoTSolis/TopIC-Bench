"""Rigorous structure matching of generated crystals against known TSMs.

Uses pymatgen's StructureMatcher with two tolerance levels:
1. Strict (collaborator's protocol): ltol=0.4, stol=0.4, angle_tol=8
2. MatterGen default: ltol=0.3, stol=0.3, angle_tol=5

For each generated structure, we first filter the TSM database to candidates
with the same reduced formula, then run StructureMatcher.fit() against each.
"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read as ase_read
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

EXCLUDED = {
    "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa",
    "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Ar", "Xe",
}


def build_tsm_index(tsm_path, max_atoms=20):
    """Build a dict: reduced_formula -> list of pymatgen Structures."""
    with gzip.open(tsm_path, "rt") as f:
        df = pd.read_json(f)

    index = defaultdict(list)
    for _, row in df.iterrows():
        s = Structure.from_dict(row["structure"])
        elems = {str(sp) for sp in s.composition.elements}
        if elems & EXCLUDED:
            continue
        if s.num_sites > max_atoms:
            continue
        formula = s.composition.reduced_formula
        index[formula].append(s)

    print(f"TSM index: {len(index)} unique formulas, "
          f"{sum(len(v) for v in index.values())} structures")
    return index


def load_generated(path):
    adaptor = AseAtomsAdaptor()
    atoms_list = ase_read(str(path), index=":")
    structures = []
    for a in atoms_list:
        structures.append(adaptor.get_structure(a))
    return structures


def match_structures(generated, tsm_index, label=""):
    matcher_strict = StructureMatcher(
        ltol=0.4, stol=0.4, angle_tol=8,
        primitive_cell=True, scale=True,
        attempt_supercell=True, allow_subset=False,
        comparator=None, supercell_size="num_sites",
    )
    matcher_default = StructureMatcher(
        ltol=0.3, stol=0.3, angle_tol=5,
        primitive_cell=True, scale=True,
        attempt_supercell=True, allow_subset=False,
        comparator=None, supercell_size="num_sites",
    )

    results = []
    n_strict = 0
    n_default = 0

    for i, gen_struct in enumerate(generated):
        formula = gen_struct.composition.reduced_formula
        try:
            sga = SpacegroupAnalyzer(gen_struct, symprec=0.1)
            sg = sga.get_space_group_number()
            sg_sym = sga.get_space_group_symbol()
        except Exception:
            sg = 0
            sg_sym = "?"

        candidates = tsm_index.get(formula, [])
        matched_strict = False
        matched_default = False

        for tsm_struct in candidates:
            try:
                if matcher_strict.fit(gen_struct, tsm_struct):
                    matched_strict = True
                    matched_default = True
                    break
            except Exception:
                pass

        if not matched_strict and candidates:
            for tsm_struct in candidates:
                try:
                    if matcher_default.fit(gen_struct, tsm_struct):
                        matched_default = True
                        break
                except Exception:
                    pass

        if matched_strict:
            n_strict += 1
        if matched_default:
            n_default += 1

        results.append({
            "index": i,
            "formula": formula,
            "space_group": sg,
            "sg_symbol": sg_sym,
            "n_atoms": gen_struct.num_sites,
            "n_candidates": len(candidates),
            "match_strict": matched_strict,
            "match_default": matched_default,
        })

        if (i + 1) % 16 == 0:
            print(f"  [{label}] {i+1}/{len(generated)}: "
                  f"strict={n_strict}, default={n_default}")

    print(f"\n  [{label}] Final: {len(generated)} structures")
    print(f"    Strict match (ltol=0.4, stol=0.4, angle=8): "
          f"{n_strict}/{len(generated)} ({100*n_strict/len(generated):.1f}%)")
    print(f"    Default match (ltol=0.3, stol=0.3, angle=5): "
          f"{n_default}/{len(generated)} ({100*n_default/len(generated):.1f}%)")

    return results, {"strict": n_strict, "default": n_default, "total": len(generated)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsm-path", required=True)
    parser.add_argument("--run-b", default=None)
    parser.add_argument("--run-a", default=None)
    parser.add_argument("--run-c", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--output-dir", default="outputs/structure_matching")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Building TSM structure index...")
    tsm_index = build_tsm_index(args.tsm_path)

    summary = {}

    runs = [
        ("baseline", args.baseline),
        ("run_a", args.run_a),
        ("run_b", args.run_b),
        ("run_c", args.run_c),
    ]

    for name, path in runs:
        if path is None or not Path(path).exists():
            print(f"\nSkipping {name} (not provided or not found)")
            continue

        print(f"\n{'='*50}")
        print(f"  {name}")
        print(f"{'='*50}")
        gen = load_generated(path)
        results, stats = match_structures(gen, tsm_index, label=name)

        with open(out / f"{name}_detailed.json", "w") as f:
            json.dump(results, f, indent=2)
        summary[name] = stats

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*50}")
    print("  Summary")
    print(f"{'='*50}")
    for name, stats in summary.items():
        n = stats["total"]
        print(f"  {name:>10}: strict={stats['strict']}/{n} "
              f"({100*stats['strict']/n:.1f}%), "
              f"default={stats['default']}/{n} "
              f"({100*stats['default']/n:.1f}%)")

    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
