"""Analyze generated structures vs real TSM dataset."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

EXCLUDED = {
    "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa",
    "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md",
    "No", "Lr", "Ar", "Xe",
}

def load_generated(path):
    from ase.io import read as ase_read
    adaptor = AseAtomsAdaptor()
    atoms_list = ase_read(path, index=":")
    structs = []
    for a in atoms_list:
        try:
            structs.append(adaptor.get_structure(a))
        except Exception:
            pass
    return structs

def load_tsm(path, max_atoms=20):
    with gzip.open(path, "rt") as f:
        df = pd.read_json(f)
    structs = []
    for _, row in df.iterrows():
        s = Structure.from_dict(row["structure"])
        elems = {str(sp) for sp in s.composition.elements}
        if elems & EXCLUDED:
            continue
        if s.num_sites > max_atoms:
            continue
        structs.append(s)
    return structs

def elem_counts(structs):
    c = Counter()
    for s in structs:
        for sp in s.composition.elements:
            c[str(sp)] += 1
    return c

def crystal_systems(structs):
    out = []
    for s in structs:
        try:
            sga = SpacegroupAnalyzer(s, symprec=0.1)
            out.append(sga.get_crystal_system())
        except Exception:
            out.append("unknown")
    return out

def uniqueness(structs):
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    unique = []
    for s in structs:
        dup = False
        for u in unique:
            try:
                if matcher.fit(s, u):
                    dup = True
                    break
            except Exception:
                pass
        if not dup:
            unique.append(s)
    return len(unique)/len(structs) if structs else 0, len(unique)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", required=True)
    parser.add_argument("--tsm-path",
        default=str(Path(__file__).resolve().parents[2] / "topoconnect_candidates_phase1.json.gz"))
    parser.add_argument("--output-dir", default="outputs/tsm_only_analysis")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading generated structures...")
    gen = load_generated(args.generated)
    print(f"  {len(gen)} generated structures")

    print("Loading real TSMs...")
    tsm = load_tsm(args.tsm_path)
    print(f"  {len(tsm)} real TSM structures")

    n = len(gen)
    vs = sum(1 for s in gen if s.volume > 0 and s.num_sites > 0)
    vc = sum(1 for s in gen if s.composition.num_atoms > 0 and len(s.composition.elements) > 0)
    print(f"\nStructural validity: {vs}/{n} ({vs/n:.3f})")
    print(f"Composition validity: {vc}/{n} ({vc/n:.3f})")

    print("\nComputing uniqueness...")
    fu, nu = uniqueness(gen)
    print(f"Unique: {nu}/{n} ({fu:.3f})")

    gn = [s.num_sites for s in gen]
    tn = [s.num_sites for s in tsm]
    print(f"\nAtom counts - Gen: mean={np.mean(gn):.1f} med={np.median(gn):.0f} [{min(gn)},{max(gn)}]")
    print(f"Atom counts - TSM: mean={np.mean(tn):.1f} med={np.median(tn):.0f} [{min(tn)},{max(tn)}]")

    # Plot 1: Atom counts
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = range(1, max(max(gn), max(tn)) + 2)
    ax.hist(tn, bins=bins, alpha=0.6, label=f"Real TSMs (n={len(tn)})", density=True, color="steelblue")
    ax.hist(gn, bins=bins, alpha=0.6, label=f"Generated (n={len(gn)})", density=True, color="coral")
    ax.set_xlabel("Atoms per unit cell"); ax.set_ylabel("Density")
    ax.set_title("Atom Count Distribution"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(out/"atom_count_dist.png", dpi=150, bbox_inches="tight")

    # Plot 2: Elements
    ge = elem_counts(gen); te = elem_counts(tsm)
    elems = sorted(set(ge)|set(te), key=lambda e: te.get(e,0), reverse=True)[:30]
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(elems)); w = 0.35
    ax.bar(x-w/2, [te.get(e,0)/len(tsm) for e in elems], w, label="Real TSMs", color="steelblue", alpha=0.8)
    ax.bar(x+w/2, [ge.get(e,0)/len(gen) for e in elems], w, label="Generated", color="coral", alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(elems, rotation=45, ha="right")
    ax.set_ylabel("Fraction containing element")
    ax.set_title("Element Frequency (Top 30)"); ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(out/"element_freq.png", dpi=150, bbox_inches="tight")

    # Plot 3: Crystal systems
    gc = crystal_systems(gen); tc = crystal_systems(tsm)
    sys_all = sorted(set(gc)|set(tc))
    gcc = Counter(gc); tcc = Counter(tc)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(sys_all)); w = 0.35
    ax.bar(x-w/2, [tcc.get(s,0)/len(tc) for s in sys_all], w, label="Real TSMs", color="steelblue", alpha=0.8)
    ax.bar(x+w/2, [gcc.get(s,0)/len(gc) for s in sys_all], w, label="Generated", color="coral", alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(sys_all, rotation=30, ha="right")
    ax.set_ylabel("Fraction"); ax.set_title("Crystal System Distribution")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(out/"crystal_system_dist.png", dpi=150, bbox_inches="tight")

    # Plot 4: Volume/density
    gv = [s.volume/s.num_sites for s in gen]; tv = [s.volume/s.num_sites for s in tsm]
    gd = [s.num_sites/s.volume for s in gen]; td = [s.num_sites/s.volume for s in tsm]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(tv, bins=50, alpha=0.6, label="Real TSMs", density=True, color="steelblue")
    axes[0].hist(gv, bins=50, alpha=0.6, label="Generated", density=True, color="coral")
    axes[0].set_xlabel("Volume/atom (A^3)"); axes[0].set_title("Volume per Atom"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].hist(td, bins=50, alpha=0.6, label="Real TSMs", density=True, color="steelblue")
    axes[1].hist(gd, bins=50, alpha=0.6, label="Generated", density=True, color="coral")
    axes[1].set_xlabel("Atoms/A^3"); axes[1].set_title("Atomic Density"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle("Lattice Statistics", fontsize=13, fontweight="bold"); fig.tight_layout()
    fig.savefig(out/"lattice_stats.png", dpi=150, bbox_inches="tight")

    summary = {"n_generated": n, "n_real_tsm": len(tsm),
               "structural_validity": vs/n, "composition_validity": vc/n,
               "uniqueness": fu, "n_unique": nu,
               "gen_mean_natoms": float(np.mean(gn)), "tsm_mean_natoms": float(np.mean(tn)),
               "gen_mean_vol_per_atom": float(np.mean(gv)), "tsm_mean_vol_per_atom": float(np.mean(tv))}
    with open(out/"summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{'='*50}\nSUMMARY\n{'='*50}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
