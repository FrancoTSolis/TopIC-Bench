"""Compare generated structures from Run B vs original MatterGen vs real TSMs.

Produces:
1. Combined train/val loss plot with smoothing
2. Three-way distribution comparisons (space groups, elements, atom counts, n_elements)
3. TSM-specific analysis (MAT_TYPE, TQC_TYPE, space group signature)
"""
import argparse, gzip, json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

SG_NAMES = {
    194:"P6_3/mmc", 221:"Pm-3m", 62:"Pnma", 225:"Fm-3m", 227:"Fd-3m",
    129:"P4/nmm", 63:"Cmcm", 127:"P4/mbm", 193:"P6_3/mcm", 189:"P-62m",
    191:"P6/mmm", 186:"P6_3mc", 139:"I4/mmm", 140:"I4/mcm", 216:"F-43m",
    223:"Pm-3n", 123:"P4/mmm", 166:"R-3m", 167:"R-3c", 12:"C2/m",
}

def load_extxyz(path):
    adaptor = AseAtomsAdaptor()
    atoms_list = ase_read(str(path), index=":")
    return [adaptor.get_structure(a) for a in atoms_list]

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
    return structs, df

def get_sg_numbers(structs):
    sgs = []
    for s in structs:
        try:
            sga = SpacegroupAnalyzer(s, symprec=0.1)
            sgs.append(sga.get_space_group_number())
        except:
            sgs.append(0)
    return sgs

def get_n_elements(structs):
    return [len(s.composition.elements) for s in structs]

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
        except:
            out.append("unknown")
    return out

def smooth(y, window=15):
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    padded = np.pad(y, (window//2, window//2), mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(y)]

def plot_training_val(metrics_csv, output_path):
    """Clean combined train+val loss on same axes with smoothing."""
    df = pd.read_csv(metrics_csv)
    train = df.dropna(subset=["loss_train_epoch"]).copy()
    val = df.dropna(subset=["loss_val"]).copy()
    train["ep"] = train["epoch"] - train["epoch"].min()
    val["ep"] = val["epoch"] - val["epoch"].min()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: total loss
    ax = axes[0]
    raw_t = train["loss_train_epoch"].values
    raw_v = val["loss_val"].values
    ax.plot(train["ep"], raw_t, alpha=0.2, color="C0", linewidth=0.8)
    ax.plot(train["ep"], smooth(raw_t, 15), color="C0", linewidth=2, label="Train loss (smoothed)")
    ax.plot(val["ep"], raw_v, "o", alpha=0.35, color="C1", markersize=3)
    ax.plot(val["ep"], smooth(raw_v, 5), color="C1", linewidth=2, label="Val loss (smoothed)")
    ax.axvline(x=90, color="gray", linestyle="--", alpha=0.5, label="Best checkpoint (ep 90)")
    ax.set_xlabel("Epoch (relative)", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Total Denoising Loss", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(-5, 305)

    # Right: component losses
    ax = axes[1]
    for col, label, color in [
        ("pos_train_epoch", "Position", "C0"),
        ("cell_train_epoch", "Cell/Lattice", "C2"),
        ("atomic_numbers_train_epoch", "Atomic Numbers", "C3"),
    ]:
        vals = train[col].values
        ax.plot(train["ep"], smooth(vals, 15), linewidth=2, label=label, color=color)
        ax.plot(train["ep"], vals, alpha=0.15, linewidth=0.6, color=color)
    ax.set_xlabel("Epoch (relative)", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Component Losses (Train)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(-5, 305)

    fig.suptitle("Run B (TSM-only): Training Progress over 300 Epochs", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    print(f"Saved: {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-b", required=True, help="Run B extxyz")
    parser.add_argument("--baseline", required=True, help="Baseline extxyz")
    parser.add_argument("--tsm-path", required=True)
    parser.add_argument("--metrics-csv", required=True, help="Run B metrics.csv")
    parser.add_argument("--alex-train-csv", default=None, help="Alex-MP-20 train.csv for training set distribution")
    parser.add_argument("--output-dir", default="outputs/comparison")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- Plot 1: Training curves ---
    print("=== Plotting training curves ===")
    plot_training_val(args.metrics_csv, str(out / "run_b_loss.png"))

    # --- Load structures ---
    print("\n=== Loading structures ===")
    run_b = load_extxyz(args.run_b)
    baseline = load_extxyz(args.baseline)
    tsm, tsm_df = load_tsm(args.tsm_path)
    print(f"  Run B: {len(run_b)}, Baseline: {len(baseline)}, Real TSMs: {len(tsm)}")

    labels = ["Real TSMs", "Baseline MatterGen", "Run B (TSM-only)"]
    colors = ["steelblue", "gray", "coral"]
    struct_sets = [tsm, baseline, run_b]

    # --- Atom count ---
    print("=== Atom count ===")
    fig, ax = plt.subplots(figsize=(8, 5))
    for structs, label, color in zip(struct_sets, labels, colors):
        natoms = [s.num_sites for s in structs]
        ax.hist(natoms, bins=range(1, 22), alpha=0.55, label=f"{label} (n={len(structs)})",
                density=True, color=color, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Atoms per unit cell", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Atom Count Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "atom_count.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {out / 'atom_count.png'}")

    # --- Number of elements per compound ---
    print("=== N elements ===")
    fig, ax = plt.subplots(figsize=(7, 5))
    for structs, label, color in zip(struct_sets, labels, colors):
        ne = get_n_elements(structs)
        vals, cnts = np.unique(ne, return_counts=True)
        ax.bar(vals + (labels.index(label)-1)*0.25, cnts/len(ne), width=0.24,
               label=label, color=color, alpha=0.8, edgecolor="white")
    ax.set_xlabel("Number of elements", fontsize=11)
    ax.set_ylabel("Fraction", fontsize=11)
    ax.set_title("Compositional Complexity", fontsize=13, fontweight="bold")
    ax.set_xticks([1,2,3,4,5])
    ax.legend(fontsize=9); ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out / "n_elements.png", dpi=150, bbox_inches="tight")

    # --- Element frequency ---
    print("=== Element frequency ===")
    elem_data = [elem_counts(s) for s in struct_sets]
    all_elems = set()
    for ec in elem_data:
        all_elems |= set(ec.keys())
    top_elems = sorted(all_elems, key=lambda e: elem_data[0].get(e, 0), reverse=True)[:25]

    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = np.arange(len(top_elems))
    w = 0.27
    for i, (ec, label, color) in enumerate(zip(elem_data, labels, colors)):
        n = sum(1 for _ in struct_sets[i])
        fracs = [ec.get(e, 0)/n for e in top_elems]
        ax.bar(x + (i-1)*w, fracs, w, label=label, color=color, alpha=0.8, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(top_elems, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Fraction of structures", fontsize=11)
    ax.set_title("Element Frequency (Top 25 by TSM prevalence)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out / "element_freq.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {out / 'element_freq.png'}")

    # --- Crystal system ---
    print("=== Crystal systems ===")
    crys_data = [crystal_systems(s) for s in struct_sets]
    all_sys = sorted(set(s for cs in crys_data for s in cs))
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(all_sys))
    w = 0.27
    for i, (cs, label, color) in enumerate(zip(crys_data, labels, colors)):
        cc = Counter(cs)
        fracs = [cc.get(s, 0)/len(cs) for s in all_sys]
        ax.bar(x + (i-1)*w, fracs, w, label=label, color=color, alpha=0.8, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(all_sys, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Fraction", fontsize=11)
    ax.set_title("Crystal System Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out / "crystal_system.png", dpi=150, bbox_inches="tight")

    # --- Space group signature (top TSM space groups) ---
    print("=== Space groups ===")
    tsm_sg = get_sg_numbers(tsm[:1000])  # sample for speed
    tsm_sg_counter = Counter(tsm_sg)
    top_sgs = [sg for sg, _ in tsm_sg_counter.most_common(15)]

    run_b_sg = get_sg_numbers(run_b)
    base_sg = get_sg_numbers(baseline)
    run_b_sg_c = Counter(run_b_sg)
    base_sg_c = Counter(base_sg)

    sg_labels_str = [f"SG {sg}\n({SG_NAMES.get(sg, '')})" for sg in top_sgs]

    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = np.arange(len(top_sgs))
    w = 0.27
    for i, (counter, n_total, label, color) in enumerate([
        (tsm_sg_counter, len(tsm_sg), "Real TSMs", "steelblue"),
        (base_sg_c, len(base_sg), "Baseline MatterGen", "gray"),
        (run_b_sg_c, len(run_b_sg), "Run B (TSM-only)", "coral"),
    ]):
        fracs = [counter.get(sg, 0)/n_total for sg in top_sgs]
        ax.bar(x + (i-1)*w, fracs, w, label=label, color=color, alpha=0.8, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(sg_labels_str, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Fraction", fontsize=11)
    ax.set_title("Space Group Distribution (Top 15 TSM Space Groups)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out / "space_groups.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {out / 'space_groups.png'}")

    # --- Volume/density ---
    print("=== Lattice stats ===")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for structs, label, color in zip(struct_sets, labels, colors):
        vpa = [s.volume/s.num_sites for s in structs]
        axes[0].hist(vpa, bins=50, alpha=0.45, label=label, density=True, color=color)
        dens = [s.num_sites/s.volume for s in structs]
        axes[1].hist(dens, bins=50, alpha=0.45, label=label, density=True, color=color)
    axes[0].set_xlabel("Volume/atom (A^3)"); axes[0].set_title("Volume per Atom", fontweight="bold")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.25)
    axes[0].set_xlim(0, 80)
    axes[1].set_xlabel("Atoms/A^3"); axes[1].set_title("Atomic Density", fontweight="bold")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.25)
    axes[1].set_xlim(0, 0.2)
    fig.suptitle("Lattice Statistics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "lattice_stats.png", dpi=150, bbox_inches="tight")

    # --- Summary table ---
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    header = f"{'Metric':<35} {'Real TSMs':>12} {'Baseline':>12} {'Run B':>12}"
    print(header)
    print("-" * len(header))
    for label_short, structs in zip(["Real TSMs", "Baseline", "Run B"], struct_sets):
        pass
    
    metrics_table = {}
    for name, structs in zip(["Real TSMs", "Baseline", "Run B"], struct_sets):
        natoms = [s.num_sites for s in structs]
        ne = get_n_elements(structs)
        vpa = [s.volume/s.num_sites for s in structs]
        metrics_table[name] = {
            "N structures": len(structs),
            "Mean atoms/cell": f"{np.mean(natoms):.1f}",
            "Mean n_elements": f"{np.mean(ne):.2f}",
            "Mean vol/atom": f"{np.mean(vpa):.1f}",
            "Frac binary": f"{sum(1 for n in ne if n==2)/len(ne):.3f}",
            "Frac ternary": f"{sum(1 for n in ne if n==3)/len(ne):.3f}",
        }
    
    for metric in metrics_table["Real TSMs"]:
        vals = [metrics_table[name][metric] for name in ["Real TSMs", "Baseline", "Run B"]]
        print(f"{metric:<35} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")

    with open(out / "summary.json", "w") as f:
        json.dump(metrics_table, f, indent=2)
    print(f"\nSaved summary to {out / 'summary.json'}")


if __name__ == "__main__":
    main()
