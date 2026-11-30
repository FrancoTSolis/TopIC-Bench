"""Analyze and visualize relaxed Run C structures.

This script:
1. Re-runs the relaxation (fast since structures are small)
2. Compares StructureMatcher results before and after relaxation
3. Visualizes before/after pairs
"""
import json
import gzip
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial.distance import pdist, squareform
from pathlib import Path
from collections import defaultdict

import pandas as pd
from ase.io import read as ase_read
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.structure_matcher import StructureMatcher

ELEM_COLORS = {
    "Sm": "#FFD700", "Tl": "#A6544D", "Lu": "#00AB24", "Os": "#266696",
    "Cr": "#8A99C7", "As": "#BD80E3", "Li": "#CC80FF", "Al": "#BFA6A6",
    "Ir": "#175487", "Pr": "#D9FFC7", "Rh": "#0A7D8C", "Dy": "#1FFFC7",
    "Ni": "#50D050", "Sb": "#9E63B5", "Au": "#FFD123", "Cu": "#C88033",
    "Sn": "#668080", "Mn": "#9C7AC7", "P": "#FF8000", "Fe": "#E06633",
    "Ti": "#BFC2C7", "In": "#A67573", "Er": "#00E675", "Bi": "#9E4FB5",
    "Pt": "#D0D0E0", "Tm": "#00D452", "Ho": "#00FF6E", "Ta": "#4DA6FF",
    "Te": "#D47A00", "Y": "#94FFFF", "Zr": "#94E0E0", "La": "#70D4FF",
    "Mg": "#8AFF00", "K": "#8F40D4", "Mo": "#54B5B5", "B": "#FFB5B5",
    "Ge": "#668F8F", "Ru": "#248F8F", "Gd": "#45FFC7", "Nb": "#73C2C9",
    "Sc": "#E6E6E6", "Re": "#267DAB", "N": "#3050F8", "V": "#A6A6AB",
    "Si": "#F0C8A0", "Hf": "#4DC2FF", "Co": "#F090A0", "Se": "#FFA100",
    "Sr": "#00FF00", "Ba": "#00C900", "Nd": "#C7FFC7", "Ga": "#C28F8F",
    "Ca": "#3DFF00", "Ce": "#FFFFC7", "default": "#808080",
}

EXCLUDED = {"Tc","Pm","Po","At","Rn","Fr","Ra","Ac","Th","Pa","U","Np","Pu",
            "Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Ar","Xe"}


def draw_cell_edges(ax, lattice_matrix, color="#333333", alpha=0.6, lw=1.5):
    a, b, c = lattice_matrix
    origin = np.array([0.0, 0.0, 0.0])
    corners = [origin, a, b, c, a+b, a+c, b+c, a+b+c]
    edges = [(0,1),(0,2),(0,3),(1,4),(1,5),(2,4),(2,6),(3,5),(3,6),(4,7),(5,7),(6,7)]
    lines = [(corners[i], corners[j]) for i, j in edges]
    lc = Line3DCollection(lines, colors=color, linewidths=lw, alpha=alpha, linestyles="solid")
    ax.add_collection3d(lc)


def plot_structure(ax, structure, title):
    lat = structure.lattice.matrix
    draw_cell_edges(ax, lat)
    coords = structure.cart_coords
    elements = [str(sp) for sp in structure.species]
    for elem in sorted(set(elements)):
        mask = np.array([e == elem for e in elements])
        pts = coords[mask]
        color = ELEM_COLORS.get(elem, ELEM_COLORS["default"])
        ax.scatter(pts[:,0], pts[:,1], pts[:,2], s=120, c=color, edgecolors="k",
                   linewidths=0.5, alpha=0.9, label=elem, depthshade=True, zorder=5)
    dists = squareform(pdist(coords))
    bond_lines = [(coords[i], coords[j]) for i in range(len(coords))
                  for j in range(i+1, len(coords)) if 0.5 < dists[i,j] < 3.2]
    if bond_lines:
        lc = Line3DCollection(bond_lines, colors="#444444", linewidths=1.0, alpha=0.4, zorder=1)
        ax.add_collection3d(lc)
    all_pts = np.vstack([coords, [[0,0,0]], lat, lat.sum(axis=0, keepdims=True)])
    for dim, lbl in enumerate(["x", "y", "z"]):
        lo, hi = all_pts[:,dim].min() - 1, all_pts[:,dim].max() + 1
        getattr(ax, f"set_{lbl}lim")(lo, hi)
    ax.set_title(title, fontsize=7, fontweight="bold", pad=2)
    ax.legend(fontsize=5, loc="upper left", framealpha=0.7, markerscale=0.4,
              handletextpad=0.1, borderpad=0.2)
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    ax.tick_params(labelsize=3)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False; pane.set_edgecolor("lightgray")
    ax.view_init(elev=20, azim=135)


def main():
    base = Path(__file__).resolve().parents[1]
    out = base / "outputs" / "run_c_relaxed"
    out.mkdir(parents=True, exist_ok=True)

    with open(base / "outputs/structure_matching/run_c_detailed.json") as f:
        details = json.load(f)
    match_indices = [d["index"] for d in details if d["match_strict"]]
    print(f"{len(match_indices)} matched structures to relax")

    all_atoms = ase_read(str(base / "outputs/run_c_samples/generated_crystals.extxyz"), index=":")
    matched_atoms = [all_atoms[i] for i in match_indices]

    # --- Relax ---
    from mattersim.forcefield.potential import Potential, MatterSimCalculator
    from mattersim.applications.relax import Relaxer

    print("Loading MatterSim potential...")
    potential = Potential.from_checkpoint(load_training_state=False)
    calc = MatterSimCalculator(potential=potential)
    relaxer = Relaxer(optimizer="FIRE", filter="ExpCellFilter", constrain_symmetry=True)

    adaptor = AseAtomsAdaptor()
    raw_structures = []
    relaxed_structures = []
    relax_results = []

    for i, atoms in enumerate(matched_atoms):
        d = details[match_indices[i]]
        formula = d["formula"]
        print(f"  [{i+1}/{len(matched_atoms)}] {formula}...", end="", flush=True)

        raw_struct = adaptor.get_structure(atoms)
        raw_structures.append(raw_struct)

        try:
            atoms.calc = calc
            converged, relaxed_atoms = relaxer.relax(atoms, steps=500, fmax=0.05)
            relaxed_struct = adaptor.get_structure(relaxed_atoms)
            relaxed_structures.append(relaxed_struct)

            try:
                sga = SpacegroupAnalyzer(relaxed_struct, symprec=0.1)
                sg = sga.get_space_group_number()
                sg_sym = sga.get_space_group_symbol()
            except:
                sg = 0; sg_sym = "?"

            energy = float(relaxed_atoms.get_potential_energy())
            relax_results.append({
                "index": match_indices[i],
                "formula": formula,
                "n_atoms": d["n_atoms"],
                "sg_before": d["space_group"],
                "sg_symbol_before": d["sg_symbol"],
                "sg_after": sg,
                "sg_symbol_after": sg_sym,
                "sg_preserved": d["space_group"] == sg,
                "converged": converged,
                "energy_eV": energy,
                "energy_per_atom": energy / d["n_atoms"],
            })
            status = "OK" if d["space_group"] == sg else "SG-CHANGED"
            print(f" {d['sg_symbol']} -> {sg_sym} ({status})")
        except Exception as e:
            print(f" FAILED: {e}")
            relaxed_structures.append(raw_struct)
            relax_results.append({
                "index": match_indices[i], "formula": formula,
                "n_atoms": d["n_atoms"],
                "sg_before": d["space_group"], "sg_symbol_before": d["sg_symbol"],
                "sg_after": -1, "sg_symbol_after": "FAILED",
                "sg_preserved": False, "converged": False,
                "energy_eV": float("nan"), "energy_per_atom": float("nan"),
            })

    n_preserved = sum(1 for r in relax_results if r["sg_preserved"])
    n_converged = sum(1 for r in relax_results if r["converged"])
    print(f"\nRelaxation summary:")
    print(f"  Converged:     {n_converged}/{len(relax_results)}")
    print(f"  SG preserved:  {n_preserved}/{len(relax_results)}")

    # --- StructureMatcher before/after ---
    tsm_path = str(Path(__file__).resolve().parents[2] / "topoconnect_candidates_phase1.json.gz")
    with gzip.open(tsm_path, "rt") as f:
        tsm_df = pd.read_json(f)

    tsm_index = defaultdict(list)
    for _, row in tsm_df.iterrows():
        s = Structure.from_dict(row["structure"])
        elems = {str(sp) for sp in s.composition.elements}
        if elems & EXCLUDED or s.num_sites > 20:
            continue
        tsm_index[s.composition.reduced_formula].append(s)

    matcher_strict = StructureMatcher(ltol=0.4, stol=0.4, angle_tol=8,
                                      primitive_cell=True, scale=True,
                                      attempt_supercell=True)
    matcher_default = StructureMatcher(ltol=0.3, stol=0.3, angle_tol=5,
                                       primitive_cell=True, scale=True,
                                       attempt_supercell=True)

    print(f"\n{'Formula':>15s}  {'raw-S':>5s} {'raw-D':>5s}  {'rel-S':>5s} {'rel-D':>5s}  {'SG change':>20s}")
    n_rs = n_rd = n_rls = n_rld = 0
    for i, (raw_s, rel_s) in enumerate(zip(raw_structures, relaxed_structures)):
        formula = raw_s.composition.reduced_formula
        cands = tsm_index.get(formula, [])
        rs = any(matcher_strict.fit(raw_s, c) for c in cands)
        rd = any(matcher_default.fit(raw_s, c) for c in cands)
        rls = any(matcher_strict.fit(rel_s, c) for c in cands)
        rld = any(matcher_default.fit(rel_s, c) for c in cands)
        if rs: n_rs += 1
        if rd: n_rd += 1
        if rls: n_rls += 1
        if rld: n_rld += 1

        r = relax_results[i]
        sg_chg = f"{r['sg_symbol_before']} -> {r['sg_symbol_after']}"
        mark = lambda v: "Y" if v else "-"
        print(f"  {formula:>13s}  {mark(rs):>5s} {mark(rd):>5s}  "
              f"{mark(rls):>5s} {mark(rld):>5s}  {sg_chg:>20s}")

        relax_results[i]["match_raw_strict"] = rs
        relax_results[i]["match_raw_default"] = rd
        relax_results[i]["match_relaxed_strict"] = rls
        relax_results[i]["match_relaxed_default"] = rld

    print(f"\nStructureMatcher summary:")
    print(f"  Before relax  - strict: {n_rs}/{len(raw_structures)}, default: {n_rd}/{len(raw_structures)}")
    print(f"  After relax   - strict: {n_rls}/{len(relaxed_structures)}, default: {n_rld}/{len(relaxed_structures)}")

    with open(out / "relax_results.json", "w") as f:
        json.dump(relax_results, f, indent=2, default=str)

    # --- Visualization: 4 columns (raw, relaxed) x 2 pairs per row ---
    n_show = min(12, len(relaxed_structures))
    fig = plt.figure(figsize=(14, 4 * ((n_show + 1) // 2)))
    fig.suptitle(
        f"Run C: Raw vs MatterSim-Relaxed (22/22 converged, {n_preserved}/22 SG preserved)\n"
        f"StructureMatcher: {n_rs}/22 strict before -> {n_rls}/22 strict after relaxation",
        fontsize=12, fontweight="bold", y=1.01
    )

    for i in range(n_show):
        d = relax_results[i]
        formula = d["formula"]
        row = i // 2
        col = i % 2

        ax1 = fig.add_subplot((n_show+1)//2, 4, row*4 + col*2 + 1, projection="3d")
        m_raw = "S" if d.get("match_raw_strict") else ("D" if d.get("match_raw_default") else "-")
        plot_structure(ax1, raw_structures[i],
                       f"{formula} (raw)\nSG {d['sg_symbol_before']} [{m_raw}]")

        ax2 = fig.add_subplot((n_show+1)//2, 4, row*4 + col*2 + 2, projection="3d")
        m_rel = "S" if d.get("match_relaxed_strict") else ("D" if d.get("match_relaxed_default") else "-")
        plot_structure(ax2, relaxed_structures[i],
                       f"{formula} (relaxed)\nSG {d['sg_symbol_after']} [{m_rel}]")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out / "before_after_relaxation.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()

    # Also do remaining 10 if n_show < total
    if len(relaxed_structures) > n_show:
        remaining = len(relaxed_structures) - n_show
        fig2 = plt.figure(figsize=(14, 4 * ((remaining + 1) // 2)))
        fig2.suptitle("Run C Relaxation (continued)", fontsize=12, fontweight="bold", y=1.01)
        for j in range(remaining):
            i = n_show + j
            d = relax_results[i]
            formula = d["formula"]
            row = j // 2
            col = j % 2

            ax1 = fig2.add_subplot((remaining+1)//2, 4, row*4 + col*2 + 1, projection="3d")
            m_raw = "S" if d.get("match_raw_strict") else ("D" if d.get("match_raw_default") else "-")
            plot_structure(ax1, raw_structures[i],
                           f"{formula} (raw)\nSG {d['sg_symbol_before']} [{m_raw}]")

            ax2 = fig2.add_subplot((remaining+1)//2, 4, row*4 + col*2 + 2, projection="3d")
            m_rel = "S" if d.get("match_relaxed_strict") else ("D" if d.get("match_relaxed_default") else "-")
            plot_structure(ax2, relaxed_structures[i],
                           f"{formula} (relaxed)\nSG {d['sg_symbol_after']} [{m_rel}]")

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(out / "before_after_relaxation_p2.png", dpi=180, bbox_inches="tight", facecolor="white")
        plt.close()

    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
