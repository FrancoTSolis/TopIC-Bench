"""Visualize the 8 exact-match TSM crystal structures from Run B.

Renders each unit cell with atom positions, bonds, and cell edges
as a 2x4 grid viewed from a 3D perspective.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from ase.io import read as ase_read
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# CPK-ish colors for common elements
ELEM_COLORS = {
    "Sm": "#FFD700", "Tl": "#A6544D", "Lu": "#00AB24", "Os": "#266696",
    "Cr": "#8A99C7", "As": "#BD80E3", "Li": "#CC80FF", "Al": "#BFA6A6",
    "Ir": "#175487", "Pr": "#D9FFC7", "Rh": "#0A7D8C", "Dy": "#1FFFC7",
    "Ni": "#50D050", "Sb": "#9E63B5", "Au": "#FFD123",
    # fallback
    "default": "#808080",
}
ELEM_RADII = {
    "Sm": 1.80, "Tl": 1.96, "Lu": 1.74, "Os": 1.30, "Cr": 1.39,
    "As": 1.19, "Li": 1.82, "Al": 1.43, "Ir": 1.36, "Pr": 1.82,
    "Rh": 1.34, "Dy": 1.78, "Ni": 1.24, "Sb": 1.39, "Au": 1.44,
}

def draw_cell_edges(ax, lattice_matrix, color="#333333", alpha=0.6, lw=1.5):
    """Draw unit cell wireframe."""
    a, b, c = lattice_matrix
    origin = np.array([0, 0, 0])
    corners = [origin, a, b, c, a+b, a+c, b+c, a+b+c]
    edges = [
        (0,1),(0,2),(0,3),(1,4),(1,5),(2,4),
        (2,6),(3,5),(3,6),(4,7),(5,7),(6,7),
    ]
    lines = [(corners[i], corners[j]) for i, j in edges]
    lc = Line3DCollection(lines, colors=color, linewidths=lw, alpha=alpha,
                          linestyles="solid")
    ax.add_collection3d(lc)

def plot_structure(ax, structure, title):
    """Plot a single crystal structure on a 3D axes."""
    lat = structure.lattice.matrix
    draw_cell_edges(ax, lat)

    coords = structure.cart_coords
    elements = [str(sp) for sp in structure.species]

    unique_elems = sorted(set(elements))
    plotted = {}

    for elem in unique_elems:
        mask = np.array([e == elem for e in elements])
        pts = coords[mask]
        color = ELEM_COLORS.get(elem, ELEM_COLORS["default"])
        r = ELEM_RADII.get(elem, 1.3)
        s = max(80, min(300, r * 120))
        sc = ax.scatter(pts[:,0], pts[:,1], pts[:,2],
                       s=s, c=color, edgecolors="k", linewidths=0.5,
                       alpha=0.9, label=elem, depthshade=True, zorder=5)
        plotted[elem] = sc

    # Draw bonds (nearest-neighbor within 3.2 A)
    from scipy.spatial.distance import pdist, squareform
    dists = squareform(pdist(coords))
    bond_lines = []
    for i in range(len(coords)):
        for j in range(i+1, len(coords)):
            if 0.5 < dists[i,j] < 3.2:
                bond_lines.append((coords[i], coords[j]))
    if bond_lines:
        lc = Line3DCollection(bond_lines, colors="#444444", linewidths=1.0,
                              alpha=0.4, zorder=1)
        ax.add_collection3d(lc)

    # Set axis limits and labels
    all_pts = np.vstack([coords, np.array([[0,0,0]]),
                         lat, lat[:2].sum(axis=0, keepdims=True),
                         (lat[0]+lat[2]).reshape(1,3),
                         (lat[1]+lat[2]).reshape(1,3),
                         lat.sum(axis=0, keepdims=True)])
    margin = 1.0
    for dim, label in enumerate(["x", "y", "z"]):
        lo, hi = all_pts[:,dim].min() - margin, all_pts[:,dim].max() + margin
        getattr(ax, f"set_{label}lim")(lo, hi)

    ax.set_title(title, fontsize=10, fontweight="bold", pad=2)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.85,
              markerscale=0.7, handletextpad=0.3, borderpad=0.4)
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    ax.tick_params(labelsize=5)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("lightgray")
    ax.yaxis.pane.set_edgecolor("lightgray")
    ax.zaxis.pane.set_edgecolor("lightgray")
    ax.view_init(elev=20, azim=135)


def main():
    extxyz_path = "outputs/tsm_only_samples/generated_crystals.extxyz"
    detail_path = "outputs/topological_classification/run_b_detailed.json"
    out_path = "outputs/topological_classification/tsm_exact_matches.png"

    with open(detail_path) as f:
        details = json.load(f)

    exact_indices = [i for i, d in enumerate(details) if d["exact_match_tsm"]]
    print(f"Found {len(exact_indices)} exact matches at indices: {exact_indices}")

    atoms_list = ase_read(extxyz_path, index=":")
    adaptor = AseAtomsAdaptor()

    fig = plt.figure(figsize=(20, 10))
    fig.suptitle("Generated TSM Structures: Exact Matches to Known Topological Semimetals",
                 fontsize=14, fontweight="bold", y=0.98)

    for panel_idx, struct_idx in enumerate(exact_indices):
        atoms = atoms_list[struct_idx]
        structure = adaptor.get_structure(atoms)
        d = details[struct_idx]

        try:
            sga = SpacegroupAnalyzer(structure, symprec=0.1)
            sg_symbol = sga.get_space_group_symbol()
            crys = sga.get_crystal_system()
        except:
            sg_symbol = d["sg_symbol"]
            crys = d["crystal_system"]

        title = (f"{d['formula']}\n"
                 f"SG {d['space_group']} ({sg_symbol})\n"
                 f"{crys}, {d['n_atoms']} atoms")

        ax = fig.add_subplot(2, 4, panel_idx + 1, projection="3d")
        plot_structure(ax, structure, title)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.savefig(out_path, dpi=250, bbox_inches="tight", facecolor="white")
    print(f"Saved to {out_path}")

if __name__ == "__main__":
    main()
