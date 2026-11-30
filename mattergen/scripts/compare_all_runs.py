from pathlib import Path
"""Plot training curves for all runs and visualize matched structures."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial.distance import pdist, squareform
from ase.io import read as ase_read
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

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


def smooth(y, w=10):
    if len(y) < w:
        return y
    return pd.Series(y).rolling(w, min_periods=1, center=True).mean().values


def plot_training_curves(metrics_paths, labels, colors, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for metrics_path, label, color in zip(metrics_paths, labels, colors):
        df = pd.read_csv(metrics_path)
        train = df.dropna(subset=["loss_train_epoch"]).copy()
        val = df.dropna(subset=["loss_val"]).copy()

        train_ep = train["epoch"].values - train["epoch"].values.min()
        val_ep = val["epoch"].values - val["epoch"].values.min()

        ax = axes[0]
        ax.plot(train_ep, smooth(train["loss_train_epoch"].values, 15),
                color=color, lw=1.8, label=f"{label} train")
        ax.plot(val_ep, smooth(val["loss_val"].values, 5),
                color=color, lw=1.8, ls="--", label=f"{label} val")

        ax = axes[1]
        ax.plot(train_ep, smooth(train["pos_train_epoch"].values, 15),
                color=color, lw=1.5, label=f"{label}")

        ax = axes[2]
        ax.plot(train_ep, smooth(train["cell_train_epoch"].values, 15),
                color=color, lw=1.5, label=f"{label}")

    axes[0].set_title("Total Denoising Loss", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch (relative)")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].set_ylim(0, 0.8)

    axes[1].set_title("Position Loss (train)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch (relative)")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=9)

    axes[2].set_title("Cell/Lattice Loss (train)", fontsize=13, fontweight="bold")
    axes[2].set_xlabel("Epoch (relative)")
    axes[2].set_ylabel("Loss")
    axes[2].legend(fontsize=9)

    fig.suptitle("Training Dynamics: All Runs Compared", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {output_path}")


def draw_cell_edges(ax, lattice_matrix, color="#333333", alpha=0.6, lw=1.5):
    a, b, c = lattice_matrix
    origin = np.array([0, 0, 0])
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
    unique_elems = sorted(set(elements))

    for elem in unique_elems:
        mask = np.array([e == elem for e in elements])
        pts = coords[mask]
        color = ELEM_COLORS.get(elem, ELEM_COLORS["default"])
        s = 120
        ax.scatter(pts[:,0], pts[:,1], pts[:,2], s=s, c=color, edgecolors="k",
                   linewidths=0.5, alpha=0.9, label=elem, depthshade=True, zorder=5)

    dists = squareform(pdist(coords))
    bond_lines = []
    for i in range(len(coords)):
        for j in range(i+1, len(coords)):
            if 0.5 < dists[i,j] < 3.2:
                bond_lines.append((coords[i], coords[j]))
    if bond_lines:
        lc = Line3DCollection(bond_lines, colors="#444444", linewidths=1.0, alpha=0.4, zorder=1)
        ax.add_collection3d(lc)

    all_pts = np.vstack([coords, np.array([[0,0,0]]), lat, lat.sum(axis=0, keepdims=True)])
    margin = 1.0
    for dim, lbl in enumerate(["x", "y", "z"]):
        lo, hi = all_pts[:,dim].min() - margin, all_pts[:,dim].max() + margin
        getattr(ax, f"set_{lbl}lim")(lo, hi)

    ax.set_title(title, fontsize=9, fontweight="bold", pad=2)
    ax.legend(fontsize=6, loc="upper left", framealpha=0.7, markerscale=0.5,
              handletextpad=0.2, borderpad=0.3)
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    ax.tick_params(labelsize=4)
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("lightgray")
    ax.yaxis.pane.set_edgecolor("lightgray")
    ax.zaxis.pane.set_edgecolor("lightgray")
    ax.view_init(elev=20, azim=135)


def visualize_matches(extxyz_path, match_json_path, output_path, title, max_panels=12):
    with open(match_json_path) as f:
        details = json.load(f)
    match_indices = [d["index"] for d in details if d["match_strict"]]

    if not match_indices:
        print(f"No matches for {title}")
        return

    atoms_list = ase_read(str(extxyz_path), index=":")
    adaptor = AseAtomsAdaptor()

    n = min(len(match_indices), max_panels)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)

    for panel_idx in range(n):
        struct_idx = match_indices[panel_idx]
        structure = adaptor.get_structure(atoms_list[struct_idx])
        d = details[struct_idx]
        label = (f"{d['formula']}\nSG {d['space_group']} ({d['sg_symbol']})\n{d['n_atoms']} atoms")
        ax = fig.add_subplot(nrows, ncols, panel_idx + 1, projection="3d")
        plot_structure(ax, structure, label)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    import os
    os.chdir(str(Path(__file__).resolve().parents[1]))

    # --- Training curves ---
    plot_training_curves(
        metrics_paths=[
            "outputs/tsm_2nd_pretrain/lightning_logs/version_0/metrics.csv",
            "outputs/tsm_only_pretrain/lightning_logs/version_0/metrics.csv",
            "outputs/tsm_mixed_100x_pretrain/lightning_logs/version_0/metrics.csv",
        ],
        labels=["Run A (mixed 8x)", "Run B (TSM-only)", "Run C (mixed 100x)"],
        colors=["#2196F3", "#FF5722", "#4CAF50"],
        output_path="outputs/all_runs_training_curves.png",
    )

    # --- Structure visualizations ---
    visualize_matches(
        "outputs/run_c_samples/generated_crystals.extxyz",
        "outputs/structure_matching/run_c_detailed.json",
        "outputs/run_c_matched_structures.png",
        "Run C (mixed 100x): 22 Strict Structural Matches to Known TSMs",
        max_panels=12,
    )

    visualize_matches(
        "outputs/run_a_samples/generated_crystals.extxyz",
        "outputs/structure_matching/run_a_detailed.json",
        "outputs/run_a_matched_structures.png",
        "Run A (mixed 8x): 1 Strict Structural Match to Known TSMs",
        max_panels=4,
    )
