#!/usr/bin/env python3
"""Plot the Pareto front from a composable guidance sweep.

Reads generated structures from a Pareto sweep, extracts the conditioned
property values, and plots the Pareto front in (E_coh, rho0_lambda) space.

Usage:
    python scripts/plot_pareto_front.py \
        --sweep-dir outputs/pareto_sweep \
        --output outputs/pareto_front.png
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_sweep_results(sweep_dir):
    """Load manifest and collect per-run property evaluations."""
    manifest_path = os.path.join(sweep_dir, "sweep_manifest.json")
    if not os.path.isfile(manifest_path):
        print(f"ERROR: No sweep_manifest.json in {sweep_dir}")
        sys.exit(1)

    with open(manifest_path) as f:
        manifest = json.load(f)

    return manifest


def is_pareto_optimal(costs):
    """Return boolean mask for Pareto-optimal points (minimize both objectives)."""
    n = len(costs)
    is_efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_efficient[i]:
            continue
        is_efficient[i] = False
        dominated = np.all(costs[i] <= costs[is_efficient], axis=1)
        is_efficient[is_efficient] &= ~dominated
        is_efficient[i] = True
    return is_efficient


def plot_pareto_front(manifest, output_path):
    """Plot guidance scale sweep results."""
    runs = manifest["runs"]
    gammas_ecoh = sorted(set(r["gamma_ecoh"] for r in runs))
    gammas_rho = sorted(set(r["gamma_rho"] for r in runs))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: heatmap of guidance scale combinations
    ax = axes[0]
    n_ecoh = len(gammas_ecoh)
    n_rho = len(gammas_rho)

    status_grid = np.zeros((n_rho, n_ecoh))
    for r in runs:
        i = gammas_rho.index(r["gamma_rho"])
        j = gammas_ecoh.index(r["gamma_ecoh"])
        status_grid[i, j] = 1.0 if r["status"] == "success" else 0.5

    ax.imshow(status_grid, cmap="RdYlGn", vmin=0, vmax=1,
              aspect="auto", origin="lower")
    ax.set_xticks(range(n_ecoh))
    ax.set_xticklabels([f"{g:.1f}" for g in gammas_ecoh])
    ax.set_yticks(range(n_rho))
    ax.set_yticklabels([f"{g:.1f}" for g in gammas_rho])
    ax.set_xlabel(r"$\gamma_{E_{\mathrm{coh}}}$")
    ax.set_ylabel(r"$\gamma_{\rho_0\lambda}$")
    ax.set_title("Guidance Scale Grid\n(green=success, yellow=partial, red=failed)")

    for r in runs:
        i = gammas_rho.index(r["gamma_rho"])
        j = gammas_ecoh.index(r["gamma_ecoh"])
        label = "OK" if r["status"] == "success" else "X"
        ax.text(j, i, label, ha="center", va="center", fontsize=8,
                color="white" if r["status"] != "success" else "black")

    # Right: placeholder for actual Pareto front (needs property evaluation)
    ax = axes[1]
    ax.set_xlabel(r"$\rho_0\lambda$ ($\Omega \cdot \mathrm{m}^2$)")
    ax.set_ylabel(r"$E_{\mathrm{coh}}$ (eV/atom)")
    ax.set_title(r"Pareto Front: $E_{\mathrm{coh}}$ vs $\rho_0\lambda$")

    ref_rho_cu = 6.7e-16
    ref_rho_ru = 5.1e-16
    ax.axvline(ref_rho_cu, color="orange", linestyle="--", alpha=0.7, label=f"Cu ({ref_rho_cu:.1e})")
    ax.axvline(ref_rho_ru, color="blue", linestyle="--", alpha=0.7, label=f"Ru ({ref_rho_ru:.1e})")
    ax.legend(fontsize=8)

    ax.text(0.5, 0.5, "Evaluate generated\nstructures with DFT\nto populate Pareto front",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=12, color="gray", alpha=0.7)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-dir", required=True, help="Path to sweep output directory")
    parser.add_argument("--output", default=None, help="Output plot path")
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(args.sweep_dir, "pareto_front.png")

    manifest = load_sweep_results(args.sweep_dir)
    plot_pareto_front(manifest, args.output)


if __name__ == "__main__":
    main()
