#!/usr/bin/env python3
"""Collect DFT-evaluated properties from generated structures and plot Pareto front.

After running evaluate_generated.py + the DFT batch script for each guidance
combination in a Pareto sweep, this script:
  1. Reads cohesive_energy.txt and rho_lambda.txt from each structure's DFT results
  2. Aggregates into a single DataFrame
  3. Identifies the Pareto front
  4. Plots E_coh vs rho0_lambda with reference lines for Cu and Ru

Usage:
    python scripts/collect_pareto_results.py \
        --sweep-dir outputs/pareto_sweep \
        --output outputs/pareto_front.png

    # Or for a single generation run:
    python scripts/collect_pareto_results.py \
        --eval-dir outputs/conditioned_samples_g2.0/evaluation \
        --output outputs/properties_scatter.png
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np


def parse_cohesive_energy(filepath):
    """Parse cohesive_energy.txt -> eV/atom."""
    with open(filepath) as f:
        for line in f:
            if "Cohesive Energy Per Atom" in line:
                match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line.split(":")[-1])
                if match:
                    return float(match.group())
    return None


def parse_rho_lambda(filepath):
    """Parse rho_lambda.txt -> rho_lambda_CMFP in Ohm*m^2."""
    with open(filepath) as f:
        for line in f:
            if "rho_lambda_CMFP" in line and ":" in line:
                match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line.split(":")[-1])
                if match:
                    return float(match.group())
    return None


def collect_from_eval_dir(eval_dir):
    """Collect properties from a single evaluation directory."""
    eval_dir = Path(eval_dir)
    results_dir = eval_dir / "results"
    summary_path = eval_dir / "evaluation_summary.json"

    if not summary_path.exists():
        return []

    with open(summary_path) as f:
        summary = json.load(f)

    results = []
    for entry in summary:
        name = Path(entry["cif_file"]).stem
        result_subdir = results_dir / name

        ecoh = None
        rho_lambda = None

        ecoh_file = result_subdir / "cohesive_energy.txt"
        if ecoh_file.exists():
            ecoh = parse_cohesive_energy(ecoh_file)

        rho_file = result_subdir / "rho_lambda.txt"
        if rho_file.exists():
            rho_lambda = parse_rho_lambda(rho_file)

        results.append({
            **entry,
            "dft_cohesive_energy": ecoh,
            "dft_rho0_lambda": rho_lambda,
        })

    return results


def collect_from_sweep(sweep_dir):
    """Collect properties from a full Pareto sweep."""
    sweep_dir = Path(sweep_dir)
    manifest_path = sweep_dir / "sweep_manifest.json"

    if not manifest_path.exists():
        print(f"No sweep_manifest.json found in {sweep_dir}")
        return [], None

    with open(manifest_path) as f:
        manifest = json.load(f)

    all_results = []
    for run in manifest["runs"]:
        if run["status"] != "success":
            continue
        eval_dir = Path(run["output_dir"]) / "evaluation"
        run_results = collect_from_eval_dir(eval_dir)
        for r in run_results:
            r["gamma_ecoh"] = run["gamma_ecoh"]
            r["gamma_rho"] = run["gamma_rho"]
        all_results.extend(run_results)

    return all_results, manifest


def is_pareto_optimal(costs):
    """Find Pareto-optimal points (minimize both objectives).
    costs: (N, 2) array where lower is better for both columns.
    """
    is_efficient = np.ones(costs.shape[0], dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            is_efficient[is_efficient] = np.any(
                costs[is_efficient] < c, axis=1
            ) | np.all(costs[is_efficient] == c, axis=1)
            is_efficient[i] = True
    return is_efficient


def plot_pareto(results, output_path, title="Generated Materials: E_coh vs ρ₀λ"):
    """Plot the Pareto front."""
    import matplotlib.pyplot as plt

    valid = [(r["dft_cohesive_energy"], r["dft_rho0_lambda"], r.get("formula", ""))
             for r in results
             if r["dft_cohesive_energy"] is not None and r["dft_rho0_lambda"] is not None]

    if not valid:
        print("No structures with both E_coh and rho0_lambda computed. Cannot plot.")
        return

    ecoh = np.array([v[0] for v in valid])
    rho = np.array([v[1] for v in valid])
    formulas = [v[2] for v in valid]

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    has_gamma = "gamma_ecoh" in results[0] if results else False
    if has_gamma:
        gamma_labels = set()
        for r in results:
            if r["dft_cohesive_energy"] is not None and r["dft_rho0_lambda"] is not None:
                gamma_labels.add((r.get("gamma_ecoh", 0), r.get("gamma_rho", 0)))
        cmap = plt.cm.viridis
        norm = plt.Normalize(0, len(gamma_labels))
        for idx, (ge, gr) in enumerate(sorted(gamma_labels)):
            mask = [(r.get("gamma_ecoh") == ge and r.get("gamma_rho") == gr)
                    for r in results
                    if r["dft_cohesive_energy"] is not None and r["dft_rho0_lambda"] is not None]
            mask = np.array(mask)
            if mask.any():
                ax.scatter(ecoh[mask], rho[mask], alpha=0.6, s=40,
                          label=f"γ_E={ge}, γ_ρ={gr}", color=cmap(norm(idx)))
        ax.legend(fontsize=8, loc="upper right")
    else:
        ax.scatter(ecoh, rho, alpha=0.6, s=40, c="steelblue", label="Generated")

    # Pareto front (minimize -E_coh and rho0_lambda -> want most negative E_coh and lowest rho)
    costs = np.column_stack([ecoh, rho])  # more negative ecoh is better, lower rho is better
    pareto_mask = is_pareto_optimal(costs)
    if pareto_mask.any():
        pareto_ecoh = ecoh[pareto_mask]
        pareto_rho = rho[pareto_mask]
        sort_idx = np.argsort(pareto_ecoh)
        ax.plot(pareto_ecoh[sort_idx], pareto_rho[sort_idx], "r-", lw=2, alpha=0.7,
                label="Pareto front")
        ax.scatter(pareto_ecoh, pareto_rho, c="red", s=80, zorder=5, edgecolors="black")
        for i in np.where(pareto_mask)[0]:
            ax.annotate(formulas[i], (ecoh[i], rho[i]), fontsize=7,
                       xytext=(5, 5), textcoords="offset points")

    # Reference lines
    ax.axhline(6.7e-16, color="orange", ls="--", lw=1.5, alpha=0.8, label="Cu (ρ₀λ=6.7e-16)")
    ax.axhline(5.1e-16, color="green", ls="--", lw=1.5, alpha=0.8, label="Ru (ρ₀λ=5.1e-16)")

    ax.set_xlabel("Cohesive Energy (eV/atom)", fontsize=12)
    ax.set_ylabel("ρ₀λ (Ω·m²)", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Pareto plot saved to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-dir", help="Path to Pareto sweep output directory")
    parser.add_argument("--eval-dir", help="Path to single evaluation directory")
    parser.add_argument("--output", default="outputs/pareto_front.png", help="Output plot path")
    args = parser.parse_args()

    if args.sweep_dir:
        results, manifest = collect_from_sweep(args.sweep_dir)
        title = "Pareto Sweep: E_coh vs ρ₀λ"
    elif args.eval_dir:
        results = collect_from_eval_dir(args.eval_dir)
        title = "Generated Materials: E_coh vs ρ₀λ"
    else:
        parser.error("Provide either --sweep-dir or --eval-dir")

    print(f"Collected {len(results)} structures")
    n_ecoh = sum(1 for r in results if r.get("dft_cohesive_energy") is not None)
    n_rho = sum(1 for r in results if r.get("dft_rho0_lambda") is not None)
    print(f"  With E_coh: {n_ecoh}")
    print(f"  With rho0_lambda: {n_rho}")
    n_both = sum(1 for r in results
                 if r.get("dft_cohesive_energy") is not None
                 and r.get("dft_rho0_lambda") is not None)
    print(f"  With both: {n_both}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    collected_path = output_path.with_suffix(".json")
    with open(collected_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Collected data saved to {collected_path}")

    if n_both > 0:
        plot_pareto(results, str(output_path), title=title)
    else:
        print("No structures with both properties evaluated yet. Plot skipped.")
        print("Run the DFT evaluation pipeline first.")


if __name__ == "__main__":
    main()
