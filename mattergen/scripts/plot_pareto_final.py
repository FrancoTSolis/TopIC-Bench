#!/usr/bin/env python3
"""Generate the final Pareto front plot (E_coh vs rho_0*lambda).

Usage:
    python scripts/plot_pareto_final.py

Reads: outputs/pareto_sweep/pareto_front.json
Saves: outputs/pareto_sweep/pareto_front_final.{png,pdf}
"""
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent.parent


def pareto_front(ecoh_arr, rho_arr):
    """Return indices of Pareto-optimal points (more negative ecoh AND lower rho preferred)."""
    n = len(ecoh_arr)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if ecoh_arr[j] <= ecoh_arr[i] and rho_arr[j] <= rho_arr[i]:
                if ecoh_arr[j] < ecoh_arr[i] or rho_arr[j] < rho_arr[i]:
                    is_pareto[i] = False
                    break
    return np.where(is_pareto)[0]


def main():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'lines.linewidth': 1.0,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'legend.fontsize': 7,
        'figure.dpi': 300,
    })

    data = json.loads((ROOT / 'outputs/pareto_sweep/pareto_front.json').read_text())

    y_max = 14
    y_min = 3.5
    x_left, x_right = -12.5, -1.5

    # Filter: both DFT properties present, exclude pure carbon (insulator false positives)
    all_valid = []
    for d in data:
        if d['dft_cohesive_energy'] is None or d['dft_rho0_lambda'] is None:
            continue
        if re.match(r'^C\d*$', d['formula']):
            continue
        all_valid.append(d)

    total_generated = len(all_valid)
    valid = [d for d in all_valid if d['dft_rho0_lambda'] * 1e16 <= y_max]

    ecoh = np.array([d['dft_cohesive_energy'] for d in valid])
    rho = np.array([d['dft_rho0_lambda'] for d in valid])
    formulas = [d['formula'] for d in valid]
    sg_numbers = [d['sg_number'] for d in valid]
    n_atoms = [d['n_atoms'] for d in valid]

    # Compute and deduplicate Pareto front
    pf_idx = pareto_front(ecoh, rho)
    seen = set()
    dedup_idx = []
    for i in sorted(pf_idx, key=lambda x: (ecoh[x], rho[x])):
        key = (formulas[i], sg_numbers[i], n_atoms[i])
        if key not in seen:
            seen.add(key)
            dedup_idx.append(i)

    pf_idx = np.array(dedup_idx)
    pf_ecoh = ecoh[pf_idx]
    pf_rho = rho[pf_idx]
    pf_formulas = [formulas[i] for i in pf_idx]

    sort_order = np.argsort(pf_ecoh)
    pf_ecoh = pf_ecoh[sort_order]
    pf_rho = pf_rho[sort_order]
    pf_formulas = [pf_formulas[i] for i in sort_order]

    # Reference metals (experimental values)
    refs = {
        'Cu': (-3.49, 6.7e-16),
        'Ru': (-6.74, 5.1e-16),
        'Co': (-4.39, 1.2e-15),
        'W':  (-8.90, 1.05e-15),
    }

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(3.5, 3.5))

    rho_unit = rho * 1e16
    pf_rho_unit = pf_rho * 1e16

    # Background scatter
    mask_view = (rho_unit >= y_min) & (rho_unit <= y_max)
    ax.scatter(ecoh[mask_view], rho_unit[mask_view], s=8, alpha=0.15, c='#95a5a6',
               edgecolors='none', rasterized=True, zorder=1)

    # Smooth Pareto front curve (PCHIP — monotone, no hooks)
    anchor_ecoh = np.array([pf_ecoh[0] - 3.0, pf_ecoh[0] - 1.0, *pf_ecoh, pf_ecoh[-1] + 4.0])
    anchor_rho = np.array([y_max + 5, y_max * 0.92, *pf_rho_unit, pf_rho_unit[-1]])

    pchip = PchipInterpolator(anchor_ecoh, anchor_rho)
    x_smooth = np.linspace(pf_ecoh[0] - 2.5, x_right, 300)
    y_smooth = pchip(x_smooth)

    mask_curve = (y_smooth >= y_min) & (y_smooth <= y_max) & (x_smooth >= x_left)
    x_curve = x_smooth[mask_curve]
    y_curve = y_smooth[mask_curve]

    # Shaded dominated region
    fill_x = np.concatenate([x_curve, [x_right, x_curve[0]]])
    fill_y = np.concatenate([y_curve, [y_min, y_min]])
    ax.fill(fill_x, fill_y, color='#c0392b', alpha=0.05, zorder=0)

    # Pareto front line and points
    ax.plot(x_curve, y_curve, '-', color='#c0392b', lw=1.8, zorder=4)
    ax.scatter(pf_ecoh, pf_rho_unit, s=45, c='#c0392b', edgecolors='white',
               linewidths=0.6, zorder=5)

    # Label Pareto-optimal structures
    label_configs = [
        ('Ir₅Re₁₁', 5, 7),
        ('Ir₂Re', 5, 7),
        ('OsC', 5, 7),
        ('PdB₂', 5, 7),
    ]
    for (lbl, ox, oy), e, r in zip(label_configs, pf_ecoh, pf_rho_unit):
        ax.annotate(lbl, (e, r), fontsize=6.5, color='#c0392b', fontweight='medium',
                   xytext=(ox, oy), textcoords='offset points', ha='left', va='bottom',
                   arrowprops=dict(arrowstyle='-', color='#c0392b', lw=0.3))

    # Reference metals
    ref_colors = {'Cu': '#e67e22', 'Ru': '#27ae60', 'Co': '#8e44ad', 'W': '#2c3e50'}
    for name, (e_ref, r_ref) in refs.items():
        r_u = r_ref * 1e16
        if y_min <= r_u <= y_max:
            ax.scatter(e_ref, r_u, marker='D', s=50, c=ref_colors[name],
                      edgecolors='black', linewidths=0.5, zorder=6)
            off_y = 5 if name != 'Co' else -7
            va = 'bottom' if off_y > 0 else 'top'
            ax.annotate(name, (e_ref, r_u), fontsize=7.5, fontweight='bold',
                       color=ref_colors[name], xytext=(5, off_y),
                       textcoords='offset points', ha='left', va=va)

    # Cu reference line
    ax.axhline(y=refs['Cu'][1] * 1e16, color='#e67e22', ls=':', lw=0.4, alpha=0.3)

    # Axes
    ax.set_xlabel(r'$E_\mathrm{coh}$ (eV/atom)  $\longleftarrow$ more stable')
    ax.set_ylabel(r'$\rho_0\lambda$ ($\times\,10^{-16}$ $\Omega$·m$^2$)  $\longleftarrow$ lower resistivity')
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_min, y_max)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#95a5a6',
               markersize=4, alpha=0.6, label=f'Generated ({total_generated})'),
        Line2D([0], [0], marker='o', color='#c0392b', markerfacecolor='#c0392b',
               markersize=5, label=f'Pareto front ({len(pf_idx)})'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='none',
               markeredgecolor='black', markeredgewidth=0.8, markersize=5,
               label='Reference metals'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', frameon=False)

    plt.tight_layout(pad=0.5)

    out_dir = ROOT / 'outputs/pareto_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / 'pareto_front_final.png', dpi=300, bbox_inches='tight')
    plt.savefig(out_dir / 'pareto_front_final.pdf', bbox_inches='tight')
    print(f"Saved to {out_dir / 'pareto_front_final.png'}")
    print(f"Saved to {out_dir / 'pareto_front_final.pdf'}")


if __name__ == '__main__':
    main()
