#!/usr/bin/env python3
"""Characterise the TopoConnect TSM dataset for the manuscript (Fig. 2).

Unlike the earlier three-way generation-comparison plots (compare_distributions.py),
this figure describes the *dataset itself*: chemistry, symmetry, cell size, and
the two interconnect figures of merit (E_coh, rho0*lambda), i.e. the design
space the benchmark operates in.

Panels
  (a) element frequency (top 25, fraction of structures containing the element)
  (b) crystal-system distribution
  (c) atoms per unit cell
  (d) cohesive-energy distribution (labelled subset)
  (e) rho0*lambda distribution, log scale, with Cu/Ru/W/Co reference lines
  (f) joint property landscape E_coh vs rho0*lambda with reference metals

Inputs
  mattergen/datasets/tsm_only/{train,val}.csv   (5,211 modelled TSM structures)
  results/<MAT_ID>/cohesive_energy.txt          (E_coh labels)
  results/<MAT_ID>/rho_lambda.txt               (rho0*lambda labels)

Output
  royal-society-of-chemistry-article-template/figures/dataset_characterisation.png/.pdf
  plus headline stats printed to stdout (quoted in the manuscript text).
"""
import os
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MG_ROOT = HERE.parent                      # .../mattergen
PROJ = MG_ROOT.parent                      # .../interconnect_benchmark
RESULTS = PROJ / "results"
OUTDIR = PROJ / "royal-society-of-chemistry-article-template" / "figures"

CU, RU, W, CO = 6.7e-16, 5.1e-16, 1.05e-15, 1.2e-15
NONMETAL = 1e-10

# space-group number -> crystal system
def sg_to_system(n):
    if n <= 2: return "triclinic"
    if n <= 15: return "monoclinic"
    if n <= 74: return "orthorhombic"
    if n <= 142: return "tetragonal"
    if n <= 167: return "trigonal"
    if n <= 194: return "hexagonal"
    return "cubic"

SYSTEM_ORDER = ["cubic", "hexagonal", "tetragonal", "orthorhombic",
                "trigonal", "monoclinic", "triclinic"]

# colours (colour-blind-safe-ish, muted)
C_BAR = "#4878A8"      # steel blue
C_ECOH = "#4878A8"
C_RHO = "#B15555"
REF_COLORS = {"Cu": "#E69F00", "Ru": "#009E73", "W": "#2B3A55", "Co": "#9467BD"}


def parse_txt(path, key):
    with open(path) as f:
        for line in f:
            if key in line:
                try:
                    return float(line.split(":")[-1].strip())
                except ValueError:
                    return None
    return None


def load_dataset():
    tr = pd.read_csv(MG_ROOT / "datasets/tsm_only/train.csv")
    va = pd.read_csv(MG_ROOT / "datasets/tsm_only/val.csv")
    df = pd.concat([tr, va], ignore_index=True)
    df["mat_id"] = df["material_id"].astype(str).str.replace("^tsm_", "", regex=True)

    ecoh, rho = {}, {}
    for m in df["mat_id"]:
        d = RESULTS / m
        p = d / "cohesive_energy.txt"
        if p.is_file():
            v = parse_txt(p, "Cohesive Energy Per Atom")
            if v is not None:
                ecoh[m] = v
        p = d / "rho_lambda.txt"
        if p.is_file():
            v = parse_txt(p, "rho_lambda_CMFP")
            if v is not None and v > 0:
                rho[m] = v
    df["e_coh"] = df["mat_id"].map(ecoh)
    df["rho0_lambda"] = df["mat_id"].map(rho)
    return df


def element_fractions(df):
    """Fraction of structures containing each element (from chemical_system)."""
    c = Counter()
    for cs in df["chemical_system"]:
        for el in str(cs).split("-"):
            c[el] += 1
    n = len(df)
    return {el: cnt / n for el, cnt in c.items()}


def sg_number_from_cif(cif):
    m = re.search(r"_symmetry_Int_Tables_number\s+(\d+)", cif)
    return int(m.group(1)) if m else None


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    n = len(df)

    # ---- symmetry: prefer the CSV space-group symbol -> number via pymatgen
    from pymatgen.symmetry.groups import SpaceGroup
    sg_num = []
    cache = {}
    for sym in df["space_group"]:
        if sym in cache:
            sg_num.append(cache[sym]); continue
        try:
            num = SpaceGroup(sym).int_number
        except Exception:
            num = None
        cache[sym] = num
        sg_num.append(num)
    df["sg_number"] = sg_num
    df["crystal_system"] = [sg_to_system(x) if x else "unknown" for x in df["sg_number"]]

    # ---- headline stats for the manuscript text
    lab_e = df["e_coh"].notna().sum()
    lab_r = df["rho0_lambda"].notna().sum()
    met = df[(df["rho0_lambda"].notna()) & (df["rho0_lambda"] <= NONMETAL)]
    # physical E_coh window: exclude the lanthanide isolated-atom-reference
    # artifact (E_coh << -15 eV/atom) and unbound (positive) entries
    E_LO, E_HI = -15.0, 0.0
    phys = df["e_coh"].between(E_LO, E_HI)
    print(f"E_coh outliers: {(df['e_coh'] < E_LO).sum()} below {E_LO}; "
          f"{(df['e_coh'] > 0).sum()} positive; {phys.sum()} within physical window")
    print(f"structures: {n}; E_coh labels: {lab_e}; rho labels: {lab_r}; metallic: {len(met)}")
    print(f"dataset sub-Cu: {(met['rho0_lambda'] < CU).sum()} "
          f"({100*(met['rho0_lambda'] < CU).mean():.1f}%); "
          f"sub-Ru: {(met['rho0_lambda'] < RU).sum()}")
    print(f"median rho0_lambda: {met['rho0_lambda'].median():.3e}; "
          f"median E_coh: {df['e_coh'].median():.2f}; "
          f"median atoms/cell: {df['num_sites'].median():.0f}")
    top_sg = df["space_group"].value_counts().head(5)
    print("top space groups:", dict(top_sg))
    cs_frac = df["crystal_system"].value_counts(normalize=True)
    print("crystal systems:", {k: round(100*v, 1) for k, v in cs_frac.items()})
    hexcub = cs_frac.get("hexagonal", 0) + cs_frac.get("cubic", 0) + cs_frac.get("tetragonal", 0)
    print(f"hex+cubic+tet fraction: {100*hexcub:.1f}%")
    # correlation between objectives (labelled-metallic subset, physical window)
    sub = met.dropna(subset=["e_coh"])
    sub = sub[sub["e_coh"].between(E_LO, E_HI)]
    r = np.corrcoef(sub["e_coh"], np.log10(sub["rho0_lambda"]))[0, 1]
    print(f"Pearson r (E_coh, log10 rho): {r:.2f}  [n={len(sub)}]")

    # ================= figure =================
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
        "font.family": "sans-serif",
        "figure.dpi": 300,
    })
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.6))
    (axA, axB, axC), (axD, axE, axF) = axes

    # (a) element frequency
    ef = element_fractions(df)
    top = sorted(ef.items(), key=lambda kv: -kv[1])[:25]
    els, fr = zip(*top)
    axA.bar(range(len(els)), fr, color=C_BAR, width=0.72)
    axA.set_xticks(range(len(els)))
    axA.set_xticklabels(els, rotation=90)
    axA.set_ylabel("Fraction of structures")
    axA.set_title("Element prevalence (top 25)")

    # (b) crystal systems
    cs = df["crystal_system"].value_counts(normalize=True).reindex(SYSTEM_ORDER).fillna(0)
    axB.bar(range(len(cs)), cs.values, color=C_BAR, width=0.62)
    axB.set_xticks(range(len(cs)))
    axB.set_xticklabels(cs.index, rotation=35, ha="right")
    axB.set_ylabel("Fraction")
    axB.set_title("Crystal system")
    # annotate top space groups inside the panel
    lines = [f"{s}: {c/n*100:.0f}%" for s, c in top_sg.head(3).items()]
    axB.text(0.97, 0.95, "top space groups\n" + "\n".join(lines),
             transform=axB.transAxes, ha="right", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", lw=0.6))

    # (c) atoms per cell
    bins = np.arange(0.5, 21.5, 1)
    axC.hist(df["num_sites"], bins=bins, color=C_BAR, edgecolor="white", lw=0.4)
    axC.set_xlabel("Atoms per unit cell")
    axC.set_ylabel("Structures")
    axC.set_title("Cell size")
    axC.axvline(df["num_sites"].median(), color="0.25", ls="--", lw=0.9)
    axC.text(df["num_sites"].median() + 0.4, axC.get_ylim()[1]*0.92,
             f"median {df['num_sites'].median():.0f}", fontsize=7.5, color="0.25")

    # (d) E_coh distribution (physical window; lanthanide-reference outliers
    #     and positive entries are flagged in the SI, not plotted)
    e_phys = df.loc[phys, "e_coh"]
    axD.hist(e_phys, bins=np.arange(E_LO, E_HI + 0.25, 0.25), color=C_ECOH,
             edgecolor="white", lw=0.3)
    axD.set_xlabel(r"$E_\mathrm{coh}$ (eV/atom)")
    axD.set_ylabel("Structures")
    axD.set_title(rf"Cohesive energy  ($n$={phys.sum():,})")
    for name, ec in [("Cu", -3.49), ("Ru", -6.74), ("W", -8.90)]:
        axD.axvline(ec, color=REF_COLORS[name], lw=1.1, ls="--")
        axD.text(ec, axD.get_ylim()[1]*0.97, f"{name} ", color=REF_COLORS[name],
                 fontsize=7.5, ha="right", va="top", rotation=90)

    # (e) rho distribution (log); axis truncated at 1e-12 for readability
    rho = met["rho0_lambda"].values
    RHO_HI = 1e-12
    n_above = int((rho > RHO_HI).sum())
    axE.hist(rho[rho <= RHO_HI], bins=np.logspace(-15.6, -12, 40),
             color=C_RHO, edgecolor="white", lw=0.3)
    axE.set_xscale("log")
    axE.set_xlim(2.5e-16, RHO_HI)
    axE.set_xlabel(r"$\rho_0\lambda$ ($\Omega\,\mathrm{m}^2$)")
    axE.set_ylabel("Structures")
    axE.set_title(rf"Transport label  ($n$={len(met):,} metallic)")
    for name, val in [("Ru", RU), ("Cu", CU)]:
        axE.axvline(val, color=REF_COLORS[name], lw=1.1, ls="--")
    axE.text(RU, axE.get_ylim()[1]*0.96, "Ru ", color=REF_COLORS["Ru"],
             fontsize=7.5, ha="right", va="top", rotation=90)
    axE.text(CU, axE.get_ylim()[1]*0.96, " Cu", color=REF_COLORS["Cu"],
             fontsize=7.5, ha="left", va="top", rotation=90)
    n_subcu = (met["rho0_lambda"] < CU).sum()
    axE.text(0.97, 0.86,
             f"below Cu:\n{n_subcu}/{len(met)} ({100*n_subcu/len(met):.1f}%)\n"
             f"$>10^{{-12}}$: {n_above} (off-scale)",
             transform=axE.transAxes, ha="right", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", lw=0.6))

    # (f) property landscape (physical E_coh window)
    axF.scatter(sub["e_coh"], sub["rho0_lambda"], s=5, c="0.55", alpha=0.35, lw=0)
    for name, val, ec in [("Cu", CU, -3.49), ("Ru", RU, -6.74), ("W", W, -8.90), ("Co", CO, -4.39)]:
        axF.scatter([ec], [val], marker="D", s=42, c=REF_COLORS[name],
                    edgecolors="black", linewidths=0.6, zorder=5)
        axF.annotate(name, (ec, val), textcoords="offset points", xytext=(5, 4),
                     fontsize=8, fontweight="bold", color=REF_COLORS[name])
    axF.axhline(CU, color=REF_COLORS["Cu"], lw=0.8, ls=":", alpha=0.7)
    axF.set_yscale("log")
    axF.set_xlim(E_LO, 0.2)
    axF.set_ylim(2.5e-16, 3e-13)
    axF.set_xlabel(r"$E_\mathrm{coh}$ (eV/atom)")
    axF.set_ylabel(r"$\rho_0\lambda$ ($\Omega\,\mathrm{m}^2$)")
    axF.set_title(rf"Joint property landscape  ($n$={len(sub):,})")
    axF.annotate("", xy=(-13.2, 3.6e-16), xytext=(-9.0, 9e-16),
                 arrowprops=dict(arrowstyle="->", color="0.2", lw=1.1))
    axF.annotate("target", xy=(-12.9, 5.5e-16), fontsize=8, color="0.2",
                 ha="left", va="center")

    for ax, letter in zip(axes.ravel(), "abcdef"):
        ax.text(-0.14, 1.06, f"({letter})", transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.6, h_pad=1.8)
    for ext in ("png", "pdf"):
        fig.savefig(OUTDIR / f"dataset_characterisation.{ext}", dpi=400,
                    bbox_inches="tight")
    print(f"wrote {OUTDIR}/dataset_characterisation.png/.pdf")


if __name__ == "__main__":
    main()
