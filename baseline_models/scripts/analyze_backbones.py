#!/usr/bin/env python3
"""Assemble the backbone comparison (Table 4 / SI S8.3) + Pareto plot from the
DFT-evaluated guidance sweeps of DiffCSP / DiffCSP++ / MatterGen.

Metrics (per backbone), all on the identical relaxation+DFT pipeline:
  Validity   = relaxed CIFs / 1024 generated (survived MatterSim relaxation)
  Uniqueness = unique reduced formulae / valid-metallic candidates
  Novelty    = valid-metallic candidates whose reduced formula is absent from the
               modelled-subset reference (tsm_only), matching the paper's
               composition-based novelty definition
  DFT success= candidates with an E_coh result / relaxed CIFs
  Median rho0*lambda, <Cu (%), <Ru (%): over valid metallic candidates
               (E_coh in [-15,0] eV/atom; 0 < rho0*lambda <= 1e-10 Ohm m^2)
"""
import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition

PROJ = Path(__file__).resolve().parents[2]
CU, RU = 6.7e-16, 5.1e-16
N_GEN = 1024

SWEEPS = {
    "MatterGen": PROJ / "mattergen/outputs/pareto_sweep",
    "DiffCSP++": PROJ / "baseline_models/outputs/sweep_diffcsppp",
    "DiffCSP":   PROJ / "baseline_models/outputs/sweep_diffcsp",
}


def parse_cohesive(fp):
    try:
        for l in open(fp):
            if "Cohesive Energy Per Atom" in l:
                m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", l.split(":")[-1])
                return float(m.group()) if m else None
    except Exception:
        return None


def parse_rho(fp):
    try:
        for l in open(fp):
            if "rho_lambda_CMFP" in l and ":" in l:
                m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", l.split(":")[-1])
                return float(m.group()) if m else None
    except Exception:
        return None


def reduce_formula(f):
    try:
        return Composition(f).reduced_formula
    except Exception:
        return None


def load_reference():
    """Unique reduced formulae of the modelled subset (tsm_only)."""
    forms = set()
    for split in ["train", "val"]:
        p = PROJ / f"mattergen/datasets/tsm_only/{split}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, usecols=["reduced_formula"])
        for f in df["reduced_formula"].dropna().unique():
            rf = reduce_formula(f)
            if rf:
                forms.add(rf)
    return forms


def candidate_records(sweep):
    """(grid_e, grid_r, reduced_formula, sg, ecoh, rho) per relaxed candidate."""
    recs = []
    for cif in glob.glob(f"{sweep}/ecoh_*/evaluation/candidates/*.cif"):
        name = Path(cif).stem                       # gen_011_Ag12Zn8_sg1
        m = re.match(r"gen_\d+_(.+)_sg(\d+)$", name)
        if not m:
            continue
        rf = reduce_formula(m.group(1))
        sg = int(m.group(2))
        evaldir = Path(cif).parent.parent           # .../evaluation
        rdir = evaldir / "results" / name
        ecoh = parse_cohesive(rdir / "cohesive_energy.txt") if (rdir / "cohesive_energy.txt").exists() else None
        rho = parse_rho(rdir / "rho_lambda.txt") if (rdir / "rho_lambda.txt").exists() else None
        gm = re.search(r"ecoh_([0-9.]+)_rho_([0-9.]+)", cif)
        recs.append(dict(ge=float(gm.group(1)), gr=float(gm.group(2)),
                         formula=rf, sg=sg, ecoh=ecoh, rho=rho))
    return recs


def metrics(recs, ref):
    n_cand = len(recs)
    n_dft = sum(1 for r in recs if r["ecoh"] is not None)
    vm = [r for r in recs if r["ecoh"] is not None and r["rho"] is not None
          and -15 <= r["ecoh"] <= 0 and 0 < r["rho"] <= 1e-10]
    rho = np.array([r["rho"] for r in vm]) if vm else np.array([])
    uforms = {r["formula"] for r in vm if r["formula"]}
    novel = [r for r in vm if r["formula"] and r["formula"] not in ref]
    return dict(
        validity=100 * n_cand / N_GEN,
        uniqueness=100 * len(uforms) / len(vm) if vm else float("nan"),
        novelty=100 * len(novel) / len(vm) if vm else float("nan"),
        dft_success=100 * n_dft / n_cand if n_cand else float("nan"),
        median_rho=float(np.median(rho)) if len(rho) else float("nan"),
        sub_cu=100 * (rho < CU).sum() / len(rho) if len(rho) else float("nan"),
        sub_ru=100 * (rho < RU).sum() / len(rho) if len(rho) else float("nan"),
        n_valid_metallic=len(vm), n_cand=n_cand,
        best_rho=float(rho.min()) if len(rho) else float("nan"),
        _vm=vm,
    )


def pareto_mask(ecoh, rho):
    c = np.column_stack([ecoh, rho])
    eff = np.ones(len(c), bool)
    for i, p in enumerate(c):
        if eff[i]:
            eff[eff] = np.any(c[eff] < p, axis=1) | np.all(c[eff] == p, axis=1)
            eff[i] = True
    return eff


def main():
    ref = load_reference()
    print(f"reference reduced formulae (modelled subset): {len(ref)}\n")
    allm = {}
    for lab, sw in SWEEPS.items():
        recs = candidate_records(sw)
        allm[lab] = metrics(recs, ref)

    hdr = f"{'Backbone':10} {'Valid':>6} {'Uniq':>6} {'Novel':>6} {'DFTok':>6} {'medRho':>9} {'<Cu':>5} {'<Ru':>5} {'nVM':>5}"
    print(hdr)
    for lab, m in allm.items():
        print(f"{lab:10} {m['validity']:6.1f} {m['uniqueness']:6.1f} {m['novelty']:6.1f} "
              f"{m['dft_success']:6.1f} {m['median_rho']:9.2e} {m['sub_cu']:5.1f} {m['sub_ru']:5.1f} {m['n_valid_metallic']:5d}")

    # ---- Pareto comparison plot ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    colors = {"MatterGen": "#1f77b4", "DiffCSP++": "#2ca02c", "DiffCSP": "#d62728"}
    for lab, m in allm.items():
        vm = m["_vm"]
        if not vm:
            continue
        e = np.array([r["ecoh"] for r in vm]); r = np.array([r["rho"] for r in vm])
        ax.scatter(e, r, s=14, alpha=0.35, color=colors[lab], label=f"{lab} (n={len(vm)})")
        pm = pareto_mask(e, r); si = np.argsort(e[pm])
        ax.plot(e[pm][si], r[pm][si], "-", color=colors[lab], lw=1.8, alpha=0.9)
    ax.axhline(CU, ls="--", color="orange", lw=1.2, label="Cu (6.7e-16)")
    ax.axhline(RU, ls="--", color="purple", lw=1.2, label="Ru (5.1e-16)")
    ax.set_yscale("log")
    ax.set_xlabel("Cohesive energy $E_\\mathrm{coh}$ (eV/atom)")
    ax.set_ylabel(r"$\rho_0\lambda$ ($\Omega\,\mathrm{m}^2$)")
    ax.set_title("Composable-guidance Pareto fronts by backbone")
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.grid(True, alpha=0.3, which="both")
    out = PROJ / "royal-society-of-chemistry-article-template/figures/backbone_pareto.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=200); print(f"\nplot -> {out}")


if __name__ == "__main__":
    main()
