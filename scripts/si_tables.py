#!/usr/bin/env python3
"""Regenerate the Supplementary Information result tables from the DFT sweep.

Reads the aggregated Pareto-sweep results (``pareto_front.json``, produced by
``mattergen/scripts/collect_pareto_results.py``) and emits the LaTeX table
bodies embedded in ``topoconnect_SI.tex``:

  * Table S8  -- full 4x4 guidance-sweep grid (16 rows),
  * Table S9  -- transport guidance scale marginalised over gamma_E,
  * Table S10 -- the unique (composition, space-group) crystals with rho0_lambda
                 below copper (deduplicated; multiplicities sum to the raw
                 sub-copper generation count).

It also prints the headline numbers (generations, valid-metallic count,
sub-Cu / sub-Ru counts, Pareto front) so they can be checked against the text.

Usage:
    python si_tables.py [--json PATH] [--outdir DIR]

Default JSON path is relative to this file, assuming the standard project
layout (.../interconnect_benchmark/mattergen/outputs/pareto_sweep/).
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CU = 6.7e-16   # Cu rho0_lambda (Ohm m^2)
RU = 5.1e-16   # Ru rho0_lambda (Ohm m^2)
NONMETAL = 1e-10          # rho0_lambda above this is a non-metallic outlier
N_PER_CELL = 64           # structures generated per guidance combination
GAMMAS = [0.5, 1.0, 2.0, 4.0]

HERE = Path(__file__).resolve().parent
DEFAULT_JSON = HERE.parent / "mattergen" / "outputs" / "pareto_sweep" / "pareto_front.json"


def sg_latex(sym: str) -> str:
    """Hermann-Mauguin symbol -> RSC style: italic letters, upright digits,
    subscripts for screw axes, overbar for inversion axes."""
    s = sym.replace("_", "\u0000_")  # tag subscript markers
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch == "\u0000":            # subscript: _<digits>
            i += 2                    # skip marker and '_'
            digits = ""
            while i < len(s) and s[i].isdigit():
                digits += s[i]; i += 1
            out.append(f"$_{{{digits}}}$")
        elif ch == "-":               # inversion axis: -<digit> -> overbar
            i += 1
            out.append(f"$\\bar{{{s[i]}}}$"); i += 1
        elif ch.isalpha():
            letters = ""
            while i < len(s) and s[i].isalpha():
                letters += s[i]; i += 1
            out.append(f"\\emph{{{letters}}}")
        else:
            out.append(ch); i += 1
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, default=DEFAULT_JSON, help="aggregated pareto_front.json")
    ap.add_argument("--outdir", type=Path, default=Path("/tmp"), help="where to write *.tex bodies")
    args = ap.parse_args()

    data = json.loads(args.json.read_text())
    both = [d for d in data if d.get("dft_cohesive_energy") is not None and d.get("dft_rho0_lambda") is not None]
    both_noC = [d for d in both if not re.match(r"^C\d*$", d["formula"])]   # drop diamond false positives
    metallic = [d for d in both_noC if d["dft_rho0_lambda"] <= NONMETAL]
    sub_cu = [d for d in metallic if d["dft_rho0_lambda"] < CU]
    sub_ru = [d for d in metallic if d["dft_rho0_lambda"] < RU]

    print(f"generated (raw):            {len(data)}")
    print(f"with both properties:       {len(both)}")
    print(f"valid metallic candidates:  {len(metallic)}")
    print(f"sub-Cu generations:         {len(sub_cu)}")
    print(f"sub-Ru generations:         {len(sub_ru)}")
    print(f"unique formulae (metallic): {len({d['formula'] for d in metallic})}")
    print(f"unique space groups:        {len({d['space_group'] for d in metallic})}")

    # ---- guidance grid (Table S8) ----
    grid = {}
    for gE in GAMMAS:
        for gR in GAMMAS:
            cell = [d for d in metallic if d["gamma_ecoh"] == gE and d["gamma_rho"] == gR]
            grid[(gE, gR)] = (
                np.median([d["dft_rho0_lambda"] for d in cell]),
                100 * np.mean([d["dft_rho0_lambda"] < CU for d in cell]),
                len(cell),
                np.median([d["dft_cohesive_energy"] for d in cell]),
            )
    s8 = []
    for gE in GAMMAS:
        for gR in GAMMAS:
            med, fcu, n, med_e = grid[(gE, gR)]
            s8.append(f"{gE:g} & {gR:g} & {n} & {100*n/N_PER_CELL:.1f} & "
                      f"${med*1e16:.2f}\\times10^{{-16}}$ & {fcu:.1f} & ${med_e:.2f}$ \\\\")
    (args.outdir / "si_grid_table.tex").write_text("\n".join(s8))

    # ---- marginal over gamma_E (Table S9) ----
    s9 = []
    for gR in GAMMAS:
        cell = [d for d in metallic if d["gamma_rho"] == gR]
        med = np.median([d["dft_rho0_lambda"] for d in cell])
        fcu = 100 * np.mean([d["dft_rho0_lambda"] < CU for d in cell])
        s9.append(f"{gR:g} & {len(cell)} & ${med*1e16:.2f}\\times10^{{-16}}$ & {fcu:.1f} \\\\")
    (args.outdir / "si_marginal_table.tex").write_text("\n".join(s9))

    # ---- unique sub-Cu crystals (Table S10) ----
    groups = defaultdict(list)
    for d in sub_cu:
        groups[(d["formula"], d["sg_number"])].append(d)
    uniq = []
    for (_, sgn), members in groups.items():
        best = min(members, key=lambda x: x["dft_rho0_lambda"])
        uniq.append({**best, "count": len(members)})
    assert sum(u["count"] for u in uniq) == len(sub_cu)
    print(f"unique sub-Cu (formula, sg): {len(uniq)} (multiplicities sum to {len(sub_cu)})")
    print("top multiplicities:", Counter((d['formula'], d['sg_number']) for d in sub_cu).most_common(3))

    s10 = []
    for k, u in enumerate(sorted(uniq, key=lambda x: x["dft_rho0_lambda"]), 1):
        rho = u["dft_rho0_lambda"]
        star = "$\\ast$" if rho < RU else ""
        s10.append(
            f"{k} & \\ce{{{u['formula']}}}{star} & {sg_latex(u['space_group'])} ({u['sg_number']}) & "
            f"{u['n_atoms']} & ${rho/1e-16:.2f}\\times10^{{-16}}$ & {rho/CU:.2f} & "
            f"${u['dft_cohesive_energy']:.2f}$ & {u['count']} & {u['gamma_ecoh']:g}/{u['gamma_rho']:g} \\\\"
        )
    (args.outdir / "si_subcu_table.tex").write_text("\n".join(s10))
    print(f"wrote table bodies to {args.outdir}/si_{{grid,marginal,subcu}}_table.tex")


if __name__ == "__main__":
    main()
