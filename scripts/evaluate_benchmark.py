#!/usr/bin/env python3
"""Unified model-agnostic evaluation script for TopIC-Bench.

Given generated crystal structures (.extxyz or a directory/glob of CIFs) and
their DFT evaluation directory/JSON, emits all TopIC-Bench benchmark metrics
as JSON:

  * Structural quality: validity (min interatomic distance >= 0.7 A and/or
    relaxation survival), uniqueness, and novelty against the frozen 5,093
    (reduced_formula, sg_number) pairs of the modelled subset.
  * Conditioning fidelity: |E_coh - E_coh*|, |log10(rho0_lambda) - log10(rho0_lambda*)|,
    and joint target-hit rate (|dE_coh| < 0.5 eV/atom and |d log10(rho0_lambda)| < 0.3).
  * Multi-objective quality: 2D Pareto hypervolume relative to the fixed
    reference point (E_coh, rho0_lambda) = (0.0 eV/atom, 2.0e-15 Ohm*m^2),
    number of deduplicated non-dominated candidates, median rho0_lambda, and
    fractions of valid metallic candidates below Cu (6.7e-16) and Ru (5.1e-16).
  * Optional joins: estimated TSM fraction (tsm_generation_ratio.py summary JSON)
    and MP+Alexandria stability / novelty / S.U.N. (evaluate_sun_archive.sh JSON).

Usage:
    python scripts/evaluate_benchmark.py \\
        --name M4 \\
        --generated "outputs/pareto_sweep/ecoh_*_rho_*/generated_crystals.extxyz" \\
        --dft-json outputs/pareto_sweep/pareto_front.json \\
        --out metrics_M4.json
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "mattergen" / "scripts"))

CU = 6.7e-16
RU = 5.1e-16
NONMETAL = 1e-10
ECOH_MIN, ECOH_MAX = -15.0, 0.0
HV_REF_ECOH = 0.0
HV_REF_RHO = 2.0e-15


def load_novelty_reference(ref_path: Path | None = None) -> set[tuple[str, int]]:
    path = ref_path or (REPO / "splits" / "novelty_reference_pairs.json")
    if path.is_file():
        data = json.loads(path.read_text())
        return {(str(f), int(sg)) for f, sg in data["pairs"]}
    from baseline_random import load_reference
    ref_pairs, _, _ = load_reference()
    return ref_pairs


def struct_key_and_valid(structure, min_dist: float = 0.7) -> tuple[bool, tuple[str, int]]:
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    if len(structure) == 0:
        return False, ("", 1)
    if len(structure) > 1:
        dm = structure.distance_matrix.copy()
        np.fill_diagonal(dm, np.inf)
        if float(dm.min()) < min_dist:
            return False, ("", 1)
    try:
        rf = structure.composition.reduced_formula
        sg = int(SpacegroupAnalyzer(structure, symprec=0.1).get_space_group_number())
    except Exception:
        rf, sg = structure.composition.formula, 1
    return True, (rf, sg)


def compute_hypervolume_2d(points: list[tuple[float, float]], ref: tuple[float, float]) -> float:
    """Exact 2D hypervolume for minimisation of (E_coh, rho0_lambda) below ref."""
    rx, ry = ref
    pts = [(x, y) for x, y in points if x < rx and y < ry]
    if not pts:
        return 0.0
    pts.sort(key=lambda p: (p[0], p[1]))
    hv = 0.0
    best_y = ry
    for i, (x, y) in enumerate(pts):
        if y < best_y:
            next_x = pts[i + 1][0] if i + 1 < len(pts) else rx
            # Sweep-line over non-dominated envelope
            best_y = y
    # Clean non-dominated sweep from lowest x to rx
    nd = []
    min_y = float("inf")
    for x, y in pts:
        if y < min_y:
            nd.append((x, y))
            min_y = y
    for i, (x, y) in enumerate(nd):
        x_next = nd[i + 1][0] if i + 1 < len(nd) else rx
        hv += (x_next - x) * (ry - y)
    return float(hv)


def non_dominated_dedup(records: list[dict]) -> list[dict]:
    best_by_key: dict[tuple[str, int], dict] = {}
    for r in records:
        k = (r["reduced_formula"], int(r["sg_number"]))
        if k not in best_by_key or r["rho0_lambda"] < best_by_key[k]["rho0_lambda"]:
            best_by_key[k] = r
    uniq = list(best_by_key.values())
    front = []
    for a in uniq:
        dominated = any(
            (b["e_coh"] <= a["e_coh"] and b["rho0_lambda"] <= a["rho0_lambda"])
            and (b["e_coh"] < a["e_coh"] or b["rho0_lambda"] < a["rho0_lambda"])
            for b in uniq
        )
        if not dominated:
            front.append(a)
    front.sort(key=lambda x: x["rho0_lambda"])
    return front


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="Method identifier (e.g. M4)")
    ap.add_argument("--generated", help="Glob of generated .extxyz or .cif files for structural metrics")
    ap.add_argument("--dft-json", type=Path, help="Aggregated pareto_front.json (from collect_pareto_results.py)")
    ap.add_argument("--eval-dirs", help="Alternative to --dft-json: glob of evaluation/ directories")
    ap.add_argument("--n-generated", type=int, default=1024, help="Total generated count (default: 1024)")
    ap.add_argument("--ecoh-target", type=float, default=-6.0, help="Target E_coh* in eV/atom")
    ap.add_argument("--rho-target", type=float, default=5e-16, help="Target rho0_lambda* in Ohm*m^2")
    ap.add_argument("--reference", type=Path, default=None, help="Path to novelty_reference_pairs.json")
    ap.add_argument("--tsm-summary", type=Path, default=None, help="Optional <method>_summary.json from tsm_generation_ratio.py")
    ap.add_argument("--sun-metrics", type=Path, default=None, help="Optional sun_evaluation/metrics.json")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON path")
    args = ap.parse_args()

    ref_pairs = load_novelty_reference(args.reference)
    result: dict = {"method": args.name}

    # 1. Structural validity / uniqueness / novelty on raw generations (if provided)
    if args.generated:
        import ase.io
        from pymatgen.core import Structure
        from pymatgen.io.ase import AseAtomsAdaptor

        paths = sorted(glob.glob(args.generated))
        n_total, keys = 0, []
        for p in paths:
            if p.endswith(".cif"):
                n_total += 1
                ok, k = struct_key_and_valid(Structure.from_file(p))
                if ok:
                    keys.append(k)
            else:
                for atoms in ase.io.read(p, index=":"):
                    n_total += 1
                    ok, k = struct_key_and_valid(AseAtomsAdaptor.get_structure(atoms))
                    if ok:
                        keys.append(k)
        n_valid = len(keys)
        result["structural"] = {
            "n_generated": n_total,
            "n_geom_valid": n_valid,
            "geom_validity_pct": round(100.0 * n_valid / max(n_total, 1), 1),
            "uniqueness_pct": round(100.0 * len(set(keys)) / max(n_valid, 1), 1),
            "novelty_pct": round(100.0 * sum(k not in ref_pairs for k in keys) / max(n_valid, 1), 1),
        }

    # 2. DFT property, conditioning-fidelity, and Pareto metrics
    entries = []
    if args.dft_json and args.dft_json.is_file():
        raw = json.loads(args.dft_json.read_text())
        entries = raw.get("all_results", raw) if isinstance(raw, dict) else raw
    elif args.eval_dirs:
        from collect_pareto_results import collect_from_eval_dir
        for d in sorted(glob.glob(args.eval_dirs)):
            entries.extend(collect_from_eval_dir(d))

    if entries:
        from pymatgen.core.composition import Composition

        n_relaxed = len(entries)
        both = [e for e in entries if e.get("dft_cohesive_energy") is not None and e.get("dft_rho0_lambda") is not None]
        metallic = []
        for e in both:
            ec = float(e["dft_cohesive_energy"])
            rh = float(e["dft_rho0_lambda"])
            raw_formula = str(e.get("formula", ""))
            try:
                rf = Composition(raw_formula).reduced_formula
            except Exception:
                rf = raw_formula
            if rf == "C":
                continue
            if ECOH_MIN <= ec <= ECOH_MAX and 0.0 < rh <= NONMETAL:
                metallic.append({
                    "reduced_formula": rf,
                    "sg_number": int(e.get("sg_number", 1)),
                    "e_coh": ec,
                    "rho0_lambda": rh,
                })

        ecohs = np.array([m["e_coh"] for m in metallic], dtype=float)
        rhos = np.array([m["rho0_lambda"] for m in metallic], dtype=float)
        log_rhos = np.log10(rhos) if len(rhos) else np.array([])
        log_target = math.log10(args.rho_target)

        de = np.abs(ecohs - args.ecoh_target) if len(ecohs) else np.array([])
        dlr = np.abs(log_rhos - log_target) if len(log_rhos) else np.array([])
        hits = (de < 0.5) & (dlr < 0.3) if len(ecohs) else np.array([])

        hv = compute_hypervolume_2d(
            [(m["e_coh"], m["rho0_lambda"]) for m in metallic],
            (HV_REF_ECOH, HV_REF_RHO),
        )
        pareto = non_dominated_dedup(metallic)

        result["relaxation_and_dft"] = {
            "n_requested": args.n_generated,
            "n_relaxed": n_relaxed,
            "relaxation_survival_pct": round(100.0 * n_relaxed / max(args.n_generated, 1), 1),
            "n_with_both_dft": len(both),
            "dft_success_over_generated_pct": round(100.0 * len(both) / max(args.n_generated, 1), 1),
            "dft_success_over_relaxed_pct": round(100.0 * len(both) / max(n_relaxed, 1), 1),
            "n_valid_metallic": len(metallic),
        }
        result["conditioning_fidelity"] = {
            "ecoh_target_eV_per_atom": args.ecoh_target,
            "rho0_lambda_target_Ohm_m2": args.rho_target,
            "mae_ecoh_eV_per_atom": float(np.mean(de)) if len(de) else None,
            "mae_log10_rho0_lambda": float(np.mean(dlr)) if len(dlr) else None,
            "joint_target_hit_rate_pct": round(100.0 * float(np.mean(hits)), 2) if len(hits) else None,
        }
        result["multi_objective"] = {
            "median_rho0_lambda_Ohm_m2": float(np.median(rhos)) if len(rhos) else None,
            "below_cu_pct": round(100.0 * float(np.mean(rhos < CU)), 1) if len(rhos) else None,
            "below_ru_pct": round(100.0 * float(np.mean(rhos < RU)), 1) if len(rhos) else None,
            "n_below_cu": int(np.sum(rhos < CU)) if len(rhos) else 0,
            "n_below_ru": int(np.sum(rhos < RU)) if len(rhos) else 0,
            "hypervolume_ref": {"e_coh": HV_REF_ECOH, "rho0_lambda": HV_REF_RHO},
            "pareto_hypervolume": hv,
            "n_pareto_optimal": len(pareto),
            "pareto_front": pareto,
        }

    if args.tsm_summary and args.tsm_summary.is_file():
        tsm = json.loads(args.tsm_summary.read_text())
        result["topological"] = {
            "tsm_fraction_pct": round(100.0 * tsm["all"]["tsm_fraction_estimate"], 1),
            "known_tsm_pct": round(100.0 * tsm["all"]["known_tsm_fraction"], 1),
        }

    if args.sun_metrics and args.sun_metrics.is_file():
        sm = {k: v["value"] for k, v in json.loads(args.sun_metrics.read_text()).items()}
        result["stability_mp_alexandria"] = {
            "stable_pct": round(100.0 * sm["frac_stable_structures"], 1),
            "new_pct": round(100.0 * sm["frac_novel_structures"], 1),
            "sun_pct": round(100.0 * sm["frac_novel_unique_stable_structures"], 1),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
