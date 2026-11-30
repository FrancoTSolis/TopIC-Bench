#!/usr/bin/env python3
"""Fraction of generated crystals that are topological semimetals (HSPSM or HSLSM).

For each relaxed generated structure of a method with all interatomic distances of at least
0.7 A (collapsed structures are counted but not classified):
  1. if it matches a classified entry of the He et al. (2025) reference (pymatgen
     StructureMatcher with default tolerances, same reduced formula), take that entry's
     class;
  2. otherwise take the calibrated probability of tsm_classifier.py.
The estimated TSM fraction is the mean of these labels and probabilities. It is reported
over all valid relaxed structures, over metallic DFT-evaluated candidates (both properties
computed, 0 < rho0_lambda < 1e-10 Ohm m^2, pure carbon excluded as in the manuscript) and
over candidates below copper, with the known-match counts alongside.

Usage: python scripts/tsm_generation_ratio.py --method M2 \
           --eval_dirs 'outputs/baselines/B2_prior/evaluation' \
           --reference outputs/tsm_reference/he2025_topology_reference.pkl.gz \
           --model outputs/tsm_reference/tsm_classifier.pkl --out_dir outputs/tsm_generation_ratio
"""
import argparse
import csv
import glob
import gzip
import json
import pickle
import signal
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_pareto_results import collect_from_eval_dir  # noqa: E402
from tsm_classifier import featurize, feature_names  # noqa: E402

CU, NONMETAL = 6.7e-16, 1e-10
ECOH_RANGE = (-15.0, 0.0)  # eV/atom, as in analyze_backbones.py
MIN_DISTANCE = 0.7  # Angstrom; the benchmark's validity cut
N_FEATURES = len(feature_names())
MATTERGEN_ROOT = Path(__file__).resolve().parent.parent
_REF = None


def _init(ref_path):
    global _REF
    with gzip.open(ref_path, "rb") as f:
        ref = pickle.load(f)
    by_formula = defaultdict(list)
    for r in ref:
        by_formula[r["reduced_formula"]].append(r)
    _REF = by_formula


def _resolve(path):
    p = Path(path)
    return p if p.is_absolute() else MATTERGEN_ROOT / p


class _Timeout(BaseException):
    pass


def _raise_timeout(signum, frame):
    raise _Timeout()


def _process(entry, limit=60):
    path = _resolve(entry["cif_file"])
    try:
        s = Structure.from_file(path)
    except Exception:
        return None
    row = {"cif": str(path), "formula": s.composition.reduced_formula,
           "ecoh": entry.get("dft_cohesive_energy"), "rho": entry.get("dft_rho0_lambda")}
    if len(s) > 1 and (s.distance_matrix + 99 * np.eye(len(s))).min() < MIN_DISTANCE:
        return {**row, "valid": 0, "match_id": "", "match_type": "", "match_is_tsm": "", "timed_out": 0,
                "features": np.full(N_FEATURES, np.nan)}
    signal.signal(signal.SIGALRM, _raise_timeout)
    match, timed_out = None, False
    matcher = StructureMatcher()
    signal.alarm(limit)
    try:
        for r in _REF.get(s.composition.reduced_formula, []):
            try:
                if matcher.fit(s, Structure.from_dict(r["structure"])):
                    match = r
                    break
            except Exception:
                continue
    except _Timeout:
        timed_out = True
    finally:
        signal.alarm(0)
    signal.alarm(limit)
    try:
        feats = featurize(s)
    except _Timeout:
        feats, timed_out = np.full(N_FEATURES, np.nan), True
    finally:
        signal.alarm(0)
    return {**row, "valid": 1,
            "match_id": match["ID"] if match else "", "match_type": match["MAT_TYPE"] if match else "",
            "match_is_tsm": (int(match["is_tsm"]) if match else ""), "timed_out": int(timed_out),
            "features": feats}


def _read_rows(path):
    def num(x, cast=float):
        return cast(x) if x not in ("", "nan", "None") else None
    rows = []
    for r in csv.DictReader(open(path)):
        r["valid"] = int(r["valid"])
        r["timed_out"] = int(r["timed_out"])
        r["ecoh"], r["rho"] = num(r["ecoh"]), num(r["rho"])
        r["match_is_tsm"] = int(float(r["match_is_tsm"])) if r["match_is_tsm"] != "" else ""
        r["p_tsm"] = float(r["p_tsm"]) if r["p_tsm"] not in ("", "nan") else np.nan
        r["tsm_estimate"] = float(r["tsm_estimate"]) if r["tsm_estimate"] not in ("", "nan") else np.nan
        rows.append(r)
    return rows


def summarise(rows, mask):
    sub = [r for r, m in zip(rows, mask) if m]
    if not sub:
        return {"n": 0}
    lab = np.array([r["tsm_estimate"] for r in sub])
    matched = [r for r in sub if r["match_id"]]
    return {"n": len(sub), "tsm_fraction_estimate": float(lab.mean()),
            "known_match_fraction": len(matched) / len(sub),
            "known_tsm_fraction": sum(r["match_is_tsm"] == 1 for r in matched) / len(sub),
            "classifier_mean_unmatched": float(np.mean([r["p_tsm"] for r in sub if not r["match_id"]]))
            if len(matched) < len(sub) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--eval_dirs", help="glob of evaluation directories (DFT read from results/)")
    src.add_argument("--entries_json", help="frozen aggregate such as pareto_front.json (same keys)")
    src.add_argument("--from_csv", action="store_true",
                     help="re-summarise <out_dir>/<method>_per_structure.csv without re-matching")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    out = Path(args.out_dir)
    if args.from_csv:
        rows = _read_rows(out / f"{args.method}_per_structure.csv")
        entries = rows
        source = json.load(open(out / f"{args.method}_summary.json")).get("source")
    else:
        entries = []
        if args.entries_json:
            entries = json.load(open(args.entries_json))
        else:
            for d in sorted(glob.glob(args.eval_dirs)):
                entries += collect_from_eval_dir(d)
        source = args.entries_json or args.eval_dirs
        with Pool(args.workers, initializer=_init, initargs=(args.reference,)) as pool:
            rows = [r for r in pool.map(_process, entries, chunksize=8) if r is not None]
        X = np.array([r.pop("features") for r in rows])
        valid = np.array([r["valid"] == 1 for r in rows])
        p = np.full(len(rows), np.nan)
        p[valid] = bundle["calibrator"].predict(bundle["model"].predict_proba(X[valid])[:, 1])
        for r, v in zip(rows, p):
            r["p_tsm"] = float(v)
            r["tsm_estimate"] = (float(r["match_is_tsm"]) if r["match_id"] else float(v)) if r["valid"] else np.nan
    valid = np.array([r["valid"] == 1 for r in rows])

    rho = np.array([r["rho"] if r["rho"] is not None else np.nan for r in rows], float)
    ecoh = np.array([r["ecoh"] if r["ecoh"] is not None else np.nan for r in rows], float)
    both = np.array([r["ecoh"] is not None and r["rho"] is not None for r in rows])
    # pure-carbon cells get a spurious finite rho0_lambda from the PBE gap (excluded in the manuscript too);
    # E_coh outside [-15, 0] eV/atom marks a failed DFT run
    metallic = (valid & both & (rho > 0) & (rho < NONMETAL) & (ecoh >= ECOH_RANGE[0]) & (ecoh <= ECOH_RANGE[1])
                & np.array([r["formula"] != "C" for r in rows]))
    summary = {"method": args.method, "source": source, "n_entries": len(entries),
               "n_relaxed": len(rows), "n_invalid_min_distance": int((~valid).sum()),
               "n_timed_out": int(sum(r["timed_out"] for r in rows)),
               "all": summarise(rows, valid),
               "metallic": summarise(rows, metallic),
               "sub_cu": summarise(rows, metallic & (rho < CU)),
               "classifier_cv": {k: bundle["metrics"][k] for k in ("roc_auc", "average_precision")},
               "classifier_cv_intermetallic_auc": bundle["metrics"]["intermetallic"]["roc_auc"]}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.method}_per_structure.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(out / f"{args.method}_summary.json", "w"), indent=2)
    a, m, c = summary["all"], summary["metallic"], summary["sub_cu"]
    print(f"{args.method}: valid n={a['n']} of {len(rows)} TSM {100 * a['tsm_fraction_estimate']:.1f}% "
          f"(known matches {100 * a['known_match_fraction']:.1f}%, known TSM {100 * a['known_tsm_fraction']:.1f}%); "
          f"metallic n={m['n']} {100 * m.get('tsm_fraction_estimate', float('nan')):.1f}%; "
          f"sub-Cu n={c['n']} {100 * c.get('tsm_fraction_estimate', float('nan')):.1f}%")


if __name__ == "__main__":
    main()
