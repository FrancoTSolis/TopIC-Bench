#!/usr/bin/env python3
"""Classifier for "is this crystal a topological semimetal (HSPSM or HSLSM)?".

Trained on the He et al. (2025) topology reference built by build_topology_reference.py
(35,608 MP/ICSD entries: trivial, TI, TCI, HSPSM, HSLSM). Features need only the
structure: composition statistics of elemental properties and element fractions,
symmetry (space group, crystal system, inversion, nonsymmorphic operations) and electron
counting (valence electrons per primitive cell and their parity, which decides whether a
band insulator is possible at all).

  train   grouped 5-fold CV by chemical system (so held-out folds contain unseen element
          sets, as most generated crystals do), isotonic calibration of the out-of-fold
          scores, then a final model on all entries; writes the model and CV metrics.
  predict calibrated P(TSM) for CIF files or an extxyz.

Usage:
  python scripts/tsm_classifier.py train --reference outputs/tsm_reference/he2025_topology_reference.pkl.gz \
      --out outputs/tsm_reference/tsm_classifier.pkl
  python scripts/tsm_classifier.py predict --model outputs/tsm_reference/tsm_classifier.pkl \
      --cifs 'outputs/baselines/B2_prior/evaluation/cifs/*.cif' --out b2_tsm.csv
"""
import argparse
import glob
import gzip
import json
import pickle
from multiprocessing import Pool

import numpy as np
from pymatgen.core import Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ELEMENTS = [Element.from_Z(z) for z in range(1, 95)]
SYMBOLS = [e.symbol for e in ELEMENTS]
CRYSTAL_SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
PROPS = ["Z", "row", "group", "X", "atomic_radius", "atomic_mass", "mendeleev_no", "valence", "is_tm", "is_f"]


def valence(el):
    """Electrons outside the noble-gas core, with lanthanide/actinide f shells in the core."""
    if el.symbol == "He":
        return 2
    if 57 <= el.Z <= 71 or 89 <= el.Z <= 103:
        return 3
    g = el.group
    return g if g <= 12 else g - 10


def _elem_props(el):
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan
    return {"Z": el.Z, "row": el.row, "group": el.group, "X": num(el.X),
            "atomic_radius": num(el.atomic_radius), "atomic_mass": num(el.atomic_mass),
            "mendeleev_no": num(el.mendeleev_no), "valence": valence(el),
            "is_tm": float(el.is_transition_metal), "is_f": float(el.is_lanthanoid or el.is_actinoid)}


ELEM_PROPS = {e.symbol: _elem_props(e) for e in ELEMENTS}


def feature_names():
    names = []
    for p in PROPS:
        names += [f"{p}_mean", f"{p}_std", f"{p}_min", f"{p}_max"]
    names += [f"frac_{s}" for s in SYMBOLS]
    names += ["sg", "n_symops", "has_inversion", "nonsymmorphic"] + [f"cs_{c}" for c in CRYSTAL_SYSTEMS]
    names += ["nsites_prim", "n_elements", "vol_per_atom", "density", "lattice_anisotropy",
              "nval_prim", "nval_prim_mod2", "nval_prim_mod4", "nval_per_atom"]
    return names


def featurize(structure):
    """Feature vector for one pymatgen Structure (NaN where undefined)."""
    comp = structure.composition.fractional_composition
    species = list(comp.elements)
    els = [getattr(e, "symbol", str(e)) for e in species]
    w = np.array([comp[e] for e in species])
    feats = []
    for p in PROPS:
        v = np.array([ELEM_PROPS.get(e, {}).get(p, np.nan) for e in els], float)
        mean = np.nansum(w * v) / max(np.sum(w[~np.isnan(v)]), 1e-12) if np.any(~np.isnan(v)) else np.nan
        std = np.sqrt(np.nansum(w * (v - mean) ** 2)) if np.any(~np.isnan(v)) else np.nan
        feats += [mean, std, np.nanmin(v) if np.any(~np.isnan(v)) else np.nan,
                  np.nanmax(v) if np.any(~np.isnan(v)) else np.nan]
    frac = dict(zip(els, w))
    feats += [frac.get(s, 0.0) for s in SYMBOLS]

    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        sg = sga.get_space_group_number()
        ops = sga.get_symmetry_operations()
        has_inv = any(np.allclose(op.rotation_matrix, -np.eye(3)) for op in ops)
        hm = sga.get_space_group_symbol()
        nonsym = int("_" in hm or any(ch in set("abcnde") for ch in hm[1:]))
        cs = sga.get_crystal_system()
        prim = sga.find_primitive()
        n_ops = len(ops)
    except Exception:
        sg, has_inv, nonsym, cs, prim, n_ops = 1, False, 0, "triclinic", structure, 1
    feats += [sg, n_ops, float(has_inv), nonsym] + [float(cs == c) for c in CRYSTAL_SYSTEMS]

    nval = sum(valence(site.specie) if hasattr(site.specie, "Z") else 0 for site in prim)
    abc = np.array(structure.lattice.abc)
    feats += [len(prim), len(els), structure.volume / len(structure), structure.density,
              abc.max() / abc.min(), nval, nval % 2, nval % 4, nval / len(prim)]
    return np.array(feats, dtype=float)


def _featurize_dict(d):
    return featurize(Structure.from_dict(d))


def _featurize_cif(path):
    try:
        return featurize(Structure.from_file(path))
    except Exception:
        return np.full(len(feature_names()), np.nan)


def train(args):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    with gzip.open(args.reference, "rb") as f:
        ref = pickle.load(f)
    with Pool(args.workers) as pool:
        X = np.array(pool.map(_featurize_dict, [r["structure"] for r in ref], chunksize=64))
    from pymatgen.core import Composition
    y = np.array([r["is_tsm"] for r in ref], int)
    groups = np.array([Composition(r["reduced_formula"]).chemical_system for r in ref])
    print(f"features {X.shape}, TSM fraction {y.mean():.3f}, {len(set(groups))} chemical systems", flush=True)

    def model():
        return HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=63,
                                              min_samples_leaf=20, l2_regularization=1.0, random_state=0)

    oof = np.zeros(len(y))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        m = model().fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        print(f"fold {k}: AUC {roc_auc_score(y[te], oof[te]):.3f}", flush=True)
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
    cal = iso.predict(oof)
    bins = np.linspace(0, 1, 11)
    reliability = [{"bin": f"{lo:.1f}-{hi:.1f}", "n": int(((cal >= lo) & (cal < hi)).sum()),
                    "mean_pred": float(cal[(cal >= lo) & (cal < hi)].mean()) if ((cal >= lo) & (cal < hi)).any() else None,
                    "frac_tsm": float(y[(cal >= lo) & (cal < hi)].mean()) if ((cal >= lo) & (cal < hi)).any() else None}
                   for lo, hi in zip(bins[:-1], bins[1:])]
    intermetallic = np.array([all(e.is_metal for e in Composition(r["reduced_formula"]).elements) for r in ref])
    metrics = {"n": int(len(y)), "tsm_fraction": float(y.mean()), "cv": "GroupKFold(5) by chemical system",
               "roc_auc": float(roc_auc_score(y, oof)), "average_precision": float(average_precision_score(y, oof)),
               "brier_calibrated": float(brier_score_loss(y, cal)),
               "accuracy_at_0.5": float(((cal >= 0.5) == y).mean()),
               "precision_at_0.5": float(y[cal >= 0.5].mean()) if (cal >= 0.5).any() else None,
               "recall_at_0.5": float((cal[y == 1] >= 0.5).mean()),
               "mean_calibrated_vs_true": [float(cal.mean()), float(y.mean())],
               "intermetallic": {"n": int(intermetallic.sum()), "tsm_fraction": float(y[intermetallic].mean()),
                                 "roc_auc": float(roc_auc_score(y[intermetallic], oof[intermetallic])),
                                 "mean_calibrated": float(cal[intermetallic].mean())},
               "other": {"n": int((~intermetallic).sum()), "tsm_fraction": float(y[~intermetallic].mean()),
                         "roc_auc": float(roc_auc_score(y[~intermetallic], oof[~intermetallic])),
                         "mean_calibrated": float(cal[~intermetallic].mean())},
               "reliability": reliability}
    np.savez_compressed(args.out.rsplit(".", 1)[0] + "_oof.npz", oof=oof, calibrated=cal, y=y,
                        intermetallic=intermetallic)
    final = model().fit(X, y)
    with open(args.out, "wb") as f:
        pickle.dump({"model": final, "calibrator": iso, "features": feature_names(), "metrics": metrics}, f)
    json.dump(metrics, open(args.out.rsplit(".", 1)[0] + "_cv_metrics.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k != "reliability"}, indent=2))


def predict(args):
    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    paths = sorted(glob.glob(args.cifs))
    with Pool(args.workers) as pool:
        X = np.array(pool.map(_featurize_cif, paths, chunksize=16))
    ok = ~np.all(np.isnan(X), axis=1)
    p = np.full(len(paths), np.nan)
    p[ok] = bundle["calibrator"].predict(bundle["model"].predict_proba(X[ok])[:, 1])
    with open(args.out, "w") as f:
        f.write("cif,p_tsm\n")
        for path, v in zip(paths, p):
            f.write(f"{path},{v:.4f}\n")
    print(f"{len(paths)} structures, mean calibrated P(TSM) = {np.nanmean(p):.3f} -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--reference", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--cifs", required=True, help="glob of CIF files")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)


if __name__ == "__main__":
    main()
