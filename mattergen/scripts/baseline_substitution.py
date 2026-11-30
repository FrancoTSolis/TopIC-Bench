#!/usr/bin/env python3
"""B1 baseline: chemically informed elemental substitution.

A strong non-generative floor for the TopoConnect inverse-design benchmark.
Takes TSM template structures from the dataset and substitutes element species
with chemically similar ones (same periodic group; nearest covalent radius as a
tie-break) to produce novel compositions on known structural frameworks. This
tests how much of "novel candidate discovery" is achievable by trivial analogy,
which any generative model should beat.

Outputs (default outputs/baselines/B1_substitution/):
  - generated_crystals.extxyz   (for the shared evaluate_generated.py + DFT pipeline)
  - candidates/*.cif
  - metrics.json                (validity / uniqueness / novelty)

DFT properties are obtained afterwards with the SAME pipeline as the generative
models (evaluate_generated.py + run_dft_parallel.sh).

Usage:
    python scripts/baseline_substitution.py --n 1024 --seed 0
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent


def _find_cache():
    for base in (ROOT, REPO):
        c = base / "datasets" / "cache" / "tsm_mixed_100x" / "train"
        if (c / "structure_id.npy").exists():
            return c
    return ROOT / "datasets" / "cache" / "tsm_mixed_100x" / "train"


CACHE = _find_cache()


def build_reference_and_templates(max_templates=4000):
    """Return (ref_pairs, templates). templates is a list of pymatgen Structures
    reconstructed from unique TSM cache entries; ref_pairs is the novelty set."""
    from pymatgen.core import Structure, Element
    from pymatgen.core.composition import Composition
    from pymatgen.symmetry.groups import SpaceGroup

    structure_ids = np.load(CACHE / "structure_id.npy", allow_pickle=True)
    atomic_numbers = np.load(CACHE / "atomic_numbers.npy")
    num_atoms = np.load(CACHE / "num_atoms.npy")
    pos = np.load(CACHE / "pos.npy")
    cell = np.load(CACHE / "cell.npy")
    sg_values = json.loads((CACHE / "space_group.json").read_text())["values"]
    cum = np.concatenate([[0], np.cumsum(num_atoms)])

    sym2num = {}
    for s in set(sg_values):
        try:
            sym2num[s] = SpaceGroup(s).int_number
        except Exception:
            sym2num[s] = None

    ref_pairs, templates, seen = set(), [], set()
    for i, sid in enumerate(structure_ids):
        if not str(sid).startswith("tsm_"):
            continue
        zs = [int(z) for z in atomic_numbers[cum[i]:cum[i + 1]]]
        counts = Counter(zs)
        formula = "".join(
            f"{Element.from_Z(z).symbol}{c if c > 1 else ''}" for z, c in sorted(counts.items())
        )
        try:
            reduced = Composition(formula).reduced_formula
        except Exception:
            reduced = formula
        sg = sym2num.get(sg_values[i]) if i < len(sg_values) else None
        if sg:
            ref_pairs.add((reduced, sg))

        key = (reduced, sg)
        if key in seen or len(templates) >= max_templates:
            continue
        seen.add(key)
        try:
            latt = np.array(cell[i]).reshape(3, 3)
            frac = np.array(pos[cum[i]:cum[i + 1]]).reshape(-1, 3)
            st = Structure(latt, [Element.from_Z(z).symbol for z in zs], frac,
                           coords_are_cartesian=False)
            templates.append((st, sg))
        except Exception:
            continue

    return ref_pairs, templates


# Cached allowed element pool (populated in main)
_ALLOWED = set()


def similar_element(sym):
    """Return a chemically similar element symbol (same group, nearest radius)."""
    from pymatgen.core import Element
    e = Element(sym)
    candidates = []
    for cand in _ALLOWED:
        if cand == sym:
            continue
        ce = Element(cand)
        if ce.group == e.group:
            candidates.append(ce)
    if not candidates:
        return None
    # nearest covalent/atomic radius as tie-break
    def rad(x):
        return (x.atomic_radius or 1.0)
    candidates.sort(key=lambda c: abs(rad(c) - rad(e)))
    return candidates[0].symbol


def is_valid(structure, min_dist=0.7):
    try:
        if len(structure) == 0:
            return False
        dm = structure.distance_matrix
        np.fill_diagonal(dm, np.inf)
        return bool(dm.min() >= min_dist)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs/baselines/B1_substitution"))
    args = ap.parse_args()

    from pymatgen.core import Element
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor

    rng = np.random.default_rng(args.seed)
    ref_pairs, templates = build_reference_and_templates()
    print(f"Reference pairs: {len(ref_pairs)} | templates: {len(templates)}")

    global _ALLOWED
    _ALLOWED = set()
    for st, _ in templates:
        for site in st:
            _ALLOWED.add(site.specie.symbol)

    out = Path(args.out)
    (out / "candidates").mkdir(parents=True, exist_ok=True)

    results, seen, atoms_list = [], set(), []
    attempts = 0
    order = rng.permutation(len(templates))
    ti = 0
    while len(results) < args.n and attempts < args.n * 30:
        attempts += 1
        st, sg = templates[order[ti % len(templates)]]
        ti += 1
        st = st.copy()
        species_present = sorted({s.specie.symbol for s in st})
        sub_from = species_present[int(rng.integers(len(species_present)))]
        sub_to = similar_element(sub_from)
        if sub_to is None or sub_to in species_present:
            continue
        try:
            st.replace_species({Element(sub_from): Element(sub_to)})
        except Exception:
            continue
        if not is_valid(st):
            continue
        try:
            reduced = st.composition.reduced_formula
            sg_new = SpacegroupAnalyzer(st, symprec=0.1).get_space_group_number()
        except Exception:
            reduced, sg_new = st.composition.formula, sg
        key = (reduced, sg_new)
        if key in ref_pairs or key in seen:
            continue  # require novelty (this is a discovery floor)
        seen.add(key)
        results.append((st, reduced, sg_new))

    n_gen = len(results)
    for idx, (st, reduced, sg_new) in enumerate(results):
        name = f"b1_{idx:04d}_{reduced.replace(' ', '')}_sg{sg_new}"
        try:
            st.to(filename=str(out / "candidates" / f"{name}.cif"))
            atoms_list.append(AseAtomsAdaptor.get_atoms(st))
        except Exception:
            pass
    if atoms_list:
        ase.io.write(str(out / "generated_crystals.extxyz"), atoms_list, format="extxyz")

    # By construction all kept structures are unique+novel; report yield too.
    metrics = {
        "baseline": "B1_substitution",
        "n_requested": args.n,
        "n_generated": n_gen,
        "acceptance_pct": round(100.0 * n_gen / max(attempts, 1), 1),
        "uniqueness_pct": 100.0,
        "novelty_pct": 100.0,
        "note": "unique+novel enforced during sampling; DFT properties via shared pipeline",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {n_gen} structures to {out}")


if __name__ == "__main__":
    main()
