#!/usr/bin/env python3
"""B0 baseline: random symmetry-constrained crystal sampler.

A non-generative "sanity floor" for the TopoConnect inverse-design benchmark.
Samples random compositions from the dataset element set with unit-cell sizes
drawn from the dataset atom-count distribution, imposes a random space group
(via pyxtal when available; otherwise a random P1 cell), and writes candidates
plus structural-quality metrics (validity, uniqueness, novelty).

Outputs (default outputs/baselines/B0_random/):
  - generated_crystals.extxyz   (for the shared evaluate_generated.py + DFT pipeline)
  - candidates/*.cif
  - metrics.json                (validity / uniqueness / novelty)

DFT properties (E_coh, rho0_lambda) are obtained afterwards with the SAME
pipeline used for the generative models:
    python scripts/evaluate_generated.py --input outputs/baselines/B0_random/generated_crystals.extxyz ...
    bash scripts/run_dft_parallel.sh ...

Usage:
    python scripts/baseline_random.py --n 1024 --seed 0
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # mattergen/
REPO = ROOT.parent                             # interconnect_benchmark/


def _find_cache():
    for base in (ROOT, REPO):
        c = base / "datasets" / "cache" / "tsm_mixed_100x" / "train"
        if (c / "structure_id.npy").exists():
            return c
    return ROOT / "datasets" / "cache" / "tsm_mixed_100x" / "train"


CACHE = _find_cache()


def load_reference():
    """Build the novelty reference set and dataset priors from the TSM cache
    (or fall back to the frozen splits/novelty_reference_pairs.json release file).

    Returns (ref_pairs, elements, atom_counts) where ref_pairs is a set of
    (reduced_formula, sg_number), elements is the list of allowed element
    symbols, and atom_counts is the empirical distribution of atoms/cell.
    """
    frozen = REPO / "splits" / "novelty_reference_pairs.json"
    if not (CACHE / "structure_id.npy").exists() and frozen.exists():
        data = json.loads(frozen.read_text())
        ref_pairs = {(f, int(sg)) for f, sg in data["pairs"]}
        elem_list = list(data["allowed_elements"])
        atom_counts = np.repeat(data["atom_count_values"], data["atom_count_counts"])
        return ref_pairs, elem_list, atom_counts

    from pymatgen.core import Element
    from pymatgen.core.composition import Composition
    from pymatgen.symmetry.groups import SpaceGroup

    structure_ids = np.load(CACHE / "structure_id.npy", allow_pickle=True)
    atomic_numbers = np.load(CACHE / "atomic_numbers.npy")
    num_atoms = np.load(CACHE / "num_atoms.npy")
    sg_values = json.loads((CACHE / "space_group.json").read_text())["values"]
    cum = np.concatenate([[0], np.cumsum(num_atoms)])

    sym2num = {}
    for s in set(sg_values):
        try:
            sym2num[s] = SpaceGroup(s).int_number
        except Exception:
            sym2num[s] = None

    ref_pairs = set()
    elements = Counter()
    atom_counts = []
    for i, sid in enumerate(structure_ids):
        if not str(sid).startswith("tsm_"):
            continue
        zs = atomic_numbers[cum[i]:cum[i + 1]]
        counts = Counter(int(z) for z in zs)
        formula = "".join(
            f"{Element.from_Z(z).symbol}{c if c > 1 else ''}"
            for z, c in sorted(counts.items())
        )
        try:
            reduced = Composition(formula).reduced_formula
        except Exception:
            reduced = formula
        sg = sym2num.get(sg_values[i]) if i < len(sg_values) else None
        if sg:
            ref_pairs.add((reduced, sg))
        for z in counts:
            elements[Element.from_Z(z).symbol] += counts[z]
        atom_counts.append(int(num_atoms[i]))

    # Elements that appear reasonably often in the TSM set (drop ultra-rare noise)
    elem_list = [e for e, c in elements.items() if c >= 5]
    return ref_pairs, elem_list, np.array(atom_counts)


def sample_structure(rng, elements, atom_counts):
    """Sample one random symmetry-constrained structure. Returns pymatgen Structure or None."""
    from pymatgen.core import Structure, Lattice

    n = int(rng.choice(atom_counts))
    n = max(2, min(n, 20))
    k = rng.integers(1, 4)  # 1-3 distinct elements
    species = list(rng.choice(elements, size=min(k, len(elements)), replace=False))

    # Try a symmetry-constrained build with pyxtal.
    try:
        from pyxtal import pyxtal
        # random composition counts summing to n
        counts = _partition(rng, n, len(species))
        sg = int(rng.integers(2, 231))  # avoid P1 for a genuine symmetry sampler
        xt = pyxtal()
        xt.from_random(3, sg, species, counts)
        if xt.valid:
            return xt.to_pymatgen()
    except Exception:
        pass

    # Fallback: random P1 cell with a plausible volume (~18 A^3/atom, TSM-like).
    try:
        a = (18.0 * n) ** (1.0 / 3.0)
        latt = Lattice.from_parameters(
            a * rng.uniform(0.85, 1.15), a * rng.uniform(0.85, 1.15),
            a * rng.uniform(0.85, 1.15),
            rng.uniform(70, 110), rng.uniform(70, 110), rng.uniform(70, 110),
        )
        counts = _partition(rng, n, len(species))
        specs = []
        for sp, c in zip(species, counts):
            specs += [sp] * c
        coords = rng.uniform(0, 1, size=(n, 3))
        return Structure(latt, specs, coords)
    except Exception:
        return None


def _partition(rng, n, k):
    """Split n atoms into k positive integer counts."""
    if k == 1:
        return [n]
    cuts = sorted(rng.choice(range(1, n), size=k - 1, replace=False))
    parts, prev = [], 0
    for c in cuts:
        parts.append(c - prev)
        prev = c
    parts.append(n - prev)
    return parts


def is_valid(structure, min_dist=0.7):
    """Geometric validity: builds, has atoms, no atomic overlap below min_dist (A)."""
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
    ap.add_argument("--out", default=str(ROOT / "outputs/baselines/B0_random"))
    args = ap.parse_args()

    from pymatgen.core.composition import Composition
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    ref_pairs, elements, atom_counts = load_reference()
    print(f"Reference (formula, SG) pairs: {len(ref_pairs)} | elements: {len(elements)}")

    out = Path(args.out)
    (out / "candidates").mkdir(parents=True, exist_ok=True)

    structures, seen, atoms_list = [], set(), []
    attempts = 0
    while len(structures) < args.n and attempts < args.n * 20:
        attempts += 1
        s = sample_structure(rng, elements, atom_counts)
        if s is None or not is_valid(s):
            continue
        structures.append(s)

    n_valid = len(structures)
    n_unique = 0
    n_novel = 0
    for idx, s in enumerate(structures):
        try:
            reduced = s.composition.reduced_formula
            sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
        except Exception:
            reduced, sg = s.composition.formula, 1
        key = (reduced, sg)
        if key not in seen:
            n_unique += 1
        seen.add(key)
        if key not in ref_pairs:
            n_novel += 1
        name = f"b0_{idx:04d}_{reduced.replace(' ', '')}_sg{sg}"
        try:
            s.to(filename=str(out / "candidates" / f"{name}.cif"))
            atoms_list.append(AseAtomsAdaptor.get_atoms(s))
        except Exception:
            pass

    if atoms_list:
        ase.io.write(str(out / "generated_crystals.extxyz"), atoms_list, format="extxyz")

    metrics = {
        "baseline": "B0_random",
        "n_requested": args.n,
        "n_generated": n_valid,
        "validity_pct": round(100.0 * n_valid / max(attempts, 1), 1),
        "uniqueness_pct": round(100.0 * n_unique / max(n_valid, 1), 1),
        "novelty_pct": round(100.0 * n_novel / max(n_valid, 1), 1),
        "note": "DFT properties via shared evaluate_generated.py + run_dft_parallel.sh",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {n_valid} structures to {out}")


if __name__ == "__main__":
    main()
