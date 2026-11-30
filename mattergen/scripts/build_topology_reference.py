#!/usr/bin/env python3
"""Compact topology reference from the He et al. (2025) dataset (topoclass.json.gz).

Keeps, for each of the 35,608 entries, the identifiers, the topology classes (MAT_TYPE,
TQC_TYPE), the structure and its reduced formula and space group, and writes them to one
pickle that the TSM classifier and the known-structure matching reuse. TSM means
MAT_TYPE in {HSPSM, HSLSM}, the definition of the TopIC-Bench dataset.

Usage: python scripts/build_topology_reference.py --topoclass ../topoclass.json.gz \
           --out outputs/tsm_reference/he2025_topology_reference.pkl.gz
"""
import argparse
import gzip
import pickle
import time
from pathlib import Path

import pandas as pd
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

TSM_CLASSES = {"HSPSM", "HSLSM"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topoclass", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    with gzip.open(args.topoclass, "rt") as f:
        df = pd.read_json(f)
    df = df[["ID", "subset", "MAT_TYPE", "TQC_TYPE", "MP_ID", "ICSD_ID", "structure"]].copy()
    print(f"loaded {len(df)} entries in {time.time() - t0:.0f} s", flush=True)
    for col in ("subset", "MAT_TYPE", "TQC_TYPE"):
        print(col, df[col].value_counts(dropna=False).to_dict(), flush=True)

    records = []
    for row in df.itertuples(index=False):
        s = Structure.from_dict(row.structure)
        try:
            sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
        except Exception:
            sg = 1
        records.append({"ID": row.ID, "subset": row.subset, "MAT_TYPE": row.MAT_TYPE,
                        "TQC_TYPE": row.TQC_TYPE, "MP_ID": row.MP_ID, "ICSD_ID": row.ICSD_ID,
                        "is_tsm": row.MAT_TYPE in TSM_CLASSES,
                        "reduced_formula": s.composition.reduced_formula, "sg": sg,
                        "nsites": len(s), "structure": s.as_dict()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wb") as f:
        pickle.dump(records, f)
    n_tsm = sum(r["is_tsm"] for r in records)
    print(f"wrote {len(records)} entries ({n_tsm} TSM) to {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
