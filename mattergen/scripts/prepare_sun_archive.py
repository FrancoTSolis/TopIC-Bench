#!/usr/bin/env python3
"""Pack the relaxed CIFs of one method into the archive that evaluate_sun_archive.sh reads.

Mirrors the layout used for the composable-guidance sweep in followup_20261118/ehull_sweep:
files are named s<index>_<cell>__<name>.cif so that the archive order is the index order,
and index.csv maps every index back to its source CIF.

Usage: python scripts/prepare_sun_archive.py --eval_dirs 'outputs/baselines/B2_prior/evaluation' \
           --out_dir outputs/benchmark_stability/M2
"""
import argparse
import csv
import glob
import json
import zipfile
from pathlib import Path

MATTERGEN_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--eval_dirs", help="glob of evaluation directories with evaluation_summary.json")
    src.add_argument("--entries_json", help="frozen aggregate such as pareto_front.json")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    entries = []
    if args.entries_json:
        entries = json.load(open(args.entries_json))
    else:
        for d in sorted(glob.glob(args.eval_dirs)):
            entries += json.load(open(Path(d) / "evaluation_summary.json"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(out / "generated_crystals_cif.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for i, e in enumerate(entries):
            cif = Path(e["cif_file"])
            cif = cif if cif.is_absolute() else MATTERGEN_ROOT / cif
            cell = cif.parent.parent.parent.name if cif.parent.name == "cifs" else ""
            name = f"s{i:04d}_{cell}__{cif.name}"
            z.write(cif, name)
            rows.append({"index": i, "zip_name": name, "cell": cell, "gen": cif.stem, "cif_path": str(cif)})
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} CIFs -> {out / 'generated_crystals_cif.zip'}")


if __name__ == "__main__":
    main()
