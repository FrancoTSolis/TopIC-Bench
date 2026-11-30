#!/usr/bin/env python3
"""Convert MatterGen-format TopoConnect datasets to DiffCSP/DiffCSP++ CSVs.

DiffCSP and DiffCSP++ consume CDVAE-style CSVs whose required columns are
`material_id`, `cif`, and one numeric property column (used by the built-in
scaler); everything else is passthrough. This script emits, from the exact same
sources used for the MatterGen runs:

  stage 1   Alex-MP-20 train/val               -> data/topoconnect_stage1/
  stage 2   Alex-MP-20 + TSM upsampled 100x    -> data/topoconnect_stage2/
  stage 3   TSM structures carrying BOTH labels (E_coh and rho0*lambda),
            with columns  e_coh  and  log_rho0_lambda  (log10)  -> data/topoconnect_stage3/

The stage-2 mixture and 90/10 split reproduce mattergen/scripts/prepare_tsm_data.py
(seed 42, global shuffle). Structures are stored as CIF; DiffCSP re-parses and
Niggli-reduces them at preprocessing time (use graph_method=none in the data
config; the CSPNet denoiser builds fully-connected graphs on the fly).

Usage:
  python prepare_diffcsp_datasets.py --stage 3 [--out-root baseline_models/data]
"""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent.parent                     # .../interconnect_benchmark
MG = PROJ / "mattergen"
RESULTS = PROJ / "results"

SEED = 42
VAL_FRAC = 0.10


def parse_txt(path, key):
    with open(path) as f:
        for line in f:
            if key in line:
                try:
                    return float(line.split(":")[-1].strip())
                except ValueError:
                    return None
    return None


def load_alex():
    cols = ["material_id", "cif"]
    tr = pd.read_csv(MG / "datasets/alex_mp_20/train.csv", usecols=cols)
    va = pd.read_csv(MG / "datasets/alex_mp_20/val.csv", usecols=cols)
    return pd.concat([tr, va], ignore_index=True)


def load_tsm(with_labels=False):
    cols = ["material_id", "cif"]
    tr = pd.read_csv(MG / "datasets/tsm_only/train.csv", usecols=cols)
    va = pd.read_csv(MG / "datasets/tsm_only/val.csv", usecols=cols)
    df = pd.concat([tr, va], ignore_index=True)
    if not with_labels:
        return df
    mid = df["material_id"].astype(str).str.replace("^tsm_", "", regex=True)
    ecoh, rho = [], []
    for m in mid:
        d = RESULTS / m
        e = parse_txt(d / "cohesive_energy.txt", "Cohesive Energy Per Atom") \
            if (d / "cohesive_energy.txt").is_file() else None
        r = parse_txt(d / "rho_lambda.txt", "rho_lambda_CMFP") \
            if (d / "rho_lambda.txt").is_file() else None
        ecoh.append(e)
        rho.append(r if (r is not None and r > 0) else None)
    df["e_coh"] = ecoh
    df["rho0_lambda"] = rho
    return df


def split_and_write(df, outdir, tag):
    outdir.mkdir(parents=True, exist_ok=True)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_val = int(math.floor(VAL_FRAC * len(df)))
    df.iloc[n_val:].to_csv(outdir / "train.csv", index=False)
    df.iloc[:n_val].to_csv(outdir / "val.csv", index=False)
    # DiffCSP's datamodule also expects a test.csv; alias the val split.
    df.iloc[:n_val].to_csv(outdir / "test.csv", index=False)
    print(f"[{tag}] train={len(df)-n_val:,}  val/test={n_val:,}  -> {outdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--out-root", type=Path, default=HERE.parent / "data")
    ap.add_argument("--tsm-upsample", type=int, default=100)
    args = ap.parse_args()

    if args.stage == 1:
        df = load_alex()
        # placeholder numeric property for the DiffCSP scaler
        df["e_coh"] = 0.0
        split_and_write(df, args.out_root / "topoconnect_stage1", "stage1")

    elif args.stage == 2:
        alex = load_alex()
        alex["e_coh"] = 0.0
        tsm = load_tsm()
        tsm["e_coh"] = 0.0
        mix = pd.concat([alex] + [tsm] * args.tsm_upsample, ignore_index=True)
        split_and_write(mix, args.out_root / "topoconnect_stage2",
                        f"stage2 (TSM x{args.tsm_upsample})")

    else:
        tsm = load_tsm(with_labels=True)
        both = tsm.dropna(subset=["e_coh", "rho0_lambda"]).copy()
        both["log_rho0_lambda"] = np.log10(both["rho0_lambda"])
        n_both = len(both)
        # Physical-window filter for property conditioning: drop the
        # lanthanide 4f isolated-atom-reference E_coh artefacts
        # (E_coh << -15 eV/atom; see SI S2.5), any non-binding E_coh > 0, and
        # the high-resistivity insulating tail (rho0*lambda > 1e-10 Ohm m^2).
        phys = both[(both["e_coh"] >= -15) & (both["e_coh"] <= 0)
                    & (both["rho0_lambda"] > 0)
                    & (both["rho0_lambda"] <= 1e-10)].copy()
        print(f"TSM structures: {len(tsm):,}; with both labels: {n_both:,}; "
              f"in physical window: {len(phys):,}")
        split_and_write(phys, args.out_root / "topoconnect_stage3", "stage3")


if __name__ == "__main__":
    main()
