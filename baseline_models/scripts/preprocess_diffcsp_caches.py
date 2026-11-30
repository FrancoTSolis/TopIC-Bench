#!/usr/bin/env python3
"""Build DiffCSP / DiffCSP++ .pt caches for TopoConnect stage CSVs.

Usage:
  python preprocess_diffcsp_caches.py --backend diffcsp --stage 1
  python preprocess_diffcsp_caches.py --backend diffcsp_pp --stage 1 --workers 32
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["diffcsp", "diffcsp_pp"], required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()

    repo = BASE / ("DiffCSP" if args.backend == "diffcsp" else "DiffCSP-PP")
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    # Load .env via DiffCSP utils
    from diffcsp.common.data_utils import preprocess

    root = DATA / f"topoconnect_stage{args.stage}"
    use_sg = args.backend == "diffcsp_pp"
    suffix = "sym" if use_sg else "ori"
    prop = "e_coh"

    for split in args.splits:
        csv_path = root / f"{split}.csv"
        save_path = root / f"{split}_{suffix}.pt"
        if save_path.exists():
            print(f"[skip] {save_path} exists")
            continue
        print(f"[build] {csv_path} -> {save_path}  (space_group={use_sg})")
        cached = preprocess(
            str(csv_path),
            args.workers,
            niggli=True,
            primitive=False,
            graph_method="none",
            prop_list=[prop],
            use_space_group=use_sg,
            tol=0.1,
        )
        import torch
        torch.save(cached, save_path)
        print(f"[done] {len(cached)} structures -> {save_path}")


if __name__ == "__main__":
    main()
