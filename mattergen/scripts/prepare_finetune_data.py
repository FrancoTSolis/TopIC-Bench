from pathlib import Path
#!/usr/bin/env python3
"""Inject cohesive_energy and rho0_lambda property labels into the
tsm_mixed_100x dataset cache for property-conditioned fine-tuning.

The existing cache has structure_id entries like 'tsm_MAT00012345' for TSM
materials.  This script reads the DFT results from the interconnect_benchmark
results directory and writes property JSON files into the cache.

Usage:
    python scripts/prepare_finetune_data.py \
        --results-dir ../results \
        --cache-dir datasets/cache/tsm_mixed_100x
"""
import argparse
import json
import os
import re
import sys

import numpy as np


def parse_cohesive_energy(filepath):
    """Extract cohesive energy per atom from a cohesive_energy.txt file."""
    with open(filepath) as f:
        for line in f:
            if "Cohesive Energy Per Atom" in line:
                return float(line.split(":")[-1].strip())
    return None


def parse_rho_lambda(filepath):
    """Extract rho_lambda_CMFP from a rho_lambda.txt file."""
    with open(filepath) as f:
        for line in f:
            if line.startswith("rho_lambda_CMFP"):
                return float(line.split(":")[-1].strip())
    return None


def build_property_lookup(results_dir):
    """Scan the results directory and build {material_id: value} dicts."""
    ecoh_data = {}
    rho_data = {}

    for mat_id in os.listdir(results_dir):
        mat_dir = os.path.join(results_dir, mat_id)
        if not os.path.isdir(mat_dir):
            continue

        ecoh_path = os.path.join(mat_dir, "cohesive_energy.txt")
        if os.path.isfile(ecoh_path):
            val = parse_cohesive_energy(ecoh_path)
            if val is not None:
                ecoh_data[mat_id] = val

        rho_path = os.path.join(mat_dir, "rho_lambda.txt")
        if os.path.isfile(rho_path):
            val = parse_rho_lambda(rho_path)
            if val is not None and val > 0:
                rho_data[mat_id] = val

    return ecoh_data, rho_data


def inject_property(cache_split_dir, property_name, mat_id_to_value):
    """Write a property JSON file into a cache split directory.

    structure_id entries are like 'tsm_MAT00012345' for TSM materials
    and 'alex<agm...>' for Alex-MP-20 materials.  Only TSM entries
    can have property labels (since our DFT was run on TSMs).
    """
    sid_path = os.path.join(cache_split_dir, "structure_id.npy")
    structure_ids = np.load(sid_path, allow_pickle=True)
    n = len(structure_ids)

    values = []
    labeled_count = 0
    for sid in structure_ids:
        sid_str = str(sid)
        if sid_str.startswith("tsm_"):
            mat_id = sid_str[4:]  # strip 'tsm_' prefix
            if mat_id in mat_id_to_value:
                values.append(mat_id_to_value[mat_id])
                labeled_count += 1
            else:
                values.append(float("nan"))
        else:
            values.append(float("nan"))

    prop_data = {
        "values": values,
        "property_source_doc_id": property_name,
        "origins": None,
    }

    out_path = os.path.join(cache_split_dir, f"{property_name}.json")
    with open(out_path, "w") as f:
        json.dump(prop_data, f)

    coverage_pct = 100.0 * labeled_count / n if n > 0 else 0
    print(f"  {cache_split_dir}: {labeled_count}/{n} labeled ({coverage_pct:.1f}%)")
    return labeled_count


def main():
    parser = argparse.ArgumentParser(description="Inject property labels into dataset cache")
    parser.add_argument(
        "--results-dir",
        default=str(Path(__file__).resolve().parents[2] / "results"),
        help="Path to DFT results directory",
    )
    parser.add_argument(
        "--cache-dir",
        default="datasets/cache/tsm_mixed_100x",
        help="Path to dataset cache directory (contains train/ and val/ subdirs)",
    )
    args = parser.parse_args()

    print("Scanning DFT results...")
    ecoh_data, rho_data = build_property_lookup(args.results_dir)
    print(f"  cohesive_energy: {len(ecoh_data)} materials")
    print(f"  rho0_lambda:     {len(rho_data)} materials")

    for split in ["train", "val"]:
        split_dir = os.path.join(args.cache_dir, split)
        if not os.path.isdir(split_dir):
            print(f"WARNING: {split_dir} not found, skipping")
            continue

        print(f"\nInjecting cohesive_energy into {split}:")
        inject_property(split_dir, "cohesive_energy", ecoh_data)

        print(f"Injecting rho0_lambda into {split}:")
        inject_property(split_dir, "rho0_lambda", rho_data)

    print("\nDone. Property JSON files written to cache.")


if __name__ == "__main__":
    main()
