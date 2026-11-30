"""
Prepare TSM structures for MatterGen 2nd pretraining.

1. Load TSM candidates from topoconnect_candidates_phase1.json.gz
2. Filter out structures with excluded elements (actinides, Tc, noble gases)
3. Convert pymatgen structure dicts to CIF strings
4. Output CSV in MatterGen format (matching Alex-MP-20 schema)
5. Merge with Alex-MP-20 train/val CSVs, upsampling TSMs
6. Create train/val split
"""

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from tqdm.auto import tqdm

EXCLUDED_ELEMENTS = {
    "Tc", "Pm",  # radioactive, excluded by MatterGen
    "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa",  # Z >= 84
    "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es",
    "Fm", "Md", "No", "Lr",
    "Ar", "Xe",  # noble gases not in MatterGen training
}

MAX_ATOMS = 20


def structure_to_cif(struct_dict: dict) -> str:
    struct = Structure.from_dict(struct_dict)
    writer = CifWriter(struct)
    return str(writer)


def get_elements_from_structure(struct_dict: dict) -> set:
    struct = Structure.from_dict(struct_dict)
    return {str(sp) for sp in struct.composition.elements}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tsm-path",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "topoconnect_candidates_phase1.json.gz"),
    )
    parser.add_argument(
        "--alex-mp-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "datasets/alex_mp_20"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "datasets/tsm_mixed"),
    )
    parser.add_argument("--tsm-upsample", type=int, default=100)
    parser.add_argument("--tsm-only", action="store_true",
                        help="Train on TSM structures only (no Alex-MP-20, no upsampling)")
    parser.add_argument("--max-atoms", type=int, default=MAX_ATOMS)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load and filter TSM data ---
    print("Loading TSM candidates...")
    with gzip.open(args.tsm_path, "rt") as f:
        tsm_df = pd.read_json(f)
    print(f"  Loaded {len(tsm_df)} TSM structures")

    # Filter excluded elements
    elem_frac_cols = [c for c in tsm_df.columns if c.startswith("ElementFraction|")]
    excluded_mask = np.zeros(len(tsm_df), dtype=bool)
    for elem in EXCLUDED_ELEMENTS:
        col = f"ElementFraction|{elem}"
        if col in tsm_df.columns:
            excluded_mask |= (tsm_df[col] > 0)
    tsm_df = tsm_df[~excluded_mask].reset_index(drop=True)
    print(f"  After element filter: {len(tsm_df)} structures")

    # Filter by atom count
    num_atoms = []
    for struct_dict in tsm_df["structure"]:
        struct = Structure.from_dict(struct_dict)
        num_atoms.append(struct.num_sites)
    tsm_df["num_sites"] = num_atoms

    if args.max_atoms > 0:
        tsm_df = tsm_df[tsm_df["num_sites"] <= args.max_atoms].reset_index(drop=True)
        print(f"  After atom count filter (≤{args.max_atoms}): {len(tsm_df)} structures")

    # --- Step 2: Convert to MatterGen CSV format ---
    print("Converting TSM structures to CIF format...")
    rows = []
    for idx, row in tqdm(tsm_df.iterrows(), total=len(tsm_df), desc="Converting"):
        struct = Structure.from_dict(row["structure"])
        try:
            cif_str = str(CifWriter(struct))
        except Exception as e:
            print(f"  Warning: Failed to write CIF for {row['ID']}: {e}")
            continue

        elements = sorted(set(str(sp) for sp in struct.composition.elements))
        chemical_system = "-".join(elements)

        try:
            sg_info = struct.get_space_group_info()
            space_group = sg_info[0]
        except Exception:
            space_group = "P1"

        rows.append({
            "material_id": f"tsm_{row['ID']}",
            "reduced_formula": struct.composition.reduced_formula,
            "space_group": space_group,
            "chemical_system": chemical_system,
            "num_sites": struct.num_sites,
            "cif": cif_str,
            "energy_above_hull": np.nan,
            "dft_band_gap": np.nan,
            "dft_bulk_modulus": np.nan,
            "dft_mag_density": np.nan,
            "hhi_score": np.nan,
            "ml_bulk_modulus": np.nan,
        })

    tsm_csv = pd.DataFrame(rows)
    print(f"  Converted {len(tsm_csv)} TSM structures")

    # Save standalone TSM CSV
    tsm_csv_path = output_dir / "tsm_only.csv"
    tsm_csv.to_csv(tsm_csv_path, index=True)
    print(f"  Saved TSM-only CSV to {tsm_csv_path}")

    if args.tsm_only:
        # --- TSM-only mode: no Alex-MP-20, no upsampling ---
        print("TSM-only mode: skipping Alex-MP-20 merge and upsampling")
        all_data = tsm_csv.copy()
        n_alex = 0
        n_tsm_upsampled = len(tsm_csv)
    else:
        # --- Step 3: Load Alex-MP-20 data ---
        print("Loading Alex-MP-20 train/val data...")
        alex_train = pd.read_csv(
            Path(args.alex_mp_dir) / "train.csv",
            low_memory=False,
        )
        alex_val = pd.read_csv(
            Path(args.alex_mp_dir) / "val.csv",
            low_memory=False,
        )
        print(f"  Alex-MP-20 train: {len(alex_train)}, val: {len(alex_val)}")

        for df in [alex_train, alex_val]:
            if "Unnamed: 0" in df.columns:
                df.drop(columns=["Unnamed: 0"], inplace=True)

        # --- Step 4: Merge with upsampling ---
        print(f"Upsampling TSM data {args.tsm_upsample}x...")
        tsm_upsampled = pd.concat(
            [tsm_csv] * args.tsm_upsample, ignore_index=True
        )
        print(f"  TSM upsampled: {len(tsm_upsampled)} structures")

        all_data = pd.concat(
            [alex_train, alex_val, tsm_upsampled], ignore_index=True
        )
        n_alex = len(alex_train) + len(alex_val)
        n_tsm_upsampled = len(tsm_upsampled)

    print(f"  Combined dataset: {len(all_data)} structures")

    # --- Step 5: Split into train/val ---
    rng = np.random.RandomState(args.seed)
    indices = rng.permutation(len(all_data))
    val_size = int(len(all_data) * args.val_fraction)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_data = all_data.iloc[train_indices].reset_index(drop=True)
    val_data = all_data.iloc[val_indices].reset_index(drop=True)

    print(f"  Train: {len(train_data)}, Val: {len(val_data)}")

    tsm_in_train = train_data["material_id"].str.startswith("tsm_").sum()
    tsm_in_val = val_data["material_id"].str.startswith("tsm_").sum()
    print(f"  TSM in train: {tsm_in_train}, TSM in val: {tsm_in_val}")

    # --- Step 6: Save ---
    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    train_data.to_csv(train_path, index=True)
    val_data.to_csv(val_path, index=True)
    print(f"\nSaved train to {train_path}")
    print(f"Saved val to {val_path}")
    print(f"\nDataset stats:")
    print(f"  Total structures: {len(all_data)}")
    print(f"  Alex-MP-20: {n_alex}")
    print(f"  TSM: {n_tsm_upsampled}")
    if n_alex > 0:
        pct = 100 * n_tsm_upsampled / len(all_data)
        print(f"  TSM fraction: {pct:.1f}%")


if __name__ == "__main__":
    main()
