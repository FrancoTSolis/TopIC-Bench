#!/usr/bin/env python
"""
Batch-extract CIF files for all (or a subset of) materials in the filtered dataset.

Loads the dataset ONCE and iterates, avoiding the overhead of reloading the
110 MB JSON file per material (as would happen calling extract_candidate.py 7k+ times).

Uses the same CIF-writing logic as extract_candidate.py and produces identical output.

Usage (from any directory):
    python metallic_conductor_dataset_proposal/scripts/batch_extract_candidates.py
    python metallic_conductor_dataset_proposal/scripts/batch_extract_candidates.py --ids-file material_ids_list.txt
    python metallic_conductor_dataset_proposal/scripts/batch_extract_candidates.py --limit 100
    python metallic_conductor_dataset_proposal/scripts/batch_extract_candidates.py --skip-existing
"""
import pandas as pd
import json
import os
import sys
import argparse


def write_cif(struct_dict, filename, mat_id):
    """
    Writes a simple CIF file from the Pymatgen-like dictionary structure.
    Assumes P1 symmetry.
    (Identical to extract_candidate.py::write_cif)
    """
    with open(filename, 'w') as f:
        f.write(f"data_{mat_id}\n")
        f.write("_symmetry_space_group_name_H-M   'P 1'\n")
        f.write("_cell_length_a    {}\n".format(struct_dict['lattice']['a']))
        f.write("_cell_length_b    {}\n".format(struct_dict['lattice']['b']))
        f.write("_cell_length_c    {}\n".format(struct_dict['lattice']['c']))
        f.write("_cell_angle_alpha {}\n".format(struct_dict['lattice']['alpha']))
        f.write("_cell_angle_beta  {}\n".format(struct_dict['lattice']['beta']))
        f.write("_cell_angle_gamma {}\n".format(struct_dict['lattice']['gamma']))
        f.write("\n")
        f.write("loop_\n")
        f.write("_atom_site_label\n")
        f.write("_atom_site_type_symbol\n")
        f.write("_atom_site_fract_x\n")
        f.write("_atom_site_fract_y\n")
        f.write("_atom_site_fract_z\n")

        for i, site in enumerate(struct_dict['sites']):
            element = site['species'][0]['element']
            label = f"{element}{i+1}"
            x, y, z = site['abc']
            f.write(f"{label} {element} {x:.8f} {y:.8f} {z:.8f}\n")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(script_dir, ".."))
    default_dataset = os.path.join(project_dir, "topoconnect_candidates_phase1.json.gz")
    default_outdir = os.path.join(project_dir, "candidates")

    parser = argparse.ArgumentParser(
        description="Batch-extract CIF files from the filtered dataset."
    )
    parser.add_argument("--dataset", default=default_dataset,
                        help="Path to the filtered dataset JSON (default: auto-detected)")
    parser.add_argument("--outdir", default=default_outdir,
                        help="Output directory for CIF and metadata files")
    parser.add_argument("--ids-file", default=None,
                        help="Optional file with material IDs to extract (one per line). "
                             "If not given, extracts ALL materials in the dataset.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit extraction to the first N materials (useful for testing)")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip materials whose CIF already exists (default: True)")
    parser.add_argument("--no-skip-existing", action="store_false", dest="skip_existing",
                        help="Re-extract even if CIF already exists")
    args = parser.parse_args()

    # ---- Load dataset ----
    if not os.path.exists(args.dataset):
        print(f"ERROR: Dataset not found at {args.dataset}")
        sys.exit(1)

    print(f"Loading dataset from {args.dataset}...")
    df = pd.read_json(args.dataset)
    print(f"Dataset contains {len(df)} materials.")

    # ---- Determine which IDs to extract ----
    if args.ids_file:
        with open(args.ids_file) as f:
            requested_ids = [line.strip() for line in f
                             if line.strip() and not line.startswith('#')]
        # Filter dataset to only requested IDs
        df = df[df['ID'].isin(requested_ids)]
        print(f"Filtered to {len(df)} materials from IDs file.")

    if args.limit:
        df = df.head(args.limit)
        print(f"Limited to first {args.limit} materials.")

    # ---- Extract ----
    os.makedirs(args.outdir, exist_ok=True)

    total = len(df)
    extracted = 0
    skipped = 0
    failed = 0

    for idx, (_, row) in enumerate(df.iterrows()):
        mat_id = row['ID']
        cif_path = os.path.join(args.outdir, f"{mat_id}.cif")
        meta_path = os.path.join(args.outdir, f"{mat_id}_meta.json")

        # Skip if already exists
        if args.skip_existing and os.path.exists(cif_path):
            skipped += 1
            continue

        try:
            struct_dict = row['structure']
            mp_id = row.get('MP_ID', '')
            mat_type = row.get('MAT_TYPE', '')

            # Write CIF
            write_cif(struct_dict, cif_path, mat_id)

            # Write metadata (same format as extract_candidate.py)
            formula = "".join(
                [s['species'][0]['element'] for s in struct_dict['sites']]
            )
            metadata = {
                "ID": mat_id,
                "MP_ID": mp_id,
                "MAT_TYPE": mat_type,
                "Formula": formula,
            }
            with open(meta_path, 'w') as f:
                json.dump(metadata, f, indent=2)

            extracted += 1

            # Progress every 500 or at the end
            if extracted % 500 == 0 or (idx + 1) == total:
                print(f"  [{idx+1}/{total}] Extracted {extracted}, "
                      f"skipped {skipped}, failed {failed}")

        except Exception as e:
            print(f"  FAILED {mat_id}: {e}")
            failed += 1

    print(f"\n=== Batch Extraction Complete ===")
    print(f"Total in dataset: {total}")
    print(f"Extracted:        {extracted}")
    print(f"Skipped (exist):  {skipped}")
    print(f"Failed:           {failed}")
    print(f"Output directory:  {args.outdir}")


if __name__ == "__main__":
    main()
