import pandas as pd
import json
import os
import argparse

def write_cif(struct_dict, filename, mat_id):
    """
    Writes a simple CIF file from the Pymatgen-like dictionary structure.
    Assumes P1 symmetry.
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
            # Get element symbol (assuming single species per site for now)
            # site['species'] is a list of dicts [{'element': 'Pr', 'occu': 1.0}]
            element = site['species'][0]['element']
            label = f"{element}{i+1}"
            x, y, z = site['abc']
            f.write(f"{label} {element} {x:.8f} {y:.8f} {z:.8f}\n")

def extract_candidate(dataset_path, mat_id, output_dir):
    """
    Extracts a single candidate material from the JSON dataset and saves it as a CIF file.
    """
    print(f"Loading dataset from {dataset_path}...")
    try:
        df = pd.read_json(dataset_path)
    except ValueError:
        print("Error: Could not read JSON file. Check format and path.")
        return

    # Find entry by ID
    entry = df[df['ID'] == mat_id]
    
    if entry.empty:
        print(f"Error: Material ID {mat_id} not found in dataset.")
        return
    
    row = entry.iloc[0]
    struct_dict = row['structure']
    mp_id = row['MP_ID']
    mat_type = row['MAT_TYPE']
    
    print(f"Found {mat_id} (MP ID: {mp_id}, Type: {mat_type})")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save as CIF using custom writer
    output_filename = os.path.join(output_dir, f"{mat_id}.cif")
    try:
        write_cif(struct_dict, output_filename, mat_id)
        print(f"Structure saved to: {output_filename}")
    except Exception as e:
        print(f"Error writing CIF: {e}")
        return
    
    # Save metadata for the properties script
    metadata = {
        "ID": mat_id,
        "MP_ID": mp_id,
        "MAT_TYPE": mat_type,
        "Formula": "".join([s['species'][0]['element'] for s in struct_dict['sites']]) # simplified formula
    }
    meta_path = os.path.join(output_dir, f"{mat_id}_meta.json")
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {meta_path}")

if __name__ == "__main__":
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Default path relative to the script location (up one level)
    default_dataset = os.path.join(script_dir, "../topoconnect_candidates_phase1.json.gz")
    
    # Default output directory relative to the proposal folder
    default_outdir = os.path.join(script_dir, "../candidates")
    
    parser = argparse.ArgumentParser(description="Extract a candidate structure to CIF.")
    parser.add_argument("mat_id", help="Material ID to extract (e.g., MAT00015322)")
    parser.add_argument("--dataset", default=default_dataset, help="Path to the filtered dataset")
    parser.add_argument("--outdir", default=default_outdir, help="Output directory for structure files")
    
    args = parser.parse_args()
    extract_candidate(args.dataset, args.mat_id, args.outdir)
