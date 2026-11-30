import sys
import os
from NanoLanguage import *
import numpy as np

def print_structure_info(hdf5_path):
    print(f"--- Inspecting {hdf5_path} ---")
    
    # 1. Read Total Energy
    try:
        total_energy = nlread(hdf5_path, object_id='total_energy')[0]
        print(f"\n[Total Energy]")
        print(f"  Value: {total_energy.inUnitsOf(eV)} eV")
    except Exception as e:
        print(f"  Could not read total_energy: {e}")

    # 2. Read Band Structure
    try:
        bs = nlread(hdf5_path, object_id='band_structure')[0]
        print(f"\n[Band Structure]")
        # Check for direct or indirect band gap
        # Bandstructure object analysis
        # getting band gap is usually bs.bandGap() if available or manual inspection
        # Let's print some basic info
        print(f"  Number of bands: {bs.evaluate().shape[1]}")
        # We can try to get the band gap if it's an insulator/semiconductor
        # For metals it will be 0.
        try:
             # This might not be a direct method on all versions, but let's try
             # checking bounds or simple analysis
             energies = bs.evaluate().inUnitsOf(eV)
             print(f"  Energy range: {np.min(energies):.2f} eV to {np.max(energies):.2f} eV")
        except:
             pass
    except Exception as e:
        print(f"  Could not read band_structure: {e}")

    # 3. Read Uniform Eigenvalues
    try:
        eig = nlread(hdf5_path, object_id='eigenvalues_uniform')[0]
        print(f"\n[Uniform Eigenvalues]")
        # Eigenvalues.evaluate() returns (kpoints, values) tuple
        eval_res = eig.evaluate()
        if isinstance(eval_res, tuple):
            kpts = eval_res[0]
            vals = eval_res[1].inUnitsOf(eV)
        else:
            # Fallback if strict tuple isn't returned (unlikely for Eigenvalues)
            vals = eval_res.inUnitsOf(eV)
            kpts = np.array([]) # Placeholder
            
        print(f"  K-point grid shape: {kpts.shape}") # usually (num_kpts, 3)
        print(f"  Eigenvalues shape: {vals.shape}")   # (num_spins, num_kpts, num_bands) or similar
        print(f"  First k-point: {kpts[0]}")
        print(f"  Energies at first k-point (first 5): {vals[0][0][:5]} ...")
    except Exception as e:
        print(f"  Could not read eigenvalues_uniform: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: atkpython read_results.py <path_to_results.hdf5>")
        sys.exit(1)
        
    hdf5_path = sys.argv[1]
    if not os.path.exists(hdf5_path):
        print(f"Error: File {hdf5_path} not found.")
        sys.exit(1)
        
    print_structure_info(hdf5_path)
