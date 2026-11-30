import sys
import os
import argparse
import numpy as np
from NanoLanguage import *

def get_calculator(elements):
    """
    Returns a calculator appropriate for the given elements.
    Uses PseudoDojo for Lanthanides/heavy elements if available, otherwise falls back.
    """
    try:
        basis_set = BasisGGAPseudoDojo.Medium
    except NameError:
        print("Warning: BasisGGAPseudoDojo not found, falling back to SG15 Medium.")
        basis_set = BasisSet.SG15.Medium

    exchange_correlation = GGA.PBE
    
    return LCAOCalculator(
        basis_set=basis_set,
        exchange_correlation=exchange_correlation,
        numerical_accuracy_parameters=NumericalAccuracyParameters(
            k_point_sampling=MonkhorstPackGrid(
                na=4, nb=4, nc=4
            ),
        )
    )

def calculate_cohesive_energy(bulk_conf, bulk_energy, output_dir):
    """
    Calculates the cohesive energy of the bulk configuration.
    E_coh = E_bulk/N - sum(c_i * E_atom_i)
    where N is number of atoms in unit cell (but usually we compare per formula unit or per atom).
    Standard definition: E_coh (per atom) = (E_bulk - sum(E_isolated)) / N_atoms
    """
    print(f"--- [2/3] Calculating Cohesive Energy ---")
    
    elements = bulk_conf.elements()
    unique_elements = sorted(list(set(elements)), key=lambda e: e.symbol())
    
    atom_energies = {}
    
    # Calculate energy for each unique isolated atom
    for element in unique_elements:
        symbol = element.symbol()
        print(f"Calculating energy for isolated atom: {symbol}")
        
        # Create isolated atom configuration (Molecule)
        # We place it in a large box or just use MoleculeConfiguration
        # MoleculeConfiguration uses vacuum boundary conditions implicitly
        atom_conf = MoleculeConfiguration(
            elements=[element],
            cartesian_coordinates=[[0, 0, 0]] * Angstrom
        )
        
        # Use same calculator settings (Gamma point for molecule)
        calc = get_calculator([element])
        atom_conf.setCalculator(calc)
        
        atom_conf.update()
        energy = TotalEnergy(atom_conf).evaluate()
        atom_energies[symbol] = energy
        print(f"  E_{symbol} = {energy.inUnitsOf(eV)} eV")

    # Sum up isolated energies corresponding to the bulk stoichiometry
    total_isolated_energy = 0.0 * eV
    for element in elements:
        total_isolated_energy += atom_energies[element.symbol()]
        
    num_atoms = len(elements)
    cohesive_energy_total = bulk_energy - total_isolated_energy
    cohesive_energy_per_atom = cohesive_energy_total / num_atoms
    
    print(f"Bulk Energy: {bulk_energy.inUnitsOf(eV)} eV")
    print(f"Total Isolated Energy: {total_isolated_energy.inUnitsOf(eV)} eV")
    print(f"Cohesive Energy (Total): {cohesive_energy_total.inUnitsOf(eV)} eV")
    print(f"Cohesive Energy (Per Atom): {cohesive_energy_per_atom.inUnitsOf(eV)} eV")
    
    # Save to file
    with open(os.path.join(output_dir, 'cohesive_energy.txt'), 'w') as f:
        f.write(f"Cohesive Energy Per Atom (eV): {cohesive_energy_per_atom.inUnitsOf(eV)}\n")
        f.write(f"Total Cohesive Energy (eV): {cohesive_energy_total.inUnitsOf(eV)}\n")
        f.write(f"Bulk Energy (eV): {bulk_energy.inUnitsOf(eV)}\n")
        f.write("Isolated Atom Energies (eV):\n")
        for sym, en in atom_energies.items():
            f.write(f"  {sym}: {en.inUnitsOf(eV)}\n")

def calculate_transport_properties(configuration, output_dir, k_grid_density=8):
    """
    Calculates transport properties (Band Structure & Eigenvalues).
    """
    print(f"--- [1/3] Calculating Transport Properties ---")
    
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Set up Calculator
    calculator = get_calculator(configuration.elements())

    configuration.setCalculator(calculator)
    configuration.update()

    # 0. Save the converged configuration (structure + calculator state)
    #    so downstream scripts can load it without re-running SCF.
    nlsave(os.path.join(output_dir, 'results.hdf5'), configuration, object_id='configuration')

    # 1. Total Energy (for Cohesive Energy later)
    bulk_energy = TotalEnergy(configuration).evaluate()
    nlsave(os.path.join(output_dir, 'results.hdf5'), bulk_energy, object_id='total_energy')

    # 2. Band Structure (Standard Route)
    print("Calculating Band Structure...")
    band_structure = Bandstructure(
        configuration=configuration,
        points_per_segment=20
    )
    nlsave(os.path.join(output_dir, 'results.hdf5'), band_structure, object_id='band_structure')
    print(f"Band structure saved to results.hdf5")

    # 3. Eigenvalues on Uniform Grid (for BoltzTraP2)
    print(f"Calculating Eigenvalues on Uniform Grid ({k_grid_density}x{k_grid_density}x{k_grid_density})...")
    # Use a denser grid for transport properties usually, e.g. 10x10x10 or based on density
    # For speed in this script, we'll use a moderate grid.
    kpoint_grid = MonkhorstPackGrid(na=k_grid_density, nb=k_grid_density, nc=k_grid_density)
    eigenvalues = Eigenvalues(
        configuration=configuration,
        kpoints=kpoint_grid
    )
    nlsave(os.path.join(output_dir, 'results.hdf5'), eigenvalues, object_id='eigenvalues_uniform')
    print(f"Uniform grid eigenvalues saved to results.hdf5")

    return bulk_energy

def main():
    parser = argparse.ArgumentParser(description="Calculate properties for a material.")
    parser.add_argument("cif_file", help="Path to the CIF file.")
    parser.add_argument("--k_grid", type=int, default=8, help="K-point grid density (Na=Nb=Nc). Default: 8")
    args = parser.parse_args()

    cif_file = args.cif_file
    if not os.path.exists(cif_file):
        print(f"Error: File {cif_file} not found.")
        sys.exit(1)
        
    # Extract ID from filename
    filename = os.path.basename(cif_file)
    mat_id = os.path.splitext(filename)[0]
    
    # Determine output directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(cif_file)))
    output_dir = os.path.join(base_dir, "results", mat_id)
    
    print(f"Processing Material: {mat_id}")
    print(f"Results will be saved to: {output_dir}")
    
    # Read CIF
    try:
        configurations = nlread(cif_file)
        if len(configurations) == 0:
            print("Error: No configurations found in CIF file.")
            sys.exit(1)
        bulk_conf = configurations[0]
    except Exception as e:
        print(f"Error reading CIF file: {e}")
        sys.exit(1)
        
    # Calculate properties
    try:
        # 1. Transport & Bulk Energy
        bulk_energy = calculate_transport_properties(bulk_conf, output_dir, k_grid_density=args.k_grid)
        
        # 2. Cohesive Energy
        calculate_cohesive_energy(bulk_conf, bulk_energy, output_dir)
        
        print("--- Calculation Complete ---")
        
    except Exception as e:
        print(f"Error calculating properties: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
