"""
compute_rho_lambda.py -- Compute rho_0 * lambda (resistivity-MFP product)

Computes the DC-transport figure of merit rho_0 * lambda for a material
from the converged Phase 1 DFT results (results.hdf5).

Physics:
    The Boltzmann transport equation in the constant relaxation time
    approximation (CRTA) gives the conductivity tensor as:

        sigma_ab / tau = (e^2 / V) * (1/N_k) * sum_{n,k} v_{n,k,a} v_{n,k,b} (-df/dE)

    where v_{n,k} = (1/hbar) dE_{n,k}/dk is the band velocity, f is the
    Fermi-Dirac distribution, and the sum runs over bands n and k-points k.

    In the constant mean free path (CMFP) model:

        sigma_ab / lambda = (e^2 / V) * (1/N_k) * sum_{n,k} v_{n,k,a} v_{n,k,b} / |v_{n,k}| (-df/dE)

    The resistivity-MFP product is then:

        rho_0 * lambda (CRTA)  = <|v|>_FS / (sigma_iso / tau)
        rho_0 * lambda (CMFP)  = 1 / (sigma_iso / lambda)

    Both are independent of the scattering rate and thus intrinsic to the
    band structure.  Lower is better for nanoscale interconnects.

Usage:
    atkpython scripts/compute_rho_lambda.py results/MAT00001504/results.hdf5
    atkpython scripts/compute_rho_lambda.py results/MAT00001504/results.hdf5 --k-grid 15
Output:
    results/<MAT_ID>/rho_lambda.txt
"""

import sys
import os
import argparse
import time
import numpy as np
from NanoLanguage import *

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------
E_CHARGE = 1.602176634e-19   # Coulomb
HBAR     = 1.054571817e-34   # J*s
KB       = 1.380649e-23      # J/K
EPSILON_0 = 8.854187817e-12  # F/m

# Reference rho*lambda values (Ohm*m^2) from Gall, J. Appl. Phys. 119 (2016)
RHO_LAMBDA_CU = 6.7e-16   # Copper
RHO_LAMBDA_RU = 5.1e-16   # Ruthenium
RHO_LAMBDA_CO = 11.7e-16  # Cobalt
RHO_LAMBDA_W  = 10.5e-16  # Tungsten

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def fermi_dirac_derivative(E, E_F, kT):
    """
    Compute -df_0/dE at energy E.

    Parameters
    ----------
    E, E_F, kT : float
        Energy, Fermi level, and thermal energy, all in eV.

    Returns
    -------
    float
        -df/dE in 1/eV.  Returns 0 for |E - E_F| >> kT.
    """
    if kT < 1e-12:
        return 0.0
    x = (E - E_F) / kT
    if abs(x) > 35.0:
        return 0.0
    f = 1.0 / (1.0 + np.exp(x))
    return (1.0 / kT) * f * (1.0 - f)


def extract_lattice_vectors(configuration):
    """
    Return the 3x3 matrix of lattice vectors in Angstrom from a configuration.
    """
    u1, u2, u3 = configuration.bravaisLattice().primitiveVectors()
    return np.array([
        [u1[0].inUnitsOf(Angstrom), u1[1].inUnitsOf(Angstrom), u1[2].inUnitsOf(Angstrom)],
        [u2[0].inUnitsOf(Angstrom), u2[1].inUnitsOf(Angstrom), u2[2].inUnitsOf(Angstrom)],
        [u3[0].inUnitsOf(Angstrom), u3[1].inUnitsOf(Angstrom), u3[2].inUnitsOf(Angstrom)],
    ])


def load_configuration(hdf5_path):
    """
    Load a BulkConfiguration with a converged calculator from results.hdf5.

    compute_properties.py (updated) saves the BulkConfiguration with
    object_id='configuration'.  This includes the converged LCAOCalculator
    state, so no SCF re-run is needed.

    Parameters
    ----------
    hdf5_path : str
        Path to results.hdf5 produced by compute_properties.py.

    Returns
    -------
    BulkConfiguration
        Configuration with a calculator attached (and converged SCF state).
    """
    # Read the saved configuration directly
    confs = nlread(hdf5_path, object_id='configuration')
    if confs:
        conf = confs[0]
        calc = conf.calculator()
        if calc is not None:
            print(f"  Loaded configuration with {type(calc).__name__} from HDF5.")
            return conf
        raise RuntimeError(
            f"BulkConfiguration found in {hdf5_path} but has no calculator.\n"
            f"The HDF5 may be corrupted -- re-run compute_properties.py for this material."
        )

    # Old HDF5 files (before configuration was saved) don't have it.
    # List what IS in the file so the user knows what's missing.
    all_objects = nlread(hdf5_path)
    obj_names = [f"{type(o).__name__}" for o in all_objects]
    raise RuntimeError(
        f"No 'configuration' object found in {hdf5_path}.\n"
        f"  File contains: {obj_names}\n"
        f"  This HDF5 was created by an older compute_properties.py that did not\n"
        f"  save the BulkConfiguration.  Re-run compute_properties.py for this\n"
        f"  material to add the converged configuration to the HDF5."
    )


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def compute_rho_lambda(hdf5_path, k_grid_density=10,
                       temperature=300.0, energy_window=0.5):
    """
    Compute rho_0*lambda from converged DFT results.

    Parameters
    ----------
    hdf5_path : str
        Path to results.hdf5.
    k_grid_density : int
        Transport k-grid NxNxN (default 10).
    temperature : float
        Temperature in Kelvin (default 300).
    energy_window : float
        Energy window around E_F for band selection in eV (default 0.5).

    Returns
    -------
    dict
        Dictionary with all computed quantities.
    """
    t_start = time.time()

    print("=" * 65)
    print("  rho_0 * lambda  (Resistivity-MFP Product) Calculator")
    print("=" * 65)

    # ------------------------------------------------------------------
    # 1. Load configuration
    # ------------------------------------------------------------------
    print(f"\n[1/6] Loading configuration from {hdf5_path} ...")
    configuration = load_configuration(hdf5_path)

    # Unit-cell volume
    lat_vecs   = extract_lattice_vectors(configuration)
    volume_A3  = abs(np.dot(lat_vecs[0], np.cross(lat_vecs[1], lat_vecs[2])))
    volume_m3  = volume_A3 * 1e-30
    print(f"  Unit cell volume : {volume_A3:.4f} A^3  ({volume_m3:.4e} m^3)")

    # Number of atoms
    n_atoms = len(configuration.elements())
    formula_parts = {}
    for el in configuration.elements():
        s = el.symbol()
        formula_parts[s] = formula_parts.get(s, 0) + 1
    formula = "".join(f"{s}{n}" if n > 1 else s for s, n in sorted(formula_parts.items()))
    print(f"  Formula          : {formula}  ({n_atoms} atoms)")

    # ------------------------------------------------------------------
    # 2. Eigenvalues on the transport k-grid
    # ------------------------------------------------------------------
    print(f"\n[2/6] Computing eigenvalues on {k_grid_density}^3 grid ...")
    kpt_grid    = MonkhorstPackGrid(na=k_grid_density, nb=k_grid_density, nc=k_grid_density)
    eigenvalues = Eigenvalues(configuration=configuration, kpoints=kpt_grid)
    eval_result = eigenvalues.evaluate()

    kpoints  = eval_result[0]                       # (N_k, 3) fractional
    energies = eval_result[1].inUnitsOf(eV)         # (N_spin, N_k, N_bands) or (N_k, N_bands)

    if energies.ndim == 2:
        energies = energies[np.newaxis, :, :]       # ensure 3-D

    N_spin, N_k, N_bands = energies.shape
    print(f"  K-points : {N_k}   Bands : {N_bands}   Spin channels : {N_spin}")

    # Fermi level -- from Eigenvalues object (not the calculator, which
    # does not expose fermiLevel(); see QuantumATK manual §Eigenvalues).
    E_F = eigenvalues.fermiLevel().inUnitsOf(eV)
    print(f"  Fermi level      : {E_F:.6f} eV")

    # ------------------------------------------------------------------
    # 3. Identify bands near E_F
    # ------------------------------------------------------------------
    print(f"\n[3/6] Selecting bands within +/-{energy_window} eV of E_F ...")
    band_mask = np.zeros(N_bands, dtype=bool)
    for s in range(N_spin):
        for b in range(N_bands):
            if np.any(np.abs(energies[s, :, b] - E_F) < energy_window):
                band_mask[b] = True
    bands_near = np.where(band_mask)[0].tolist()
    N_bands_near = len(bands_near)
    print(f"  {N_bands_near} bands selected: {bands_near}")

    if N_bands_near == 0:
        raise RuntimeError(
            "No bands found within the energy window of E_F.  "
            "The material may be insulating -- rho_0*lambda is infinite."
        )

    # ------------------------------------------------------------------
    # 4. Compute band velocities at every k-point
    # ------------------------------------------------------------------
    print(f"\n[4/6] Computing band velocities ({N_k} k-pts x {N_bands_near} bands) ...")
    # Shape: (N_spin, N_k, N_bands_near, 3) in m/s
    velocities = np.zeros((N_spin, N_k, N_bands_near, 3))

    spin_list = [Spin.Up] if N_spin == 1 else [Spin.Up, Spin.Down]
    progress_step = max(1, N_k // 20)
    t_vel_start = time.time()

    for k_idx in range(N_k):
        kpt = [float(kpoints[k_idx][i]) for i in range(3)]
        for s_idx, spin in enumerate(spin_list):
            vel = calculateVelocity(
                configuration, kpoint=kpt, spin=spin, band_indices=bands_near
            )

            # vel shape: (N_bands, N_spin_requested, 3_cartesian)
            #   - vel[band][spin][cartesian]
            #   - spin index is 0 when a single spin is requested
            if k_idx == 0 and s_idx == 0:
                print(f"  calculateVelocity returned: type={type(vel).__name__}, "
                      f"shape=({len(vel)}, {len(vel[0])}, {len(vel[0][0])})")
                v_sample = vel[0][0][0].inUnitsOf(Meter / Second)
                print(f"    vel[0][0][0] = {vel[0][0][0]}  ->  {v_sample:.4e} m/s")
            for b_loc in range(N_bands_near):
                for alpha in range(3):
                    velocities[s_idx, k_idx, b_loc, alpha] = \
                        vel[b_loc][0][alpha].inUnitsOf(Meter / Second)

        if (k_idx + 1) % progress_step == 0 or k_idx == N_k - 1:
            elapsed = time.time() - t_vel_start
            eta = elapsed / (k_idx + 1) * (N_k - k_idx - 1)
            print(f"    {k_idx+1:>5d}/{N_k}  ({100*(k_idx+1)//N_k:>3d}%)  "
                  f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s")

    t_vel = time.time() - t_vel_start
    print(f"  Velocity computation finished in {t_vel:.1f}s")

    # ------------------------------------------------------------------
    # 5. Boltzmann transport integrals
    # ------------------------------------------------------------------
    print(f"\n[5/6] Evaluating Boltzmann transport integrals (T={temperature} K) ...")
    kT_eV = temperature * KB / E_CHARGE       # kT in eV

    # Spin degeneracy factor: x2 if only one (spin-degenerate) channel stored
    g_s = 2.0 if N_spin == 1 else 1.0

    # Accumulators
    sigma_over_tau    = np.zeros((3, 3))   # sigma/tau  [S/(m*s)]
    sigma_over_lambda = np.zeros((3, 3))   # sigma/lam  [S/m^2]
    v_weight_sum      = 0.0                # sum |v| * (-df/dE)
    df_weight_sum     = 0.0                # sum (-df/dE)

    for s in range(N_spin):
        for k_idx in range(N_k):
            for b_loc, b_idx in enumerate(bands_near):
                E     = energies[s, k_idx, b_idx]
                v     = velocities[s, k_idx, b_loc, :]     # m/s
                v_mag = np.linalg.norm(v)

                # -df/dE in 1/eV
                df_eV = fermi_dirac_derivative(E, E_F, kT_eV)
                if df_eV < 1e-40:
                    continue

                # Convert to SI:  1/eV -> 1/J
                df_SI = df_eV / E_CHARGE

                # sigma/tau  += g_s * v_a * v_b * (-df/dE)
                for a in range(3):
                    for b in range(3):
                        sigma_over_tau[a, b] += g_s * v[a] * v[b] * df_SI

                # sigma/lambda  += g_s * v_a * v_b / |v| * (-df/dE)
                if v_mag > 1.0:        # 1 m/s threshold
                    for a in range(3):
                        for b in range(3):
                            sigma_over_lambda[a, b] += g_s * v[a] * v[b] / v_mag * df_SI

                v_weight_sum  += g_s * v_mag * df_SI
                df_weight_sum += g_s * df_SI

    # Prefactor:  e^2 / (V_cell * N_k)
    prefactor = E_CHARGE**2 / (volume_m3 * N_k)
    sigma_over_tau    *= prefactor     # S/(m*s)
    sigma_over_lambda *= prefactor     # S/m^2

    # Average Fermi velocity
    avg_v_F = v_weight_sum / df_weight_sum if df_weight_sum > 0 else 0.0

    # ------------------------------------------------------------------
    # 6. Derive rho_0 * lambda
    # ------------------------------------------------------------------
    print(f"\n[6/6] Computing rho_0 * lambda ...")

    # Isotropic averages
    sigma_tau_iso = np.trace(sigma_over_tau) / 3.0     # S/(m*s)
    sigma_lam_iso = np.trace(sigma_over_lambda) / 3.0  # S/m^2

    # rho_0 * lambda
    rho_lam_CRTA = avg_v_F / sigma_tau_iso if sigma_tau_iso > 0 else float('inf')
    rho_lam_CMFP = 1.0 / sigma_lam_iso    if sigma_lam_iso > 0 else float('inf')

    # Directional rho_0*lambda (CMFP model)
    rho_lam_dir = {}
    for idx, label in enumerate(['xx', 'yy', 'zz']):
        val = sigma_over_lambda[idx, idx]
        rho_lam_dir[label] = 1.0 / val if val > 0 else float('inf')

    # Anisotropy ratio (max/min diagonal of sigma/tau)
    diag = np.diag(sigma_over_tau)
    diag_pos = diag[diag > 0]
    anisotropy = float(np.max(diag_pos) / np.min(diag_pos)) if len(diag_pos) > 0 else float('inf')

    t_total = time.time() - t_start

    # ==================================================================
    # Print report
    # ==================================================================
    print()
    print("=" * 65)
    print("  RESULTS: rho_0 * lambda")
    print("=" * 65)
    print(f"  Formula            : {formula}")
    print(f"  Temperature        : {temperature} K  (kT = {kT_eV*1000:.1f} meV)")
    print(f"  K-grid             : {k_grid_density}^3 ({N_k} points)")
    print(f"  Unit cell volume   : {volume_A3:.4f} A^3")
    print(f"  Fermi level        : {E_F:.6f} eV")
    print(f"  Bands near E_F     : {N_bands_near}")
    print(f"  Avg |v| at E_F     : {avg_v_F:.4e} m/s")
    print()
    print("  sigma/tau tensor [S/(m*s)]:")
    for i in range(3):
        print(f"    [{sigma_over_tau[i,0]:12.4e}  "
              f"{sigma_over_tau[i,1]:12.4e}  "
              f"{sigma_over_tau[i,2]:12.4e}]")
    print(f"  sigma/tau (iso)    : {sigma_tau_iso:.4e} S/(m*s)")
    print()
    print("  sigma/lambda tensor [S/m^2]:")
    for i in range(3):
        print(f"    [{sigma_over_lambda[i,0]:12.4e}  "
              f"{sigma_over_lambda[i,1]:12.4e}  "
              f"{sigma_over_lambda[i,2]:12.4e}]")
    print(f"  sigma/lambda (iso) : {sigma_lam_iso:.4e} S/m^2")
    print()
    print(f"  *** rho_0*lambda (CRTA)  = {rho_lam_CRTA:.4e}  Ohm*m^2 ***")
    print(f"  *** rho_0*lambda (CMFP)  = {rho_lam_CMFP:.4e}  Ohm*m^2 ***")
    print()
    print(f"  Directional rho_0*lambda (CMFP) [Ohm*m^2]:")
    for label, val in rho_lam_dir.items():
        print(f"    {label}: {val:.4e}")
    print(f"  Anisotropy (sigma_max/sigma_min): {anisotropy:.2f}")
    print()
    print(f"  Comparison with reference metals (rho_0*lambda in Ohm*m^2):")
    refs = [("Cu", RHO_LAMBDA_CU), ("Ru", RHO_LAMBDA_RU),
            ("Co", RHO_LAMBDA_CO), ("W",  RHO_LAMBDA_W)]
    for name, ref in refs:
        ratio_cmfp = rho_lam_CMFP / ref if ref > 0 else float('inf')
        print(f"    vs {name:2s} ({ref:.1e}): ratio = {ratio_cmfp:.2f}")
    print()
    print(f"  Total wall time: {t_total:.1f}s")
    print("=" * 65)

    return {
        'formula':              formula,
        'n_atoms':              n_atoms,
        'rho_lambda_CRTA':      rho_lam_CRTA,
        'rho_lambda_CMFP':      rho_lam_CMFP,
        'rho_lambda_xx':        rho_lam_dir.get('xx', float('inf')),
        'rho_lambda_yy':        rho_lam_dir.get('yy', float('inf')),
        'rho_lambda_zz':        rho_lam_dir.get('zz', float('inf')),
        'sigma_over_tau':       sigma_over_tau,
        'sigma_over_lambda':    sigma_over_lambda,
        'avg_fermi_velocity':   avg_v_F,
        'anisotropy':           anisotropy,
        'volume_A3':            volume_A3,
        'fermi_level_eV':       E_F,
        'temperature':          temperature,
        'k_grid':               k_grid_density,
        'n_bands_near_fermi':   N_bands_near,
        'wall_time_s':          t_total,
    }


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results(results, output_path):
    """Write results to a human- and machine-readable text file."""
    with open(output_path, 'w') as f:
        f.write("# rho_0 * lambda (Resistivity-MFP Product)\n")
        f.write(f"# Formula: {results['formula']}  ({results['n_atoms']} atoms/cell)\n")
        f.write(f"# Temperature: {results['temperature']} K\n")
        f.write(f"# K-grid: {results['k_grid']}^3\n")
        f.write(f"# Unit cell volume (A^3): {results['volume_A3']:.4f}\n")
        f.write(f"# Fermi level (eV): {results['fermi_level_eV']:.6f}\n")
        f.write(f"# Bands near E_F: {results['n_bands_near_fermi']}\n")
        f.write(f"# Wall time (s): {results['wall_time_s']:.1f}\n")
        f.write("#\n")
        f.write(f"rho_lambda_CRTA (Ohm*m^2): {results['rho_lambda_CRTA']:.6e}\n")
        f.write(f"rho_lambda_CMFP (Ohm*m^2): {results['rho_lambda_CMFP']:.6e}\n")
        f.write(f"rho_lambda_xx (Ohm*m^2): {results['rho_lambda_xx']:.6e}\n")
        f.write(f"rho_lambda_yy (Ohm*m^2): {results['rho_lambda_yy']:.6e}\n")
        f.write(f"rho_lambda_zz (Ohm*m^2): {results['rho_lambda_zz']:.6e}\n")
        f.write(f"avg_fermi_velocity (m/s): {results['avg_fermi_velocity']:.6e}\n")
        f.write(f"anisotropy_ratio: {results['anisotropy']:.4f}\n")

        # sigma/tau diagonal
        st = results['sigma_over_tau']
        f.write(f"sigma_over_tau_xx (S/(m*s)): {st[0,0]:.6e}\n")
        f.write(f"sigma_over_tau_yy (S/(m*s)): {st[1,1]:.6e}\n")
        f.write(f"sigma_over_tau_zz (S/(m*s)): {st[2,2]:.6e}\n")

        # sigma/lambda diagonal
        sl = results['sigma_over_lambda']
        f.write(f"sigma_over_lambda_xx (S/m^2): {sl[0,0]:.6e}\n")
        f.write(f"sigma_over_lambda_yy (S/m^2): {sl[1,1]:.6e}\n")
        f.write(f"sigma_over_lambda_zz (S/m^2): {sl[2,2]:.6e}\n")

        # Ratios to reference metals
        f.write(f"ratio_to_Cu: {results['rho_lambda_CMFP'] / RHO_LAMBDA_CU:.4f}\n")
        f.write(f"ratio_to_Ru: {results['rho_lambda_CMFP'] / RHO_LAMBDA_RU:.4f}\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute rho_0*lambda (resistivity-MFP product) from Phase 1 DFT results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  atkpython scripts/compute_rho_lambda.py results/MAT00001504/results.hdf5\n"
            "  atkpython scripts/compute_rho_lambda.py results/MAT00001504/results.hdf5 --k-grid 15\n"
        ),
    )
    parser.add_argument(
        "hdf5_file",
        help="Path to results.hdf5 from Phase 1 computation.",
    )
    parser.add_argument(
        "--k-grid", type=int, default=10,
        help="Transport k-grid density NxNxN (default: 10).",
    )
    parser.add_argument(
        "--temperature", type=float, default=300.0,
        help="Temperature in Kelvin (default: 300).",
    )
    parser.add_argument(
        "--energy-window", type=float, default=0.5,
        help="Energy window around E_F for band selection in eV (default: 0.5).",
    )
    args = parser.parse_args()

    hdf5_file = args.hdf5_file
    if not os.path.exists(hdf5_file):
        print(f"Error: File {hdf5_file} not found.")
        sys.exit(1)

    # Output directory = same directory as the HDF5 file
    output_dir  = os.path.dirname(os.path.abspath(hdf5_file))
    output_path = os.path.join(output_dir, "rho_lambda.txt")

    try:
        results = compute_rho_lambda(
            hdf5_path=hdf5_file,
            k_grid_density=args.k_grid,
            temperature=args.temperature,
            energy_window=args.energy_window,
        )
        save_results(results, output_path)
        print(f"\nResults saved to: {output_path}")

    except Exception as e:
        print(f"\n*** ERROR: {e} ***")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
