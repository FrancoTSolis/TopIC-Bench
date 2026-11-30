#!/usr/bin/env python3
"""Evaluate generated structures: relax with MatterSim, export CIFs, compute properties.

This script bridges MatterGen's generated structures to the existing DFT evaluation
pipeline (compute_properties.py + compute_rho_lambda.py). It:
  1. Loads generated_crystals.extxyz
  2. Relaxes each structure with MatterSim (FIRE optimizer, constrain_symmetry=True)
  3. Exports relaxed structures as individual CIF files
  4. Generates a batch script to run QuantumATK DFT on all CIFs

After running this script, execute the generated batch script with atkpython to
compute E_coh and rho0_lambda for each structure via the standard pipeline.

Usage:
    python scripts/evaluate_generated.py \
        --input outputs/conditioned_samples_g2.0/generated_crystals.extxyz \
        --output-dir outputs/conditioned_samples_g2.0/evaluation \
        [--skip-relax]  # skip MatterSim relaxation
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np


def load_generated_structures(extxyz_path):
    """Load generated structures from extxyz file."""
    import ase.io
    atoms_list = ase.io.read(extxyz_path, index=":")
    return atoms_list


# Cache the MatterSim calculator so the pretrained model is loaded once, not
# reloaded per structure (much faster, and avoids GPU-memory accumulation).
_MATTERSIM_CALC = None


def _get_mattersim_calc():
    global _MATTERSIM_CALC
    if _MATTERSIM_CALC is None:
        from mattersim.forcefield import MatterSimCalculator
        _MATTERSIM_CALC = MatterSimCalculator()
    return _MATTERSIM_CALC


def relax_structure(atoms, fmax=0.05, max_steps=500):
    """Relax a single structure with MatterSim (raises on failure; caller skips)."""
    from ase.optimize import FIRE
    from ase.constraints import ExpCellFilter

    atoms = atoms.copy()
    atoms.calc = _get_mattersim_calc()
    ecf = ExpCellFilter(atoms)
    opt = FIRE(ecf, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)
    converged = opt.converged()
    energy_per_atom = atoms.get_potential_energy() / len(atoms)
    return atoms, converged, energy_per_atom


def atoms_to_pymatgen(atoms):
    """Convert ASE Atoms to pymatgen Structure."""
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_structure(atoms)


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated structures")
    parser.add_argument("--input", required=True, help="Path to generated_crystals.extxyz")
    parser.add_argument("--output-dir", required=True, help="Output directory for evaluation")
    parser.add_argument("--skip-relax", action="store_true", help="Skip MatterSim relaxation")
    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence threshold (eV/A)")
    parser.add_argument("--max-steps", type=int, default=500, help="Max relaxation steps")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    cif_dir = output_dir / "cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading structures from {args.input}...")
    atoms_list = load_generated_structures(args.input)
    print(f"  Loaded {len(atoms_list)} structures")

    results = []

    for i, atoms in enumerate(atoms_list):
        formula = atoms.get_chemical_formula(mode="metal")
        print(f"\n[{i+1}/{len(atoms_list)}] {formula} ({len(atoms)} atoms)")

        if not args.skip_relax:
            print("  Relaxing with MatterSim...")
            try:
                atoms_relaxed, converged, e_per_atom = relax_structure(
                    atoms, fmax=args.fmax, max_steps=args.max_steps
                )
            except Exception as e:
                # A single pathological structure must not abort the whole
                # grid point; skip it and continue.
                print(f"  SKIP (relax/energy failed): {e}")
                continue
            status = "converged" if converged else "not_converged"
            print(f"  {status}, E/atom = {e_per_atom:.4f} eV")
        else:
            atoms_relaxed = atoms
            converged = None
            e_per_atom = None
            status = "skipped_relax"

        try:
            struct = atoms_to_pymatgen(atoms_relaxed)
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            try:
                sga = SpacegroupAnalyzer(struct, symprec=0.1)
                sg_symbol = sga.get_space_group_symbol()
                sg_number = sga.get_space_group_number()
            except Exception:
                sg_symbol = "P1"
                sg_number = 1

            cif_name = f"gen_{i:03d}_{formula}_sg{sg_number}.cif"
            cif_path = cif_dir / cif_name
            struct.to(filename=str(cif_path))
        except Exception as e:
            print(f"  SKIP (CIF export failed): {e}")
            continue

        results.append({
            "index": i,
            "formula": formula,
            "n_atoms": len(atoms_relaxed),
            "space_group": sg_symbol,
            "sg_number": int(sg_number),
            "relax_converged": bool(converged) if converged is not None else None,
            "mattersim_e_per_atom": float(e_per_atom) if e_per_atom is not None else None,
            "cif_file": str(cif_path),
        })

    summary_path = output_dir / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\nSummary saved to {summary_path}")

    if not args.skip_relax:
        n_converged = sum(1 for r in results if r["relax_converged"])
        print(f"Relaxation: {n_converged}/{len(results)} converged")
        energies = [r["mattersim_e_per_atom"] for r in results if r["mattersim_e_per_atom"] is not None]
        if energies:
            print(f"Energy/atom: mean={np.mean(energies):.3f}, min={np.min(energies):.3f}, max={np.max(energies):.3f} eV")

    # The compute_properties.py script derives output dir as:
    #   base_dir = dirname(dirname(cif_file))
    #   output_dir = base_dir/results/<mat_id>/
    # So we place CIFs in <eval_dir>/candidates/<name>.cif
    # and results will land in <eval_dir>/results/<name>/
    candidates_dir = output_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        src = Path(r["cif_file"])
        dst = candidates_dir / src.name
        if not dst.exists():
            import shutil
            shutil.copy2(src, dst)
        r["cif_file"] = str(dst)

    batch_script = output_dir / "run_dft_evaluation.sh"
    project_root = str(Path(__file__).resolve().parents[2])
    with open(batch_script, "w") as f:
        f.write("#!/usr/bin/env bash\n")
        f.write("# Auto-generated script to run QuantumATK DFT evaluation on generated structures.\n")
        f.write("# Prerequisites: activate QuantumATK environment and license.\n")
        f.write("#   source $QATK_HOME/atkpython/bin/activate_env\n")
        f.write("#   export SNPSLMD_LICENSE_FILE=\"27000@localhost\"\n")
        f.write("#   bash qatk_tunnel_daemon.sh start\n")
        f.write("#\n")
        f.write(f"# Generated from: {args.input}\n")
        f.write(f"# Total structures: {len(results)}\n\n")
        f.write("set -euo pipefail\n\n")
        f.write(f'PROJECT_DIR="{project_root}"\n')
        f.write(f'EVAL_DIR="{output_dir}"\n')
        f.write('mkdir -p "$EVAL_DIR/results"\n\n')
        f.write(f'COMPUTE_SCRIPT="$PROJECT_DIR/scripts/compute_properties.py"\n')
        f.write(f'RHO_LAMBDA_SCRIPT="$PROJECT_DIR/scripts/compute_rho_lambda.py"\n\n')
        f.write("TOTAL=0\nSUCCESS=0\nFAILED=0\n\n")

        for r in results:
            cif = r["cif_file"]
            name = Path(cif).stem
            # compute_properties.py uses: results/<stem>/ relative to parent of parent of CIF
            # Since CIF is in <eval_dir>/candidates/<name>.cif,
            # results go to <eval_dir>/results/<name>/
            result_dir = f"$EVAL_DIR/results/{name}"
            f.write(f'echo "=== {name} ==="\n')
            f.write(f'if [ ! -f "{result_dir}/cohesive_energy.txt" ]; then\n')
            f.write(f'    TOTAL=$((TOTAL + 1))\n')
            f.write(f'    if atkpython "$COMPUTE_SCRIPT" "{cif}" 2>"{result_dir}_compute.log"; then\n')
            f.write(f'        echo "  Phase 1 done"\n')
            f.write(f'        if atkpython "$RHO_LAMBDA_SCRIPT" "{result_dir}/results.hdf5" 2>"{result_dir}_rho.log"; then\n')
            f.write(f'            echo "  Phase 2a done"\n')
            f.write(f'            SUCCESS=$((SUCCESS + 1))\n')
            f.write(f'        else\n')
            f.write(f'            echo "  Phase 2a FAILED"\n')
            f.write(f'            FAILED=$((FAILED + 1))\n')
            f.write(f'        fi\n')
            f.write(f'    else\n')
            f.write(f'        echo "  Phase 1 FAILED"\n')
            f.write(f'        FAILED=$((FAILED + 1))\n')
            f.write(f'    fi\n')
            f.write(f'else\n')
            f.write(f'    echo "  Already computed, skipping"\n')
            f.write(f'fi\n\n')

        f.write('echo ""\n')
        f.write('echo "========================================"\n')
        f.write('echo "  DFT Evaluation Complete"\n')
        f.write('echo "  Total: $TOTAL, Success: $SUCCESS, Failed: $FAILED"\n')
        f.write('echo "========================================"\n')

    os.chmod(batch_script, 0o755)
    print(f"\nDFT evaluation batch script: {batch_script}")
    print("Run with: bash " + str(batch_script))


if __name__ == "__main__":
    main()
