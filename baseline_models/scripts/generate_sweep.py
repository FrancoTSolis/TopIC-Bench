#!/usr/bin/env python3
"""Composable-guidance (gamma_E, gamma_rho) sweep for DiffCSP / DiffCSP++ stage-3.

Mirrors mattergen/scripts/run_pareto_sweep.sh: for each (gamma_ecoh, gamma_rho)
pair on a grid it generates `--batch-size` structures with the stage-3
property-conditioned model and writes `generated_crystals.extxyz` in the same
format the model-agnostic evaluator consumes
(mattergen/scripts/evaluate_generated.py -> MatterSim relax -> QuantumATK).

DiffCSP (no space group): generation batches specify only num_atoms, sampled
from the stage-3 train atom-count distribution.
DiffCSP++ (space group): batches are real Wyckoff templates drawn from the
stage-3 dataset (carry ops / anchor_index / spacegroup), matching the TSM
space-group distribution.

Usage:
  python generate_sweep.py --backbone diffcsp \
      --checkpoint <stage3>/last.ckpt --output-dir <sweepdir> \
      --gammas 0.5,1.0,2.0,4.0 --ecoh-target -6.0 --rho-target 5e-16 \
      --batch-size 64
"""
import argparse
import itertools
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def load_model(backbone, checkpoint, device):
    if backbone == "diffcsp":
        from diffcsp.pl_modules.diffusion_w_type_prop import CSPDiffusionProp
    else:
        from diffcsp.pl_modules.diffusion_w_type_prop import CSPDiffusionProp
    model = CSPDiffusionProp.load_from_checkpoint(checkpoint, map_location=device)
    return model.to(device).eval()


def atom_count_distribution(train_csv):
    """Empirical num_atoms distribution from the stage-3 train CIFs."""
    import pandas as pd
    from pymatgen.core import Structure
    df = pd.read_csv(train_csv)
    counts = []
    for cif in df["cif"].values:
        try:
            counts.append(len(Structure.from_str(cif, fmt="cif")))
        except Exception:
            pass
    counts = np.array([c for c in counts if 1 <= c <= 20])
    return counts


def build_diffcsp_batch(num_atoms_list, device):
    na = torch.tensor(num_atoms_list, dtype=torch.long, device=device)
    batch_idx = torch.repeat_interleave(torch.arange(len(na), device=device), na)
    return SimpleNamespace(num_atoms=na, num_graphs=len(na),
                           num_nodes=int(na.sum()), batch=batch_idx)


def build_pp_batch(dataset, indices, device):
    """Collate real Wyckoff-template Data objects for space-group generation."""
    from torch_geometric.data import Batch
    data_list = [dataset[i] for i in indices]
    batch = Batch.from_data_list(data_list).to(device)
    if not hasattr(batch, "num_nodes"):
        batch.num_nodes = int(batch.num_atoms.sum())
    return batch


def res_to_structures(res):
    """Convert a sample_guided output dict to a list of pymatgen Structures."""
    from pymatgen.core import Structure, Lattice
    na = res["num_atoms"].detach().cpu().tolist()
    at = res["atom_types"].detach().cpu()
    if at.dim() == 2:                     # raw logits -> Z
        at = at.argmax(dim=-1) + 1
    at = at.tolist()
    fc = res["frac_coords"].detach().cpu().numpy()
    lat = res["lattices"].detach().cpu().numpy()
    structs = []
    idx = 0
    for i, n in enumerate(na):
        sp = at[idx:idx + n]
        coords = fc[idx:idx + n]
        idx += n
        if any((z < 1 or z > 100) for z in sp):
            continue
        try:
            structs.append(Structure(Lattice(lat[i]), sp, coords,
                                      coords_are_cartesian=False))
        except Exception:
            pass
    return structs


def write_extxyz(structs, path):
    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor
    ad = AseAtomsAdaptor()
    atoms = [ad.get_atoms(s) for s in structs]
    ase.io.write(str(path), atoms, format="extxyz")
    return len(atoms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["diffcsp", "diffcsp_pp"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--gammas", default="0.5,1.0,2.0,4.0")
    ap.add_argument("--ecoh-target", type=float, default=-6.0)
    ap.add_argument("--rho-target", type=float, default=5e-16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--train-csv", default=None,
                    help="stage-3 train.csv for the num_atoms prior / pp templates")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--step-lr", type=float, default=1e-5)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gammas = [float(g) for g in args.gammas.split(",")]
    target_log_rho = math.log10(args.rho_target)

    model = load_model(args.backbone, args.checkpoint, device)
    print(f"loaded {args.backbone} stage-3 model; prop_stats={model.prop_stats}")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # generation prior / templates
    pp_dataset = None
    if args.backbone == "diffcsp":
        counts = atom_count_distribution(args.train_csv)
        print(f"num_atoms prior from {len(counts)} train structures "
              f"(median {int(np.median(counts))})")
    else:
        from diffcsp.pl_data.dataset_prop import CrystDatasetProp
        pp_dataset = CrystDatasetProp(
            name="pp_templates", path=args.train_csv,
            save_path=str(Path(args.train_csv).with_name("train_prop_sym.pt")),
            prop="e_coh", niggli=True, primitive=False, graph_method="none",
            preprocess_workers=8, lattice_scale_method="scale_length",
            tolerance=0.1, use_space_group=True, use_pos_index=False)
        print(f"pp templates: {len(pp_dataset)} structures with Wyckoff ops")

    manifest = {"backbone": args.backbone, "checkpoint": args.checkpoint,
                "ecoh_target": args.ecoh_target, "rho_target": args.rho_target,
                "gammas": gammas, "runs": []}

    for gamma_e, gamma_rho in itertools.product(gammas, gammas):
        run = outdir / f"ecoh_{gamma_e:.1f}_rho_{gamma_rho:.1f}"
        run.mkdir(parents=True, exist_ok=True)
        out_xyz = run / "generated_crystals.extxyz"
        if out_xyz.exists():
            print(f"[skip] {run.name} exists")
            manifest["runs"].append({"gamma_ecoh": gamma_e, "gamma_rho": gamma_rho,
                                     "output_dir": str(run), "status": "skipped"})
            continue
        print(f"\n=== gamma_E={gamma_e}, gamma_rho={gamma_rho} ===")
        try:
            if args.backbone == "diffcsp":
                na = np.random.choice(counts, size=args.batch_size).tolist()
                batch = build_diffcsp_batch(na, device)
            else:
                idx = np.random.choice(len(pp_dataset), size=args.batch_size,
                                       replace=len(pp_dataset) < args.batch_size).tolist()
                batch = build_pp_batch(pp_dataset, idx, device)
            with torch.no_grad():
                res, _ = model.sample_guided(
                    batch, target_e_coh=args.ecoh_target,
                    target_log_rho=target_log_rho, gamma_e=gamma_e,
                    gamma_rho=gamma_rho, step_lr=args.step_lr)
            structs = res_to_structures(res)
            n = write_extxyz(structs, out_xyz)
            print(f"  wrote {n} structures -> {out_xyz}")
            status = f"success:{n}"
        except Exception as e:
            import traceback
            traceback.print_exc()
            status = f"failed: {e}"
        manifest["runs"].append({"gamma_ecoh": gamma_e, "gamma_rho": gamma_rho,
                                 "output_dir": str(run), "status": status})

    with open(outdir / "sweep_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nsweep manifest -> {outdir / 'sweep_manifest.json'}")


if __name__ == "__main__":
    main()
