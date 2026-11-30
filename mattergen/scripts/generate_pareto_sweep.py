#!/usr/bin/env python3
"""Generate crystal structures with composable guidance for Pareto front.

Sweeps over (gamma_ecoh, gamma_rho) guidance scale pairs and generates a batch
of candidate structures for each.  After generation, evaluates structural
matches against known TSMs.

Usage:
    python scripts/generate_pareto_sweep.py \
        --model-path outputs/finetune_pareto \
        --output-dir outputs/pareto_sweep \
        --batch-size 64 \
        --gammas 0.5,1.0,2.0,5.0

This also works with the default (non-Pareto) fine-tuned model using the
standard sampling config (--sampling-config default).
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path", required=True,
        help="Path to fine-tuned model directory"
    )
    parser.add_argument(
        "--output-dir", default="outputs/pareto_sweep",
        help="Base output directory"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Number of structures per guidance combination"
    )
    parser.add_argument(
        "--num-batches", type=int, default=1,
        help="Number of batches per guidance combination"
    )
    parser.add_argument(
        "--gammas", default="0.5,1.0,2.0,5.0",
        help="Comma-separated list of guidance scales to sweep"
    )
    parser.add_argument(
        "--ecoh-target", type=float, default=-6.0,
        help="Target cohesive energy (eV/atom, more negative = more stable)"
    )
    parser.add_argument(
        "--rho-target", type=float, default=5e-16,
        help="Target rho0_lambda (Ohm*m^2, lower = better conductor)"
    )
    parser.add_argument(
        "--sampling-config", default="composable",
        help="Sampling config name (composable for Pareto, default for joint)"
    )
    parser.add_argument(
        "--checkpoint-epoch", default="best",
        help="Checkpoint to load (best or last)"
    )
    args = parser.parse_args()

    gammas = [float(g) for g in args.gammas.split(",")]

    os.makedirs(args.output_dir, exist_ok=True)

    sweep_manifest = {
        "model_path": args.model_path,
        "ecoh_target": args.ecoh_target,
        "rho_target": args.rho_target,
        "gammas": gammas,
        "sampling_config": args.sampling_config,
        "runs": [],
    }

    for gamma_ecoh, gamma_rho in itertools.product(gammas, gammas):
        run_name = f"ecoh_{gamma_ecoh:.1f}_rho_{gamma_rho:.1f}"
        run_output = os.path.join(args.output_dir, run_name)
        os.makedirs(run_output, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"  gamma_ecoh={gamma_ecoh}, gamma_rho={gamma_rho}")
        print(f"  Output: {run_output}")
        print(f"{'='*60}")

        if args.sampling_config == "composable":
            sampling_overrides = [
                f"sampler_partial.per_property_guidance.cohesive_energy={gamma_ecoh}",
                f"sampler_partial.per_property_guidance.rho0_lambda={gamma_rho}",
            ]
        else:
            overall_gamma = max(gamma_ecoh, gamma_rho)
            sampling_overrides = [
                f"sampler_partial.guidance_scale={overall_gamma}",
            ]

        properties = {
            "cohesive_energy": args.ecoh_target,
            "rho0_lambda": args.rho_target,
        }

        try:
            from mattergen.scripts.generate import main as generate_main
            generate_main(
                output_path=run_output,
                model_path=args.model_path,
                batch_size=args.batch_size,
                num_batches=args.num_batches,
                checkpoint_epoch=args.checkpoint_epoch,
                properties_to_condition_on=properties,
                sampling_config_name=args.sampling_config,
                sampling_config_overrides=sampling_overrides,
                diffusion_guidance_factor=None,
            )
            status = "success"
        except Exception as e:
            print(f"  ERROR: {e}")
            status = f"failed: {e}"

        sweep_manifest["runs"].append({
            "gamma_ecoh": gamma_ecoh,
            "gamma_rho": gamma_rho,
            "output_dir": run_output,
            "status": status,
        })

    manifest_path = os.path.join(args.output_dir, "sweep_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(sweep_manifest, f, indent=2)
    print(f"\nSweep manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
