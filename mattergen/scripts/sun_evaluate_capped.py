#!/usr/bin/env python3
"""MatterGen S.U.N. evaluator with modern lmdb compatibility and a cap on relaxation steps.

MatterSim's BatchRelaxer iterates until every structure reaches fmax, so one structure that never
converges (such as a random M0 cell) would otherwise keep the batch running indefinitely. Any
structure still unconverged after RELAX_MAX_STEPS FIRE steps (default 2000) is released with its
last frame, and the count of released structures is logged.
"""
from collections import defaultdict
import os
import sys
from pathlib import Path

from mattersim.applications.batch_relax import BatchRelaxer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
MAX_STEPS = int(os.environ.get("RELAX_MAX_STEPS", "2000"))
_insert = BatchRelaxer.insert
released = []


def _patch_reference_lmdb_for_modern_lmdb() -> None:
    """Avoid a re-entrant LMDB open rejected by lmdb >= 2.0."""
    from mattergen.evaluation.reference.reference_dataset_serializer import (
        LMDBBackedReferenceDatasetImpl,
    )
    from mattergen.evaluation.utils.lmdb_utils import lmdb_get

    method = LMDBBackedReferenceDatasetImpl._build_num_entries_by_chemsys_reduced_formulas
    if getattr(method, "_lmdb2_compat", False):
        return

    def build_index(self, _lmdb_path):
        result = defaultdict(dict)
        with self.env.begin() as transaction:
            for chemical_system in lmdb_get(transaction, "chemical_systems"):
                for reduced_formula in lmdb_get(transaction, f"{chemical_system}.reduced_formulas"):
                    result[chemical_system][reduced_formula] = lmdb_get(
                        transaction, f"{chemical_system}.{reduced_formula}.length"
                    )
        return dict(result)

    build_index._lmdb2_compat = True
    LMDBBackedReferenceDatasetImpl._build_num_entries_by_chemsys_reduced_formulas = build_index


def insert(self, atoms):
    _insert(self, atoms)
    opt = self.optimizer_instances[-1]
    converged, steps = opt.converged, [0]

    def capped(*args, **kwargs):
        steps[0] += 1
        if converged(*args, **kwargs):
            return True
        if steps[0] >= MAX_STEPS:
            released.append(atoms.info.get("structure_index"))
            print(
                f"released structure {released[-1]} unconverged after {MAX_STEPS} steps "
                f"({len(released)} so far)",
                flush=True,
            )
            return True
        return False

    opt.converged = capped


BatchRelaxer.insert = insert

if __name__ == "__main__":
    _patch_reference_lmdb_for_modern_lmdb()
    from mattergen.scripts.evaluate import _main

    _main()
