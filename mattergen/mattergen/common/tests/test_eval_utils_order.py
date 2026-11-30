from pathlib import Path

from pymatgen.core import Lattice, Structure

from mattergen.common.utils.eval_utils import extract_structures_from_folder


def test_extract_structures_uses_natural_generation_order(
    tmp_path: Path,
) -> None:
    for index, species in ((10, "Ne"), (2, "He"), (1, "H")):
        structure = Structure(
            Lattice.cubic(4.0),
            [species],
            [[0.0, 0.0, 0.0]],
        )
        structure.to(tmp_path / f"gen_{index}.cif")

    structures = extract_structures_from_folder(str(tmp_path))
    assert [structure.composition.reduced_formula for structure in structures] == [
        "H2",
        "He",
        "Ne",
    ]
