"""Receptor and ligand preparation: the PDBQT files, and what prep must refuse (contract 16.3, 16.10).

Contract 16.10 records that no Vina binary is installed here, so the PDBQT files this package writes have
never been parsed by the real engine. The format is therefore asserted structurally and, in particular,
**by column**: the charge field is six characters at 71-76 and the AutoDock atom type sits at 78-79. A
freak charge is the one thing that could push the type column sideways and make Vina read the wrong
element, so that is attacked directly.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from bioagents.docking.box import MAX_LIGAND_HEAVY_ATOMS, MIN_LIGAND_HEAVY_ATOMS
from bioagents.docking.models import NO_HYDROGENS_NOTE, PreparationError
from bioagents.docking.prepare import (
    MAX_LIGAND_TORSIONS,
    MIN_RECEPTOR_ATOMS,
    ligand_atom_type,
    ligand_from_structure,
    pdbqt_atom_line,
    prepare_ligand,
    prepare_ligand_detailed,
    prepare_ligand_from_mol,
    prepare_receptor,
    prepare_receptor_detailed,
    rotatable_bonds,
)

from tests.docking import helpers as h

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


# ------------------------------------------------------------------ PDBQT columns


def _charge_field(line: str) -> str:
    return line[70:76]


def _type_field(line: str) -> str:
    return line[77:79]


def test_a_pdbqt_line_puts_the_charge_and_the_type_in_the_fixed_columns() -> None:
    line = pdbqt_atom_line(
        serial=1, name="CA", resname="ALA", chain="A", seq_id=12,
        x=1.0, y=-2.0, z=3.5, charge=-0.123, ad_type="OA",
    )
    assert len(line) == 79
    assert line.startswith("ATOM  ")
    assert _charge_field(line) == "-0.123"
    assert _type_field(line) == "OA"


@pytest.mark.parametrize(
    "charge",
    [0.0, 0.5, -0.5, 9.999, -9.999, 10.0, -10.0, 1e9, -1e9, 1e300, float("nan"), float("inf"), float("-inf")],
)
def test_a_freak_charge_cannot_shift_the_atom_type_column(charge: float) -> None:
    """The charge field is clamped to six characters, so the type column never moves (contract 16.3)."""
    line = pdbqt_atom_line(
        serial=99, name="O", resname="SER", chain="A", seq_id=7,
        x=0.0, y=0.0, z=0.0, charge=charge, ad_type="OA",
    )
    assert len(line) == 79, f"charge {charge!r} changed the line length"
    assert len(_charge_field(line)) == 6
    assert _type_field(line) == "OA", f"charge {charge!r} moved the atom type"
    assert float(_charge_field(line)) == pytest.approx(
        0.0 if not math.isfinite(charge) else max(min(charge, 9.999), -9.999)
    )


def test_a_non_finite_coordinate_is_refused_before_anything_is_written() -> None:
    for bad in (float("nan"), float("inf")):
        with pytest.raises(PreparationError, match="non-finite coordinate"):
            pdbqt_atom_line(
                serial=1, name="CA", resname="ALA", chain="A", seq_id=1,
                x=bad, y=0.0, z=0.0, charge=0.0, ad_type="C",
            )


def test_a_long_atom_name_or_resname_cannot_run_over_its_field() -> None:
    line = pdbqt_atom_line(
        serial=123456, name="CLONGNAME", resname="TOOLONG", chain="ABCD", seq_id=123456,
        x=0.0, y=0.0, z=0.0, charge=0.0, ad_type="LONGTYPE",
    )
    assert len(line) == 79
    assert _type_field(line) == "LO"


# ------------------------------------------------------------------ receptor


def test_the_receptor_keeps_only_amino_acids_and_lists_every_removal(
    tmp_path: Path, receptor_file: Path
) -> None:
    """Waters, ions, additives and the ligand itself are removed, counted and named (contract 16.3)."""
    prep = prepare_receptor_detailed(receptor_file, tmp_path / "receptor.pdbqt")
    assert prep.removed_waters == 3
    removed = " ".join(prep.removed_residues)
    for name in (h.LIGAND_RESNAME, "ZN", "GOL", "FRG"):
        assert f"{name} x" in removed, f"{name} was removed but not reported"
    assert prep.n_atoms >= MIN_RECEPTOR_ATOMS
    assert prep.source_file == "1ogs.pdb"
    text = prep.path.read_text(encoding="ascii")
    assert h.LIGAND_RESNAME not in text and "HOH" not in text
    assert "Partial charges are 0.000" in text


def test_every_receptor_atom_is_written_with_a_zero_charge_and_a_type(
    tmp_path: Path, receptor_file: Path
) -> None:
    """Contract 16.10: receptor charges are 0.000 because Vina's default function ignores them."""
    prep = prepare_receptor_detailed(receptor_file, tmp_path / "receptor.pdbqt")
    atom_lines = [line for line in prep.path.read_text().splitlines() if line.startswith("ATOM")]
    assert len(atom_lines) == prep.n_atoms
    for line in atom_lines:
        assert len(line) == 79
        assert _charge_field(line) == " 0.000"
        assert _type_field(line).strip() in {"C", "A", "N", "NA", "OA", "SA", "HD"}


def test_a_receptor_with_no_hydrogens_carries_the_incomplete_hbond_warning(
    tmp_path: Path, receptor_file: Path
) -> None:
    prep = prepare_receptor_detailed(receptor_file, tmp_path / "receptor.pdbqt")
    assert prep.n_polar_hydrogens == 0
    assert NO_HYDROGENS_NOTE in prep.warnings


def test_removing_a_nucleic_acid_chain_is_a_warning_not_a_detail(tmp_path: Path) -> None:
    """A protein-DNA interface pocket would be silently gone, so the removal is warned about."""
    path = h.write_experimental(tmp_path, nucleic=True, name="withdna.pdb")
    prep = prepare_receptor_detailed(path, tmp_path / "receptor.pdbqt")
    assert any("Nucleic-acid residues were removed" in warning for warning in prep.warnings)


def test_a_file_with_no_protein_is_refused_rather_than_prepared(tmp_path: Path) -> None:
    """Fewer than 100 atoms after cleaning is not a receptor, and no PDBQT is written."""
    path = tmp_path / "ligandonly.pdb"
    path.write_text(h.pdb_text({"A": [h.chain_of_carbons("STI", 1)]}), encoding="ascii")
    dest = tmp_path / "receptor.pdbqt"
    with pytest.raises(PreparationError, match="no protein receptor here"):
        prepare_receptor_detailed(path, dest)
    assert not dest.exists()


def test_prepare_receptor_returns_the_path_the_contract_promises(
    tmp_path: Path, receptor_file: Path
) -> None:
    path = prepare_receptor(receptor_file, tmp_path / "r.pdbqt")
    assert path.is_file() and path.suffix == ".pdbqt"


# ------------------------------------------------------------------ ligand refusals


@pytest.mark.parametrize(
    "smiles",
    [
        "",
        "   ",
        "C1CC",            # unclosed ring: RDKit cannot parse it
        "c1ccccc",         # bad aromatic ring
        "[[[",
        "not-a-smiles",
        "C" * 1_001,       # over the length cap
    ],
)
def test_an_unparseable_or_oversized_smiles_is_refused(tmp_path: Path, smiles: str) -> None:
    dest = tmp_path / "lig.pdbqt"
    with pytest.raises(PreparationError):
        prepare_ligand_detailed(smiles, dest, seed=0)
    assert not dest.exists()


def test_a_none_smiles_is_refused_without_an_attribute_error(tmp_path: Path) -> None:
    with pytest.raises(PreparationError, match="non-empty string"):
        prepare_ligand_detailed(None, tmp_path / "lig.pdbqt", seed=0)  # type: ignore[arg-type]


def test_a_fragment_under_six_heavy_atoms_is_refused(tmp_path: Path) -> None:
    """Three heavy atoms cannot be docked meaningfully, and the floor is the box module's own."""
    assert MIN_LIGAND_HEAVY_ATOMS == 6
    with pytest.raises(PreparationError, match="heavy atoms"):
        prepare_ligand_detailed("CCO", tmp_path / "lig.pdbqt", seed=0)


def test_a_molecule_over_two_hundred_heavy_atoms_is_refused(tmp_path: Path) -> None:
    """Over 200 heavy atoms is a peptide or a polymer, not a small molecule (contract 16.3).

    The molecule is given a cheap 2D conformer and handed to the writer directly: a 3D embedding of 205
    carbons takes tens of seconds and the guard being tested sits in the writer, after the embedding.
    """
    assert MAX_LIGAND_HEAVY_ATOMS == 200
    mol = Chem.MolFromSmiles("C" * 205)
    assert mol is not None and mol.GetNumHeavyAtoms() == 205
    AllChem.Compute2DCoords(mol)
    dest = tmp_path / "lig.pdbqt"
    with pytest.raises(PreparationError, match="heavy atoms"):
        prepare_ligand_from_mol(mol, dest)
    assert not dest.exists()


def test_a_ligand_over_the_torsion_cap_is_refused(tmp_path: Path) -> None:
    """A search cannot cover more than 32 torsions, so a score from one is a search failure."""
    assert MAX_LIGAND_TORSIONS == 32
    with pytest.raises(PreparationError) as excinfo:
        prepare_ligand_detailed("C" * 40, tmp_path / "lig.pdbqt", seed=0)
    assert "rotatable bonds" in str(excinfo.value)
    assert "search failure, not a result" in str(excinfo.value)


@pytest.mark.parametrize(
    "smiles",
    [
        "OB(O)c1ccccc1",            # boron: no AutoDock type
        "C[Si](C)(C)c1ccccc1",      # silicon: no AutoDock type
        "c1ccccc1[Zn]c1ccccc1",     # a metal in the ligand
        "[Se]C(C)CC(N)C(=O)O",      # selenium
    ],
)
def test_an_element_vina_cannot_type_is_refused_not_guessed(tmp_path: Path, smiles: str) -> None:
    """Boron, silicon, selenium or a metal is a refusal: nothing is typed as something else."""
    dest = tmp_path / "lig.pdbqt"
    with pytest.raises(PreparationError):
        prepare_ligand_detailed(smiles, dest, seed=0)
    assert not dest.exists()


@pytest.mark.parametrize("symbol", ["B", "Si", "Se", "Zn", "Fe", "Pt", "As"])
def test_ligand_atom_type_has_no_type_for_those_elements(symbol: str) -> None:
    """The typing function itself returns None, which is what turns into the refusal."""
    mol = Chem.MolFromSmiles(f"[{symbol}]", sanitize=False)
    assert mol is not None
    assert ligand_atom_type(mol.GetAtomWithIdx(0)) is None


# ------------------------------------------------------------------ ligand happy path


def test_a_real_ligand_is_written_with_matching_types_in_the_type_column(tmp_path: Path) -> None:
    prep = prepare_ligand_detailed(ASPIRIN, tmp_path / "aspirin.pdbqt", seed=7)
    assert prep.inchikey == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert prep.n_heavy_atoms == 13
    lines = [line for line in prep.path.read_text().splitlines() if line.startswith("ATOM")]
    assert len(lines) == len(prep.atom_types) == len(prep.coordinates) == len(prep.atom_names)
    for line, ad_type in zip(lines, prep.atom_types, strict=True):
        assert len(line) == 79
        assert _type_field(line).strip() == ad_type
        float(_charge_field(line))  # the charge field is always a parseable six-character number


def test_the_written_ligand_has_a_root_and_a_closed_torsion_tree(tmp_path: Path) -> None:
    prep = prepare_ligand_detailed(ASPIRIN, tmp_path / "aspirin.pdbqt", seed=7)
    text = prep.path.read_text()
    assert text.count("ROOT") == 2  # ROOT and ENDROOT
    assert text.count("BRANCH") == text.count("ENDBRANCH") * 2  # BRANCH matches inside ENDBRANCH
    assert f"TORSDOF {prep.n_torsions}" in text
    assert prep.n_torsions == len(rotatable_bonds(Chem.AddHs(Chem.MolFromSmiles(ASPIRIN))))


def test_the_seed_is_recorded_and_the_conformer_is_reproducible(tmp_path: Path) -> None:
    """A docking score without its seed is not reproducible, so the seed is on the result."""
    first = prepare_ligand_detailed(CAFFEINE, tmp_path / "a.pdbqt", seed=11)
    again = prepare_ligand_detailed(CAFFEINE, tmp_path / "b.pdbqt", seed=11)
    other = prepare_ligand_detailed(CAFFEINE, tmp_path / "c.pdbqt", seed=12)
    assert any("seed 11" in warning for warning in first.warnings)
    assert first.coordinates == again.coordinates
    assert first.inchikey == again.inchikey == other.inchikey


def test_a_counter_ion_is_dropped_and_the_drop_is_reported(tmp_path: Path) -> None:
    """Only the largest fragment is scored, and the smaller ones are always named."""
    prep = prepare_ligand_detailed(f"{ASPIRIN}.[Na+]", tmp_path / "salt.pdbqt", seed=0)
    assert prep.inchikey.startswith("BSYNRYMUTXBXSQ")
    assert any("fragments" in warning and "dropped" in warning for warning in prep.warnings)


def test_prepare_ligand_returns_the_path_the_contract_promises(tmp_path: Path) -> None:
    path = prepare_ligand(ASPIRIN, tmp_path / "lig.pdbqt", seed=0)
    assert path.is_file() and path.suffix == ".pdbqt"


# ------------------------------------------------------------------ the co-crystallised ligand


def test_the_co_crystallised_ligand_is_read_with_its_crystal_coordinates(receptor_file: Path) -> None:
    mol, candidate = ligand_from_structure(receptor_file, h.LIGAND_RESNAME)
    assert candidate.resname == h.LIGAND_RESNAME
    assert candidate.n_heavy_atoms == h.LIGAND_N_ATOMS
    conformer = mol.GetConformer()
    assert conformer.GetAtomPosition(0).x == pytest.approx(h.LIGAND_START_X, abs=0.01)


def test_a_template_smiles_that_does_not_match_is_refused_rather_than_guessed(
    receptor_file: Path,
) -> None:
    with pytest.raises(PreparationError, match="does not match the co-crystallised ligand"):
        ligand_from_structure(receptor_file, h.LIGAND_RESNAME, template_smiles=ASPIRIN)


def test_an_unparseable_template_smiles_is_refused(receptor_file: Path) -> None:
    with pytest.raises(PreparationError, match="not a SMILES RDKit can parse"):
        ligand_from_structure(receptor_file, h.LIGAND_RESNAME, template_smiles="C1CC")


def test_reading_a_ligand_that_is_not_there_is_refused(receptor_file: Path) -> None:
    with pytest.raises(PreparationError, match="no co-crystallised residue named"):
        ligand_from_structure(receptor_file, "XYZ")
