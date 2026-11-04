"""The box is never guessed (contract 16.3): what it may be centred on, and what is refused.

A box decides the answer. Make it big enough and Vina finds a pose for anything, so these tests attack the
three ways a blind box could get in: a large padding, a far-apart residue list, and a centre on a water,
an ion or a crystallisation additive. The fourth way, a paper's legacy numbering, is the numbering guard's
job and is tested at the bottom: it must run **first**, and on a mismatch nothing may be measured.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from bioagents.docking.box import (
    MAX_BOX_RESIDUES,
    MAX_BOX_SIDE_A,
    MAX_BOX_VOLUME_A3,
    MIN_BOX_SIDE_A,
    MIN_LIGAND_HEAVY_ATOMS,
    box_from_ligand,
    box_from_residues,
    box_plddt,
    candidate_ligands,
    guarded_residue_box,
    parse_residue_token,
    point_in_box,
    read_coordinates,
)
from bioagents.docking.models import BoxError, DockingBox
from bioagents.structure.geometry import CoordinateFileError
from bioagents.structure.numbering import STOP_MESSAGE
from bioagents.structure.sources import StructureHttp

from tests.docking import helpers as h
from tests.structure.conftest import Api

UNIPROT = "P04062"


# ------------------------------------------------------------------ the contract's own numbers


def test_box_limits_are_the_contract_numbers() -> None:
    """30 A per side and 27,000 A^3: the limits contract 16.3 names, not something the code chose."""
    assert MAX_BOX_SIDE_A == 30.0
    assert MAX_BOX_VOLUME_A3 == 27_000.0
    assert MIN_BOX_SIDE_A == 10.0
    assert MAX_BOX_RESIDUES == 24


def test_only_two_origins_exist() -> None:
    """There is no third origin: a `DockingBox` cannot say it came from the whole protein."""
    with pytest.raises(ValueError):
        DockingBox(
            center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0), origin="whole_protein",
            reference="the whole protein", padding_a=4.0,
        )


# ------------------------------------------------------------------ a blind whole-protein box


def test_a_far_apart_residue_list_is_refused_as_a_blind_box(receptor_file: Path) -> None:
    """ASN 370 and TRP 61 are 40 A apart: boxing both is a whole-protein search, so it is refused."""
    with pytest.raises(BoxError) as excinfo:
        box_from_residues(receptor_file, [370, 61])
    message = str(excinfo.value)
    assert "blind" in message and "whole-protein" in message
    assert "30 A per side" in message


def test_a_large_padding_cannot_smuggle_in_a_big_box(receptor_file: Path) -> None:
    """Padding over 12 A is refused outright, so the back door of a huge padding is closed."""
    with pytest.raises(BoxError, match="padding_a must be between 0 and 12"):
        box_from_ligand(receptor_file, h.LIGAND_RESNAME, padding_a=50.0)


def test_padding_at_the_limit_still_cannot_exceed_the_side_limit(tmp_path: Path) -> None:
    """A 20-atom ligand plus the maximum legal padding is over 30 A per side, and is refused."""
    path = h.write_experimental(tmp_path, ligand_atoms=20)
    with pytest.raises(BoxError) as excinfo:
        box_from_ligand(path, h.LIGAND_RESNAME, padding_a=12.0)
    assert "blind" in str(excinfo.value)


def test_a_box_from_a_real_ligand_is_accepted_and_names_its_reference(receptor_file: Path) -> None:
    """The legal case: centred on a co-crystallised ligand that is really in the file."""
    box = box_from_ligand(receptor_file, h.LIGAND_RESNAME, padding_a=4.0)
    assert box.origin == "ligand"
    assert max(box.size) <= MAX_BOX_SIDE_A
    assert min(box.size) >= MIN_BOX_SIDE_A
    # The ligand runs from x=20.0 to x=33.5, so the centre is its midpoint and nothing was guessed.
    assert box.center[0] == pytest.approx(26.75, abs=0.01)
    assert h.LIGAND_RESNAME in box.reference
    assert "1ogs.pdb" in box.reference


# ------------------------------------------------------------------ waters, ions and additives


@pytest.mark.parametrize("resname", ["HOH", "WAT", "ZN", "NA", "SO4", "GOL", "EDO", "UNL"])
def test_a_box_on_a_water_ion_or_additive_is_refused(receptor_file: Path, resname: str) -> None:
    """A box centred on a glycerol, a zinc or a water is a box centred on nothing (contract 16.3)."""
    with pytest.raises(BoxError) as excinfo:
        box_from_ligand(receptor_file, resname)
    assert "not a ligand" in str(excinfo.value)
    assert "centred on nothing" in str(excinfo.value)


def test_the_water_refusal_fires_before_the_file_is_even_searched(tmp_path: Path) -> None:
    """The additive check is on the name, so it refuses even when that residue is absent from the file."""
    path = h.write_experimental(tmp_path, waters=0, ion=False, glycerol=False)
    with pytest.raises(BoxError, match="not a ligand"):
        box_from_ligand(path, "HOH")


def test_candidate_ligands_leaves_out_waters_ions_additives_and_fragments(receptor_file: Path) -> None:
    """Only a real small molecule is offered as a box centre; everything else is filtered out."""
    candidates = candidate_ligands(receptor_file)
    names = [item.resname for item in candidates]
    assert names == [h.LIGAND_RESNAME]
    assert candidates[0].n_heavy_atoms == h.LIGAND_N_ATOMS
    assert candidates[0].elements == ["C"]
    for excluded in ("HOH", "ZN", "GOL", "FRG", "ALA"):
        assert excluded not in names


def test_a_fragment_under_six_heavy_atoms_cannot_define_a_site(receptor_file: Path) -> None:
    """Six heavy atoms is the floor: under it the residue is noise, not a site."""
    assert MIN_LIGAND_HEAVY_ATOMS == 6
    with pytest.raises(BoxError) as excinfo:
        box_from_ligand(receptor_file, "FRG")
    # FRG is not on the additive list, so it fails on its size, and the message lists what is there.
    assert "FRG" in str(excinfo.value) or "too small" in str(excinfo.value)


def test_an_absent_ligand_name_lists_what_the_structure_does_hold(receptor_file: Path) -> None:
    """Naming a ligand the entry does not have is refused with the real candidates, never a guessed centre."""
    with pytest.raises(BoxError) as excinfo:
        box_from_ligand(receptor_file, "XYZ")
    assert "no residue named XYZ" in str(excinfo.value)
    assert h.LIGAND_RESNAME in str(excinfo.value)


def test_a_structure_with_no_ligand_offers_nothing(tmp_path: Path) -> None:
    """An empty candidate list is the honest answer; the box must then come from residues."""
    path = h.write_experimental(tmp_path, ligand=None, fragment=False, glycerol=False)
    assert candidate_ligands(path) == []


# ------------------------------------------------------------------ residue boxes in code


def test_residues_must_all_sit_in_one_chain(tmp_path: Path) -> None:
    """A box spanning two copies of a protein is not a site, so a cross-chain list is refused."""
    residues_a = [h.residue("ASN", 370, x=0.0), *[h.residue("ALA", 100 + i, x=0.5 * i) for i in range(30)]]
    residues_b = [h.residue("PHE", 331, x=0.0, y=50.0)]
    path = tmp_path / "dimer.pdb"
    path.write_text(h.pdb_text({"A": residues_a, "B": residues_b}), encoding="ascii")
    with pytest.raises(BoxError) as excinfo:
        box_from_residues(path, [370, 331])
    assert "one chain" in str(excinfo.value)


def test_an_empty_or_repeated_residue_list_is_refused(receptor_file: Path) -> None:
    """Rule 4 at the box boundary: no residues, or the same residue twice, is not a request."""
    with pytest.raises(BoxError, match="at least one residue"):
        box_from_residues(receptor_file, [])
    with pytest.raises(BoxError, match="repeats a residue number"):
        box_from_residues(receptor_file, [370, 370])


def test_more_than_the_residue_cap_is_not_one_site(receptor_file: Path) -> None:
    """Twenty-five residues is not a pocket, whatever the caller calls it."""
    with pytest.raises(BoxError, match="at most 24 residues"):
        box_from_residues(receptor_file, list(range(100, 125)))


def test_a_residue_that_is_not_an_amino_acid_is_refused(receptor_file: Path) -> None:
    """The ligand's own residue number is not a pocket residue; nothing is averaged over heteroatoms."""
    with pytest.raises(BoxError, match="is an amino acid"):
        box_from_residues(receptor_file, [h.LIGAND_SEQ])


def test_a_nearby_residue_pair_makes_a_legal_box(receptor_file: Path) -> None:
    """ASN 370 and PHE 331 are 3 A apart, so their box is a site and is accepted."""
    box = box_from_residues(receptor_file, [370, 331], padding_a=5.0)
    assert box.origin == "residues"
    assert max(box.size) <= MAX_BOX_SIDE_A
    assert "N370" in box.reference and "F331" in box.reference
    assert box.padding_a == 5.0


# ------------------------------------------------------------------ the numbering guard runs first


def test_the_guard_runs_before_anything_is_measured(http: StructureHttp, api: Api, receptor_file: Path) -> None:
    """"N370" is legacy GBA1 numbering: UniProt 370 is F, so the run stops and no mapping is fetched."""
    with pytest.raises(BoxError) as excinfo:
        guarded_residue_box(
            http, receptor_file, uniprot_id=UNIPROT, kind="experimental", identifier="1OGS",
            residues=["N370"],
        )
    message = str(excinfo.value)
    assert STOP_MESSAGE in message
    assert "mismatch" in message
    assert "found F370" in message
    # Nothing was measured: the SIFTS mapping was never asked for, so no residue was ever located.
    assert not [url for url in api.urls if "mappings" in url]
    assert not [url for url in api.urls if "residue_listing" in url]


def test_the_sifts_fixture_is_the_mapping_the_helpers_document() -> None:
    """The author numbers the seeded SIFTS mapping produces, so no test does the arithmetic itself."""
    assert h.AUTHOR_OF_UNIPROT == {409: 370, 370: 331, 100: 61, 500: 461}


def test_the_guard_accepts_the_corrected_numbering_and_maps_through_sifts(
    http: StructureHttp, api: Api, receptor_file: Path
) -> None:
    """N409 is the UniProt-numbered form of legacy N370; SIFTS maps it onto author number 370."""
    box, checks, notes = guarded_residue_box(
        http, receptor_file, uniprot_id=UNIPROT, kind="experimental", identifier="1OGS",
        residues=["N409", "F370"], padding_a=4.0,
    )
    assert [check.ok for check in checks] == [True, True]
    assert box.origin == "residues"
    assert "chain A" in box.reference
    # The author numbers come from the mapping, never from arithmetic in our code.
    assert any("SIFTS" in note for note in notes)
    assert any("author numbers [370, 331]" in note for note in notes)
    assert any("sequence version" in note for note in notes)
    assert [url for url in api.urls if "mappings" in url]


def test_a_residue_the_structure_does_not_hold_stops_the_box(
    http: StructureHttp, receptor_file: Path
) -> None:
    """UniProt 500 maps to author 461, which this entry has; UniProt 1 maps to nothing, so it stops."""
    with pytest.raises(BoxError) as excinfo:
        guarded_residue_box(
            http, receptor_file, uniprot_id=UNIPROT, kind="experimental", identifier="1OGS",
            residues=["A1"],
        )
    assert "does not hold the residues" in str(excinfo.value)


def test_a_guarded_box_can_still_be_refused_for_being_too_big(
    http: StructureHttp, receptor_file: Path
) -> None:
    """Passing the guard is not enough: N409 and W100 map 40 A apart, so the box is still blind."""
    with pytest.raises(BoxError) as excinfo:
        guarded_residue_box(
            http, receptor_file, uniprot_id=UNIPROT, kind="experimental", identifier="1OGS",
            residues=["N409", "W100"],
        )
    assert "blind" in str(excinfo.value)


@pytest.mark.parametrize("token", ["273", "", "R", "RR273", "r273999999", "R-5", "Z273", "273R"])
def test_a_residue_token_must_carry_its_wild_type_letter(token: str) -> None:
    """Without the letter the guard cannot check anything, so a bare number is refused."""
    with pytest.raises(BoxError):
        parse_residue_token(token)


def test_a_residue_token_is_parsed_case_insensitively() -> None:
    assert parse_residue_token("r273") == ("R", 273)
    assert parse_residue_token(" N409 ") == ("N", 409)


# ------------------------------------------------------------------ confidence of a predicted box


def test_a_predicted_box_reports_its_plddt(predicted_file: Path) -> None:
    """Every predicted receptor's box carries the pLDDT of the residues lining it (contract 16.3)."""
    box = box_from_residues(predicted_file, [409, 370], padding_a=4.0)
    summary = box_plddt(predicted_file, box)
    assert summary.n_residues > 0
    assert summary.min_plddt == h.PREDICTED_MIN_PLDDT
    assert summary.mean_plddt is not None and summary.mean_plddt > summary.min_plddt


def test_box_plddt_of_an_empty_box_reports_nothing_rather_than_a_number(predicted_file: Path) -> None:
    """A box with no residues in it gets no confidence, not a default."""
    far = DockingBox(
        center=(5_000.0, 0.0, 0.0), size=(10.0, 10.0, 10.0), origin="residues",
        reference="nowhere near the model", padding_a=4.0,
    )
    summary = box_plddt(predicted_file, far)
    assert (summary.n_residues, summary.min_plddt, summary.mean_plddt) == (0, None, None)


def test_point_in_box_is_inclusive_on_the_face() -> None:
    box = DockingBox(
        center=(0.0, 0.0, 0.0), size=(10.0, 10.0, 10.0), origin="ligand", reference="x", padding_a=0.0
    )
    assert point_in_box((5.0, 0.0, 0.0), box)
    assert point_in_box({"x": 0.0, "y": -5.0, "z": 5.0}, box)
    assert not point_in_box((5.01, 0.0, 0.0), box)


# ------------------------------------------------------------------ the coordinate file itself


def test_reading_coordinates_drops_waters_and_counts_them(receptor_file: Path) -> None:
    structure, waters = read_coordinates(receptor_file)
    assert waters == 3
    assert not [
        residue for chain in structure[0] for residue in chain if residue.name.strip().upper() == "HOH"
    ]


def test_an_empty_coordinate_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdb"
    path.write_text("", encoding="ascii")
    with pytest.raises(CoordinateFileError, match="is empty"):
        read_coordinates(path)


def test_a_garbage_coordinate_file_yields_no_site_rather_than_a_guessed_one(tmp_path: Path) -> None:
    """gemmi reads a non-PDB text as a structure with no atoms, so the refusal has to come later.

    It does: there is no candidate ligand to centre a box on, and a named one is reported absent. This is
    the honest outcome, and it is asserted here so a later change cannot turn an unreadable file into a
    box at the origin.
    """
    path = tmp_path / "broken.pdb"
    path.write_text("not a coordinate file at all\n", encoding="ascii")
    assert candidate_ligands(path) == []
    with pytest.raises(BoxError, match="no residue named"):
        box_from_ligand(path, h.LIGAND_RESNAME)
    with pytest.raises(BoxError, match="is an amino acid"):
        box_from_residues(path, [370])


def test_a_missing_coordinate_file_says_to_fetch_the_structure_first(tmp_path: Path) -> None:
    with pytest.raises(CoordinateFileError, match="fetch the structure first"):
        read_coordinates(tmp_path / "never-written.pdb")


def test_a_coordinate_file_over_the_byte_limit_is_refused(receptor_file: Path) -> None:
    with pytest.raises(CoordinateFileError, match="larger than"):
        read_coordinates(receptor_file, max_bytes=10)
