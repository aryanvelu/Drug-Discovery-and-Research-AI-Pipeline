"""Where Vina is allowed to look: the docking box, which is never guessed (contract section 16.3).

A box decides the answer. Make it big enough and Vina will find a pose for anything, so the scores of a
blind whole-protein box mean nothing at all. This module therefore offers exactly two origins:

* `box_from_ligand` - centred on a **co-crystallised ligand** that is actually in the structure file;
* `box_from_residues` - centred on **residue numbers the caller supplies**, which must first pass agent
  6's `check_residue_numbering` (`guarded_residue_box` does that, and stops on a mismatch exactly as
  piece 14.2 does).

Anything else is refused, including a box whose side would exceed `MAX_BOX_SIDE_A`: that is the blind
whole-protein box the contract forbids, arriving by the back door of a large padding or a far-apart
residue list.

Coordinates are read only from a file written by `fetch_structure` (14.1) and resolved through
`StructureFileStore` (14.2). No path from the model is ever opened here.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import gemmi
import numpy as np

from bioagents.docking.models import BoxError, DockingBox, LigandCandidate, PlddtSummary
from bioagents.structure.geometry import (
    MAX_COORDINATE_BYTES,
    CoordinateFileError,
    heavy_atoms,
    residue_confidence,
    residue_one_letter,
)
from bioagents.structure.numbering import STOP_MESSAGE, NumberingCheck, check_residue_numbering
from bioagents.structure.sources import STANDARD_AMINO_ACIDS, StructureHttp, fetch_protein, map_residue

logger = logging.getLogger(__name__)

WATER_NAMES = frozenset({"HOH", "DOD", "WAT", "H2O", "TIP", "SOL"})

# Resnames that are crystallisation additives, ions or cryoprotectants rather than a ligand of interest.
# A box centred on a glycerol or a sulfate is a box centred on nothing.
NOT_A_LIGAND = frozenset(
    {
        # ions
        "NA", "K", "LI", "CS", "RB", "CL", "BR", "IOD", "F", "CA", "MG", "MN", "MN3", "ZN", "FE", "FE2",
        "CU", "CU1", "NI", "CO", "CD", "HG", "AU", "AG", "PT", "PB", "BA", "SR", "AL", "SO4", "PO4",
        "NO3", "NH4", "CO3", "ACT", "ACY", "FMT", "OXY", "OH", "O", "PER",
        # solvents, cryoprotectants and buffers
        "GOL", "EDO", "PEG", "PG4", "PGE", "P6G", "1PE", "2PE", "MPD", "DMS", "DMF", "EOH", "MOH", "IPA",
        "ACN", "TRS", "EPE", "MES", "BME", "DTT", "DTU", "CIT", "FLC", "TLA", "MLA", "MLI", "SCN", "AZI",
        "BCT", "IMD", "BTB", "POP", "PPV", "UNX", "UNL", "UNK",
    }
)

MIN_LIGAND_HEAVY_ATOMS = 6     # smaller than this is an ion, a fragment of solvent, or noise
MAX_LIGAND_HEAVY_ATOMS = 200   # bigger than this is a peptide or a nucleic acid, not a small molecule
MIN_BOX_SIDE_A = 10.0          # Vina needs room to rotate even a tiny ligand
MAX_BOX_SIDE_A = 30.0          # beyond this the box stops being a site and becomes the whole protein
MAX_BOX_VOLUME_A3 = 27_000.0   # 30 x 30 x 30; a box this size already needs far more exhaustiveness
MAX_BOX_RESIDUES = 24

_RESIDUE_TOKEN_RE = re.compile(r"^([A-Za-z])(\d{1,5})$")


# --------------------------------------------------------------------------------------------------
# Reading the receptor file
# --------------------------------------------------------------------------------------------------


def read_coordinates(path: str | Path, *, max_bytes: int = MAX_COORDINATE_BYTES) -> tuple[gemmi.Structure, int]:
    """Parse a coordinate file and drop its waters; returns the structure and how many waters went.

    Unlike `structure.geometry.load_structure` this keeps hydrogens, because the few receptor files that
    carry them are the only ones where Vina can see a hydrogen-bond donor at all.
    """
    file = Path(path)
    if not file.is_file():
        raise CoordinateFileError(f"no coordinate file at {file.name}; fetch the structure first")
    size = file.stat().st_size
    if size == 0:
        raise CoordinateFileError(f"coordinate file {file.name} is empty")
    if size > max_bytes:
        raise CoordinateFileError(f"coordinate file {file.name} is larger than the {max_bytes}-byte limit")
    try:
        structure = gemmi.read_structure(str(file))
    except Exception as exc:  # gemmi raises RuntimeError/ValueError on malformed input
        raise CoordinateFileError(f"could not read coordinates from {file.name}: {type(exc).__name__}") from None
    if len(structure) == 0:
        raise CoordinateFileError(f"coordinate file {file.name} holds no model")
    waters = sum(1 for chain in structure[0] for residue in chain if is_water(residue))
    structure.remove_waters()
    structure.remove_empty_chains()
    return structure, waters


def is_water(residue: gemmi.Residue) -> bool:
    """Whether this residue is a water molecule (by gemmi's own flag or by name)."""
    return residue.is_water() or residue.name.strip().upper() in WATER_NAMES


def is_amino_acid(residue: gemmi.Residue) -> bool:
    """Whether this residue is one of the 20 standard amino acids (the only thing we keep as receptor)."""
    return residue_one_letter(residue) in STANDARD_AMINO_ACIDS


def candidate_ligands(structure_path: str | Path) -> list[LigandCandidate]:
    """Every residue in the file that could be a co-crystallised ligand, biggest first (tier `database`).

    Ions, solvents and cryoprotectants are left out: a box centred on a glycerol is a box centred on
    nothing. An empty list means the file has no co-crystallised ligand, so the box must come from
    residue numbers instead.
    """
    structure, _waters = read_coordinates(structure_path)
    found: list[LigandCandidate] = []
    for chain in structure[0]:
        for residue in chain:
            if is_water(residue) or is_amino_acid(residue):
                continue
            name = residue.name.strip().upper()
            if name in NOT_A_LIGAND:
                continue
            atoms = heavy_atoms(residue)
            if not MIN_LIGAND_HEAVY_ATOMS <= len(atoms) <= MAX_LIGAND_HEAVY_ATOMS:
                continue
            found.append(
                LigandCandidate(
                    resname=name,
                    chain=chain.name,
                    seq_id=residue.seqid.num,
                    n_heavy_atoms=len(atoms),
                    elements=sorted({atom.element.name for atom in atoms}),
                )
            )
    found.sort(key=lambda item: (-item.n_heavy_atoms, item.chain, item.seq_id))
    return found


def find_ligand_residues(
    structure: gemmi.Structure, ligand_resname: str
) -> list[tuple[str, gemmi.Residue]]:
    """Every copy of a named co-crystallised ligand in the first model, as (chain name, residue)."""
    wanted = (ligand_resname or "").strip().upper()
    if not wanted:
        raise BoxError("ligand_resname must be the residue name of a co-crystallised ligand, e.g. STI")
    if wanted in WATER_NAMES or wanted in NOT_A_LIGAND:
        raise BoxError(
            f"{wanted} is a water, ion or crystallisation additive, not a ligand: a box centred on it "
            "would be centred on nothing"
        )
    copies = [
        (chain.name, residue)
        for chain in structure[0]
        for residue in chain
        if residue.name.strip().upper() == wanted and not is_water(residue)
    ]
    return copies


def select_ligand_copy(
    copies: Sequence[tuple[str, gemmi.Residue]],
    *,
    chain: str | None = None,
    seq_id: int | None = None,
) -> tuple[str, gemmi.Residue]:
    """Pick one copy of a multi-copy ligand deterministically: first by chain name, then by residue number.

    2HYY holds four copies of STI. Until this existed, the box and the re-docked reference ligand each took
    "the first copy in the file", which is file order and not the same thing when the file lists chains out
    of order: identical settings measured 1.97 A and 2.17 A. One rule, used by both, makes the pair agree.
    `chain` and `seq_id` pin an exact copy when the caller already knows which one the other side chose.
    """
    if not copies:
        raise BoxError("no copy of that ligand to choose from")
    if chain is not None or seq_id is not None:
        wanted_chain = None if chain is None else str(chain).strip()
        picked = [
            copy
            for copy in copies
            if (wanted_chain is None or copy[0].strip() == wanted_chain)
            and (seq_id is None or copy[1].seqid.num == int(seq_id))
        ]
        if not picked:
            raise BoxError(
                f"that structure has no copy of the ligand in chain {chain} at residue {seq_id}; the copies "
                f"it holds are {', '.join(f'{name}/{res.seqid.num}' for name, res in copies)}"
            )
        copies = picked
    return min(copies, key=lambda copy: (copy[0].strip(), copy[1].seqid.num))


def ligand_copy_label(
    chain_name: str, residue: gemmi.Residue, n_copies: int
) -> str:
    """Name the copy that was used, so a number measured on one copy is never read as "the ligand"."""
    return (
        f"{residue.name.strip().upper()} in chain {chain_name} at residue {residue.seqid.num} "
        f"({n_copies} copy/copies in the file)"
    )


# --------------------------------------------------------------------------------------------------
# Building a box
# --------------------------------------------------------------------------------------------------


def _positions(atoms: Sequence[gemmi.Atom]) -> np.ndarray:
    """An (n, 3) array of atom positions."""
    return np.array([[atom.pos.x, atom.pos.y, atom.pos.z] for atom in atoms], dtype=float)


def _build_box(
    positions: np.ndarray, *, origin: str, reference: str, padding_a: float
) -> DockingBox:
    """Centre and size a box on a set of atom positions, refusing anything that is not a site."""
    if positions.size == 0:
        raise BoxError(f"no atoms to build a box from ({reference})")
    if not np.isfinite(positions).all():
        raise BoxError(f"the coordinates of {reference} are not all finite numbers")
    if padding_a < 0.0 or padding_a > 12.0:
        raise BoxError("padding_a must be between 0 and 12 A")
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    center = (lower + upper) / 2.0
    size = (upper - lower) + 2.0 * float(padding_a)
    size = np.maximum(size, MIN_BOX_SIDE_A)
    if float(size.max()) > MAX_BOX_SIDE_A or float(np.prod(size)) > MAX_BOX_VOLUME_A3:
        raise BoxError(
            f"that box would be {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} A, over the "
            f"{MAX_BOX_SIDE_A:.0f} A per side this project allows. A box that large is a blind "
            "whole-protein search, whose scores mean nothing; name a smaller site or fewer residues"
        )
    return DockingBox(
        center=(round(float(center[0]), 3), round(float(center[1]), 3), round(float(center[2]), 3)),
        size=(round(float(size[0]), 2), round(float(size[1]), 2), round(float(size[2]), 2)),
        origin="ligand" if origin == "ligand" else "residues",
        reference=reference[:200],
        padding_a=round(float(padding_a), 2),
    )


def box_from_ligand(
    structure_path: str | Path,
    ligand_resname: str,
    *,
    padding_a: float = 4.0,
    chain: str | None = None,
    seq_id: int | None = None,
) -> DockingBox:
    """Box centred on a co-crystallised ligand that is really in the file (never on a guessed centre).

    With several copies of the ligand one copy is chosen by `select_ligand_copy` -- first chain name, then
    residue number -- and named in `reference`, so the choice is deterministic and visible. `chain` and
    `seq_id` pin a specific copy, which is how the redocking control puts its reference ligand and its box
    on the same copy.
    """
    structure, _waters = read_coordinates(structure_path)
    copies = find_ligand_residues(structure, ligand_resname)
    if not copies:
        names = ", ".join(f"{item.resname} ({item.n_heavy_atoms} atoms)" for item in
                          candidate_ligands(structure_path)[:10]) or "none"
        raise BoxError(
            f"this structure has no residue named {ligand_resname.strip().upper()}; co-crystallised "
            f"ligands present: {names}"
        )
    chain_name, residue = select_ligand_copy(copies, chain=chain, seq_id=seq_id)
    atoms = heavy_atoms(residue)
    if len(atoms) < MIN_LIGAND_HEAVY_ATOMS:
        raise BoxError(
            f"{residue.name.strip().upper()} has only {len(atoms)} heavy atoms, too small to define a site"
        )
    reference = (
        f"co-crystallised {ligand_copy_label(chain_name, residue, len(copies))} of "
        f"{Path(structure_path).name}"
    )
    return _build_box(_positions(atoms), origin="ligand", reference=reference, padding_a=padding_a)


def box_from_residues(
    structure_path: str | Path,
    residues: Sequence[int],
    *,
    padding_a: float = 5.0,
    chain: str | None = None,
) -> DockingBox:
    """Box centred on the residues the caller named, by author residue number in the receptor file.

    The numbers are author numbers as the coordinate file writes them: `guarded_residue_box` is what
    turns a paper's UniProt-numbered residues into these, after the numbering guard has passed. All the
    residues must sit in one chain, so a list that spans a dimer is refused rather than averaged into a
    box across both copies. `chain` names that chain; without it the chain holding the most of them wins.
    """
    wanted = [int(number) for number in residues]
    if not wanted:
        raise BoxError("name at least one residue, or use a co-crystallised ligand instead")
    if len(wanted) > MAX_BOX_RESIDUES:
        raise BoxError(f"name at most {MAX_BOX_RESIDUES} residues; more than that is not one site")
    if len(set(wanted)) != len(wanted):
        raise BoxError("the residue list repeats a residue number")
    structure, _waters = read_coordinates(structure_path)
    by_chain: dict[str, dict[int, gemmi.Residue]] = {}
    for chain_obj in structure[0]:
        if chain is not None and chain_obj.name != chain:
            continue
        for residue in chain_obj:
            if is_amino_acid(residue) and residue.seqid.num in wanted:
                by_chain.setdefault(chain_obj.name, {}).setdefault(residue.seqid.num, residue)
    if not by_chain:
        where = f" in chain {chain}" if chain else ""
        raise BoxError(f"none of the residues {wanted} is an amino acid in this structure{where}")
    best = max(sorted(by_chain), key=lambda name: len(by_chain[name]))
    missing = [number for number in wanted if number not in by_chain[best]]
    if missing:
        raise BoxError(
            f"chain {best} does not hold residue(s) {missing}: all the residues of a box must sit in one "
            "chain, and a box spanning two copies of a protein is not a site"
        )
    atoms = [atom for number in wanted for atom in heavy_atoms(by_chain[best][number])]
    labels = ", ".join(f"{residue_one_letter(by_chain[best][number])}{number}" for number in wanted)
    reference = f"residues {labels} of chain {best} in {Path(structure_path).name}"
    return _build_box(_positions(atoms), origin="residues", reference=reference, padding_a=padding_a)


# --------------------------------------------------------------------------------------------------
# The numbering guard in front of a residue box (contract 16.3, rule from 14.1)
# --------------------------------------------------------------------------------------------------


def parse_residue_token(token: str) -> tuple[str, int]:
    """"R273" -> ("R", 273). A bare number is refused: without the letter the guard cannot run."""
    match = _RESIDUE_TOKEN_RE.fullmatch((token or "").strip())
    if match is None:
        raise BoxError(
            f"{token!r} is not a residue: write the wild-type letter and the position together, e.g. R273, "
            "so the numbering guard can check that it really is that residue"
        )
    letter = match.group(1).upper()
    if letter not in STANDARD_AMINO_ACIDS:
        raise BoxError(f"{letter} is not a standard amino-acid letter")
    return letter, int(match.group(2))


def guarded_residue_box(
    http: StructureHttp,
    structure_path: str | Path,
    *,
    uniprot_id: str,
    kind: str,
    identifier: str,
    residues: Sequence[str],
    padding_a: float = 5.0,
) -> tuple[DockingBox, list[NumberingCheck], list[str]]:
    """Check the caller's residues against UniProt, map them onto the file, then box them.

    The guard runs **first** (contract 16.3): a paper's legacy numbering would otherwise centre the box on
    a real, confident, wrong place -- the same failure mode as 14.8's `N370S`. On a mismatch nothing is
    measured and the run stops with 14.1's own stop message.

    Returns the box, every numbering check that ran, and notes about how the residues were mapped.
    """
    tokens = [parse_residue_token(token) for token in residues]
    if not tokens:
        raise BoxError("name at least one residue for a residues-origin box")
    protein = fetch_protein(http, uniprot_id)
    checks = [check_residue_numbering(protein, letter, position) for letter, position in tokens]
    failures = [
        f"{letter}{position} does not match {protein.uniprot_id}: {check.reason} "
        f"(found {check.found or 'nothing at that position'})"
        for (letter, position), check in zip(tokens, checks, strict=True)
        if not check.ok
    ]
    if failures:
        logger.warning("numbering guard stopped a docking box: %s", "; ".join(failures))
        raise BoxError(f"{STOP_MESSAGE} " + "; ".join(failures))

    notes: list[str] = [
        f"Residues were checked against {protein.uniprot_id} sequence version "
        f"{protein.sequence_version} (UniProt release {protein.release}) before the box was built."
    ]
    if kind == "predicted":
        numbers = [position for _letter, position in tokens]
        notes.append(
            "An AlphaFold DB model is numbered on the UniProt canonical sequence, so the author residue "
            "numbers are the UniProt positions."
        )
        chain = None
    else:
        numbers, chain, mapping_notes = _author_numbers_from_sifts(
            http, identifier=identifier, uniprot_id=protein.uniprot_id, tokens=tokens
        )
        notes.extend(mapping_notes)
    box = box_from_residues(structure_path, numbers, padding_a=padding_a, chain=chain)
    return box, checks, notes


def _author_numbers_from_sifts(
    http: StructureHttp, *, identifier: str, uniprot_id: str, tokens: Sequence[tuple[str, int]]
) -> tuple[list[int], str, list[str]]:
    """Map UniProt positions onto one chain's author numbering through SIFTS, never by arithmetic."""
    per_position: dict[int, dict[str, int]] = {}
    problems: list[str] = []
    for letter, position in tokens:
        mappings = map_residue(http, identifier, uniprot_id, position)
        usable = {
            mapping.chain: mapping.author_residue_number
            for mapping in mappings
            if mapping.residue_one_letter == letter and mapping.observed
        }
        if not usable:
            detail = (
                "; ".join(
                    f"chain {mapping.chain} has {mapping.residue_one_letter} at "
                    f"{mapping.author_residue_number} (observed={mapping.observed})"
                    for mapping in mappings[:4]
                )
                or "no SIFTS mapping covers that position in this entry"
            )
            problems.append(f"{letter}{position}: {detail}")
        per_position[position] = usable
    if problems:
        raise BoxError(
            "the structure does not hold the residues the box would be built from, so nothing may be "
            "docked against them: " + "; ".join(problems)
        )
    chains = set.intersection(*(set(usable) for usable in per_position.values()))
    if not chains:
        raise BoxError(
            "no single chain of this entry holds all the named residues; a box across two chains is not "
            "one site"
        )
    chain = sorted(chains)[0]
    numbers = [per_position[position][chain] for _letter, position in tokens]
    notes = [
        f"UniProt positions were mapped onto chain {chain} author numbering through the SIFTS mapping "
        f"from PDBe (positions {[p for _l, p in tokens]} -> author numbers {numbers})."
    ]
    return numbers, chain, notes


# --------------------------------------------------------------------------------------------------
# Confidence of a box in a predicted receptor (contract 16.3)
# --------------------------------------------------------------------------------------------------


def point_in_box(position: Mapping[str, float] | Sequence[float], box: DockingBox) -> bool:
    """Whether an (x, y, z) point lies inside the box."""
    point = [position["x"], position["y"], position["z"]] if isinstance(position, Mapping) else list(position)
    return all(
        abs(float(point[axis]) - box.center[axis]) <= box.size[axis] / 2.0 for axis in range(3)
    )


def box_plddt(structure_path: str | Path, box: DockingBox) -> PlddtSummary:
    """pLDDT of every residue lining the box of a predicted model (its B-factor column holds pLDDT).

    Only ever called for a predicted receptor: in an experimental file that column holds crystallographic
    B-factors, which are not a confidence score (contract 14.2).
    """
    structure, _waters = read_coordinates(structure_path)
    values: list[float] = []
    for chain in structure[0]:
        for residue in chain:
            if not is_amino_acid(residue):
                continue
            atoms = heavy_atoms(residue)
            if not any(point_in_box((atom.pos.x, atom.pos.y, atom.pos.z), box) for atom in atoms):
                continue
            value = residue_confidence(residue)
            if value is not None:
                values.append(value)
    if not values:
        return PlddtSummary(n_residues=0, min_plddt=None, mean_plddt=None)
    return PlddtSummary(
        n_residues=len(values),
        min_plddt=round(min(values), 2),
        mean_plddt=round(float(np.mean(values)), 2),
    )
