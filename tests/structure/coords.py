"""Synthetic coordinate files for the piece 14.2 (geometry and verdict) tests.

Nothing here touches the network: a test builds the atoms it wants, writes them as mmCIF or PDB text, and
either serves the bytes through the mocked `Api` (so the real `StructureFileStore` downloads them) or
hands the path to a stand-in store. Both formats are built because agent 6 reads mmCIF from RCSB and from
AlphaFold DB, and PDB when that is all AlphaFold DB offers.

The B-factor column is deliberately the only place a confidence number can live: for an AlphaFold model it
is the per-residue pLDDT, for an experimental entry it is a crystallographic B-factor. The same builder
writes both, which is exactly how agent 6 can be caught relabelling one as the other.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY",
    "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER",
    "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


@dataclass(frozen=True)
class Atom:
    """One heavy atom: a name, a position and the B-factor column value (pLDDT in an AlphaFold file)."""

    name: str
    x: float
    y: float
    z: float
    b: float = 90.0

    @property
    def element(self) -> str:
        return self.name[0]


@dataclass(frozen=True)
class Res:
    """One residue of a chain, numbered the way the coordinate file numbers it (author numbering)."""

    name: str  # three-letter code
    seq: int
    atoms: tuple[Atom, ...]


# A model is {chain name: [residues]}; a file is a list of models (an NMR ensemble has many).
Model = Mapping[str, Sequence[Res]]


def aa(letter: str, seq: int, *, x: float = 0.0, y: float = 0.0, z: float = 0.0, b: float = 90.0,
       atoms: Sequence[Atom] | None = None) -> Res:
    """One residue given by its one-letter code; a single CA atom unless `atoms` says otherwise."""
    name = ONE_TO_THREE[letter.upper()]
    chosen = tuple(atoms) if atoms is not None else (Atom("CA", x, y, z, b),)
    return Res(name=name, seq=seq, atoms=chosen)


def side_chain(letter: str, seq: int, *, ca: tuple[float, float, float],
               cb: tuple[float, float, float], b: float = 90.0) -> Res:
    """A residue with a CA and a CB, so `ca`, `closest_heavy_atom` and `centroid` give different answers."""
    return aa(letter, seq, atoms=(Atom("CA", *ca, b=b), Atom("CB", *cb, b=b)))


def shift(residues: Sequence[Res], *, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
          b: float | None = None) -> list[Res]:
    """The same residues moved, optionally with a different B-factor (a second chain copy)."""
    return [
        Res(
            name=residue.name,
            seq=residue.seq,
            atoms=tuple(
                Atom(atom.name, atom.x + dx, atom.y + dy, atom.z + dz, atom.b if b is None else b)
                for atom in residue.atoms
            ),
        )
        for residue in residues
    ]


_MMCIF_HEADER = """data_{block}
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
"""


def mmcif_text(models: Sequence[Model], *, block: str = "TEST") -> str:
    """An mmCIF document holding exactly these atoms (one `_atom_site` loop, model numbers from 1)."""
    lines = [_MMCIF_HEADER.format(block=block)]
    serial = 0
    for model_index, model in enumerate(models, start=1):
        for chain_name, residues in model.items():
            for label_seq, residue in enumerate(residues, start=1):
                for atom in residue.atoms:
                    serial += 1
                    lines.append(
                        f"ATOM {serial} {atom.element} {atom.name} . {residue.name} {chain_name} 1 "
                        f"{label_seq} ? {atom.x:.3f} {atom.y:.3f} {atom.z:.3f} 1.00 {atom.b:.2f} "
                        f"{residue.seq} {residue.name} {chain_name} {atom.name} {model_index}"
                    )
    return "\n".join(lines) + "\n#\n"


def pdb_text(models: Sequence[Model]) -> str:
    """A PDB-format document holding exactly these atoms (MODEL/ENDMDL when there is more than one)."""
    lines: list[str] = []
    serial = 0
    many = len(models) > 1
    for model_index, model in enumerate(models, start=1):
        if many:
            lines.append(f"MODEL     {model_index:4d}")
        for chain_name, residues in model.items():
            if len(chain_name) != 1:
                raise AssertionError("PDB format holds a one-character chain id; use mmCIF for longer ones")
            for residue in residues:
                for atom in residue.atoms:
                    serial += 1
                    lines.append(
                        f"ATOM  {serial:5d} {atom.name:^4s} {residue.name:>3s} {chain_name}"
                        f"{residue.seq:4d}    {atom.x:8.3f}{atom.y:8.3f}{atom.z:8.3f}"
                        f"{1.00:6.2f}{atom.b:6.2f}          {atom.element:>2s}"
                    )
        if many:
            lines.append("ENDMDL")
    lines.append("END")
    return "\n".join(lines) + "\n"


def text_for(models: Sequence[Model], file_format: str) -> str:
    """The document in the format a `StructureHit` claims to carry."""
    if file_format in ("mmcif", "cif"):
        return mmcif_text(models)
    if file_format == "pdb":
        return pdb_text(models)
    raise AssertionError(f"no test builder for file format {file_format!r}")
