"""Receptor and ligand preparation: the PDBQT files AutoDock Vina reads (contract section 16.3).

Vina is a binary that reads PDBQT. The usual preparation tools (Meeko, AutoDockTools) are not
dependencies of this project, so the files are written here, from RDKit and gemmi, and the rules below are
the ones that keep that honest:

* **Nothing from the model reaches the command line or the filesystem.** A ligand arrives as a SMILES
  string and *we* write the file; a receptor comes only from a coordinate file that `fetch_structure`
  (14.1) wrote and `StructureFileStore` (14.2) resolved.
* **Waters, ions and other heteroatoms are removed and every removal is listed** (contract 16.3). Only the
  20 standard amino acids are kept, so a nucleic-acid chain or a cofactor is reported as removed rather
  than quietly docked around.
* **Hydrogens are kept when the file has them and never invented.** Most X-ray entries and every AlphaFold
  model carry none, so hydroxyl and amide donors end up typed as acceptors only and Vina's
  hydrogen-bond term is incomplete. That is reported as a warning on every result
  (`NO_HYDROGENS_NOTE`), and the mandatory redocking control is what tests whether the preparation can
  still reproduce a known pose.
* **Partial charges do not enter Vina's default scoring function** (it scores on atom types: steric,
  hydrophobic and hydrogen-bond terms), so the receptor is written with 0.000 charges and the ligand with
  Gasteiger charges for completeness. `--scoring` is never changed, so this cannot silently become an
  AD4 run, where charges would matter.
* An element with no AutoDock atom type (boron, silicon, a metal in the ligand) is a **refusal**, not a
  guess.
"""
from __future__ import annotations

import logging
import math
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import gemmi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from bioagents.docking.box import (
    MAX_LIGAND_HEAVY_ATOMS,
    MIN_LIGAND_HEAVY_ATOMS,
    find_ligand_residues,
    is_amino_acid,
    read_coordinates,
    select_ligand_copy,
)
from bioagents.docking.models import (
    NO_HYDROGENS_NOTE,
    LigandCandidate,
    LigandPrep,
    PreparationError,
    ReceptorPrep,
)

logger = logging.getLogger(__name__)

RDLogger.DisableLog("rdApp.*")  # RDKit writes its own warnings to stderr; ours go through `logging`

MIN_RECEPTOR_ATOMS = 100       # fewer than this is not a protein receptor
MAX_RECEPTOR_ATOMS = 200_000
MAX_LIGAND_TORSIONS = 32       # a ligand with more torsions than this cannot be searched meaningfully
POLAR_PARENTS = frozenset({"N", "O", "S"})
MAX_H_BOND_A = 1.35            # a hydrogen further than this from a heavy atom is not bonded to it

# Carbons inside an aromatic ring of a standard residue get AutoDock type "A". Vina maps both "A" and "C"
# to the same hydrophobic carbon type, so this only keeps the file conventional.
_AROMATIC_CARBONS: dict[str, frozenset[str]] = {
    "PHE": frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),
    "TYR": frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),
    "TRP": frozenset({"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"}),
    "HIS": frozenset({"CG", "CD2", "CE1"}),
}
_HIS_RING_NITROGENS = frozenset({"ND1", "NE2"})

# Nucleic-acid residue names. These are polymer, not solvent: if one is removed the receptor may be
# missing part of the pocket, which is a warning, not a detail.
_NUCLEIC = frozenset({"DA", "DC", "DG", "DT", "DU", "A", "C", "G", "U", "I", "PSU", "5MC"})

# AutoDock atom types Vina knows for ligand elements. Anything absent here is refused.
_LIGAND_TYPE_BY_ELEMENT: dict[str, str] = {
    "F": "F", "CL": "Cl", "BR": "Br", "I": "I", "P": "P",
}


# --------------------------------------------------------------------------------------------------
# PDBQT lines
# --------------------------------------------------------------------------------------------------


def pdbqt_atom_line(
    *,
    serial: int,
    name: str,
    resname: str,
    chain: str,
    seq_id: int,
    x: float,
    y: float,
    z: float,
    charge: float,
    ad_type: str,
    record: str = "ATOM",
) -> str:
    """One PDBQT ATOM record in the fixed columns Vina parses (charge 71-76, atom type 78-79)."""
    if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(z):
        raise PreparationError("an atom has a non-finite coordinate; nothing is written")
    # The charge field is six characters wide; clamping keeps a freak value from shifting the atom-type
    # column, which would make Vina read the wrong element.
    charge_value = min(max(charge, -9.999), 9.999) if math.isfinite(charge) else 0.0
    return (
        f"{record:<6s}{serial % 100000:5d} {name[:4]:<4s} {resname[:3]:>3s} {chain[:1]:1s}"
        f"{seq_id % 10000:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}    "
        f"{charge_value:6.3f} {ad_type[:2]:<2s}"
    )


def _write_atomic(lines: Sequence[str], dest: Path) -> Path:
    """Write the file through a temporary name, so a half-written PDBQT is never handed to Vina."""
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        temporary.write_text("\n".join(lines) + "\n", encoding="ascii")
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


# --------------------------------------------------------------------------------------------------
# Receptor
# --------------------------------------------------------------------------------------------------


def receptor_atom_type(resname: str, atom_name: str, element: str, *, has_hydrogen: bool) -> str | None:
    """The AutoDock type for one receptor atom, or None when Vina has no type for it (so it is dropped)."""
    name = atom_name.strip().upper()
    symbol = element.strip().upper()
    if symbol == "C":
        return "A" if name in _AROMATIC_CARBONS.get(resname.strip().upper(), frozenset()) else "C"
    if symbol == "N":
        if resname.strip().upper() == "HIS" and name in _HIS_RING_NITROGENS and not has_hydrogen:
            return "NA"  # an unprotonated histidine ring nitrogen is an acceptor
        return "N"
    if symbol == "O":
        return "OA"
    if symbol == "S":
        return "SA"
    return None


def _hydrogen_parents(residue: gemmi.Residue) -> dict[int, int]:
    """For each hydrogen in a residue, the index of the heavy atom it is bonded to (by distance)."""
    atoms = list(residue.first_conformer())
    heavy = [(index, atom) for index, atom in enumerate(atoms) if not atom.is_hydrogen()]
    parents: dict[int, int] = {}
    for index, atom in enumerate(atoms):
        if not atom.is_hydrogen():
            continue
        best: tuple[float, int] | None = None
        for heavy_index, candidate in heavy:
            distance = atom.pos.dist(candidate.pos)
            if distance <= MAX_H_BOND_A and (best is None or distance < best[0]):
                best = (distance, heavy_index)
        if best is not None:
            parents[index] = best[1]
    return parents


def prepare_receptor_detailed(structure_path: str | Path, dest: str | Path) -> ReceptorPrep:
    """Turn a fetched coordinate file into a receptor PDBQT and list everything that was removed.

    Only the 20 standard amino acids survive. Waters, ions, cofactors, nucleic acids and any atom whose
    element Vina has no type for are removed, counted and named in the result, because a removal that is
    not reported is a change to the receptor nobody can see.
    """
    source = Path(structure_path)
    structure, waters = read_coordinates(source)
    if len(structure) > 1:
        logger.info("%s holds %d models; the first is used as receptor", source.name, len(structure))
    model = structure[0]
    lines: list[str] = [
        "REMARK  Receptor prepared by bioagents.docking (contract 16.3)",
        f"REMARK  Source coordinate file: {source.name}",
        "REMARK  Partial charges are 0.000: the default Vina scoring function does not use them",
    ]
    removed_residues: Counter[str] = Counter()
    removed_atoms: Counter[str] = Counter()
    n_residues = 0
    n_polar_h = 0
    serial = 0
    for chain in model:
        wrote_in_chain = False
        for residue in chain:
            resname = residue.name.strip().upper()
            if not is_amino_acid(residue):
                removed_residues[resname] += 1
                continue
            n_residues += 1
            atoms = list(residue.first_conformer())
            parents = _hydrogen_parents(residue)
            has_h = {parent for parent in parents.values()}
            for index, atom in enumerate(atoms):
                if atom.is_hydrogen():
                    parent = parents.get(index)
                    parent_element = atoms[parent].element.name.upper() if parent is not None else ""
                    if parent is None or parent_element not in POLAR_PARENTS:
                        continue  # non-polar hydrogens are merged away, as every Vina preparation does
                    ad_type = "HD"
                    n_polar_h += 1
                else:
                    ad_type = receptor_atom_type(
                        resname, atom.name, atom.element.name, has_hydrogen=index in has_h
                    ) or ""
                    if not ad_type:
                        removed_atoms[f"{resname}.{atom.name.strip()}"] += 1
                        continue
                serial += 1
                if serial > MAX_RECEPTOR_ATOMS:
                    raise PreparationError(
                        f"{source.name} holds more than {MAX_RECEPTOR_ATOMS} receptor atoms; that is not a "
                        "single docking target"
                    )
                lines.append(
                    pdbqt_atom_line(
                        serial=serial, name=atom.name, resname=resname, chain=chain.name or "A",
                        seq_id=residue.seqid.num, x=atom.pos.x, y=atom.pos.y, z=atom.pos.z,
                        charge=0.0, ad_type=ad_type,
                    )
                )
                wrote_in_chain = True
        if wrote_in_chain:
            lines.append("TER")
    if serial < MIN_RECEPTOR_ATOMS:
        raise PreparationError(
            f"{source.name} yielded only {serial} receptor atoms after waters and heteroatoms were "
            "removed; there is no protein receptor here"
        )
    warnings: list[str] = []
    if n_polar_h == 0:
        warnings.append(NO_HYDROGENS_NOTE)
    polymer_removed = sorted(name for name in removed_residues if name in _NUCLEIC)
    if polymer_removed:
        warnings.append(
            "Nucleic-acid residues were removed with the heteroatoms: "
            f"{', '.join(polymer_removed[:10])}. This receptor is protein only, so if the pocket is at a "
            "protein-DNA or protein-RNA interface, nothing may be docked against it."
        )
    if removed_atoms:
        warnings.append(
            "Atoms with no AutoDock type were dropped from kept residues: "
            + ", ".join(f"{key} x{value}" for key, value in sorted(removed_atoms.items())[:10])
        )
    path = _write_atomic(lines, Path(dest))
    return ReceptorPrep(
        path=path,
        source_file=source.name,
        n_residues=n_residues,
        n_atoms=serial,
        n_polar_hydrogens=n_polar_h,
        removed_waters=waters,
        removed_residues=[f"{name} x{count}" for name, count in sorted(removed_residues.items())],
        removed_atoms=[f"{name} x{count}" for name, count in sorted(removed_atoms.items())],
        warnings=warnings,
    )


def prepare_receptor(structure_path: str | Path, dest: str | Path) -> Path:
    """The contract's signature: write the receptor PDBQT and return its path.

    `prepare_receptor_detailed` returns the same file plus the list of removals the contract requires to
    be reported; this wrapper exists because the contract's signature returns only the path.
    """
    return prepare_receptor_detailed(structure_path, dest).path


# --------------------------------------------------------------------------------------------------
# Ligand
# --------------------------------------------------------------------------------------------------


def _heavy_degree(atom: Chem.Atom) -> int:
    """How many non-hydrogen neighbours this atom has."""
    return sum(1 for neighbour in atom.GetNeighbors() if neighbour.GetAtomicNum() > 1)


def _has_triple_bond(atom: Chem.Atom) -> bool:
    """Whether the atom carries a triple bond (its neighbours' rotation is not a torsion)."""
    return any(bond.GetBondType() == Chem.BondType.TRIPLE for bond in atom.GetBonds())


def _is_amide_like(atom_a: Chem.Atom, atom_b: Chem.Atom) -> bool:
    """Whether a bond is an amide or sulfonamide N-C/N-S bond, which AutoDock keeps rigid."""
    for nitrogen, other in ((atom_a, atom_b), (atom_b, atom_a)):
        if nitrogen.GetAtomicNum() != 7:
            continue
        for bond in other.GetBonds():
            partner = bond.GetOtherAtom(other)
            if partner.GetAtomicNum() in (8, 16) and bond.GetBondType() == Chem.BondType.DOUBLE:
                return True
    return False


def rotatable_bonds(mol: Chem.Mol) -> list[tuple[int, int]]:
    """The single, acyclic, non-terminal bonds Vina will treat as torsions (amides stay rigid)."""
    found: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        atom_a, atom_b = bond.GetBeginAtom(), bond.GetEndAtom()
        if atom_a.GetAtomicNum() == 1 or atom_b.GetAtomicNum() == 1:
            continue
        if _heavy_degree(atom_a) < 2 or _heavy_degree(atom_b) < 2:
            continue
        if _has_triple_bond(atom_a) or _has_triple_bond(atom_b):
            continue
        if _is_amide_like(atom_a, atom_b):
            continue
        found.append((atom_a.GetIdx(), atom_b.GetIdx()))
    return found


def ligand_atom_type(atom: Chem.Atom) -> str | None:
    """The AutoDock type for one ligand atom, or None when Vina has no type for its element."""
    symbol = atom.GetSymbol().upper()
    if symbol == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if symbol == "N":
        has_h = atom.GetTotalNumHs() > 0 or any(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
        if has_h or atom.GetFormalCharge() > 0:
            return "N"
        if atom.GetIsAromatic() and _heavy_degree(atom) >= 3:
            return "N"  # pyrrole-type nitrogen: its lone pair is in the ring
        if _is_amide_nitrogen(atom):
            return "N"
        return "NA"
    if symbol == "O":
        return "OA"
    if symbol == "S":
        return "SA" if atom.GetIsAromatic() or _has_double_bond(atom) else "S"
    return _LIGAND_TYPE_BY_ELEMENT.get(symbol)


def _has_double_bond(atom: Chem.Atom) -> bool:
    """Whether the atom carries a double bond."""
    return any(bond.GetBondType() == Chem.BondType.DOUBLE for bond in atom.GetBonds())


def _is_amide_nitrogen(atom: Chem.Atom) -> bool:
    """Whether this nitrogen is bonded to a carbonyl or sulfonyl, so its lone pair is delocalised."""
    for neighbour in atom.GetNeighbors():
        if neighbour.GetAtomicNum() not in (6, 16):
            continue
        if _has_double_bond(neighbour) and any(
            bond.GetOtherAtom(neighbour).GetAtomicNum() in (8, 16)
            and bond.GetBondType() == Chem.BondType.DOUBLE
            for bond in neighbour.GetBonds()
        ):
            return True
    return False


def _gasteiger_charges(mol: Chem.Mol) -> list[float]:
    """Gasteiger charge per atom, with a non-finite value replaced by zero (and said so in the log)."""
    AllChem.ComputeGasteigerCharges(mol)
    charges: list[float] = []
    for atom in mol.GetAtoms():
        try:
            value = float(atom.GetDoubleProp("_GasteigerCharge"))
        except (KeyError, RuntimeError):
            value = 0.0
        if not math.isfinite(value):
            logger.info("Gasteiger charge of atom %d is not finite; recorded as 0.0", atom.GetIdx())
            value = 0.0
        charges.append(value)
    return charges


def _merge_nonpolar_hydrogens(mol: Chem.Mol, charges: list[float]) -> tuple[list[int], list[float]]:
    """Drop non-polar hydrogens into their parent's charge; returns the atoms to write and their charges."""
    merged = list(charges)
    kept: list[int] = []
    for atom in mol.GetAtoms():
        index = atom.GetIdx()
        if atom.GetAtomicNum() != 1:
            kept.append(index)
            continue
        neighbours = atom.GetNeighbors()
        if len(neighbours) != 1:
            continue  # a hydrogen with no parent (or two) is not written at all
        parent = neighbours[0]
        if parent.GetSymbol().upper() in POLAR_PARENTS:
            kept.append(index)
        else:
            merged[parent.GetIdx()] += merged[index]
    return kept, merged


def _components(mol: Chem.Mol, heavy: Sequence[int], torsions: Sequence[tuple[int, int]]) -> dict[int, int]:
    """Group heavy atoms into rigid fragments: connected components once the torsions are cut."""
    cut = {frozenset(bond) for bond in torsions}
    neighbours: dict[int, list[int]] = {index: [] for index in heavy}
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if begin not in neighbours or end not in neighbours or frozenset((begin, end)) in cut:
            continue
        neighbours[begin].append(end)
        neighbours[end].append(begin)
    component: dict[int, int] = {}
    for index in heavy:
        if index in component:
            continue
        label = len(set(component.values()))
        stack = [index]
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component[current] = label
            stack.extend(neighbour for neighbour in neighbours[current] if neighbour not in component)
    return component


def _component_order(
    atoms: Sequence[int], entry: int | None, hydrogens: dict[int, list[int]]
) -> list[int]:
    """The write order inside one rigid fragment: the entry atom first, each heavy atom then its hydrogens."""
    heavy = sorted(atoms)
    if entry is not None:
        heavy = [entry] + [index for index in heavy if index != entry]
    order: list[int] = []
    for index in heavy:
        order.append(index)
        order.extend(hydrogens.get(index, []))
    return order


def _tree_events(
    *,
    component: dict[int, int],
    members: dict[int, list[int]],
    links: dict[int, list[tuple[int, int, int]]],
    hydrogens: dict[int, list[int]],
    root: int,
) -> list[tuple[str, int, int]]:
    """Flatten the torsion tree into ("atom"|"open"|"close", a, b) events in PDBQT write order."""
    events: list[tuple[str, int, int]] = []
    visited = {root}

    def walk(label: int, entry: int | None) -> None:
        for index in _component_order(members[label], entry, hydrogens):
            events.append(("atom", index, 0))
        for other, here, there in sorted(links.get(label, []), key=lambda item: (item[1], item[2])):
            if other in visited:
                continue
            visited.add(other)
            events.append(("open", here, there))
            walk(other, there)
            events.append(("close", here, there))

    walk(root, None)
    if len(visited) != len(members):
        raise PreparationError("the ligand falls into pieces that are not connected; nothing is written")
    return events


def _write_ligand(
    mol: Chem.Mol, dest: str | Path, *, inchikey: str, smiles: str, warnings: Sequence[str]
) -> LigandPrep:
    """Write one embedded, charged molecule as a PDBQT with its torsion tree."""
    if mol.GetNumConformers() == 0:
        raise PreparationError("the ligand has no 3D conformer; nothing is written")
    conformer = mol.GetConformer()
    charges = _gasteiger_charges(mol)
    kept, merged = _merge_nonpolar_hydrogens(mol, charges)
    heavy = [index for index in kept if mol.GetAtomWithIdx(index).GetAtomicNum() > 1]
    if not MIN_LIGAND_HEAVY_ATOMS <= len(heavy) <= MAX_LIGAND_HEAVY_ATOMS:
        raise PreparationError(
            f"this ligand has {len(heavy)} heavy atoms; only {MIN_LIGAND_HEAVY_ATOMS} to "
            f"{MAX_LIGAND_HEAVY_ATOMS} are accepted"
        )
    types: dict[int, str] = {}
    for index in kept:
        atom = mol.GetAtomWithIdx(index)
        if atom.GetAtomicNum() == 1:
            types[index] = "HD"
            continue
        ad_type = ligand_atom_type(atom)
        if ad_type is None:
            raise PreparationError(
                f"AutoDock Vina has no atom type for {atom.GetSymbol()}, so this ligand cannot be scored; "
                "it is refused rather than typed as something else"
            )
        types[index] = ad_type
    hydrogens: dict[int, list[int]] = {}
    for index in kept:
        atom = mol.GetAtomWithIdx(index)
        if atom.GetAtomicNum() == 1:
            hydrogens.setdefault(atom.GetNeighbors()[0].GetIdx(), []).append(index)

    torsions = [bond for bond in rotatable_bonds(mol) if bond[0] in types and bond[1] in types]
    if len(torsions) > MAX_LIGAND_TORSIONS:
        raise PreparationError(
            f"this ligand has {len(torsions)} rotatable bonds, over the {MAX_LIGAND_TORSIONS} a Vina "
            "search can cover; a score from it would be a search failure, not a result"
        )
    component = _components(mol, heavy, torsions)
    members: dict[int, list[int]] = {}
    for index, label in component.items():
        members.setdefault(label, []).append(index)
    links: dict[int, list[tuple[int, int, int]]] = {}
    for begin, end in torsions:
        label_a, label_b = component[begin], component[end]
        links.setdefault(label_a, []).append((label_b, begin, end))
        links.setdefault(label_b, []).append((label_a, end, begin))
    root = max(sorted(members), key=lambda label: len(members[label]))

    events = _tree_events(
        component=component, members=members, links=links, hydrogens=hydrogens, root=root
    )
    serials = {index: position + 1 for position, (kind, index, _) in enumerate(
        [event for event in events if event[0] == "atom"]
    )}
    lines = [
        "REMARK  Ligand prepared by bioagents.docking (contract 16.3) from a SMILES string",
        f"REMARK  InChIKey: {inchikey}",
        f"REMARK  {len(torsions)} active torsions",
    ]
    names: list[str] = []
    written_types: list[str] = []
    coordinates: list[tuple[float, float, float]] = []
    atom_indices: list[int] = []
    inside_root = True
    lines.append("ROOT")
    for kind, first, second in events:
        if kind == "atom":
            atom = mol.GetAtomWithIdx(first)
            position = conformer.GetAtomPosition(first)
            name = f"{atom.GetSymbol().upper()}{serials[first]}"[:4]
            names.append(name)
            atom_indices.append(int(first))
            written_types.append(types[first])
            coordinates.append((round(position.x, 3), round(position.y, 3), round(position.z, 3)))
            lines.append(
                pdbqt_atom_line(
                    serial=serials[first], name=name, resname="UNL", chain="",
                    seq_id=1, x=position.x, y=position.y, z=position.z,
                    charge=merged[first], ad_type=types[first],
                )
            )
            continue
        if inside_root:
            lines.append("ENDROOT")
            inside_root = False
        if kind == "open":
            lines.append(f"BRANCH {serials[first]:3d} {serials[second]:3d}")
        else:
            lines.append(f"ENDBRANCH {serials[first]:3d} {serials[second]:3d}")
    if inside_root:
        lines.append("ENDROOT")
    lines.append(f"TORSDOF {len(torsions)}")
    path = _write_atomic(lines, Path(dest))
    return LigandPrep(
        path=path,
        inchikey=inchikey,
        smiles=smiles,
        n_heavy_atoms=len(heavy),
        n_torsions=len(torsions),
        atom_names=names,
        atom_types=written_types,
        coordinates=coordinates,
        atom_indices=atom_indices,
        warnings=list(warnings),
    )


def _largest_fragment(mol: Chem.Mol) -> tuple[Chem.Mol, list[str]]:
    """The biggest fragment of a SMILES, so a counter-ion is never the thing that gets scored."""
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(fragments) <= 1:
        return mol, []
    biggest = max(fragments, key=lambda fragment: (fragment.GetNumHeavyAtoms(), Chem.MolToSmiles(fragment)))
    dropped = [Chem.MolToSmiles(fragment) for fragment in fragments if fragment is not biggest]
    note = (
        f"The SMILES held {len(fragments)} fragments; the largest one was scored and "
        f"{len(dropped)} smaller fragment(s) were dropped ({', '.join(dropped[:3])})."
    )
    return biggest, [note]


def ligand_inchikey(smiles: str) -> str:
    """The InChIKey a ligand will be docked under: the largest fragment's, exactly as `prepare` computes it.

    A screen needs this to recognise its own reference compounds. ChEMBL's recorded InChIKey is the key of
    the whole structure, counter-ions included, while the docked key is recomputed after they are dropped,
    so for any salt the two differ. Raises `PreparationError` for a SMILES that cannot be read at all.
    """
    text = (smiles or "").strip()
    mol = Chem.MolFromSmiles(text) if text else None
    if mol is None:
        raise PreparationError("RDKit cannot parse that SMILES; it is refused rather than repaired")
    biggest, _notes = _largest_fragment(mol)
    try:
        key = Chem.MolToInchiKey(biggest)
    except Exception:  # the InChI toolkit refuses some structures
        key = ""
    if not key:
        raise PreparationError("no InChIKey could be computed for that SMILES, so the compound has no identity")
    return key


def prepare_ligand_detailed(smiles: str, dest: str | Path, *, seed: int) -> LigandPrep:
    """Build one 3D ligand from a SMILES string and write it as a PDBQT; the seed is fixed and recorded.

    An unparseable SMILES, an element Vina cannot type, or a molecule that will not embed in 3D is a
    refusal: there is no fallback that quietly scores something else.
    """
    text = (smiles or "").strip()
    if not text or len(text) > 1_000:
        raise PreparationError("smiles must be a non-empty string of at most 1000 characters")
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise PreparationError("RDKit cannot parse that SMILES; it is refused rather than repaired")
    mol, warnings = _largest_fragment(mol)
    try:
        inchikey = Chem.MolToInchiKey(mol)
    except Exception:  # the InChI toolkit refuses some structures
        inchikey = ""
    if not inchikey:
        raise PreparationError("no InChIKey could be computed for that SMILES, so the compound has no identity")
    mol = Chem.AddHs(mol)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, parameters) != 0:
        parameters.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, parameters) != 0:
            raise PreparationError("RDKit could not generate a 3D conformer for that SMILES")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        status = AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        field = "MMFF94"
    else:
        status = AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        field = "UFF"
    if status != 0:
        warnings.append(
            f"The {field} geometry optimisation did not converge in 500 steps, so the input conformer is "
            "only approximately relaxed."
        )
    warnings.append(f"3D conformer generated with RDKit ETKDGv3, seed {int(seed)}, relaxed with {field}.")
    return _write_ligand(mol, dest, inchikey=inchikey, smiles=text, warnings=warnings)


def prepare_ligand(smiles: str, dest: str | Path, *, seed: int) -> Path:
    """The contract's signature: write the ligand PDBQT and return its path."""
    return prepare_ligand_detailed(smiles, dest, seed=seed).path


# --------------------------------------------------------------------------------------------------
# The co-crystallised ligand, for the redocking control
# --------------------------------------------------------------------------------------------------


def ligand_pdb_block(residue: gemmi.Residue, chain_name: str) -> str:
    """One co-crystallised ligand residue as a PDB block RDKit can read (heavy atoms, as deposited)."""
    lines: list[str] = []
    serial = 0
    for atom in residue.first_conformer():
        if atom.is_hydrogen():
            continue
        serial += 1
        element = atom.element.name.upper()
        lines.append(
            f"HETATM{serial:5d} {atom.name[:4]:<4s} {residue.name[:3]:>3s} {chain_name[:1] or 'A':1s}"
            f"{residue.seqid.num % 10000:4d}    {atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
            f"{1.0:6.2f}{0.0:6.2f}          {element[:2]:>2s}"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def ligand_from_structure(
    structure_path: str | Path,
    ligand_resname: str,
    *,
    template_smiles: str | None = None,
    chain: str | None = None,
    seq_id: int | None = None,
) -> tuple[Chem.Mol, LigandCandidate]:
    """Read a co-crystallised ligand out of the receptor file, keeping its crystal coordinates.

    A PDB file states no bond orders, so without `template_smiles` the molecule is read with proximity
    bonding and every bond single. That over-counts torsions and under-states hydrogen-bond donors, which
    makes the redocking control harder to pass, not easier: the conservative direction. With a template
    SMILES the bond orders and hydrogens are correct.

    With several copies of the ligand in the file, the copy comes from `select_ligand_copy` -- the same rule
    the box uses -- and `chain`/`seq_id` pin an exact one, so the reference ligand and the box are never two
    different copies (contract 18.44 item 2d).
    """
    structure, _waters = read_coordinates(structure_path)
    copies = find_ligand_residues(structure, ligand_resname)
    if not copies:
        raise PreparationError(
            f"this structure has no co-crystallised residue named {ligand_resname.strip().upper()}"
        )
    chain_name, residue = select_ligand_copy(copies, chain=chain, seq_id=seq_id)
    block = ligand_pdb_block(residue, chain_name)
    mol = Chem.MolFromPDBBlock(block, sanitize=True, removeHs=False, proximityBonding=True)
    if mol is None:
        mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False, proximityBonding=True)
        if mol is not None:
            Chem.SanitizeMol(mol, catchErrors=True)
    if mol is None or mol.GetNumAtoms() == 0:
        raise PreparationError(
            f"RDKit could not read the co-crystallised {ligand_resname.strip().upper()} out of this entry, "
            "so the redocking control cannot run"
        )
    if template_smiles:
        template = Chem.MolFromSmiles(template_smiles)
        if template is None:
            raise PreparationError("template_smiles is not a SMILES RDKit can parse")
        try:
            mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
            mol = Chem.AddHs(mol, addCoords=True)
        except Exception as exc:
            raise PreparationError(
                f"the template SMILES does not match the co-crystallised ligand ({type(exc).__name__}), so "
                "the redocking control was not run on a guess"
            ) from None
    candidate = LigandCandidate(
        resname=residue.name.strip().upper(),
        chain=chain_name,
        seq_id=residue.seqid.num,
        n_heavy_atoms=sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1),
        elements=sorted({atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1}),
    )
    return mol, candidate


def prepare_ligand_from_mol(
    mol: Chem.Mol, dest: str | Path, *, smiles: str | None = None, warnings: Sequence[str] = ()
) -> LigandPrep:
    """Write an already-3D molecule (a co-crystallised ligand) as a PDBQT, keeping its coordinates.

    Used by the redocking control, where re-embedding the molecule would throw away the very pose the
    control measures against.
    """
    try:
        inchikey = Chem.MolToInchiKey(mol)
    except Exception:
        inchikey = ""
    text = smiles if smiles is not None else _safe_smiles(mol)
    return _write_ligand(mol, dest, inchikey=inchikey or "", smiles=text, warnings=warnings)


def _safe_smiles(mol: Chem.Mol) -> str:
    """The molecule's SMILES, or an empty string when RDKit cannot produce one."""
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return ""
