"""Builders for the bioagents.docking tests: synthetic coordinate files and a fake Vina binary.

Nothing here touches the network, the filesystem outside `tmp_path`, or a real AutoDock Vina binary. No
Vina is installed on this machine (contract 16.10, "Not verified against the real engine"), so the engine
is driven entirely through the injectable `runner` that `vina.py` accepts.

`FakeVina` is the important piece. It behaves like `subprocess.run`:

* `--version` answers with a version line, which is what goes into provenance;
* a docking call **reads the ligand PDBQT we wrote** and echoes its atoms back, shifted by
  `rmsd_offset` angstroms along x. The redocking RMSD is therefore exactly `rmsd_offset`, so the 2.0 A
  gate of `Settings.redock_rmsd_max_a` can be driven from either side on purpose rather than by luck;
* it can refuse to write a pose file, exit non-zero, or raise `TimeoutExpired`, which are the three ways
  a run must come back `failed` with no score.

The coordinates are the GBA1 fixtures of contract 14.1/14.2 reused: UniProt P04062 with a 39-residue
signal peptide, SIFTS mapping UniProt 409 -> author 370 (ASN), 370 -> 331 (PHE), 100 -> 61 (TRP),
500 -> 461 (TYR). That lets a residues-origin box be built through agent 6's numbering guard with no
arithmetic anywhere in the test.
"""
from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bioagents.structure.sources import StructureHit

# --------------------------------------------------------------------------------------------- atoms


@dataclass(frozen=True)
class Atom:
    """One atom of a synthetic coordinate file; `b` is the B-factor column (pLDDT in a predicted model)."""

    name: str
    element: str
    x: float
    y: float
    z: float
    b: float = 90.0


@dataclass(frozen=True)
class Res:
    """One residue, numbered the way the coordinate file numbers it (author numbering)."""

    name: str
    seq: int
    atoms: tuple[Atom, ...]
    het: bool = False


BACKBONE: tuple[str, ...] = ("N", "CA", "C", "O", "CB")
_ATOM_ELEMENT = {"N": "N", "CA": "C", "C": "C", "O": "O", "CB": "C", "SG": "S"}


def residue(
    name: str,
    seq: int,
    *,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    b: float = 90.0,
    atoms: Sequence[str] = BACKBONE,
) -> Res:
    """One amino-acid residue whose atoms sit within half an angstrom of (x, y, z)."""
    return Res(
        name=name,
        seq=seq,
        atoms=tuple(
            Atom(atom, _ATOM_ELEMENT.get(atom, atom[0]), x + 0.1 * index, y, z, b)
            for index, atom in enumerate(atoms)
        ),
    )


def het_residue(
    name: str,
    seq: int,
    *,
    positions: Sequence[tuple[float, float, float]],
    element: str = "C",
    b: float = 20.0,
) -> Res:
    """One HETATM residue: a co-crystallised ligand, a water, an ion or a crystallisation additive."""
    return Res(
        name=name,
        seq=seq,
        het=True,
        atoms=tuple(
            Atom(f"{element}{index + 1}", element, px, py, pz, b)
            for index, (px, py, pz) in enumerate(positions)
        ),
    )


def chain_of_carbons(
    name: str, seq: int, *, n: int = 10, start_x: float = 20.0, y: float = 0.0, spacing: float = 1.5
) -> Res:
    """A co-crystallised ligand modelled as a straight chain of carbons 1.5 A apart (so RDKit bonds them)."""
    return het_residue(
        name, seq, positions=[(start_x + spacing * index, y, 0.0) for index in range(n)]
    )


# ----------------------------------------------------------------------------------------- PDB files


def pdb_text(chains: Mapping[str, Sequence[Res]]) -> str:
    """A PDB document holding exactly these residues, with the element in columns 77-78."""
    lines: list[str] = []
    serial = 0
    for chain_name, residues in chains.items():
        if len(chain_name) != 1:
            raise AssertionError("PDB format holds a one-character chain id")
        for res in residues:
            record = "HETATM" if res.het else "ATOM  "
            for atom in res.atoms:
                serial += 1
                lines.append(
                    f"{record}{serial:5d} {atom.name:^4s} {res.name:>3s} {chain_name}{res.seq:4d}    "
                    f"{atom.x:8.3f}{atom.y:8.3f}{atom.z:8.3f}{1.00:6.2f}{atom.b:6.2f}"
                    f"          {atom.element:>2s}"
                )
        lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


LIGAND_RESNAME = "STI"
LIGAND_SEQ = 701
LIGAND_N_ATOMS = 10
LIGAND_START_X = 20.0

# Author numbers that the seeded SIFTS fixture maps the UniProt positions onto (contract 14.2 fixtures).
AUTHOR_OF_UNIPROT: dict[int, int] = {409: 370, 370: 331, 100: 61, 500: 461}


def experimental_residues(
    *,
    ligand: str | None = LIGAND_RESNAME,
    ligand_atoms: int = LIGAND_N_ATOMS,
    ligand_start_x: float = LIGAND_START_X,
    waters: int = 3,
    ion: bool = True,
    glycerol: bool = True,
    nucleic: bool = False,
    fragment: bool = True,
    n_filler: int = 40,
) -> list[Res]:
    """A 1OGS-like chain A: four named residues, filler, a ligand, waters, an ion and additives."""
    residues: list[Res] = [
        residue("ASN", 370, x=0.0, b=25.0),    # UniProt 409
        residue("PHE", 331, x=3.0, b=18.0),    # UniProt 370
        residue("TYR", 461, x=6.0, b=22.0),    # UniProt 500
        residue("TRP", 61, x=40.0, b=30.0),    # UniProt 100: deliberately 40 A away
    ]
    residues += [
        residue("ALA", 100 + index, x=20.0 + 0.7 * index, y=6.0, b=20.0) for index in range(n_filler)
    ]
    if ligand:
        residues.append(
            chain_of_carbons(ligand, LIGAND_SEQ, n=ligand_atoms, start_x=ligand_start_x)
        )
    if fragment:
        # Three heavy atoms: under MIN_LIGAND_HEAVY_ATOMS, so never a box centre.
        residues.append(het_residue("FRG", 702, positions=[(50.0, 0.0, 0.0), (51.5, 0.0, 0.0), (53.0, 0.0, 0.0)]))
    if glycerol:
        # Glycerol has six heavy atoms, so only the additive allow-list keeps it out of the candidates.
        residues.append(
            het_residue("GOL", 703, positions=[(55.0 + 1.5 * index, 0.0, 0.0) for index in range(6)])
        )
    if nucleic:
        residues.append(
            het_residue("DA", 960, positions=[(70.0 + 1.5 * index, 0.0, 0.0) for index in range(4)])
        )
    if ion:
        residues.append(het_residue("ZN", 950, positions=[(61.0, 0.0, 0.0)], element="ZN"))
    for index in range(waters):
        residues.append(het_residue("HOH", 901 + index, positions=[(65.0 + index, 0.0, 0.0)], element="O"))
    return residues


def write_experimental(directory: Path, name: str = "1ogs.pdb", **kwargs: Any) -> Path:
    """Write the 1OGS-like coordinate file and return its path."""
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pdb_text({"A": experimental_residues(**kwargs)}), encoding="ascii")
    return path


# A predicted model is numbered on the UniProt canonical sequence, so the author numbers *are* the
# UniProt positions and the B-factor column holds pLDDT (contract 14.2).
PREDICTED_MIN_PLDDT = 55.0


def predicted_residues(*, n_filler: int = 40, low_plddt: float = PREDICTED_MIN_PLDDT) -> list[Res]:
    """An AlphaFold-like chain A: ASN 409 and PHE 370 in UniProt numbering, pLDDT in the B-factor column."""
    residues = [
        residue("ASN", 409, x=0.0, b=92.0),
        residue("PHE", 370, x=3.0, b=low_plddt),
    ]
    residues += [
        residue("ALA", 1 + index, x=0.5 * index, y=2.0, b=95.0) for index in range(n_filler)
    ]
    return residues


def write_predicted(directory: Path, name: str = "AF-P04062-F1.pdb", **kwargs: Any) -> Path:
    """Write the AlphaFold-like coordinate file and return its path."""
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pdb_text({"A": predicted_residues(**kwargs)}), encoding="ascii")
    return path


# ---------------------------------------------------------------------------------- the file store


class FakeStore:
    """Stand-in for `StructureFileStore`: hands back a file the test wrote and records every request.

    The point it proves is the one contract 16.3 cares about: the receptor comes only from a file the
    structure layer resolved from a validated `kind` + `identifier`, never from a path the model named.
    """

    def __init__(self, hit: StructureHit, path: Path) -> None:
        self.hit = hit
        self.path = Path(path)
        self.calls: list[dict[str, Any]] = []

    def resolve(
        self, kind: str, identifier: str, *, uniprot_id: str | None = None
    ) -> tuple[StructureHit, Path]:
        """Record the request and return the one file this store holds."""
        self.calls.append({"kind": kind, "identifier": identifier, "uniprot_id": uniprot_id})
        return self.hit, self.path


def experimental_hit(identifier: str = "1OGS", *, url: str = "https://files.rcsb.org/download/1ogs.pdb") -> StructureHit:
    """A PDB-entry hit, as `pdb_entry_hit` would have built it."""
    return StructureHit(
        kind="experimental",
        identifier=identifier,
        method="X-RAY DIFFRACTION",
        resolution_a=2.0,
        chains=["A"],
        title=f"PDB entry {identifier}",
        url=url,
        file_format="pdb",
        version="1.3",
    )


def predicted_hit(identifier: str = "AF-P04062-F1") -> StructureHit:
    """An AlphaFold DB hit, as `afdb_predictions` would have built it."""
    return StructureHit(
        kind="predicted",
        identifier=identifier,
        method="AlphaFold prediction",
        resolution_a=None,
        chains=[],
        title="AlphaFold DB predicted model of glucosylceramidase",
        url="https://alphafold.ebi.ac.uk/files/AF-P04062-F1-model_v6.pdb",
        file_format="pdb",
        version="6",
    )


# ------------------------------------------------------------------------------------- fake engine

VINA_VERSION_LINE = "AutoDock Vina v1.2.7"


class FakeVina:
    """A `subprocess.run` stand-in that behaves like the Vina binary, without any binary."""

    def __init__(
        self,
        *,
        scores: Sequence[float] = (-9.1, -8.4, -7.9),
        rmsd_offset: float = 0.3,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        timeout: bool = False,
        write_out: bool = True,
        version: str = VINA_VERSION_LINE,
        n_atoms: int | None = None,
        oserror: bool = False,
    ) -> None:
        self.scores = list(scores)
        self.rmsd_offset = float(rmsd_offset)
        self.returncode = int(returncode)
        self.stdout = stdout
        self.stderr = stderr
        self.timeout = timeout
        self.write_out = write_out
        self.version = version
        self.n_atoms = n_atoms
        self.oserror = oserror
        self.calls: list[list[str]] = []
        self.cwds: list[str | None] = []
        self.timeouts: list[float | None] = []
        self.version_calls = 0

    # -- what the test asserts on ------------------------------------------------------------------

    @property
    def dock_calls(self) -> list[list[str]]:
        """Every call that actually tried to score something (a `--ligand` call)."""
        return [call for call in self.calls if "--ligand" in call]

    @property
    def docked_ligands(self) -> list[str]:
        """The ligand file name of every docking call, in order."""
        return [Path(self._value(call, "--ligand")).name for call in self.dock_calls]

    @staticmethod
    def _value(args: Sequence[str], flag: str) -> str:
        return args[list(args).index(flag) + 1]

    def argument_value(self, flag: str, *, index: int = 0) -> str:
        """The value Vina was given for one flag on the `index`-th docking call."""
        return self._value(self.dock_calls[index], flag)

    # -- the runner --------------------------------------------------------------------------------

    def __call__(self, args: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Behave like `subprocess.run(args, capture_output=True, text=True, timeout=..., check=False)`."""
        if isinstance(args, str):
            raise AssertionError("Vina must be run with an argument list, never a shell string")
        call = [str(item) for item in args]
        self.calls.append(call)
        self.cwds.append(kwargs.get("cwd"))
        if kwargs.get("check") is True:
            raise AssertionError("the runner is called with check=False so a failure is a result")
        if "--version" in call:
            self.version_calls += 1
            return subprocess.CompletedProcess(call, 0, self.version, "")
        self.timeouts.append(kwargs.get("timeout"))
        if self.oserror:
            raise OSError("exec format error")
        if self.timeout:
            raise subprocess.TimeoutExpired(call, float(kwargs.get("timeout") or 0.0))
        if self.write_out and self.returncode == 0:
            self._write_poses(call)
        return subprocess.CompletedProcess(call, self.returncode, self.stdout, self.stderr)

    def _write_poses(self, call: Sequence[str]) -> None:
        """Echo the ligand we wrote back as poses, shifted along x so the RMSD is known exactly."""
        ligand = Path(self._value(call, "--ligand"))
        out = Path(self._value(call, "--out"))
        atom_lines = [
            line
            for line in ligand.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith(("ATOM", "HETATM"))
        ]
        if self.n_atoms is not None:
            atom_lines = atom_lines[: self.n_atoms]
        lines: list[str] = []
        for rank, score in enumerate(self.scores, start=1):
            shift = self.rmsd_offset if rank == 1 else self.rmsd_offset + rank
            lines.append(f"MODEL {rank}")
            lines.append(f"REMARK VINA RESULT:  {score:9.3f}  {0.0:9.3f}  {0.0:9.3f}")
            for line in atom_lines:
                moved = float(line[30:38]) + shift
                lines.append(f"{line[:30]}{moved:8.3f}{line[38:]}")
            lines.append("ENDMDL")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="ascii")


class ExplodingWorkspace:
    """A workspace that fails the test if a tool reaches it: used to prove rule 4 rejects first."""

    def __init__(self) -> None:
        self.touched = False

    def _boom(self, *args: Any, **kwargs: Any) -> Any:
        self.touched = True
        raise AssertionError("the tool body ran on arguments that should have been rejected")

    describe_sites = _boom
    setup = _boom
    dock_smiles = _boom
    dock_smiles_many = _boom
    prepare_smiles = _boom
    get_setup = _boom
