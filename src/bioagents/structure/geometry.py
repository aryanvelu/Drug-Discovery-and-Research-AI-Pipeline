"""Geometry on downloaded coordinates for agent 6 (contract section 14.2).

What this module does and, more importantly, what it refuses to do:

* Coordinates are read **only** from a file that `bioagents.structure.sources.fetch_structure_file` (piece
  14.1) wrote into a server-side directory. `StructureFileStore` turns a validated `kind` + `identifier`
  into that file. No path, URL or file name from the model ever reaches `gemmi`.
* `check_residue_numbering` (14.1) runs here, in code, before anything is measured. A failed check stops
  the run: `measure_geometry` returns `status="numbering_failed"` and measures nothing.
* Every copy (chain) and every model in the file is measured and the **range** is reported, never one
  number. Confidence (pLDDT, and PAE/ipTM availability) sits next to every single distance.
* Thresholds come from `ConfidenceThresholds`, proposed by `research/01-structure-and-variants.md` and
  fixed in contract 14.2: a measurement counts only if both residues have pLDDT >= 70; across chains (or
  domains) PAE <= 10 A and ipTM >= 0.6 are also required. An unobserved residue, or pLDDT < 50, forces
  `inconclusive` for the whole claim, however good the other copies look.
* AlphaFold DB stores per-residue pLDDT in the B-factor column, so a *predicted* file's B-factors are
  pLDDT. An *experimental* file's B-factors are real B-factors and are never relabelled as pLDDT.
* PAE and ipTM live in separate AlphaFold DB documents (`paeDocUrl`, the complex endpoint) that 14.1's
  `fetch_structure` does not download, so in v1 they are reported as unavailable and a cross-chain or
  inter-domain measurement on a predicted model can only ever be `inconclusive`. That is the safe
  direction and is deliberate; see the report for piece 4.4.

The verdict itself is not decided here: that is `bioagents.structure.verdict.evaluate_claim`.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import gemmi
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bioagents.llm.errors import LLMBadRequestError
from bioagents.steplog import StepLogger
from bioagents.structure.numbering import STOP_MESSAGE, NumberingCheck, check_residue_numbering
from bioagents.structure.sources import (
    STANDARD_AMINO_ACIDS,
    THREE_TO_ONE,
    Protein,
    StructureHit,
    StructureHttp,
    afdb_entry_accession,
    afdb_predictions,
    fetch_protein,
    fetch_structure_file,
    map_residue,
    pdb_entry_hit,
    split_accession,
)

logger = logging.getLogger(__name__)

GEMMI_VERSION = gemmi.__version__  # recorded in provenance: the reader is part of how a number was made

# A coordinate file bigger than this is not something we measure a single residue pair on.
MAX_COORDINATE_BYTES = 120_000_000
MAX_MODELS = 40            # NMR ensembles run to ~20-40 models; beyond that we measure the first 40 and say so
MAX_COPIES_PER_MODEL = 60  # chain copies of one residue inside one model
MAX_MEASUREMENTS = 400
MAX_CONTACT_PAIRS = 300
MAX_CHAIN_ATOMS = 200_000

PREDICTION_NOTE = (
    "This is a computational prediction, not a measurement of a real molecule. Report its confidence next "
    "to every number taken from it."
)
PAE_UNAVAILABLE_NOTE = (
    "PAE and ipTM are published by AlphaFold DB in separate documents that this version does not "
    "download, so they are unavailable. A measurement across chains or domains therefore cannot pass the "
    "confidence gate and stays inconclusive."
)
B_FACTOR_NOTE = (
    "This is an experimental structure, so the B-factor column holds crystallographic B-factors, NOT "
    "pLDDT. A high B-factor means a poorly ordered atom; it is not a confidence score."
)
AFDB_COMPLEX_NOTE = (
    "A precomputed predicted complex is not evidence on its own (AlphaFold DB serves an APP/KLK11 "
    "'complex' at ipTM 0.78). Independent literature or experimental support is required."
)

DistanceType = Literal["closest_heavy_atom", "ca", "centroid"]
ConfidenceMetric = Literal["plddt", "b_factor"]
GeometryStatus = Literal[
    "ok",
    "numbering_failed",
    "frame_mismatch",
    "residue_not_in_structure",
    "residue_mismatch",
    "not_observed",
    "no_pair",
]


class CoordinateFileError(LLMBadRequestError):
    """A coordinate file that is missing, too large, or that gemmi cannot parse."""


# --------------------------------------------------------------------------------------------------
# Thresholds (contract 14.2) and the claim-side inputs
# --------------------------------------------------------------------------------------------------


class ConfidenceThresholds(BaseModel):
    """The confidence gate of contract 14.2, configurable so the owner can change the numbers in one place."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_plddt: float = Field(default=70.0, ge=0.0, le=100.0)
    very_low_plddt: float = Field(default=50.0, ge=0.0, le=100.0)
    high_plddt: float = Field(default=90.0, ge=0.0, le=100.0)
    max_pae_a: float = Field(default=10.0, gt=0.0)
    min_iptm: float = Field(default=0.6, ge=0.0, le=1.0)
    high_iptm: float = Field(default=0.8, ge=0.0, le=1.0)
    contact_cutoff_a: float = Field(default=5.0, gt=0.0, le=20.0)
    # Two residues this far apart in sequence can sit in different domains, whose relative placement a
    # predicted model only gets right when PAE says so. Code cannot see domain boundaries, so sequence
    # separation is the stand-in and over-blocking is the accepted direction.
    inter_domain_separation: int = Field(default=50, ge=1, le=10_000)
    high_resolution_a: float = Field(default=2.5, gt=0.0)

    @model_validator(mode="after")
    def _ordered(self) -> ConfidenceThresholds:
        if not self.very_low_plddt <= self.min_plddt <= self.high_plddt:
            raise ValueError("pLDDT thresholds must satisfy very_low <= min <= high")
        if self.min_iptm > self.high_iptm:
            raise ValueError("min_iptm must not exceed high_iptm")
        return self


DEFAULT_THRESHOLDS = ConfidenceThresholds()


class ResidueTarget(BaseModel):
    """One residue of a structural claim, in UniProt numbering, with the residue letter the paper states."""

    model_config = ConfigDict(extra="forbid")

    wild_type: str = Field(min_length=1, max_length=1)
    uniprot_position: int = Field(ge=1, le=100_000)
    chain: str | None = Field(default=None, max_length=8)

    @model_validator(mode="after")
    def _standard_residue(self) -> ResidueTarget:
        if self.wild_type.upper() not in STANDARD_AMINO_ACIDS:
            raise ValueError("wild_type must be one standard amino-acid letter")
        return self

    def label(self) -> str:
        """The residue as a paper would write it, e.g. "P301"."""
        return f"{self.wild_type.upper()}{self.uniprot_position}"


# --------------------------------------------------------------------------------------------------
# Result models. `status` is the first field of every report, so a truncated serialisation can never
# hide a refusal or an "inconclusive" behind a long result body.
# --------------------------------------------------------------------------------------------------


class ResidueSite(BaseModel):
    """Where one claimed residue actually sits in the coordinate file, and whether it is the right residue."""

    chain: str
    author_residue_number: int
    uniprot_position: int
    expected_one_letter: str
    found_one_letter: str
    matches_expected: bool
    observed: bool
    excluded_because: str | None = None


class Measurement(BaseModel):
    """One distance, in one model, between one copy of each residue, with its confidence beside it."""

    model_num: int
    label_a: str
    label_b: str
    chain_a: str
    chain_b: str
    same_chain: bool
    sequence_separation: int | None
    atom_a: str
    atom_b: str
    distance_a: float
    confidence_metric: ConfidenceMetric
    confidence_a: float | None
    confidence_b: float | None
    pae_a: float | None = None
    iptm: float | None = None
    counts: bool
    excluded_because: list[str] = []


class DistanceRange(BaseModel):
    """The range of one distance over every copy and model measured (never a single number)."""

    n: int
    min_a: float
    max_a: float
    mean_a: float
    spread_a: float


class ConfidenceSummary(BaseModel):
    """Which confidence numbers exist for this structure, and what they are."""

    metric: ConfidenceMetric
    plddt_available: bool
    pae_available: bool = False
    iptm_available: bool = False
    pae_a: float | None = None
    iptm: float | None = None
    min_value: float | None = None
    max_value: float | None = None
    method: str | None = None
    resolution_a: float | None = None
    notes: list[str] = []


class GeometryReport(BaseModel):
    """Everything `measure_geometry` found: the distances, their range, and why anything was excluded."""

    status: GeometryStatus
    usable_measurements: int = 0
    forces_inconclusive: bool = False
    stop: bool = False
    message: str = ""
    identifier: str = ""
    kind: Literal["experimental", "predicted"] = "predicted"
    file_format: str = ""
    version: str | None = None
    uniprot_id: str = ""
    sequence_version: int = 0
    release: str = ""
    distance_type: DistanceType = "closest_heavy_atom"
    numbering: list[NumberingCheck] = []
    sites_a: list[ResidueSite] = []
    sites_b: list[ResidueSite] = []
    models_measured: list[int] = []
    measurements: list[Measurement] = []
    distance_range: DistanceRange | None = None          # every copy and model measured
    distance_range_counted: DistanceRange | None = None  # only those that passed the confidence gate
    confidence: ConfidenceSummary | None = None
    requires_independent_literature_support: bool = False
    reasons: list[str] = []
    warnings: list[str] = []
    evidence_tier: Literal["computational_prediction"] = "computational_prediction"
    structure_identity_tier: Literal["database"] = "database"


class ResidueContact(BaseModel):
    """One residue-residue contact across an interface, with both residues' confidence."""

    model_num: int
    residue_a: str
    residue_b: str
    min_distance_a: float
    confidence_a: float | None
    confidence_b: float | None


class ContactReport(BaseModel):
    """What `interface_contacts` found between two chains of one structure."""

    status: Literal["ok", "chain_not_found", "no_contacts"]
    usable: bool = False
    identifier: str = ""
    kind: Literal["experimental", "predicted"] = "predicted"
    file_format: str = ""
    version: str | None = None
    chain_a: str = ""
    chain_b: str = ""
    cutoff_a: float = 0.0
    models_measured: list[int] = []
    contacts_per_model: dict[str, int] = {}
    contact_count_min: int = 0
    contact_count_max: int = 0
    contacts: list[ResidueContact] = []
    confidence: ConfidenceSummary | None = None
    requires_independent_literature_support: bool = False
    reasons: list[str] = []
    warnings: list[str] = []
    evidence_tier: Literal["computational_prediction"] = "computational_prediction"
    structure_identity_tier: Literal["database"] = "database"


class ChainConfidence(BaseModel):
    """Per-chain confidence distribution of one structure."""

    chain: str
    n_residues: int
    metric: ConfidenceMetric
    min_value: float | None
    max_value: float | None
    mean_value: float | None
    fraction_at_or_above_min: float | None = None
    fraction_below_very_low: float | None = None


class ConfidenceDetail(BaseModel):
    """What `get_confidence` reports: the confidence a structure actually carries, and what it does not."""

    status: Literal["ok", "chain_not_found"]
    identifier: str = ""
    kind: Literal["experimental", "predicted"] = "predicted"
    file_format: str = ""
    version: str | None = None
    metric: ConfidenceMetric = "plddt"
    chains: list[ChainConfidence] = []
    confidence: ConfidenceSummary | None = None
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS
    reasons: list[str] = []
    warnings: list[str] = []
    evidence_tier: Literal["computational_prediction"] = "computational_prediction"
    structure_identity_tier: Literal["database"] = "database"


# --------------------------------------------------------------------------------------------------
# The coordinate file store: the only way coordinates enter this module
# --------------------------------------------------------------------------------------------------


class StructureFileStore:
    """Turns a validated `kind` + `identifier` into a coordinate file fetched by 14.1's `fetch_structure_file`.

    The model never supplies a path, a URL or a file name: it names a structure the same way
    `fetch_structure` is named, and the destination directory is fixed by the server. Files already
    fetched in this process are reused, so measuring twice does not download twice.
    """

    def __init__(self, http: StructureHttp, dest_dir: str | Path) -> None:
        self._http = http
        self._dir = Path(dest_dir)
        self._files: dict[tuple[str, str], tuple[StructureHit, Path]] = {}

    def resolve(
        self, kind: Literal["experimental", "predicted"], identifier: str, *, uniprot_id: str | None = None
    ) -> tuple[StructureHit, Path]:
        """The structure's metadata and the local file holding its coordinates (downloading it if needed)."""
        key = (kind, (identifier or "").strip().upper())
        cached = self._files.get(key)
        if cached is not None and cached[1].is_file():
            return cached
        hit = self._hit(kind, identifier, uniprot_id)
        path = fetch_structure_file(self._http, hit, self._dir)
        self._files[key] = (hit, path)
        return hit, path

    def _hit(
        self, kind: Literal["experimental", "predicted"], identifier: str, uniprot_id: str | None
    ) -> StructureHit:
        """The StructureHit for this identifier; raises when no such structure exists."""
        if kind == "experimental":
            return pdb_entry_hit(self._http, identifier, uniprot_id)
        candidates = afdb_predictions(self._http, identifier)
        wanted = (identifier or "").strip().upper()
        hit = next(
            (candidate for candidate in candidates if candidate.identifier.upper() == wanted),
            candidates[0] if candidates else None,
        )
        if hit is None:
            raise CoordinateFileError("AlphaFold DB has no model for that identifier")
        return hit


# --------------------------------------------------------------------------------------------------
# Reading coordinates with gemmi
# --------------------------------------------------------------------------------------------------


def load_structure(path: str | Path, *, max_bytes: int = MAX_COORDINATE_BYTES) -> gemmi.Structure:
    """Parse one mmCIF or PDB file from disk (hydrogens and waters dropped); never takes a model-supplied path."""
    file = Path(path)
    if not file.is_file():
        raise CoordinateFileError(f"no coordinate file at {file.name}; fetch the structure first")
    size = file.stat().st_size
    if size == 0:
        raise CoordinateFileError(f"coordinate file {file.name} is empty")
    if size > max_bytes:
        raise CoordinateFileError(f"coordinate file {file.name} is larger than the {max_bytes}-byte reader limit")
    try:
        structure = gemmi.read_structure(str(file))
    except Exception as exc:  # gemmi raises RuntimeError/ValueError on malformed input
        raise CoordinateFileError(f"could not read coordinates from {file.name}: {type(exc).__name__}") from None
    if len(structure) == 0:
        raise CoordinateFileError(f"coordinate file {file.name} holds no model")
    structure.remove_hydrogens()
    structure.remove_waters()
    structure.remove_empty_chains()
    return structure


def models_of(structure: gemmi.Structure) -> list[gemmi.Model]:
    """Every model in the file, capped at MAX_MODELS (an NMR ensemble is measured model by model)."""
    return [structure[index] for index in range(min(len(structure), MAX_MODELS))]


def residue_one_letter(residue: gemmi.Residue) -> str:
    """The residue's one-letter code, or "X" for anything that is not a standard amino acid."""
    return THREE_TO_ONE.get(residue.name.strip().upper(), "X")


def heavy_atoms(residue: gemmi.Residue) -> list[gemmi.Atom]:
    """The residue's non-hydrogen atoms in its first conformer (alternate locations are not double counted)."""
    return [atom for atom in residue.first_conformer() if not atom.is_hydrogen()]


def residue_confidence(residue: gemmi.Residue) -> float | None:
    """The residue's B-factor column value: pLDDT for an AlphaFold model, a B-factor for an experiment.

    AlphaFold DB writes one pLDDT per residue into every atom, so the CA value is the residue's pLDDT.
    Without a CA (an incomplete residue) the lowest atom value is used, which is the cautious choice.
    """
    atoms = heavy_atoms(residue)
    if not atoms:
        return None
    for atom in atoms:
        if atom.name.strip().upper() == "CA":
            return round(float(atom.b_iso), 2)
    return round(min(float(atom.b_iso) for atom in atoms), 2)


def find_residue(model: gemmi.Model, chain_name: str, author_residue_number: int) -> gemmi.Residue | None:
    """The residue with this author number in this chain, or None (the first match wins on an insertion code)."""
    for chain in model:
        if chain.name != chain_name:
            continue
        for residue in chain:
            if residue.seqid.num == author_residue_number and not residue.is_water():
                return residue
    return None


def protein_chain_names(model: gemmi.Model) -> list[str]:
    """Chains in this model that hold at least one standard amino acid."""
    names: list[str] = []
    for chain in model:
        if any(residue_one_letter(residue) != "X" for residue in chain):
            names.append(chain.name)
    return names


def _coordinates(atoms: Sequence[gemmi.Atom]) -> np.ndarray:
    """An (n, 3) float array of atom positions."""
    return np.array([[atom.pos.x, atom.pos.y, atom.pos.z] for atom in atoms], dtype=float)


def _closest_atoms(residue_a: gemmi.Residue, residue_b: gemmi.Residue) -> tuple[float, str, str] | None:
    """The shortest heavy-atom distance between two residues and the two atom names."""
    atoms_a, atoms_b = heavy_atoms(residue_a), heavy_atoms(residue_b)
    if not atoms_a or not atoms_b:
        return None
    distances = np.linalg.norm(_coordinates(atoms_a)[:, None, :] - _coordinates(atoms_b)[None, :, :], axis=-1)
    index_a, index_b = np.unravel_index(int(np.argmin(distances)), distances.shape)
    return (
        round(float(distances[index_a, index_b]), 3),
        atoms_a[int(index_a)].name,
        atoms_b[int(index_b)].name,
    )


def _ca_distance(residue_a: gemmi.Residue, residue_b: gemmi.Residue) -> tuple[float, str, str] | None:
    """The CA-CA distance, or None when either residue has no CA atom."""
    ca_a = next((atom for atom in heavy_atoms(residue_a) if atom.name.strip().upper() == "CA"), None)
    ca_b = next((atom for atom in heavy_atoms(residue_b) if atom.name.strip().upper() == "CA"), None)
    if ca_a is None or ca_b is None:
        return None
    return round(float(ca_a.pos.dist(ca_b.pos)), 3), ca_a.name, ca_b.name


def _centroid_distance(residue_a: gemmi.Residue, residue_b: gemmi.Residue) -> tuple[float, str, str] | None:
    """The distance between the two residues' heavy-atom centroids."""
    atoms_a, atoms_b = heavy_atoms(residue_a), heavy_atoms(residue_b)
    if not atoms_a or not atoms_b:
        return None
    centre_a = _coordinates(atoms_a).mean(axis=0)
    centre_b = _coordinates(atoms_b).mean(axis=0)
    return round(float(np.linalg.norm(centre_a - centre_b)), 3), "centroid", "centroid"


def distance_between(
    residue_a: gemmi.Residue, residue_b: gemmi.Residue, distance_type: DistanceType
) -> tuple[float, str, str] | None:
    """The requested distance between two residues, with the atoms it was measured on."""
    if distance_type == "ca":
        return _ca_distance(residue_a, residue_b)
    if distance_type == "centroid":
        return _centroid_distance(residue_a, residue_b)
    return _closest_atoms(residue_a, residue_b)


def summarise_range(distances: Sequence[float]) -> DistanceRange | None:
    """The min, max, mean and spread of every copy measured, or None when nothing was measured."""
    if not distances:
        return None
    values = np.array(distances, dtype=float)
    return DistanceRange(
        n=len(distances),
        min_a=round(float(values.min()), 3),
        max_a=round(float(values.max()), 3),
        mean_a=round(float(values.mean()), 3),
        spread_a=round(float(values.max() - values.min()), 3),
    )


# --------------------------------------------------------------------------------------------------
# Resolving a claimed residue onto the coordinate file
# --------------------------------------------------------------------------------------------------


def _predicted_sites(
    structure: gemmi.Structure, target: ResidueTarget, chains: Sequence[str]
) -> list[ResidueSite]:
    """Where a UniProt position sits in a predicted model: AlphaFold numbering is UniProt numbering."""
    expected = target.wild_type.upper()
    sites: list[ResidueSite] = []
    first_model = structure[0]
    for chain_name in chains[:MAX_COPIES_PER_MODEL]:
        residue = find_residue(first_model, chain_name, target.uniprot_position)
        if residue is None:
            sites.append(
                ResidueSite(
                    chain=chain_name, author_residue_number=target.uniprot_position,
                    uniprot_position=target.uniprot_position, expected_one_letter=expected,
                    found_one_letter="-", matches_expected=False, observed=False,
                    excluded_because="that position is not modelled in this chain",
                )
            )
            continue
        found = residue_one_letter(residue)
        matches = found == expected
        sites.append(
            ResidueSite(
                chain=chain_name, author_residue_number=residue.seqid.num,
                uniprot_position=target.uniprot_position, expected_one_letter=expected,
                found_one_letter=found, matches_expected=matches, observed=True,
                excluded_because=None if matches else f"the model has {found} there, not {expected}",
            )
        )
    return sites


def _experimental_sites(
    http: StructureHttp, structure: gemmi.Structure, pdb_id: str, uniprot_id: str, target: ResidueTarget
) -> list[ResidueSite]:
    """Where a UniProt position sits in a PDB entry, via the SIFTS mapping (never by arithmetic)."""
    expected = target.wild_type.upper()
    mappings = map_residue(http, pdb_id, uniprot_id, target.uniprot_position)
    sites: list[ResidueSite] = []
    first_model = structure[0]
    for mapping in mappings[:MAX_COPIES_PER_MODEL]:
        residue = find_residue(first_model, mapping.chain, mapping.author_residue_number)
        in_file = residue_one_letter(residue) if residue is not None else "-"
        reason: str | None = None
        if residue is None:
            reason = "the mapped residue has no coordinates in this entry (unobserved)"
        elif in_file != expected:
            reason = f"the coordinates have {in_file} at that position, not {expected}"
        elif mapping.residue_one_letter == "X":
            reason = "PDBe gave no residue-level detail for this chain, so its identity is unconfirmed"
        elif mapping.residue_one_letter != expected:
            reason = f"SIFTS reports {mapping.residue_one_letter} there, not {expected}"
        elif not mapping.observed:
            reason = "PDBe reports this residue as not observed"
        sites.append(
            ResidueSite(
                chain=mapping.chain,
                author_residue_number=mapping.author_residue_number,
                uniprot_position=target.uniprot_position,
                expected_one_letter=expected,
                found_one_letter=in_file,
                matches_expected=in_file == expected,
                observed=residue is not None and mapping.observed,
                excluded_because=reason,
            )
        )
    return sites


def _usable(sites: Iterable[ResidueSite]) -> list[ResidueSite]:
    """Only the sites nothing is wrong with."""
    return [site for site in sites if site.excluded_because is None]


def _site_problems(sites: Sequence[ResidueSite], label: str) -> tuple[GeometryStatus | None, list[str]]:
    """The status a set of sites forces (nothing found, wrong residue, unobserved) and why."""
    if not sites:
        return "residue_not_in_structure", [f"{label} is not present in this structure at all"]
    reasons = [f"{label} chain {site.chain}: {site.excluded_because}" for site in sites if site.excluded_because]
    if _usable(sites):
        return None, reasons
    if any(site.observed is False for site in sites):
        return "not_observed", reasons
    if any(site.matches_expected is False for site in sites):
        return "residue_mismatch", reasons
    return "residue_not_in_structure", reasons


# --------------------------------------------------------------------------------------------------
# The confidence gate (contract 14.2)
# --------------------------------------------------------------------------------------------------


def gate_measurement(
    *,
    is_prediction: bool,
    same_chain: bool,
    sequence_separation: int | None,
    confidence_a: float | None,
    confidence_b: float | None,
    pae_a: float | None,
    iptm: float | None,
    thresholds: ConfidenceThresholds,
) -> tuple[bool, list[str], bool]:
    """Whether one distance counts as evidence; returns (counts, reasons, forces_inconclusive).

    Contract 14.2: both residues need pLDDT >= 70; across chains or domains PAE <= 10 A and ipTM >= 0.6
    are needed too; pLDDT < 50 anywhere forces the whole claim to `inconclusive`.
    """
    reasons: list[str] = []
    forces = False
    if not is_prediction:
        # Experimental coordinates: the B-factor column is not a confidence score, so the gate is simply
        # that the residue is observed, which the site resolution already checked.
        return True, reasons, forces
    if confidence_a is None or confidence_b is None:
        reasons.append("the predicted model carries no per-residue pLDDT for one of the residues")
        return False, reasons, True
    lowest = min(confidence_a, confidence_b)
    if lowest < thresholds.very_low_plddt:
        reasons.append(
            f"pLDDT {lowest:g} is below {thresholds.very_low_plddt:g}: very low confidence, often disordered, "
            "which forces an inconclusive verdict"
        )
        return False, reasons, True
    counts = True
    if lowest < thresholds.min_plddt:
        reasons.append(f"pLDDT {lowest:g} is below the required {thresholds.min_plddt:g}")
        counts = False
    crosses = (not same_chain) or (
        sequence_separation is not None and sequence_separation > thresholds.inter_domain_separation
    )
    if crosses:
        where = "chains" if not same_chain else "possible domains (far apart in sequence)"
        if pae_a is None or iptm is None:
            reasons.append(
                f"this distance spans {where}, which needs PAE <= {thresholds.max_pae_a:g} A and ipTM >= "
                f"{thresholds.min_iptm:g}; neither number is available for this model"
            )
            counts = False
        else:
            if pae_a > thresholds.max_pae_a:
                reasons.append(f"PAE {pae_a:g} A exceeds {thresholds.max_pae_a:g} A across {where}")
                counts = False
            if iptm < thresholds.min_iptm:
                reasons.append(f"ipTM {iptm:g} is below {thresholds.min_iptm:g} across {where}")
                counts = False
    return counts, reasons, forces


def _confidence_summary(hit: StructureHit, values: Sequence[float]) -> ConfidenceSummary:
    """The confidence block that travels with every measurement of one structure."""
    is_prediction = hit.kind == "predicted"
    notes = [PREDICTION_NOTE, PAE_UNAVAILABLE_NOTE] if is_prediction else [B_FACTOR_NOTE]
    numbers = [float(value) for value in values]
    return ConfidenceSummary(
        metric="plddt" if is_prediction else "b_factor",
        plddt_available=is_prediction and bool(numbers),
        pae_available=False,
        iptm_available=False,
        min_value=round(min(numbers), 2) if numbers else None,
        max_value=round(max(numbers), 2) if numbers else None,
        method=hit.method,
        resolution_a=hit.resolution_a,
        notes=notes,
    )


# --------------------------------------------------------------------------------------------------
# measure_geometry
# --------------------------------------------------------------------------------------------------


def _numbering_guard(
    protein: Protein, targets: Sequence[ResidueTarget]
) -> tuple[list[NumberingCheck], list[str]]:
    """Run 14.1's numbering check on every claimed residue; returns the checks and any failure reasons."""
    checks = [check_residue_numbering(protein, target.wild_type, target.uniprot_position) for target in targets]
    failures = [
        f"{target.label()} does not match {protein.uniprot_id}: {check.reason}"
        f" (found {check.found or 'nothing at that position'})"
        for target, check in zip(targets, checks, strict=True)
        if not check.ok
    ]
    return checks, failures


# An AlphaFold DB entry id names the exact sequence the model was built from: AF-P10636-F1 is the 758-aa
# canonical tau, AF-P10636-8-F1 the 441-aa 2N4R isoform (both verified live, 2026-11-07). The numbering
# frame the guard checked is the one `fetch_protein` returned, isoform suffix included, so the entry id
# has to agree with it or the distance is measured in a frame nobody checked. The entry id is read by
# `sources.afdb_entry_accession`, the one place that does it, so `find_structures` and this check cannot
# disagree about what a model is numbered on.
def _frame_mismatch(protein: Protein, hit: StructureHit) -> str | None:
    """Why these coordinates are not numbered in the frame the guard checked, or None when they agree."""
    accession, isoform = split_accession(protein.uniprot_id)
    if hit.kind == "experimental":
        if isoform is None:
            return None
        # SIFTS (`/mappings/uniprot/{pdb_id}`) maps author numbering onto the *canonical* sequence only.
        # Contract 14.1 names `/mappings/all_isoforms/{accession}` for the isoform mapping, and nothing in
        # this code base calls it yet, so an isoform position cannot be placed in a PDB entry at all.
        return (
            f"the numbering guard checked {protein.uniprot_id}, an isoform frame, but the SIFTS mapping of "
            f"experimental entry {hit.identifier} is against canonical {accession}, so nothing here can "
            f"place an isoform position in it (PDBe /mappings/all_isoforms/{accession} is not used in this "
            f"version). Ask again with the canonical accession {accession} and its canonical position, or "
            f"measure the isoform in its own AlphaFold DB model"
        )
    modelled = afdb_entry_accession(hit.identifier)
    if modelled is None or modelled == protein.uniprot_id.upper():
        # Not an AlphaFold DB entry id (so it says nothing about a frame), or the same frame: nothing here.
        return None
    try:
        modelled_accession, _modelled_isoform = split_accession(modelled)
    except ValueError:
        return None  # an entry id that is not a UniProt accession at all tells us nothing either
    if modelled_accession != accession:
        return None  # another protein entirely; `_structure_warnings` already flags that
    return (
        f"the numbering guard checked {protein.uniprot_id} ({len(protein.sequence)} residues) but the "
        f"coordinates come from {hit.identifier}, which models {modelled}: AlphaFold DB serves one model "
        "per isoform and two isoforms do not share a residue numbering, so nothing was measured. Name the "
        f"model of the frame that was checked (for {protein.uniprot_id} that is AF-{protein.uniprot_id}-F1, "
        "which find_structures lists for that accession)"
    )


def _pair_chains(
    sites_a: Sequence[ResidueSite], sites_b: Sequence[ResidueSite],
    target_a: ResidueTarget, target_b: ResidueTarget,
) -> list[tuple[ResidueSite, ResidueSite]]:
    """Which copies to measure against which: the same chain unless the caller named two chains."""
    wanted_a = target_a.chain
    wanted_b = target_b.chain
    chosen_a = [site for site in sites_a if wanted_a is None or site.chain == wanted_a]
    chosen_b = [site for site in sites_b if wanted_b is None or site.chain == wanted_b]
    if wanted_a is None and wanted_b is None:
        # No chain was named, so this is an intra-chain claim: measure it inside every copy that has both.
        by_chain = {site.chain: site for site in chosen_b}
        return [(site, by_chain[site.chain]) for site in chosen_a if site.chain in by_chain]
    pairs = [(site_a, site_b) for site_a in chosen_a for site_b in chosen_b]
    return pairs[:MAX_COPIES_PER_MODEL]


def measure_geometry(
    http: StructureHttp,
    store: StructureFileStore,
    *,
    uniprot_id: str,
    kind: Literal["experimental", "predicted"],
    identifier: str,
    target_a: ResidueTarget,
    target_b: ResidueTarget,
    distance_type: DistanceType = "closest_heavy_atom",
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    step_logger: StepLogger | None = None,
) -> GeometryReport:
    """Measure one residue-residue distance in every copy and every model of one structure.

    The numbering guard runs first and stops the run on a mismatch. Every copy is measured, the range is
    reported, and each distance carries the confidence of both of its residues. Nothing here decides a
    verdict: `verdict.evaluate_claim` does that from this report.
    """
    if target_a.uniprot_position == target_b.uniprot_position and target_a.chain == target_b.chain:
        raise ValueError("the two residues of a claim must be different positions, or sit in named chains")
    protein = fetch_protein(http, uniprot_id)
    checks, failures = _run_guard(protein, (target_a, target_b), step_logger)
    base: dict[str, Any] = {
        "uniprot_id": protein.uniprot_id,
        "sequence_version": protein.sequence_version,
        "release": protein.release,
        "distance_type": distance_type,
        "numbering": checks,
    }
    if failures:
        logger.warning("numbering guard stopped a measurement of %s: %s", protein.uniprot_id, "; ".join(failures))
        return GeometryReport(
            status="numbering_failed", stop=True, forces_inconclusive=True, message=STOP_MESSAGE,
            reasons=failures, **base,
        )

    hit, path = store.resolve(kind, identifier, uniprot_id=protein.uniprot_id)
    base |= {
        "identifier": hit.identifier, "kind": hit.kind,
        "file_format": hit.file_format, "version": hit.version,
    }
    # The guard ran in the frame of `uniprot_id`; the coordinates are whatever entry was named. If those
    # are two different frames, every residue letter that happens to agree is a coincidence, so refuse
    # before parsing anything (contract 14.1: the frame must be the checked one).
    if (reason := _frame_mismatch(protein, hit)) is not None:
        logger.warning("numbering frame mismatch for %s: %s", protein.uniprot_id, reason)
        return GeometryReport(
            status="frame_mismatch", forces_inconclusive=True, reasons=[reason],
            confidence=_confidence_summary(hit, []), **base,
        )

    structure = load_structure(path)
    is_prediction = hit.kind == "predicted"
    warnings = list(_structure_warnings(hit, structure, protein))

    if is_prediction:
        chains = protein_chain_names(structure[0])
        sites_a = _predicted_sites(structure, target_a, chains)
        sites_b = _predicted_sites(structure, target_b, chains)
    else:
        sites_a = _experimental_sites(http, structure, hit.identifier, protein.uniprot_id, target_a)
        sites_b = _experimental_sites(http, structure, hit.identifier, protein.uniprot_id, target_b)

    reasons: list[str] = []
    for sites, target in ((sites_a, target_a), (sites_b, target_b)):
        status, site_reasons = _site_problems(sites, target.label())
        reasons.extend(site_reasons)
        if status is not None:
            return GeometryReport(
                status=status, forces_inconclusive=True, sites_a=sites_a, sites_b=sites_b,
                reasons=reasons, warnings=warnings,
                confidence=_confidence_summary(hit, []), **base,
            )

    pairs = _pair_chains(_usable(sites_a), _usable(sites_b), target_a, target_b)
    if not pairs:
        reasons.append(
            "no copy of the structure holds both residues in the chains asked for, so nothing was measured"
        )
        return GeometryReport(
            status="no_pair", forces_inconclusive=True, sites_a=sites_a, sites_b=sites_b,
            reasons=reasons, warnings=warnings, confidence=_confidence_summary(hit, []), **base,
        )

    measurements, values, forced = _measure_pairs(
        structure, pairs, distance_type=distance_type, is_prediction=is_prediction, thresholds=thresholds,
        step_logger=step_logger,
    )
    counted = [measurement.distance_a for measurement in measurements if measurement.counts]
    if len(structure) > MAX_MODELS:
        warnings.append(f"the file holds {len(structure)} models; only the first {MAX_MODELS} were measured")
    return GeometryReport(
        status="ok",
        usable_measurements=len(counted),
        forces_inconclusive=forced,
        sites_a=sites_a,
        sites_b=sites_b,
        models_measured=sorted({measurement.model_num for measurement in measurements}),
        measurements=measurements,
        distance_range=summarise_range([measurement.distance_a for measurement in measurements]),
        distance_range_counted=summarise_range(counted),
        confidence=_confidence_summary(hit, values),
        requires_independent_literature_support=is_prediction
        and any(not measurement.same_chain for measurement in measurements),
        reasons=reasons,
        warnings=warnings,
        **base,
    )


def _run_guard(
    protein: Protein, targets: Sequence[ResidueTarget], step_logger: StepLogger | None
) -> tuple[list[NumberingCheck], list[str]]:
    """The numbering guard, logged as its own step (rule 6) when a step logger was given."""
    if step_logger is None:
        return _numbering_guard(protein, targets)
    inputs = {
        "uniprot_id": protein.uniprot_id,
        "residues": [target.label() for target in targets],
        "sequence_version": protein.sequence_version,
        "release": protein.release,
    }
    with step_logger.timed("guard", "check_residue_numbering", inputs) as handle:
        checks, failures = _numbering_guard(protein, targets)
        handle.set_output({"ok": not failures, "failures": failures})
        return checks, failures


def _structure_warnings(hit: StructureHit, structure: gemmi.Structure, protein: Protein) -> list[str]:
    """Structure-level warnings plus the ones that need the UniProt record we measured against."""
    warnings = _structure_warnings_for(hit, structure)
    if hit.kind == "predicted":
        accession, _isoform = split_accession(protein.uniprot_id)
        if accession not in hit.identifier.upper():
            warnings.append(
                f"the predicted model {hit.identifier} is not named after {accession}; check that it really "
                "models this protein before trusting any number from it"
            )
    else:
        # Contract 14.5: find_structures cuts its shortlist by RCSB's own ranking, so a verdict must never
        # be read as "the best available structure" when only one entry was named.
        warnings.append(
            "this is the one entry that was named, not necessarily the best structure available: list "
            "structures with find_structures before concluding anything about 'the best' structure"
        )
    return warnings


def _measure_pairs(
    structure: gemmi.Structure,
    pairs: Sequence[tuple[ResidueSite, ResidueSite]],
    *,
    distance_type: DistanceType,
    is_prediction: bool,
    thresholds: ConfidenceThresholds,
    step_logger: StepLogger | None = None,
) -> tuple[list[Measurement], list[float], bool]:
    """Measure every pair in every model; returns the measurements, the confidence values seen, and the force flag."""
    measurements: list[Measurement] = []
    confidences: list[float] = []
    forced = False
    for model in models_of(structure):
        for site_a, site_b in pairs:
            if len(measurements) >= MAX_MEASUREMENTS:
                break
            residue_a = find_residue(model, site_a.chain, site_a.author_residue_number)
            residue_b = find_residue(model, site_b.chain, site_b.author_residue_number)
            if residue_a is None or residue_b is None:
                continue
            measured = distance_between(residue_a, residue_b, distance_type)
            if measured is None:
                continue
            distance, atom_a, atom_b = measured
            confidence_a = residue_confidence(residue_a)
            confidence_b = residue_confidence(residue_b)
            confidences.extend(value for value in (confidence_a, confidence_b) if value is not None)
            same_chain = site_a.chain == site_b.chain
            separation = (
                abs(site_a.uniprot_position - site_b.uniprot_position) if same_chain else None
            )
            counts, reasons, forces = gate_measurement(
                is_prediction=is_prediction, same_chain=same_chain, sequence_separation=separation,
                confidence_a=confidence_a, confidence_b=confidence_b, pae_a=None, iptm=None,
                thresholds=thresholds,
            )
            forced = forced or forces
            measurements.append(
                Measurement(
                    model_num=model.num,
                    label_a=f"{site_a.chain}:{site_a.expected_one_letter}{site_a.author_residue_number}",
                    label_b=f"{site_b.chain}:{site_b.expected_one_letter}{site_b.author_residue_number}",
                    chain_a=site_a.chain, chain_b=site_b.chain, same_chain=same_chain,
                    sequence_separation=separation, atom_a=atom_a, atom_b=atom_b, distance_a=distance,
                    confidence_metric="plddt" if is_prediction else "b_factor",
                    confidence_a=confidence_a, confidence_b=confidence_b,
                    counts=counts, excluded_because=reasons,
                )
            )
    if step_logger is not None:
        step_logger.log(
            "tool",
            "measure_distances",
            {"pairs": len(pairs), "models": len(models_of(structure)), "distance_type": distance_type},
            output={"measured": len(measurements), "counted": sum(1 for m in measurements if m.counts)},
        )
    return measurements, confidences, forced


# --------------------------------------------------------------------------------------------------
# interface_contacts
# --------------------------------------------------------------------------------------------------


def _polymer_residues(model: gemmi.Model, chain_name: str) -> list[gemmi.Residue]:
    """Standard amino-acid residues of one chain in one model."""
    for chain in model:
        if chain.name == chain_name:
            return [residue for residue in chain if residue_one_letter(residue) != "X"]
    return []


def _residue_atom_arrays(residues: Sequence[gemmi.Residue]) -> list[np.ndarray]:
    """One (n, 3) coordinate array per residue, in the same order."""
    return [_coordinates(heavy_atoms(residue)) for residue in residues]


def contacts_between(
    model: gemmi.Model, chain_a: str, chain_b: str, cutoff_a: float
) -> list[tuple[gemmi.Residue, gemmi.Residue, float]]:
    """Residue pairs of two chains whose closest heavy atoms are within `cutoff_a`, closest first."""
    residues_a = _polymer_residues(model, chain_a)
    residues_b = _polymer_residues(model, chain_b)
    arrays_a = _residue_atom_arrays(residues_a)
    arrays_b = _residue_atom_arrays(residues_b)
    if sum(len(array) for array in arrays_a) > MAX_CHAIN_ATOMS or sum(len(a) for a in arrays_b) > MAX_CHAIN_ATOMS:
        raise CoordinateFileError("one of these chains has more atoms than the contact search will handle")
    atoms_b = np.vstack([array for array in arrays_b if len(array)]) if any(len(a) for a in arrays_b) else None
    if atoms_b is None:
        return []
    owner_b = np.concatenate(
        [np.full(len(array), index) for index, array in enumerate(arrays_b) if len(array)]
    )
    found: list[tuple[gemmi.Residue, gemmi.Residue, float]] = []
    for index_a, array_a in enumerate(arrays_a):
        if not len(array_a):
            continue
        distances = np.linalg.norm(array_a[:, None, :] - atoms_b[None, :, :], axis=-1)
        per_atom_min = distances.min(axis=0)  # closest approach of residue A to each atom of chain B
        close = np.where(per_atom_min <= cutoff_a)[0]
        if not len(close):
            continue
        for residue_index in np.unique(owner_b[close]):
            mask = owner_b == residue_index
            found.append(
                (residues_a[index_a], residues_b[int(residue_index)], round(float(per_atom_min[mask].min()), 3))
            )
    found.sort(key=lambda item: item[2])
    return found


def interface_contacts(
    store: StructureFileStore,
    *,
    kind: Literal["experimental", "predicted"],
    identifier: str,
    chain_a: str,
    chain_b: str,
    cutoff_a: float | None = None,
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    step_logger: StepLogger | None = None,
) -> ContactReport:
    """List the residue-residue contacts between two chains, in every model, with both residues' confidence."""
    cutoff = thresholds.contact_cutoff_a if cutoff_a is None else float(cutoff_a)
    if not 1.0 <= cutoff <= 20.0:
        raise ValueError("cutoff_a must be between 1 and 20 A")
    hit, path = store.resolve(kind, identifier)
    structure = load_structure(path)
    is_prediction = hit.kind == "predicted"
    base: dict[str, Any] = {
        "identifier": hit.identifier, "kind": hit.kind, "file_format": hit.file_format,
        "version": hit.version, "chain_a": chain_a, "chain_b": chain_b, "cutoff_a": round(cutoff, 2),
    }
    available = protein_chain_names(structure[0])
    missing = [name for name in (chain_a, chain_b) if name not in available]
    if missing or chain_a == chain_b:
        reason = (
            "chain_a and chain_b must be different chains"
            if chain_a == chain_b
            else f"this structure has no chain {', '.join(missing)} (chains present: {', '.join(available[:30])})"
        )
        return ContactReport(
            status="chain_not_found", reasons=[reason], confidence=_confidence_summary(hit, []), **base
        )

    contacts: list[ResidueContact] = []
    per_model: dict[str, int] = {}
    confidences: list[float] = []
    for model in models_of(structure):
        pairs = contacts_between(model, chain_a, chain_b, cutoff)
        per_model[str(model.num)] = len(pairs)
        for residue_a, residue_b, distance in pairs[:MAX_CONTACT_PAIRS]:
            confidence_a = residue_confidence(residue_a)
            confidence_b = residue_confidence(residue_b)
            confidences.extend(value for value in (confidence_a, confidence_b) if value is not None)
            if len(contacts) < MAX_CONTACT_PAIRS:
                contacts.append(
                    ResidueContact(
                        model_num=model.num,
                        residue_a=f"{chain_a}:{residue_one_letter(residue_a)}{residue_a.seqid.num}",
                        residue_b=f"{chain_b}:{residue_one_letter(residue_b)}{residue_b.seqid.num}",
                        min_distance_a=distance,
                        confidence_a=confidence_a,
                        confidence_b=confidence_b,
                    )
                )
    counts = list(per_model.values()) or [0]
    reasons: list[str] = []
    warnings = _structure_warnings_for(hit, structure)
    if is_prediction:
        warnings.append(PAE_UNAVAILABLE_NOTE)
        reasons.append(
            "an interface in a predicted model cannot pass the confidence gate without PAE and ipTM, so it "
            "is not usable as evidence in this version"
        )
    if min(counts) != max(counts):
        warnings.append(
            f"the number of contacts differs between copies/models ({min(counts)}-{max(counts)}): the "
            "interface is not identical in every copy"
        )
    if step_logger is not None:
        step_logger.log(
            "tool", "interface_contacts",
            {"identifier": hit.identifier, "chain_a": chain_a, "chain_b": chain_b, "cutoff_a": cutoff},
            output={"models": len(per_model), "contacts": len(contacts)},
        )
    return ContactReport(
        status="ok" if contacts else "no_contacts",
        usable=bool(contacts) and not is_prediction,
        models_measured=sorted(int(key) for key in per_model),
        contacts_per_model=per_model,
        contact_count_min=min(counts),
        contact_count_max=max(counts),
        contacts=contacts,
        confidence=_confidence_summary(hit, confidences),
        requires_independent_literature_support=is_prediction,
        reasons=reasons,
        warnings=warnings,
        **base,
    )


# --------------------------------------------------------------------------------------------------
# get_confidence
# --------------------------------------------------------------------------------------------------


def chain_confidence(
    model: gemmi.Model, chain_name: str, *, is_prediction: bool, thresholds: ConfidenceThresholds
) -> ChainConfidence:
    """The confidence distribution of one chain: pLDDT for a prediction, B-factors for an experiment."""
    values = [
        value
        for residue in _polymer_residues(model, chain_name)
        if (value := residue_confidence(residue)) is not None
    ]
    metric: ConfidenceMetric = "plddt" if is_prediction else "b_factor"
    if not values:
        return ChainConfidence(
            chain=chain_name, n_residues=0, metric=metric,
            min_value=None, max_value=None, mean_value=None,
        )
    array = np.array(values, dtype=float)
    return ChainConfidence(
        chain=chain_name,
        n_residues=len(values),
        metric=metric,
        min_value=round(float(array.min()), 2),
        max_value=round(float(array.max()), 2),
        mean_value=round(float(array.mean()), 2),
        fraction_at_or_above_min=(
            round(float((array >= thresholds.min_plddt).mean()), 3) if is_prediction else None
        ),
        fraction_below_very_low=(
            round(float((array < thresholds.very_low_plddt).mean()), 3) if is_prediction else None
        ),
    )


def get_confidence(
    store: StructureFileStore,
    *,
    kind: Literal["experimental", "predicted"],
    identifier: str,
    chain: str | None = None,
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    step_logger: StepLogger | None = None,
) -> ConfidenceDetail:
    """Report what confidence a structure actually carries: pLDDT per chain, or method and resolution."""
    hit, path = store.resolve(kind, identifier)
    structure = load_structure(path)
    is_prediction = hit.kind == "predicted"
    base: dict[str, Any] = {
        "identifier": hit.identifier, "kind": hit.kind,
        "file_format": hit.file_format, "version": hit.version,
        "metric": "plddt" if is_prediction else "b_factor",
        "thresholds": thresholds,
    }
    names = protein_chain_names(structure[0])
    if chain is not None and chain not in names:
        return ConfidenceDetail(
            status="chain_not_found",
            reasons=[f"this structure has no chain {chain} (chains present: {', '.join(names[:30])})"],
            confidence=_confidence_summary(hit, []),
            **base,
        )
    wanted = [chain] if chain is not None else names[:MAX_COPIES_PER_MODEL]
    chains = [
        chain_confidence(structure[0], name, is_prediction=is_prediction, thresholds=thresholds)
        for name in wanted
    ]
    values = [value for item in chains for value in (item.min_value, item.max_value) if value is not None]
    reasons: list[str] = []
    if is_prediction:
        reasons.append(PAE_UNAVAILABLE_NOTE)
        if len(names) > 1:
            reasons.append(AFDB_COMPLEX_NOTE)
    else:
        reasons.append(B_FACTOR_NOTE)
    if step_logger is not None:
        step_logger.log(
            "guard", "get_confidence", {"identifier": hit.identifier, "chain": chain},
            output={"chains": len(chains), "metric": base["metric"]},
        )
    return ConfidenceDetail(
        status="ok",
        chains=chains,
        confidence=_confidence_summary(hit, values),
        reasons=reasons,
        warnings=_structure_warnings_for(hit, structure),
        **base,
    )


def _structure_warnings_for(hit: StructureHit, structure: gemmi.Structure) -> list[str]:
    """Structure-level warnings that need no protein record (used where no UniProt entry was fetched)."""
    warnings: list[str] = []
    if hit.kind == "predicted":
        warnings.append(PREDICTION_NOTE)
        if len(protein_chain_names(structure[0])) > 1:
            warnings.append(AFDB_COMPLEX_NOTE)
    elif hit.resolution_a is None:
        warnings.append(
            f"this entry reports no resolution (method: {hit.method or 'not stated'}), so the coordinates' "
            "precision is unknown"
        )
    return warnings
