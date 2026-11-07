"""Data models, licences and the wording guard for agent 10's docking engine (contract section 16.3).

The one thing this module exists to stop: **a docking score is not a binding affinity and not a
prediction of activity**. Vina's score is a scoring-function number in kcal/mol whose correlation with
measured affinity is weak, so every sentence this package generates goes through
`assert_no_overclaim`, which raises if one of the forbidden words slips in. It follows
`bioagents.structure.verdict._assert_no_overclaim`: the rule lives in code, so it cannot rot silently.

The only text allowed to contain a forbidden word is one of the fixed disclaimer constants below (a
disclaimer has to be able to name the thing it is denying). They are matched as whole strings and
removed before the regex runs, never by a loose exemption.

Everything produced here is `computational_prediction`, always, whatever the receptor was.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.llm.errors import LLMBadRequestError

TOOL_VERSION = "bioagents.docking/0.1"

EvidenceTier = Literal["literature", "database", "computational_prediction"]
PREDICTION_TIER: EvidenceTier = "computational_prediction"
DATABASE_TIER: EvidenceTier = "database"

# Contract 16.0: every result carries its licence and a commercial-use flag.
VINA_LICENCE = "AutoDock Vina 1.2.x: Apache-2.0"
RDKIT_LICENCE = "RDKit: BSD-3-Clause"
LICENCE = f"{VINA_LICENCE}; {RDKIT_LICENCE}"
COMMERCIAL_USE_OK = True

VINA_SOURCE = "AutoDock Vina (local binary) on a receptor from the RCSB PDB file service or AlphaFold DB"

# --------------------------------------------------------------------------------------------------
# The fixed disclaimers. These are the only strings allowed to contain a forbidden word, and they are
# removed by whole-string match before the wording check runs.
# --------------------------------------------------------------------------------------------------

SCORE_NOTE = (
    "A Vina score is a scoring-function number in kcal/mol produced by a search over rigid-receptor "
    "poses. Its correlation with measured binding affinity is weak, so it is not an affinity, not a "
    "prediction of biological activity, and not evidence that the compound does anything in a cell. It "
    "orders compounds against each other under exactly this receptor, box and preparation, and nothing "
    "more."
)
PREDICTED_RECEPTOR_NOTE = (
    "This receptor is a predicted model. Side-chain placement in a predicted model is unreliable for "
    "docking, so the pose and the score depend on side chains that were never observed. The pLDDT of "
    "the box residues is reported beside every result."
)
NO_HYDROGENS_NOTE = (
    "This receptor file carries no hydrogens, so hydroxyl and amide groups are typed as acceptors only "
    "and the hydrogen-bond term of the scoring function is incomplete. Scores from this receptor may be "
    "compared with each other and with nothing else."
)
REDOCK_NOTE = (
    "The redocking control re-docks the co-crystallised ligand into the same box and reports the RMSD "
    "to its crystal pose. A box that cannot reproduce a known pose cannot rank unknown compounds. "
    "2.0 Å is the field's conventional figure and is not calibrated on this setup."
)
NO_TOXICITY_NOTE = (
    "Nothing here ranks, filters or optimises for toxicity, and no option to do so exists."
)

_ALLOWED_PHRASES: tuple[str, ...] = (
    SCORE_NOTE,
    PREDICTED_RECEPTOR_NOTE,
    NO_HYDROGENS_NOTE,
    REDOCK_NOTE,
    NO_TOXICITY_NOTE,
)

# Contract 16.0 plus `structure.verdict.OVERCLAIM_RE`'s own words, so one vocabulary covers the project.
# "binding" is in the list deliberately: a "binding site" in a sentence about a score is exactly the slide
# this rule exists to stop. Say "pocket" or "the co-crystallised ligand's site" instead.
OVERCLAIM_RE = re.compile(
    r"\b("
    r"bind|binds|binding|bindable"
    r"|active|actives|activity|inactive"
    r"|potent|potency|selective|selectivity|efficacy|efficacious"
    r"|safe|safer|safety|drug|drugs|druggable|drug-like|druglike|lead|leads"
    r"|hit|hits|affinity|affinities|inhibit|inhibits|inhibitor|inhibitors|inhibition"
    r"|ic50|ec50|ki|kd"
    r"|prov(?:e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*|demonstrat\w*"
    r")\b",
    re.IGNORECASE,
)


class DockingError(LLMBadRequestError):
    """Docking cannot be done safely or at all; the message says what to do about it."""


class VinaUnavailableError(DockingError):
    """The AutoDock Vina binary is absent or not runnable. Never downloaded automatically."""


class PreparationError(DockingError):
    """A receptor or ligand cannot be turned into a file Vina can read."""


class BoxError(DockingError):
    """A docking box cannot be built from what the caller supplied, or would be a blind whole-protein box."""


VINA_INSTALL_MESSAGE = (
    "AutoDock Vina is not installed. It is a binary, not a Python package: the `vina` PyPI wheel needs "
    "Boost headers and fails to build here, so it is not a dependency of this project. Install it by hand "
    "and nothing will download it for you: take `vina_1.2.7_mac_aarch64` (the native Apple Silicon build) "
    "from the AutoDock Vina v1.2.7 release page at github.com/ccsb-scripps/AutoDock-Vina/releases, check "
    "it, make it executable (chmod +x), put it outside the repository (the binary is never committed), and "
    "set VINA_BINARY in .env to its full path so Settings.vina_binary points at it. Until then every "
    "docking tool refuses, which is the correct outcome: a score with no engine is not a score."
)


def assert_no_overclaim(text: str) -> str:
    """Return the text, or raise if this package ever generated a forbidden word such as "potent"."""
    stripped = text
    for phrase in _ALLOWED_PHRASES:
        stripped = stripped.replace(phrase, " ")
    match = OVERCLAIM_RE.search(stripped)
    if match is not None:
        raise AssertionError(f"wording rule broken: agent 10 may not say {match.group(0)!r}")
    return text


def is_overclaim(text: str) -> str | None:
    """The first forbidden word in a text, or None. Used to check text we did not write ourselves."""
    stripped = text
    for phrase in _ALLOWED_PHRASES:
        stripped = stripped.replace(phrase, " ")
    match = OVERCLAIM_RE.search(stripped)
    return match.group(0) if match is not None else None


def assert_no_overclaim_all(texts: object) -> None:
    """Run the wording check over every string in a nested structure of lists, dicts and strings."""
    if isinstance(texts, str):
        assert_no_overclaim(texts)
    elif isinstance(texts, dict):
        for value in texts.values():
            assert_no_overclaim_all(value)
    elif isinstance(texts, (list, tuple)):
        for item in texts:
            assert_no_overclaim_all(item)


# --------------------------------------------------------------------------------------------------
# Results. `status` is the first field of every report, so a truncated serialisation can never hide a
# refusal behind a long body (write-a-tool, rule 5).
# --------------------------------------------------------------------------------------------------


class DockingBox(BaseModel):
    """The search box: where Vina is allowed to look. Never guessed (contract 16.3)."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    origin: Literal["ligand", "residues"]
    reference: str
    padding_a: float


class Pose(BaseModel):
    """One pose Vina returned: its rank, its score and its RMSD bounds to the best-scoring pose."""

    rank: int
    score_kcal_mol: float
    rmsd_lb: float
    rmsd_ub: float


class DockingResult(BaseModel):
    """What one ligand scored in one box, with everything needed to reproduce or distrust it."""

    status: Literal["ok", "refused", "failed"]
    inchikey: str
    receptor: str
    box: DockingBox
    poses: list[Pose] = []
    best_score: float | None = None
    exhaustiveness: int = 0
    seed: int = 0
    vina_version: str = ""
    wording: str = ""
    warnings: list[str] = []
    refusal_reasons: list[str] = []
    evidence_tier: Literal["computational_prediction"] = PREDICTION_TIER
    licence: str = LICENCE
    commercial_use_ok: bool = COMMERCIAL_USE_OK


class LigandCandidate(BaseModel):
    """A residue in the receptor file that could be a co-crystallised ligand (tier `database`)."""

    resname: str
    chain: str
    seq_id: int
    n_heavy_atoms: int
    elements: list[str] = []


class PlddtSummary(BaseModel):
    """pLDDT of the residues lining the box of a predicted receptor (contract 16.3)."""

    n_residues: int
    min_plddt: float | None
    mean_plddt: float | None


class ReceptorPrep(BaseModel):
    """A receptor PDBQT we wrote, and everything that was taken out of the structure to make it."""

    path: Path
    source_file: str
    n_residues: int
    n_atoms: int
    n_polar_hydrogens: int
    removed_waters: int
    removed_residues: list[str] = []   # "resname xN", the removals the contract requires to be listed
    removed_atoms: list[str] = []
    warnings: list[str] = []


class LigandPrep(BaseModel):
    """A ligand PDBQT we wrote from a SMILES string (never from anything the model names as a path)."""

    path: Path
    inchikey: str
    smiles: str
    n_heavy_atoms: int
    n_torsions: int
    atom_names: list[str] = []
    atom_types: list[str] = []                           # AutoDock types, in the order written
    coordinates: list[tuple[float, float, float]] = []   # as written, for the redocking RMSD
    # The RDKit atom index of each written atom, in the order written. The PDBQT is written in torsion-tree
    # order, not molecule order, so without this map a symmetry-aware RMSD cannot tell which written atom
    # is which graph atom. Empty on a prep written before this field existed, which falls back to file order.
    atom_indices: list[int] = []
    warnings: list[str] = []


class RedockControl(BaseModel):
    """What the mandatory redocking control measured, with everything needed to judge the number.

    The verdict value is `rmsd_a`: the *best* of the per-seed symmetry-aware RMSDs, because the control asks
    whether this setup **can** reproduce a pose known to be right, and one search that found it answers yes.
    `file_order_rmsds_a` is the same comparison without symmetry resolved, kept beside it so the effect of
    the symmetry matching is visible rather than asserted.
    """

    ligand: str                                 # the co-crystallised residue name that was re-docked
    copy_label: str = ""                        # which copy of it: chain, residue number, copies in the file
    chain: str = ""                             # the chain of that copy, so the wording can place it
    seq_id: int | None = None                   # its author residue number
    n_copies: int = 1                           # how many copies of this ligand the file holds
    rmsd_a: float                               # the verdict: min over seeds of the symmetry-aware RMSD
    rmsds_a: list[float] = []                   # symmetry-aware RMSD per seed, in seed order
    file_order_rmsds_a: list[float] = []        # the file-order RMSD per seed, in the same order
    seeds: list[int] = []
    exhaustiveness: int = 0
    symmetry_matches: int = 1                   # graph matches considered (capped; see MAX_SYMMETRY_MATCHES)


class DockingSetup(BaseModel):
    """A receptor, a box and a passed redocking control: the only thing a ligand may be docked against."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal["ok", "refused"]
    receptor: str
    receptor_kind: Literal["experimental", "predicted"]
    receptor_pdbqt: Path | None = None
    # How this receptor was tied to a protein. `uniprot_id` is the accession the setup was resolved
    # against (for a predicted model it is the model's own protein); `uniprot_chains` are the chains SIFTS
    # maps that accession to in an experimental entry, so an empty list means the entry was never shown to
    # contain that protein. Agent 10's finding guard reads both: without them a score against whatever
    # structure the model named could be filed under any gene the caller happened to pass.
    uniprot_id: str | None = None
    uniprot_chains: list[str] = []
    box: DockingBox | None = None
    redock_rmsd_a: float | None = None
    redock_ligand: str | None = None
    redock_rmsd_max_a: float | None = None
    # The full control beside its verdict value (contract 18.44 item 2c): both seeds' RMSDs, the seeds, the
    # exhaustiveness and which copy of the ligand was used. `redock_rmsd_a` stays the single number callers
    # compare against the threshold.
    redock_control: RedockControl | None = None
    box_plddt: PlddtSummary | None = None
    candidate_ligands: list[LigandCandidate] = []
    removals: list[str] = []
    vina_version: str = ""
    wording: str = ""
    warnings: list[str] = []
    refusal_reasons: list[str] = []
    evidence_tier: Literal["computational_prediction"] = PREDICTION_TIER
    licence: str = LICENCE
    commercial_use_ok: bool = COMMERCIAL_USE_OK


class DockingBatch(BaseModel):
    """A sequential run over many ligands. The counts are the point: a truncated run cannot look complete."""

    status: Literal["ok", "partial", "refused"]
    n_requested: int
    n_attempted: int = 0
    n_completed: int = 0
    n_failed: int = 0
    stopped_because: str | None = None
    results: list[DockingResult] = []
    wording: str = ""
    warnings: list[str] = []
    refusal_reasons: list[str] = []
    evidence_tier: Literal["computational_prediction"] = PREDICTION_TIER
    licence: str = LICENCE
    commercial_use_ok: bool = COMMERCIAL_USE_OK


class BoxRequest(BaseModel):
    """How a box is to be built: from a co-crystallised ligand, or from residues the caller names."""

    model_config = ConfigDict(extra="forbid")

    origin: Literal["ligand", "residues"]
    ligand_resname: str | None = Field(default=None, min_length=1, max_length=5)
    residues: list[str] = Field(default=[], max_length=24)
    padding_a: float = Field(default=4.0, ge=0.0, le=12.0)


# --------------------------------------------------------------------------------------------------
# Wording, generated in code and checked before it leaves
# --------------------------------------------------------------------------------------------------

_ORDINAL_SUFFIX = {1: "st", 2: "nd", 3: "rd"}


def ordinal(number: int) -> str:
    """1 -> "1st", 12 -> "12th", 23 -> "23rd" (used for "ranks it Nth of M")."""
    if number % 100 in (11, 12, 13):
        return f"{number}th"
    return f"{number}{_ORDINAL_SUFFIX.get(number % 10, 'th')}"


def score_wording(
    *, score: float, receptor: str, vina_version: str, rank: int | None = None, total: int | None = None
) -> str:
    """The only sentence allowed about a score: the number, the engine, and the rank it earns."""
    engine = vina_version or "AutoDock Vina"
    where = f"against receptor {receptor}" if receptor else "against this receptor"
    if rank is not None and total is not None and total > 1:
        ranked = f", which ranks it {ordinal(rank)} of {total:,} in this screen"
    else:
        ranked = ", with no ranking yet because it is the only compound scored in this box"
    return assert_no_overclaim(f"Scores {score:.1f} kcal/mol under {engine} {where}{ranked}. {SCORE_NOTE}")


def no_score_wording(*, receptor: str, reasons: Sequence[str]) -> str:
    """The sentence for a run that produced no score, so an empty result is never read as a low score.

    The reason may quote the engine's own message, which is not our wording: it is substituted after the
    check, by exact replacement of the placeholder, so quoted engine text cannot fail our rule and cannot
    smuggle a claim into a sentence either.
    """
    where = f"receptor {receptor}" if receptor else "this receptor"
    detail = " ".join((reasons[0] if reasons else "the run produced no pose").split())[:200]
    template = (
        f"No score was produced against {where}: <detail>. This is not a low score and not an absence of "
        f"interaction; nothing was measured. {SCORE_NOTE}"
    )
    assert_no_overclaim(template)
    return template.replace("<detail>", detail)


def batch_wording(*, n_requested: int, n_attempted: int, n_completed: int, stopped_because: str | None) -> str:
    """The counts in words, so a screen that stopped early can never be read as a finished one."""
    text = (
        f"{n_completed:,} of {n_requested:,} compounds were scored. "
        f"{max(n_attempted - n_completed, 0):,} were attempted and produced no score; "
        f"{max(n_requested - n_attempted, 0):,} were never attempted."
    )
    if stopped_because:
        text += f" The run stopped early: {stopped_because}. The compounds never attempted are not ranked."
    return assert_no_overclaim(f"{text} {SCORE_NOTE}")


# Import-time self-check: every fixed sentence this package can emit obeys the wording rule, so a later
# edit to one of the notes cannot quietly introduce a claim about a compound.
for _fixed in (
    VINA_INSTALL_MESSAGE, SCORE_NOTE, PREDICTED_RECEPTOR_NOTE, NO_HYDROGENS_NOTE, REDOCK_NOTE,
    NO_TOXICITY_NOTE,
):
    assert_no_overclaim(_fixed)
