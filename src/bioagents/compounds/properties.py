"""Molecular standardisation and descriptors, computed with RDKit (contract 16.2).

Pure computation: nothing in this module opens a socket, a database or a model. Every number here is our
own output, so its tier is `computational_prediction` (research/03, Q-S1): the method and the RDKit version
decide the value, and a different toolkit gives a different number.

Two things this module refuses to do, both from contract 16.2:

* an unparseable SMILES is refused with `InvalidSmilesError`, never turned into an empty molecule (RDKit
  returns a zero-atom molecule for the empty string, which would otherwise score as a valid compound);
* a molecule that loses every heavy atom while the largest fragment is chosen is also a refusal, not an
  empty result.

Compound identity is the standardised InChIKey, never a name (contract 16.0). Descriptors are computed on
the standardised molecule - largest fragment, neutralised where chemistry allows - so the same salt and the
same free acid give the same numbers, and the counter-ions that were dropped are reported.
"""
from __future__ import annotations

import logging
import re
from typing import Final

import rdkit
from pydantic import BaseModel, ConfigDict, Field
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors as RDDescriptors, QED, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

logger = logging.getLogger(__name__)

TOOL_VERSION: Final = "bioagents.compounds.properties/0.1"
RDKIT_VERSION: Final = rdkit.__version__
SOURCE: Final = f"RDKit {RDKIT_VERSION} (computed locally; no external data)"
LICENCE: Final = "RDKit: BSD-3-Clause"
COMMERCIAL_USE_OK: Final = True
PREDICTION_TIER: Final = "computational_prediction"

MAX_SMILES_CHARS: Final = 500  # research/03: at most 500 characters of SMILES per call
DECIMALS: Final = 4  # every real-valued descriptor is rounded here, so results are stable across runs

# Characters a SMILES may contain. Whitespace, '*' (a dummy atom) and the SMARTS operators are not in the
# set: the model supplies a concrete molecule, never a query or a pattern (write-a-tool, rule 4).
_SMILES_RE: Final = re.compile(r"^[A-Za-z0-9@+\-\[\]()=#$:/\\%.]+$")

# How hbd and hba are counted here, stated with every result: these are the counts Lipinski, Veber and CNS
# MPO are defined on, and they differ from ChEMBL's own `hbd`/`hba` fields (which use RDKit's newer
# definitions and are, for aspirin, 1 and 3 rather than 1 and 4).
DEFINITIONS: Final[dict[str, str]] = {
    "mw": "average molecular weight in g/mol (RDKit Descriptors.MolWt)",
    "logp": "Crippen calculated logP (RDKit Crippen.MolLogP), an estimate, not a measured logP",
    "tpsa": "topological polar surface area in square angstroms (RDKit CalcTPSA)",
    "hbd": "Lipinski hydrogen-bond donors: N-H plus O-H hydrogens (RDKit CalcNumLipinskiHBD)",
    "hba": "Lipinski hydrogen-bond acceptors: nitrogen plus oxygen atoms (RDKit CalcNumLipinskiHBA)",
    "rotb": "rotatable bonds, RDKit's strict definition (CalcNumRotatableBonds)",
    "arom_rings": "aromatic rings (RDKit CalcNumAromaticRings)",
    "heavy_atoms": "non-hydrogen atoms of the standardised molecule",
    "fsp3": "fraction of carbon atoms that are sp3 (RDKit CalcFractionCSP3)",
    "formal_charge": "net formal charge after neutralisation; non-zero means a charge chemistry cannot remove",
    "qed": "QED (Bickerton et al. 2012, Nat Chem 4:90): a 0-1 average of eight property desirability curves",
}

STANDARDISATION_NOTE: Final = (
    "Standardisation cleans the molecule up, keeps its largest fragment and neutralises charges where "
    "chemistry allows, so a salt and its free form give the same InChIKey and the same descriptors. Dropped "
    "counter-ions are listed, because dropping them changes the material."
)


class InvalidSmilesError(ValueError):
    """A SMILES this module refuses: unparseable, out of range, or left with no heavy atoms."""


class Standardised(BaseModel):
    """One standardised molecule: its canonical SMILES, its InChIKey and what standardisation changed."""

    model_config = ConfigDict(extra="forbid")

    smiles: str  # canonical, isomeric SMILES of the standardised molecule
    inchikey: str
    input_smiles: str
    fragments_removed: int = 0
    removed_fragments: list[str] = Field(default_factory=list)
    neutralised: bool = False
    warnings: list[str] = Field(default_factory=list)


class Descriptors(BaseModel):
    """The twelve descriptors of contract 16.2, computed on the standardised molecule."""

    model_config = ConfigDict(extra="forbid")

    inchikey: str
    mw: float
    logp: float
    tpsa: float
    hbd: int
    hba: int
    rotb: int
    arom_rings: int
    heavy_atoms: int
    fsp3: float
    formal_charge: int
    qed: float


def _short(text: str, limit: int = 120) -> str:
    """A caller's string cut short, so a refusal message cannot be a wall of their own input."""
    return text if len(text) <= limit else text[:limit] + "..."


def check_smiles_text(smiles: str) -> str:
    """Return a SMILES string that is worth handing to RDKit, or raise `InvalidSmilesError` (rule 4)."""
    if not isinstance(smiles, str):
        raise InvalidSmilesError(f"smiles must be a string, not {type(smiles).__name__}")
    text = smiles.strip()
    if not text:
        raise InvalidSmilesError(
            "an empty SMILES is refused: RDKit parses it into a molecule with no atoms, which is not a compound"
        )
    if len(text) > MAX_SMILES_CHARS:
        raise InvalidSmilesError(
            f"SMILES is {len(text)} characters; at most {MAX_SMILES_CHARS} are accepted in one call"
        )
    if not _SMILES_RE.match(text):
        bad = sorted({character for character in text if not _SMILES_RE.match(character)})
        raise InvalidSmilesError(
            f"SMILES contains character(s) this tool does not accept: {''.join(bad)!r}. "
            "Give one concrete molecule as SMILES; '*' and SMARTS query syntax are not accepted."
        )
    return text


def _parse(text: str) -> Chem.Mol:
    """Parse one SMILES, or raise `InvalidSmilesError` with whatever RDKit says is wrong with it."""
    with rdBase.BlockLogs():  # RDKit writes parse errors to stderr; we report them ourselves instead
        mol = Chem.MolFromSmiles(text)
        if mol is not None:
            return mol
        unsanitised = Chem.MolFromSmiles(text, sanitize=False)
        problems = (
            [problem.Message() for problem in Chem.DetectChemistryProblems(unsanitised)]
            if unsanitised is not None
            else []
        )
    detail = f": {_short('; '.join(problems), 200)}" if problems else ""
    logger.info("refused an unparseable SMILES (%d characters)", len(text))
    raise InvalidSmilesError(f"RDKit cannot parse this SMILES{detail}")


def _fragment_smiles(mol: Chem.Mol) -> list[str]:
    """The SMILES of each disconnected fragment of a molecule."""
    with rdBase.BlockLogs():
        return [Chem.MolToSmiles(fragment) for fragment in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)]


def _dropped(before: list[str], kept: list[str]) -> list[str]:
    """Which fragments the largest-fragment choice dropped, counting duplicates (two HCl, not one)."""
    remaining = list(kept)
    removed: list[str] = []
    for fragment in before:
        if fragment in remaining:
            remaining.remove(fragment)
        else:
            removed.append(fragment)
    return removed


def standardise(smiles: str) -> Standardised:
    """Standardise one SMILES: clean up, keep the largest fragment, neutralise, and give the InChIKey."""
    text = check_smiles_text(smiles)
    mol = _parse(text)
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise InvalidSmilesError(
            "this SMILES contains a dummy atom ('*'), so it is a fragment or a query, not one compound"
        )
    before = _fragment_smiles(mol)
    with rdBase.BlockLogs():
        parent = rdMolStandardize.FragmentParent(mol)  # cleanup, then keep the largest fragment
        charge_before = Chem.GetFormalCharge(parent)
        kept = _fragment_smiles(parent)
        neutral = rdMolStandardize.Uncharger().uncharge(parent)
        canonical = Chem.MolToSmiles(neutral)
        inchikey = Chem.MolToInchiKey(neutral)
    heavy_atoms = neutral.GetNumHeavyAtoms()
    if heavy_atoms == 0:
        raise InvalidSmilesError(
            "after cleanup and largest-fragment choice this molecule has no heavy atoms left, so there is "
            "nothing to describe; this is a refusal, not an empty result"
        )
    if not inchikey:
        raise InvalidSmilesError("RDKit could not compute an InChIKey for this molecule, so it has no identity here")
    removed = _dropped(before, kept)
    warnings: list[str] = []
    if removed:
        warnings.append(
            f"{len(removed)} fragment(s) were dropped when the largest fragment was kept; a salt and its "
            "free form share these descriptors but are not the same material"
        )
    if not any(atom.GetAtomicNum() == 6 for atom in neutral.GetAtoms()):
        warnings.append("the retained fragment contains no carbon atom")
    return Standardised(
        smiles=canonical,
        inchikey=inchikey,
        input_smiles=text,
        fragments_removed=len(removed),
        removed_fragments=removed[:10],
        neutralised=Chem.GetFormalCharge(neutral) != charge_before,
        warnings=warnings,
    )


def standardise_smiles(smiles: str) -> str:
    """The canonical SMILES of the standardised molecule; `standardise` returns the InChIKey with it."""
    return standardise(smiles).smiles


def _round(value: float) -> float:
    """A descriptor rounded to a fixed number of decimals, so the same input always gives the same number."""
    return round(float(value), DECIMALS)


def descriptors_of(standardised: Standardised) -> Descriptors:
    """The twelve descriptors of an already standardised molecule (its SMILES is re-parsed canonically)."""
    mol = _parse(standardised.smiles)
    return Descriptors(
        inchikey=standardised.inchikey,
        mw=_round(RDDescriptors.MolWt(mol)),
        logp=_round(Crippen.MolLogP(mol)),
        tpsa=_round(rdMolDescriptors.CalcTPSA(mol)),
        hbd=int(rdMolDescriptors.CalcNumLipinskiHBD(mol)),
        hba=int(rdMolDescriptors.CalcNumLipinskiHBA(mol)),
        rotb=int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        arom_rings=int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        heavy_atoms=int(mol.GetNumHeavyAtoms()),
        fsp3=_round(rdMolDescriptors.CalcFractionCSP3(mol)),
        formal_charge=int(Chem.GetFormalCharge(mol)),
        qed=_round(QED.qed(mol)),
    )


def descriptors(smiles: str) -> Descriptors:
    """Standardise one SMILES and compute its twelve descriptors (tier computational_prediction)."""
    return descriptors_of(standardise(smiles))
