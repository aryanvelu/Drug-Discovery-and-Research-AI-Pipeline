"""Models, licences, refusals and wording rules for compound identity and bioactivity (contract 16.0, 16.1).

The one rule this package exists for: ChEMBL's `standard_relation` is part of the value. A row with `>` or
`<` is **censored** and its number is a limit, not a measurement. `Kd > 10000 nM` means the compound did not
bind measurably at the highest concentration tested; reading 10000 as a value turns a non-binder into a weak
binder. Censored rows are therefore kept and reported, counted in `censored_excluded`, and never used as
numbers (verified live 2026-11-03: activity for CHEMBL4361 has `standard_relation ">"`, `standard_value`
"10000.0", `pchembl_value` null).

Everything else here follows from real properties of the data:

* `pchembl_value` is ChEMBL's own -log10 molar value and is null for censored and non-convertible rows. It is
  never computed here.
* `assay_type` (B binding, F functional, A ADMET, T toxicity, P physicochemical) separates measurements that
  must not share a median.
* `data_validity_comment` ("Outside typical range", "Potential transcription error", ...) marks a row ChEMBL
  itself distrusts; such rows are surfaced and excluded from summaries.
* `target_organism` is kept: non-human rows are reported separately and no human statement rests on them.
* Compound identity is the InChIKey. A name is not an identifier.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.tools.evidence import QUOTED_SPAN_RE
from bioagents.tools.evidence import blank_verified_quotes as shared_blank_verified_quotes

EvidenceTier = Literal["literature", "database", "computational_prediction"]
DATABASE_TIER: EvidenceTier = "database"

# --------------------------------------------------------------------------------------- identifiers

# InChIKey: 14 letters, 10 letters, 1 letter (BSYNRYMUTXBXSQ-UHFFFAOYSA-N).
INCHIKEY_PATTERN = r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$"
CHEMBL_ID_PATTERN = r"^CHEMBL[0-9]{1,12}$"
# UniProt's own accession regex (https://www.uniprot.org/help/accession_numbers).
UNIPROT_PATTERN = r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$"
# A compound name the model may pass on: letters, digits and the punctuation chemical names really use
# ("(R)-thalidomide", "beta-D-glucose", "2,4-dinitrophenol", "Fe(3+)"). Deliberately excluded:
# * `"` and `\`, because a query is echoed back inside double quotes and a quote would escape that quoting;
# * `= # @ * % / $ { }`, which are SMILES syntax: the model supplies names and identifiers, never a
#   structure string or a formula (contract 16.0, rule 4).
COMPOUND_NAME_PATTERN = r"^[A-Za-z0-9(\[][A-Za-z0-9 ,.;:'()\[\]+\-αβγδ]{0,127}$"

MatchKind = Literal["inchikey", "chembl_id", "pref_name", "synonym", "fuzzy_search", "none"]

# --------------------------------------------------------------------------------------- assays

ASSAY_TYPES: dict[str, str] = {
    "B": "binding",
    "F": "functional",
    "A": "ADMET",
    "T": "toxicity",
    "P": "physicochemical",
    "U": "unassigned",  # ChEMBL uses U for rows with no assay type assigned
}
BINDING_ASSAY_TYPE = "B"
HUMAN_ORGANISM = "Homo sapiens"
UNSPECIFIED_ORGANISM = "unspecified"

# A censored relation means the true value lies beyond the number: the number is a limit.
CENSORED_RELATIONS: frozenset[str] = frozenset({">", "<", ">=", "<=", ">>", "<<"})
# Only these relations report a measured value. "~" is approximate and ChEMBL still gives a pChEMBL for it.
USABLE_RELATIONS: frozenset[str] = frozenset({"=", "~"})

# --------------------------------------------------------------------------------------- licences
# One place to switch a source off for a commercial deployment (contract 15.0, 16.0).


class Licence(BaseModel):
    """Licence text and whether commercial use is allowed, for one data source."""

    model_config = ConfigDict(frozen=True)

    licence: str
    commercial_use_ok: bool


SHARE_ALIKE_NOTE = (
    "ChEMBL data is CC BY-SA 3.0: anything redistributed from it must keep the same licence and attribute "
    "ChEMBL (EMBL-EBI), with the release named."
)

LICENCES: dict[str, Licence] = {
    "chembl": Licence(
        licence="ChEMBL data: CC BY-SA 3.0 (attribution and share-alike; EMBL-EBI)",
        commercial_use_ok=True,
    ),
    "pubchem": Licence(
        licence="PubChem: public domain (NCBI places no copyright on its own data; depositor records vary)",
        commercial_use_ok=True,
    ),
}


def combined_licence(*sources: str) -> Licence:
    """The licences of several sources joined; commercial use allowed only if every one allows it."""
    parts = [LICENCES[name] for name in sources]
    text = "; ".join(f"{name}: {part.licence}" for name, part in zip(sources, parts, strict=True))
    return Licence(licence=text, commercial_use_ok=all(part.commercial_use_ok for part in parts))


# --------------------------------------------------------------------------------------- notes

DISCLAIMER = (
    "Research use only. Measured values are quoted from ChEMBL as ChEMBL recorded them; nothing here is a "
    "statement about what a compound does in a person."
)
CENSORED_NOTE = (
    "A censored row (standard_relation '>' or '<') reports a limit, not a measurement: 'Kd > 10000 nM' means "
    "the compound did not bind measurably at the highest concentration tested. Censored rows are listed but "
    "excluded from every median and never used as numbers."
)
ASSAY_TYPE_NOTE = (
    "Binding (B) and functional (F) measurements are different quantities and never share a median; ADMET "
    "(A), toxicity (T) and physicochemical (P) rows are different again. Read each assay type on its own."
)
VALIDITY_NOTE = (
    "A row with a data_validity_comment is one ChEMBL itself flags (for example 'Outside typical range' or "
    "'Potential transcription error'). Such rows are shown with their comment and excluded from summaries."
)
ORGANISM_NOTE = (
    "Rows whose target_organism is not Homo sapiens are kept and counted separately. A statement about human "
    "biology may not rest on them."
)
NOT_FOUND_NOTE = (
    "Not found in this source. That means this source does not list it: it is not evidence of inactivity, "
    "not evidence that the target is undruggable, and not evidence that no data exists elsewhere."
)
IDENTITY_NOTE = (
    "Compound identity is the InChIKey. A name can match several different compounds and a ChEMBL id is not "
    "stable across unrelated databases, so carry the InChIKey everywhere."
)
MEDIAN_NOTE = (
    "median_pchembl covers human binding (assay_type B) rows with an uncensored, unflagged pChEMBL value "
    "only. Medians for the other assay types and for non-human rows are reported separately, each with its "
    "count and range, so a single number is never shown without the spread it came from."
)

# --------------------------------------------------------------------------------------- wording
# Contract 12.7's regex plus the wave-5 additions (15.0) and wave 6's ban on claims of activity, potency,
# selectivity, efficacy or safety (16.0). Applies to statements this package writes itself.
BANNED_WORDS_RE = re.compile(
    r"\b(prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*"
    r"|pathogenic|benign|causal|causes|regulates|damaging"
    r"|potent|potency|selectiv\w*|efficac\w*|non-?toxic"
    r"|is a hit|will bind|binds to"
    r"|(?:is|are|was|were)\s+(?:in)?active)\b",
    re.IGNORECASE,
)
# Data labels we quote verbatim (a ChEMBL standard_type such as "Potency", a validity comment) sit inside
# double quotes and are exempt: they are the database's words, reported as such, not our claim.
#
# That exemption is unconditional **only for statements this code writes**, where the quoted span is a
# value we copied out of a tool result ourselves. Text the MODEL wrote goes through
# `banned_words_in_model_text`, which exempts a quoted span only when it is a whole string value of a tool
# result from this run (provenance and echoed arguments removed first -- `bioagents.tools.evidence`):
# otherwise `the rows show it is "a potent, selective inhibitor with IC50 0.4 nM"` would pass the check by
# quoting itself, which is exactly what `resolve_compound(text=...)` used to let it do.
_QUOTED_RE = QUOTED_SPAN_RE


def banned_words(statement: str) -> list[str]:
    """Banned words in a statement WE generated, ignoring anything inside double quotes (quoted data)."""
    stripped = _QUOTED_RE.sub(" ", statement)
    return sorted({match.group(0).lower() for match in BANNED_WORDS_RE.finditer(stripped)})


def blank_verified_quotes(statement: str, evidence: Sequence[str]) -> str:
    """The statement with only its *verified* quoted spans blanked out (the one shared span check).

    A quoted span is verified when it is a whole string value of a tool result recorded in this run, or a
    whole word of a quote already checked against its chunk; a result's provenance and the arguments the
    model itself passed are not evidence. Every other quoted span is left in place, so whatever it says is
    checked as the writer's own words. The rules live in `bioagents.tools.evidence`, in one copy for agents
    11-14, because four copies of this function had already diverged (contract 18.19, 18.27, 18.34).
    """
    return shared_blank_verified_quotes(statement, evidence)


def banned_words_in_model_text(statement: str, evidence: Sequence[str] = ()) -> list[str]:
    """Banned words in text the MODEL wrote; a quoted span is data only if it is verbatim in `evidence`."""
    stripped = blank_verified_quotes(statement, evidence)
    return sorted({match.group(0).lower() for match in BANNED_WORDS_RE.finditer(stripped)})


def checked_statement(statement: str) -> str:
    """Return the statement unchanged, or raise ValueError if it uses banned wording outside a quote."""
    found = banned_words(statement)
    if found:
        raise ValueError(f"generated statement uses banned wording {found}: {statement!r}")
    return statement


# --------------------------------------------------------------------------------------- models


def classify_compound_text(text: str) -> Literal["inchikey", "chembl_id", "name"]:
    """Say whether the text is an InChIKey, a ChEMBL id or a name; raises InvalidCompoundQuery otherwise.

    SMILES and molecular formulae are deliberately not accepted: the model supplies identifiers and names,
    never a structure string, and turning a SMILES into an InChIKey needs RDKit, which piece 6.2 owns.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise InvalidCompoundQuery("Refused: the compound text is empty.")
    if re.fullmatch(INCHIKEY_PATTERN, cleaned.upper()):
        return "inchikey"
    if re.fullmatch(CHEMBL_ID_PATTERN, cleaned.upper()):
        return "chembl_id"
    if re.fullmatch(COMPOUND_NAME_PATTERN, cleaned):
        return "name"
    raise InvalidCompoundQuery(
        "Refused: that text is neither an InChIKey (BSYNRYMUTXBXSQ-UHFFFAOYSA-N), a ChEMBL id (CHEMBL25) nor "
        "an acceptable compound name. SMILES strings and molecular formulae are not accepted here: pass a "
        "name or an identifier."
    )


class Compound(BaseModel):
    """One compound, identified by its InChIKey; the ChEMBL id and name are labels, not identity."""

    chembl_id: str | None = Field(default=None, pattern=CHEMBL_ID_PATTERN)
    inchikey: str = Field(pattern=INCHIKEY_PATTERN)
    smiles: str = Field(min_length=1, max_length=4_000)
    pref_name: str | None = None
    max_phase: float | None = None  # ChEMBL's own highest clinical phase for any indication
    first_approval: int | None = None
    molecule_type: str | None = None
    withdrawn: bool = False


class Activity(BaseModel):
    """One ChEMBL activity row, with the relation that decides whether its number is a measurement."""

    molecule_chembl_id: str
    target_chembl_id: str
    standard_type: str
    standard_relation: str  # "" when ChEMBL has none: then the row carries no usable value
    standard_value: float | None
    standard_units: str | None
    pchembl_value: float | None  # ChEMBL's own value; null for censored and non-convertible rows
    assay_type: str
    assay_description: str
    target_organism: str | None
    data_validity_comment: str | None
    document_chembl_id: str | None

    @property
    def censored(self) -> bool:
        """True when the relation is '>' or '<' (or an inclusive form): the number is a limit."""
        return self.standard_relation in CENSORED_RELATIONS

    @property
    def flagged(self) -> bool:
        """True when ChEMBL attached a data_validity_comment to this row."""
        return bool((self.data_validity_comment or "").strip())

    @property
    def human(self) -> bool:
        """True when the target organism is Homo sapiens."""
        return (self.target_organism or "").strip().lower() == HUMAN_ORGANISM.lower()

    @property
    def usable_pchembl(self) -> float | None:
        """ChEMBL's pChEMBL value if this row may enter a median, else None (never computed here)."""
        if self.censored or self.flagged or self.standard_relation not in USABLE_RELATIONS:
            return None
        return self.pchembl_value

    @property
    def censored_meaning(self) -> str | None:
        """Plain-language meaning of a censored row, or None when the row is not censored."""
        if not self.censored:
            return None
        units = self.standard_units or ""
        value = "the tested limit" if self.standard_value is None else f"{self.standard_value:g} {units}".strip()
        if self.standard_relation.startswith(">"):
            return (
                f"{self.standard_type} {self.standard_relation} {value}: no measurable effect up to that "
                "concentration. The number is a limit, not a measurement."
            )
        return (
            f"{self.standard_type} {self.standard_relation} {value}: the true value is below that limit and "
            "was not measured. The number is a limit, not a measurement."
        )


class BioactivitySummary(BaseModel):
    """Counts and the human binding median for one target's activity rows, with every exclusion counted."""

    target_chembl_id: str
    n_activities: int = Field(ge=0)
    n_compounds: int = Field(ge=0)
    by_type: dict[str, int] = {}  # rows per assay_type: binding and functional never share a median
    median_pchembl: float | None = None  # human binding rows only; see MEDIAN_NOTE
    censored_excluded: int = Field(default=0, ge=0)
    organisms: dict[str, int] = {}


# --------------------------------------------------------------------------------------- refusals

RefusalStatus = Literal["ambiguous", "no_structure", "invalid", "not_found"]


class CompoundRefusal(Exception):
    """The request cannot be answered as asked; `message` says why and what to do instead."""

    status: RefusalStatus = "invalid"

    def __init__(self, message: str, *, candidates: list[Compound] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.candidates = list(candidates or [])


class AmbiguousCompound(CompoundRefusal):
    """The text matches several distinct structures: the candidates are returned and none is chosen."""

    status: RefusalStatus = "ambiguous"


class NoStructure(CompoundRefusal):
    """The record has no structure, so it has no InChIKey and cannot be identified here."""

    status: RefusalStatus = "no_structure"


class InvalidCompoundQuery(CompoundRefusal):
    """The text is not an InChIKey, a ChEMBL id or an acceptable compound name."""

    status: RefusalStatus = "invalid"
