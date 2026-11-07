"""Data models, licences, notes and wording rules for agent 12's Open Targets data (contract 16.0, 16.4).

The rule this module exists to enforce: **an association score is not causality, and the overall number
hides what produced it**. `Association` therefore cannot be built without its `datatype_scores` breakdown
(`min_length=1`), and `association_statement` always prints the breakdown beside the overall score. Two of
Open Targets' datatypes, `literature` and `genetic_literature`, are TEXT-MINED - they mean the target and
the disease are co-mentioned in papers, not that anything was demonstrated - so every statement that
contains one of them carries that sentence with it.

Tractability buckets and safety liabilities are Open Targets' own assessment. They are quoted and
attributed here and never restated as ours; an empty liability list is "Open Targets lists none", never a
statement about risk.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bioagents.tools.evidence import QUOTED_SPAN_RE
from bioagents.tools.evidence import blank_verified_quotes as shared_blank_verified_quotes

EvidenceTier = Literal["literature", "database", "computational_prediction"]

# Open Targets Platform data is CC0 1.0 (public domain dedication), so commercial use is allowed; the
# Platform still asks to be cited (contract 16.0). Drug and bioactivity records inside the Platform are
# derived from ChEMBL, which is CC BY-SA 3.0, so anything redistributing them carries the share-alike note.
DATABASE_TIER: EvidenceTier = "database"
CHEMBL_SHARE_ALIKE_NOTE = (
    "Drug records in the Open Targets Platform are derived from ChEMBL (CC BY-SA 3.0): if this data is "
    "redistributed, the share-alike condition applies to it."
)

DISCLAIMER = (
    "Research use only. Open Targets evidence is aggregated from other databases and from text mining; "
    "every number here is quoted from Open Targets, not produced by this agent."
)

# ---------------------------------------------------------------------------------------------- notes

SCORE_NOTE = (
    "An Open Targets association score is a weighted aggregation of evidence of very different strength. "
    "It is not causality, not an effect size and not a probability. Read the datatype breakdown that comes "
    "with it: a score driven by text mining is not the same claim as one driven by genetics."
)
TEXT_MINED_NOTE = (
    "The datatypes 'literature' and 'genetic_literature' are TEXT-MINED: they mean the target and the "
    "disease are co-mentioned in papers, not that a relationship was demonstrated."
)
TRACTABILITY_NOTE = (
    "Tractability buckets are Open Targets' own assessment, quoted here verbatim and attributed to it. "
    "They are not this agent's assessment and say nothing about whether a molecule can be found."
)
SAFETY_NOTE = (
    "Safety liabilities are reported exactly as Open Targets records them, with the datasource. An empty "
    "list means Open Targets lists no liability for this target; it is NOT a statement that the target "
    "carries no risk, and absence of a record is not absence of a liability."
)
INDIRECT_NOTE = (
    "Associations are INDIRECT (enableIndirect: true in our fixed query): evidence attached to descendant "
    "diseases in the ontology is aggregated in, which is the Open Targets website's default view. A target "
    "can therefore appear associated with a parent term on evidence that is really about one subtype."
)
DIRECT_ONLY_NOTE = (
    "Associations are DIRECT only (enableIndirect: false in our fixed query): evidence attached to "
    "descendant diseases in the ontology is not aggregated in, so these counts are lower than the Open "
    "Targets website's default view."
)


def rollup_note(enable_indirect: bool) -> str:
    """The note saying which ontology rollup produced these associations. Every result carries one."""
    return INDIRECT_NOTE if enable_indirect else DIRECT_ONLY_NOTE


def rollup_phrase(enable_indirect: bool) -> str:
    """How a sentence names the rollup these associations came from; never the word "directly" when they
    were rolled up, because the rolled-up score is not the direct one (APP and Alzheimer disease: 0.874
    rolled up, 0.815 direct)."""
    return (
        "associated (evidence from descendant diseases in the ontology rolled up)"
        if enable_indirect
        else "directly associated (no descendant-disease evidence rolled up)"
    )


NOT_FOUND_NOTE = (
    "Not found in this source. Open Targets does not list it. That is NOT 'not a target', NOT 'no "
    "evidence' and NOT a negative result."
)
PARTIAL_LIST_NOTE = (
    "Only the highest-scoring rows are shown, in Open Targets' own score order. A row missing from this "
    "list was not looked at, not ruled out."
)

# Datatypes that come from mining text rather than from an experiment or a curated database.
TEXT_MINED_DATATYPES: frozenset[str] = frozenset({"literature", "genetic_literature"})

# --------------------------------------------------------------------------------------------- wording
# The contract 12.7 regex plus the wave-5 additions (15.0), plus `safe`/`non-toxic`, because the one thing
# a missing safety liability must never become is "safe" (contract 16.4). The noun `causality` is
# deliberately NOT banned: the notes in this module have to be able to say "a score is not causality",
# while the verb and adjective forms (causes, causal) stay banned.
BANNED_WORDS_RE = re.compile(
    r"\b(prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*"
    r"|caus(e|es|ed|al|ing)|pathogenic|benign|damaging|regulates"
    r"|safe|non-?toxic)\b",
    re.IGNORECASE,
)
# Double quotes are reserved, in every statement this package writes, for material quoted verbatim from
# the source: a disease name, a tractability bucket label, a datasource name, or the term the model asked
# about. Those spans are not our wording, so they are exempt from the banned-word check in a statement
# that attributes itself to Open Targets. Without this, a real disease name such as "benign prostatic
# hyperplasia" would make every statement about it raise.
#
# The exemption is unconditional **only for the statements in this module**, which quote values this code
# copied out of a response itself. Text the MODEL wrote goes through `banned_words_in_model_text`, where a
# quoted span counts as data only when it is a whole string VALUE of a result from this run, provenance and
# echoed arguments excluded (`bioagents.tools.evidence`); otherwise a model could put any wording it liked
# inside quotation marks and have it pass -- and `"safe"` passed, because `provenance` contains `safe`'s
# letters in `safety_liabilities_count` and every result carries a provenance.
#
# The "Open Targets" precondition below is deliberate and applies to OUR statements only: it is this
# module's attribution rule, not part of the shared span check.
_ATTRIBUTION_RE = re.compile(r"\bOpen Targets\b", re.IGNORECASE)
_QUOTED_SPAN_RE = QUOTED_SPAN_RE


def quoted(value: Any) -> str:
    """A verbatim value wrapped in double quotes (its own quotes flattened), ready for a statement."""
    text = str(value).replace('"', "'")
    return f'"{text}"'


def banned_words(statement: str) -> list[str]:
    """Banned words in a statement WE wrote ourselves, ignoring spans quoted from Open Targets."""
    stripped = statement
    if _ATTRIBUTION_RE.search(stripped):
        stripped = _QUOTED_SPAN_RE.sub(" ", stripped)
    return sorted({match.group(0).lower() for match in BANNED_WORDS_RE.finditer(stripped)})


def blank_verified_quotes(statement: str, evidence: Sequence[str]) -> str:
    """The statement with only its *verified* quoted spans blanked out (the one shared span check).

    A span is verified when it is a whole string value of a tool result recorded in this run, or a whole
    word of a quote already checked against its chunk; a result's provenance and the arguments the model
    passed are not evidence. Anything else stays in place and is checked as the writer's own words. The
    rules live in `bioagents.tools.evidence`, shared with agents 11, 13 and 14 so a fix lands once.
    """
    return shared_blank_verified_quotes(statement, evidence)


def banned_words_in_model_text(statement: str, evidence: Sequence[str] = ()) -> list[str]:
    """Banned words in text the MODEL wrote; a quoted span is data only if it is verbatim in `evidence`."""
    stripped = blank_verified_quotes(statement, evidence)
    return sorted({match.group(0).lower() for match in BANNED_WORDS_RE.finditer(stripped)})


def checked_statement(statement: str) -> str:
    """Return the statement unchanged, or raise ValueError when it uses a banned word outside a quote."""
    found = banned_words(statement)
    if found:
        raise ValueError(f"generated statement uses banned wording {found}: {statement!r}")
    return statement


# ---------------------------------------------------------------------------------------------- models


class Licence(BaseModel):
    """Licence text and whether commercial use is allowed, for one data source."""

    model_config = ConfigDict(frozen=True)

    licence: str
    commercial_use_ok: bool


OPEN_TARGETS_LICENCE = Licence(
    licence="Open Targets Platform data: CC0 1.0 (public domain dedication); citation requested",
    commercial_use_ok=True,
)
OPEN_TARGETS_DRUGS_LICENCE = Licence(
    licence=(
        "Open Targets Platform data: CC0 1.0 (public domain dedication); the drug records it aggregates "
        "come from ChEMBL (CC BY-SA 3.0), whose share-alike condition applies to redistributed data"
    ),
    commercial_use_ok=True,
)


class DatatypeScore(BaseModel):
    """One evidence datatype's contribution to an association score, as Open Targets reports it."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    score: float = Field(ge=0.0)

    @property
    def text_mined(self) -> bool:
        """True for the datatypes that only mean "co-mentioned in papers"."""
        return self.id in TEXT_MINED_DATATYPES


class Association(BaseModel):
    """One target-disease association: the overall score and, always, the breakdown that produced it.

    `datatype_scores` is required and non-empty. A tool result that reports `score` without the breakdown
    is a bug (contract 16.4), so the breakdown cannot be dropped on the way through this model.
    """

    model_config = ConfigDict(extra="forbid")

    disease_id: str = Field(min_length=1, max_length=64)
    disease_name: str = Field(min_length=1, max_length=400)
    score: float = Field(ge=0.0)
    datatype_scores: list[DatatypeScore] = Field(min_length=1)
    # Set when the row came from a disease -> targets query: then the disease fields hold the disease that
    # was asked about and these hold the target of this row (contract 16.4 returns `list[Association]`
    # for both directions, and a target id must never be put in a field named `disease_id`).
    target_id: str | None = Field(default=None, max_length=64)
    target_symbol: str | None = Field(default=None, max_length=64)

    @field_validator("datatype_scores")
    @classmethod
    def _unique_datatypes(cls, values: list[DatatypeScore]) -> list[DatatypeScore]:
        """Two scores for one datatype would mean we misread the response; refuse rather than pick one."""
        ids = [value.id for value in values]
        if len(set(ids)) != len(ids):
            raise ValueError("Open Targets returned the same datatype twice in one breakdown")
        return values

    @property
    def text_mined_datatypes(self) -> list[str]:
        """The text-mined datatypes present in this breakdown, in Open Targets' order."""
        return [score.id for score in self.datatype_scores if score.text_mined]

    def breakdown(self) -> dict[str, float]:
        """The datatype breakdown as a mapping, highest contribution first."""
        ordered = sorted(self.datatype_scores, key=lambda s: (-s.score, s.id))
        return {score.id: score.score for score in ordered}


class TargetProfile(BaseModel):
    """One target as Open Targets describes it, with the data release it came from."""

    model_config = ConfigDict(extra="forbid")

    ensembl_id: str = Field(min_length=1, max_length=32)
    symbol: str = Field(min_length=1, max_length=64)
    biotype: str = ""
    tractability: list[dict[str, Any]] = []
    safety_liabilities: list[dict[str, Any]] = []
    known_drugs_count: int = Field(default=0, ge=0)
    associations: list[Association] = []
    release: str = Field(min_length=1, max_length=64)
    # How many associations Open Targets lists in total, so the shown rows always have a denominator.
    # Additive to the contract's field list; see the report's "Deviations".
    associations_total: int = Field(default=0, ge=0)


class DiseaseTargetsPage(BaseModel):
    """One page of a disease's associated targets, with the total and the release that answered it.

    The page and its denominator come from one response, so a shown list can never lose its total.
    """

    model_config = ConfigDict(extra="forbid")

    disease_id: str = Field(min_length=1, max_length=64)
    disease_name: str = ""
    targets_total: int = Field(default=0, ge=0)
    release: str = Field(min_length=1, max_length=64)
    associations: list[Association] = []


class KnownDrugsPage(BaseModel):
    """The drug and clinical-candidate rows Open Targets lists for one target, with total and release.

    The release is carried here as well as on each row, so an empty list is still a result with a
    recorded data release rather than a result with no provenance.
    """

    model_config = ConfigDict(extra="forbid")

    ensembl_id: str = Field(min_length=1, max_length=32)
    symbol: str = ""
    rows_total: int = Field(default=0, ge=0)
    release: str = Field(min_length=1, max_length=64)
    drugs: list[dict[str, Any]] = []
    found: bool = True  # False means Open Targets does not list this Ensembl gene id at all


def association_statement(association: Association, release: str, *, subject: str | None = None) -> str:
    """One association as a fixed-template sentence: the score, its full breakdown, and the caveats.

    The breakdown is never left out, and when a text-mined datatype contributed, the sentence says what
    that datatype means (contract 16.4).
    """
    parts = ", ".join(f"{name} {value:.3f}" for name, value in association.breakdown().items())
    subject_text = quoted(subject or association.target_symbol or "this target")
    text = (
        f"Open Targets {release}: association between {subject_text} and {quoted(association.disease_name)} "
        f"({association.disease_id}) scores {association.score:.3f} overall, from {parts}. "
        "The overall score is an aggregation of evidence of differing strength, not a measure of mechanism."
    )
    mined = association.text_mined_datatypes
    if mined:
        text += (
            f" {', '.join(mined)} {'are' if len(mined) > 1 else 'is'} TEXT-MINED: co-mention in papers, "
            "not a demonstrated relationship."
        )
    return checked_statement(text)


def tractability_statement(profile: TargetProfile, release: str) -> str:
    """Open Targets' tractability buckets for a target, quoted and attributed to Open Targets."""
    symbol = quoted(profile.symbol)
    true_buckets = [
        f"{quoted(row.get('modality'))}: {quoted(str(row.get('label'))[:80])}"
        for row in profile.tractability
        if row.get("value") is True
    ]
    assessed = len(profile.tractability)
    if not assessed:
        return checked_statement(
            f"Open Targets {release} lists no tractability assessment for {symbol}. "
            "That is an absent record, not an assessment of this target."
        )
    if not true_buckets:
        return checked_statement(
            f"Open Targets {release} assessed {assessed} tractability bucket(s) for {symbol} and "
            "marks none of them true. This is Open Targets' assessment, quoted, not ours."
        )
    shown = "; ".join(true_buckets[:8])
    rest = len(true_buckets) - len(true_buckets[:8])
    tail = f" and {rest} more" if rest > 0 else ""
    # The bucket labels sit inside double quotes attributed to Open Targets, which is what the wording
    # check exempts: a label such as "Druggable Family" is theirs, never our wording.
    return checked_statement(
        f"Open Targets tractability (its own assessment, quoted): {shown}{tail}; "
        f"{len(true_buckets)} of {assessed} assessed buckets are true for {symbol} in {release}."
    )


def safety_statement(profile: TargetProfile, release: str) -> str:
    """How many safety liabilities Open Targets records, with the explicit non-conclusion for zero."""
    count = len(profile.safety_liabilities)
    symbol = quoted(profile.symbol)
    if count == 0:
        return checked_statement(
            f"Open Targets {release} records no safety liability for {symbol}. An absent record "
            f"says nothing about the risk of {symbol}: it has not been assessed here."
        )
    sources = sorted({quoted(row.get("datasource") or "unknown") for row in profile.safety_liabilities})
    return checked_statement(
        f"Open Targets {release} records {count} safety liability entr{'y' if count == 1 else 'ies'} for "
        f"{symbol}, from {', '.join(sources[:5])}. Each is quoted from Open Targets and is not "
        "this agent's assessment."
    )
