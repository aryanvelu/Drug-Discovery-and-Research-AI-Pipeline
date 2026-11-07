"""Data models, refusals, licences and wording rules for agent 7's variant data (contract 15.0, 15.1).

Agent 7 writes evidence summaries only. ClinVar's classification is quoted and attributed; nothing in this
package assigns its own pathogenic/benign or ACMG label (owner's decision, 2026-11-03).
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EvidenceTier = Literal["literature", "database", "computational_prediction"]
Numbering = Literal["hgvs", "legacy_protein", "rsid", "genomic"]
Agreement = Literal["agree", "disagree", "single_source"]

DISCLAIMER = (
    "Research use only. Not for clinical or diagnostic use. ClinVar classifications are quoted from ClinVar, "
    "not made by this agent."
)

# --------------------------------------------------------------------------------------------- licences
# One place to switch resources off for a commercial deployment (owner's decision, contract 15).
# "terms not verified" means the research could not read the terms (research/01, "Not verified"), so the
# flag fails closed until the owner checks them.


class Licence(BaseModel):
    """Licence text and whether commercial use is allowed, for one data source or predictor."""

    model_config = ConfigDict(frozen=True)

    licence: str
    commercial_use_ok: bool


LICENCES: dict[str, Licence] = {
    "clingen": Licence(licence="ClinGen Allele Registry terms (not verified)", commercial_use_ok=False),
    "variantvalidator": Licence(licence="VariantValidator terms and conditions (not verified)", commercial_use_ok=False),
    "mutalyzer": Licence(licence="Mutalyzer terms (not verified)", commercial_use_ok=False),
    "clinvar": Licence(
        licence="ClinVar public data, attribution requested; not intended for direct diagnostic use",
        commercial_use_ok=True,
    ),
    "gnomad": Licence(licence="gnomAD primary data CC0 1.0, attribution requested", commercial_use_ok=True),
    "dbsnp": Licence(licence="NCBI dbSNP public data (terms not verified)", commercial_use_ok=False),
    "ensembl": Licence(licence="Ensembl REST / VEP terms (not verified)", commercial_use_ok=False),
    "alphamissense": Licence(licence="CC BY 4.0", commercial_use_ok=True),
    "spliceai": Licence(licence="CC BY-NC 4.0 / Illumina academic", commercial_use_ok=False),
    "cadd": Licence(licence="terms not verified", commercial_use_ok=False),
    "uniprot": Licence(licence="UniProt CC BY 4.0 (terms page not read)", commercial_use_ok=False),
    # research/01: the PDB archive policy page was read ([V]); the AFDB licence only from a page snippet.
    "pdb": Licence(licence="PDB archive CC0 1.0 (rcsb.org/pages/policies)", commercial_use_ok=True),
    "alphafold_db": Licence(licence="AlphaFold DB CC BY 4.0 (page snippet only, not verified)", commercial_use_ok=False),
}


def combined_licence(*sources: str) -> Licence:
    """The licences of several sources joined, commercial use allowed only if every one allows it."""
    parts = [LICENCES[name] for name in sources]
    text = "; ".join(f"{name}: {part.licence}" for name, part in zip(sources, parts, strict=True))
    return Licence(licence=text, commercial_use_ok=all(part.commercial_use_ok for part in parts))


# --------------------------------------------------------------------------------------------- wording
# Contract 12.7 regex plus the wave-5 additions (15.0). Applies to statements this package writes itself.
BANNED_WORDS_RE = re.compile(
    r"\b(prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*"
    r"|pathogenic|benign|causal|causes|regulates|damaging)\b",
    re.IGNORECASE,
)
# A database's own label quoted verbatim and attributed, e.g. ClinVar: "Pathogenic" or
# AlphaMissense: "likely_benign". Only these quoted spans are exempt from the banned-word check. Between the
# source name and the colon only a fixed label word may stand (ClinVar review status: "..."), never free
# text, so 'ClinVar says this is pathogenic: "Pathogenic"' still fails.
_ATTRIBUTED_QUOTE_RE = re.compile(
    r"\b(ClinVar|AlphaMissense|VEP|gnomAD|dbSNP|Ensembl|SpliceAI|CADD)\b"
    r"(?: (?:germline classification|classification|review status|class|consequence))?"
    r":\s*\"([^\"\n]*)\""
)


def banned_words(statement: str, allowed_labels: Mapping[str, Collection[str]] | None = None) -> list[str]:
    """Banned words in a statement, ignoring attributed verbatim database labels.

    With `allowed_labels` None (this package's own templates), every attributed quote is exempt. Given a mapping
    from source name to labels a tool actually returned (contract 15.12), a quoted span is exempt only if it equals
    one of that source's labels; any other quoted text is checked like the rest of the statement.
    """

    def exempt(match: re.Match[str]) -> str:
        if allowed_labels is None or match.group(2) in allowed_labels.get(match.group(1), ()):
            return " "
        return match.group(0)

    stripped = _ATTRIBUTED_QUOTE_RE.sub(exempt, statement)
    return sorted({match.group(0).lower() for match in BANNED_WORDS_RE.finditer(stripped)})


def masked_foreign(text: Any) -> str:
    """Upstream text (an error message, a provider warning) made safe to embed in one of our statements.

    Contract 17.8 (5.13): foreign text is not ours, so its banned words are replaced with "[...]" rather than
    failing our wording check; double quotes become single so it cannot open or close an attributed quote.
    Our own template text is still checked by `checked_statement`.
    """
    return BANNED_WORDS_RE.sub("[...]", str(text)).replace('"', "'")


def checked_statement(statement: str) -> str:
    """Return the statement unchanged, or raise ValueError if it uses a banned word outside a quote."""
    found = banned_words(statement)
    if found:
        raise ValueError(f"generated statement uses banned wording {found}: {statement!r}")
    return statement


# --------------------------------------------------------------------------------------------- models


class VariantQuery(BaseModel):
    """A variant as the user wrote it, plus which numbering it uses."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=200)
    gene: str | None = Field(default=None, min_length=1, max_length=64)
    numbering: Numbering = "hgvs"

    @model_validator(mode="after")
    def _legacy_needs_gene(self) -> VariantQuery:
        """A legacy protein name (N370S) means nothing without the gene it belongs to."""
        if not self.text.strip():
            raise ValueError("text must not be blank")
        if self.numbering == "legacy_protein" and not (self.gene or "").strip():
            raise ValueError("numbering='legacy_protein' needs gene (e.g. GBA1 for N370S)")
        return self


class NormalisedVariant(BaseModel):
    """One GRCh38 allele as two independent normalisers read it, with the IDs other sources use."""

    clingen_ca_id: str | None
    hgvs_g: str  # "" when the services disagree: no reading is handed on
    hgvs_c: str | None
    hgvs_p: str | None
    transcript: str | None  # MANE Select transcript, with its version
    gene_hgnc_id: str | None
    rsids: list[str]
    gnomad_id: str | None
    clinvar_variation_ids: list[str]
    agreement: Agreement
    services: list[str]
    warnings: list[str]


class ClinVarRecord(BaseModel):
    """One ClinVar variation record, its germline classification quoted verbatim."""

    variation_id: str
    accession: str
    title: str
    classification: str
    review_status: str
    stars: int = Field(ge=0, le=4)  # from the fixed table in clinvar.py, never guessed
    conflicting: bool
    conditions: list[str]
    last_evaluated: str | None
    submitter_count: int | None  # counted as distinct SCV submissions (esummary lists no submitter names)
    release: str


class AlleleCounts(BaseModel):
    """Allele count, number and frequency in one gnomAD sequencing set, with a Wilson 95% interval."""

    ac: int = Field(ge=0)
    an: int = Field(ge=0)
    af: float
    af_ci95: tuple[float, float]
    homozygotes: int | None


class AncestryAF(BaseModel):
    """Allele counts for one gnomAD genetic ancestry group in one sequencing set (exome or genome)."""

    group: str
    data_type: Literal["exome", "genome"]
    ac: int
    an: int
    af: float | None
    homozygotes: int | None


class PopulationFrequency(BaseModel):
    """gnomAD r4 frequencies for one variant: context, never grounds for exclusion."""

    gnomad_id: str
    dataset: str
    exome: AlleleCounts | None
    genome: AlleleCounts | None
    faf95_max: float | None
    ancestry: list[AncestryAF]
    filters: list[str]
    release: str
    warnings: list[str] = Field(default_factory=list)  # GraphQL errors returned alongside the data


class VepAnnotation(BaseModel):
    """Ensembl VEP consequence on the MANE Select transcript, plus predictor scores."""

    most_severe_consequence: str
    transcript: str
    consequence_terms: list[str]
    hgvs_p: str | None
    alphamissense: float | None
    alphamissense_class: str | None
    cadd_phred: float | None
    spliceai: dict[str, float] | None


# --------------------------------------------------------------------------------------------- refusals

RefusalStatus = Literal["unsupported", "numbering_mismatch", "invalid", "ambiguous", "disagree", "not_queryable"]


class VariantRefusal(Exception):
    """The variant cannot be handled as asked; `message` says why and what to do instead."""

    status: RefusalStatus = "invalid"

    def __init__(self, message: str, *, candidate_frames: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.candidate_frames = list(candidate_frames or [])


class UnsupportedVariant(VariantRefusal):
    """Repeat expansions, APOE haplotypes, structural and mitochondrial variants (not in v1)."""

    status: RefusalStatus = "unsupported"


class NumberingMismatch(VariantRefusal):
    """A legacy protein name whose wild-type residue is not at that position of UniProt canonical."""

    status: RefusalStatus = "numbering_mismatch"


class InvalidVariant(VariantRefusal):
    """Malformed text, the wrong build, or a description both normalisers rejected."""

    status: RefusalStatus = "invalid"


class AmbiguousVariant(VariantRefusal):
    """The input names several alleles (a multi-allelic rsid, several registered nucleotide changes)."""

    status: RefusalStatus = "ambiguous"


class VariantDisagreement(VariantRefusal):
    """The normalisers read different alleles: nothing downstream may use this variant."""

    status: RefusalStatus = "disagree"


class NotQueryable(VariantRefusal):
    """The variant lacks the identifier a source needs (e.g. no gnomAD-style id)."""

    status: RefusalStatus = "not_queryable"


def require_agreement(variant: NormalisedVariant) -> None:
    """Raise VariantDisagreement, naming both readings, unless the variant may be used downstream."""
    if variant.agreement == "disagree" or not variant.hgvs_g:
        readings = [w for w in variant.warnings if w.startswith("disagreement:")]
        detail = " ".join(readings) if readings else "the normalisers did not agree on one allele."
        raise VariantDisagreement(
            f"Refused: the normalisers read different alleles, so no source is queried. {detail}"
        )
