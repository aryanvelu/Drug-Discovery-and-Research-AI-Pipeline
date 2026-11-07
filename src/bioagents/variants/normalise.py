"""Variant normalisation with two-service agreement (contract 15.1).

Every variant is read by two independent services, ClinGen Allele Registry and VariantValidator, and
compared on its GRCh38 genomic HGVS. Same allele -> `agree`. Different -> Mutalyzer breaks the tie; still
different -> `disagree`, and every downstream function refuses it (`models.require_agreement`). One service
down -> `single_source` with a warning.

Response shapes verified live on 2026-11-03 (no secrets involved):

* ClinGen `GET https://reg.genome.network/allele?hgvs=NM_000484.4:c.2149G%3EA` -> `@id` .../CA127791,
  `genomicAlleles[]` with `referenceGenome` "GRCh38" and `hgvs` ["NC_000021.9:g.25891784C>T", ...],
  `transcriptAlleles[]` with `hgvs` and a `MANE` block (`maneStatus` "MANE Select", RefSeq/Ensembl
  nucleotide and protein HGVS), `externalRecords` with `ClinVarVariations[].variationId` (18088),
  `dbSNP[].rs` (63750264) and `gnomAD_4[].id` ("21-25891784-C-T"). A wrong reference answers HTTP 400 with
  `errorType` "IncorrectReferenceAllele". A protein HGVS (`ENSP00000357357.3:p.Asn409Ser`) returns
  `aminoAcidAlleles[].matchingRegisteredTranscripts[].hgvs` ("ENST00000368373.8:c.1226A>G").
* VariantValidator `GET /VariantValidator/variantvalidator/GRCh38/{hgvs}/mane_select` -> `flag`
  ("gene_variant", "intergenic" or "warning"), `metadata` (versions) and one record per transcript with
  `primary_assembly_loci.grch38.hgvs_genomic_description` and `.vcf`, `hgvs_transcript_variant`,
  `hgvs_predicted_protein_consequence.tlr`, `gene_ids.hgnc_id`, `annotations.mane_select`,
  `validation_warnings`. A wrong reference gives `flag` "warning" with "ReferenceMismatchError: ...".
* Mutalyzer `GET https://mutalyzer.nl/api/normalize/{hgvs}` -> `normalized_description`, plus
  `equivalent_descriptions.c[].description` ("NC_000021.9(NM_000484.4):c.2149G>A") for a genomic input.
  An error answers 4xx with `custom.errors[]` (e.g. ESEQUENCEMISMATCH).
  Tie-break form, verified live 2026-11-03 (piece 5.2): a bare `NM_000484.4:c.2149G>A` returns
  `equivalent_descriptions` = {} (no genomic form). `NC_000021.9(NM_000484.4):c.2149G>A` (fully
  percent-encoded, parentheses included, also works) returns `equivalent_descriptions.g` =
  [{"description": "NC_000021.9:g.25891784C>T"}]; likewise `NC_000001.11(NM_000157.4):c.1226A>G` ->
  `NC_000001.11:g.155235843T>C`. The wrong chromosome (`NC_000001.11(NM_000484.4):...`) and an Ensembl
  selector (`NC_000001.11(ENST00000368373.8):...`) answer 422 ENOSELECTORFOUND; a wrong reference base
  answers 422 ESEQUENCEMISMATCH. `NC_000021.9:g.25891784C>T` returns itself as `normalized_description`.
* Ensembl `GET /lookup/id/{ENSG}?expand=1&mane=1` lists the MANE Select transcript (ENST00000368373 v8,
  refseq_match NM_000157.4) and its `Translation` (ENSP00000357357 v3); `/sequence/id/{ENSP}?type=protein`
  (unversioned id; the versioned one answers 400) gives `seq`.
* HGNC `fetch/hgnc_id/{id}` -> `uniprot_ids`: MAPT ["P10636"], GBA1 ["P04062"], APOE ["P02649"].
* Isoform frames in `protein_site` (checked live 2026-11-04, UniProt release 2026_04):
  - MAPT's MANE Select is NOT 2N4R: Ensembl gives ENST00000262410.10 / ENSP00000262410.6, refseq_match
    NM_001377265.1, an 833-aa protein. It is byte-identical to none of P10636's named isoforms (-2 352 aa,
    -3 316, -4 381, -5 410, -6 383, -7 412, -8 441, -9 776; canonical 758). Both NM_005910.6:c.902C>T and
    NM_005910.5:c.902C>T normalise (agree, CA225444) to NM_001377265.1:c.2078C>T / NP_001364194.1:p.Pro693Leu,
    so no isoform is identical and the MANE-protein position is mapped directly (coordinator-approved
    extension): the 31-residue window around MANE P693 occurs exactly once in canonical P10636 (P618) and
    once in isoform P10636-8 (2N4R, P301).
  - CACNA1C's MANE protein ENSP00000382563.1 (NM_000719.7, 2138 aa) is byte-identical to Q13936-12 (canonical
    Q13936 is 2221 aa): NM_000719.7:c.1216G>A = p.(Gly406Arg) maps to canonical G406 by a unique 31-residue window.
  - GBA1 N409S and APP V717I keep the direct path (MANE protein identical to canonical P04062 / P05067).
* Legacy names through an isoform frame (coordinator-approved 2026-11-05; checked live, UniProt 2026_04): when
  canonical fails the guard, the name is read in the ONE named isoform holding the stated residue, mapped to the
  MANE protein by the same exact unique window rule, and the frame is stated (`LegacyFrame`). MAPT P301L is
  ambiguous under this rule: P10636-8 (2N4R) and P10636-5 (410 aa) both have P301, and the two readings land on
  MANE P693 and P724, so it refuses with both readings listed. GBA1 N370S (no isoform has N370; mature-protein
  frame N409 listed) and APOE C112R (no named isoforms; mature frame C130 listed) also refuse.
* Documented frames (contract 17.7, owner's decision 2026-11-05): when canonical fails and the gene is in
  `legacy_frames.LEGACY_FRAMES`, its documented frame is applied INSTEAD of the exact-isoform rule, with the
  same checks: an isoform frame (MAPT -> P10636-8, 2N4R) must hold the residue and reach the MANE protein by the
  exact unique window with the same MANE residue; a mature frame (GBA1 +39, APOE +18) must hold the residue at
  position + offset on canonical (and the offset must still equal UniProt's signal-peptide end), then canonical
  -> MANE (identical, or the exact window). Any failed check refuses with the table frame and every other
  candidate frame; the exact-isoform rule is never tried as a fallback for a listed gene.
  When canonical PASSES and the gene's documented frame also holds the residue (coordinator's decision
  2026-11-05), both readings are mapped to the MANE protein: different MANE positions, or a documented reading
  that cannot be placed, refuse as ambiguous with both readings and the frame's source; the same MANE position
  is accepted and stated. For GBA1/APOE (MANE identical to canonical) the two readings always differ by the
  offset, so such a name always refuses.
* The GRCh38 chromosome -> RefSeq accession table below was read from Ensembl
  `/info/assembly/homo_sapiens?synonyms=1` (GRCh38.p14) on 2026-11-03.

Every HGVS string is URL-encoded before it goes into a URL (`>` -> `%3E`): a raw `>` returned a non-JSON
body from Ensembl in the 2026-11-03 check (contract 15.0).
"""
from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel

from bioagents.config import Settings
from bioagents.genomics.cache import EUTILS_HOST, HGNC_HOST, GenomicsHTTPClient, HttpCache
from bioagents.genomics.ids import HGNC_BASE, GeneIdentity, resolve_gene_identity
from bioagents.llm.errors import LLMBadRequestError, LLMError
from bioagents.llm.retry import RetryPolicy
from bioagents.structure.numbering import NumberingCheck, check_residue_numbering
from bioagents.structure.sources import (
    THREE_TO_ONE,
    Protein,
    ResourceNotFound,
    StructureHttp,
    fetch_protein,
    split_accession,
)
from bioagents.variants.dbsnp import DBSNP_HOST, resolve_rsid
from bioagents.variants.legacy_frames import DocumentedFrame, documented_frame
from bioagents.variants.models import (
    AmbiguousVariant,
    InvalidVariant,
    NormalisedVariant,
    NotQueryable,
    NumberingMismatch,
    UnsupportedVariant,
    VariantQuery,
    masked_foreign,
    require_agreement,
)

logger = logging.getLogger(__name__)

CLINGEN_HOST = "reg.genome.network"
VARIANTVALIDATOR_HOST = "rest.variantvalidator.org"
MUTALYZER_HOST = "mutalyzer.nl"
GNOMAD_HOST = "gnomad.broadinstitute.org"
ENSEMBL_HOST = "rest.ensembl.org"
# Contract 15.1's hosts, plus HGNC: 15.0 requires gene identity to go through
# genomics.ids.resolve_gene_identity, which calls rest.genenames.org (reported as a deviation).
VARIANT_HOSTS: frozenset[str] = frozenset(
    {
        CLINGEN_HOST, VARIANTVALIDATOR_HOST, MUTALYZER_HOST, EUTILS_HOST, GNOMAD_HOST, ENSEMBL_HOST,
        DBSNP_HOST, HGNC_HOST,
    }
)

CLINGEN_ALLELE_URL = f"https://{CLINGEN_HOST}/allele"
VARIANTVALIDATOR_BASE = f"https://{VARIANTVALIDATOR_HOST}/VariantValidator/variantvalidator"
MUTALYZER_NORMALIZE_URL = f"https://{MUTALYZER_HOST}/api/normalize"
ENSEMBL_BASE = f"https://{ENSEMBL_HOST}"
BUILD = "GRCh38"

SERVICE_CLINGEN = "ClinGen Allele Registry"
SERVICE_VV = "VariantValidator"
SERVICE_MUTALYZER = "Mutalyzer"

# GRCh38 primary assembly chromosome -> RefSeq accession (Ensembl GRCh38.p14 synonyms, read 2026-11-03).
GRCH38_CHROMOSOMES: dict[str, str] = {
    "1": "NC_000001.11", "2": "NC_000002.12", "3": "NC_000003.12", "4": "NC_000004.12", "5": "NC_000005.10",
    "6": "NC_000006.12", "7": "NC_000007.14", "8": "NC_000008.11", "9": "NC_000009.12", "10": "NC_000010.11",
    "11": "NC_000011.10", "12": "NC_000012.12", "13": "NC_000013.11", "14": "NC_000014.9", "15": "NC_000015.10",
    "16": "NC_000016.10", "17": "NC_000017.11", "18": "NC_000018.10", "19": "NC_000019.10", "20": "NC_000020.11",
    "21": "NC_000021.9", "22": "NC_000022.11", "X": "NC_000023.11", "Y": "NC_000024.10",
}
GRCH38_ACCESSIONS: dict[str, str] = {acc: chrom for chrom, acc in GRCH38_CHROMOSOMES.items()}
MITOCHONDRIAL_ACCESSION = "NC_012920"

# The usual size boundary between a small indel and a structural variant. A definition of what this agent
# handles, not a tunable evidence threshold, so it is not in Settings.
STRUCTURAL_VARIANT_MIN_BP = 50

_HGVS_RE = re.compile(
    r"^(?P<ref>(?P<acc>(?:NC|NM|NR|NG)_[0-9]{6,9}|ENST[0-9]{11})(?P<ver>\.[0-9]{1,3})?)"
    r"(?:\((?P<sel>[A-Za-z0-9_.]+)\))?:(?P<kind>[a-z])\.(?P<desc>[A-Za-z0-9_+\-*>()\[\]?=]+)$"
)
_GENOMIC_RE = re.compile(
    r"^(?:chr)?(?P<chrom>[0-9]{1,2}|X|Y|M|MT)[-:_](?P<pos>[0-9]{1,9})[-:_](?P<ref>[ACGT]{1,200})[-:_/>]"
    r"(?P<alt>[ACGT]{1,200})$",
    re.IGNORECASE,
)
_AA3 = "Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val"
_LEGACY_RE = re.compile(
    rf"^(?:p\.)?\(?(?P<wt>{_AA3}|[ACDEFGHIKLMNPQRSTVWY])(?P<pos>[1-9][0-9]{{0,4}})"
    rf"(?P<mut>{_AA3}|Ter|[ACDEFGHIKLMNPQRSTVWY*])\)?$"
)
_LOOKS_LEGACY_RE = re.compile(r"^(?:p\.)?\(?[A-Z](?:[a-z]{2})?[0-9]{1,5}(?:[A-Z](?:[a-z]{2})?|\*)\)?$")
ONE_TO_THREE: dict[str, str] = {one: three.title() for three, one in THREE_TO_ONE.items() if three != "MSE"}

# ----------------------------------------------------------------------------- unsupported variant classes
_MITO_RE = re.compile(
    r"(?i)(\bm\.[0-9]|NC_012920|\bchr(?:M|MT)\b|^(?:chr)?MT?[-:_][0-9]|\bmitochondri|\bMT-[A-Z0-9]+\b)"
)
_REPEAT_RE = re.compile(
    r"(?i)(\brepeats?\b|\bexpan(?:sion|ded)\b|\bhexanucleotide\b|\bG4C2\b|GGGGCC|\bCAG\s*(?:n|[0-9]+|\[)|"
    r"\(CAG\)|\[[0-9]+\]|\bmicrosatellite\b)"
)
_APOE_HAPLOTYPE_RE = re.compile(
    r"(?i)(ε|\bhaplotype\b|\bapo\s*e\s*[-*]?\s*e?\s*[234]\b|(?<![A-Za-z0-9.])e\s*[234](?:\s*/\s*e?\s*[234])?(?![A-Za-z0-9]))"
)
_STRUCTURAL_RE = re.compile(
    r"(?i)(\bstructural\b|\bcopy[- ]?number\b|\bCNVs?\b|\btranslocation\b|\binversion\b|\btriplication\b|"
    r"\baneuploidy\b|\btrisomy\b|\bwhole[- ]gene\b|\bexons?\s*[0-9]*(?:-[0-9]+)?\s*(?:deletion|duplication)\b|"
    r"\b(?:deletion|duplication)\s+of\s+exons?\b|::|[0-9]inv\b|[0-9]con\b)"
)
_RANGE_RE = re.compile(r"\.(?P<start>-?[0-9]+)_(?P<end>-?[0-9]+)(?P<op>del|dup|ins|delins|inv)(?P<seq>[ACGTN]*)")
_INSERTED_SEQ_RE = re.compile(r"ins(?P<seq>[ACGTN]+)")


def _clip(text: str, limit: int = 300) -> str:
    """Shorten text from an external service before it reaches a message."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def unsupported_reason(query: VariantQuery) -> str | None:
    """Why this agent will not handle the variant in v1, or None when it may try."""
    return _unsupported_text_reason(query.text, query.gene)


def _refuse_unsupported_hgvs(hgvs: str) -> None:
    """Raise UnsupportedVariant if a derived HGVS (from a position, an rsID or ClinGen) is out of scope.

    The user's text is checked first, but a GRCh38 position or an rsID can still resolve to a >= 50 bp
    allele, so every HGVS is checked again before any normaliser sees it.
    """
    reason = _unsupported_text_reason(hgvs, None)
    if reason is not None:
        raise UnsupportedVariant(reason)


def _unsupported_text_reason(raw_text: str, raw_gene: str | None) -> str | None:
    """The unsupported-class check on any variant text (user input or a derived HGVS)."""
    text = raw_text.strip()
    gene = (raw_gene or "").strip().upper()
    if _MITO_RE.search(text) or gene.startswith("MT-"):
        return "Mitochondrial variants are not supported by this agent in v1 (GRCh38 nuclear chromosomes only)."
    if _REPEAT_RE.search(text) or (gene in {"C9ORF72", "HTT"} and re.search(r"(?i)CAG|GGGGCC|G4C2", text)):
        return (
            "Repeat expansions (for example the C9orf72 hexanucleotide repeat or the HTT CAG repeat) are not "
            "supported by this agent in v1: their size cannot be normalised as a single allele here."
        )
    if _APOE_HAPLOTYPE_RE.search(text) and (gene in {"", "APOE"} or "APO" in text.upper()):
        return (
            "APOE haplotypes (e2/e3/e4) are combinations of two variants (rs429358 and rs7412), not one allele, "
            "and are not supported by this agent in v1. Ask about each rsID separately."
        )
    if _STRUCTURAL_RE.search(text):
        return "Structural variants (copy number, inversions, translocations, exon-level events) are not supported in v1."
    for match in _RANGE_RE.finditer(text):
        span = abs(int(match.group("end")) - int(match.group("start"))) + 1
        if span >= STRUCTURAL_VARIANT_MIN_BP or len(match.group("seq")) >= STRUCTURAL_VARIANT_MIN_BP:
            return (
                f"Variants of {STRUCTURAL_VARIANT_MIN_BP} bp or more count as structural variants and are not "
                "supported by this agent in v1."
            )
    for match in _INSERTED_SEQ_RE.finditer(text):  # a single-position delins can still insert >= 50 bp
        if len(match.group("seq")) >= STRUCTURAL_VARIANT_MIN_BP:
            return (
                f"Variants of {STRUCTURAL_VARIANT_MIN_BP} bp or more count as structural variants and are not "
                "supported by this agent in v1."
            )
    return None


# ----------------------------------------------------------------------------- HTTP client factory


def variant_http_client(
    settings: Settings,
    cache: HttpCache | None = None,
    *,
    transport: Any | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GenomicsHTTPClient:
    """The shared genomics client restricted to agent 7's hosts (gnomAD has its own, see gnomad.py)."""
    key = settings.ncbi_api_key.get_secret_value() if settings.ncbi_api_key else None
    return GenomicsHTTPClient(
        cache,
        contact_email=settings.ncbi_email,
        ncbi_api_key=key,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        allowed_hosts=VARIANT_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


def encode_hgvs(hgvs: str) -> str:
    """An HGVS string made safe for a URL path segment (every reserved character escaped, `>` -> `%3E`)."""
    return quote(hgvs, safe="")


def _hgvs_query(hgvs: str) -> dict[str, str]:
    """An HGVS query parameter. httpx percent-encodes it (`:` -> `%3A`, `>` -> `%3E`, checked 2026-11-03).

    It must go through `params`, not into the URL by hand: the shared client always passes a params
    dict, and httpx then replaces any query string already written into the URL.
    """
    return {"hgvs": hgvs}


# ----------------------------------------------------------------------------- input parsing


def hgvs_from_genomic(text: str) -> str:
    """A VCF-style GRCh38 position ("21-25891784-C-T") as genomic HGVS on the RefSeq chromosome."""
    match = _GENOMIC_RE.fullmatch(text.strip())
    if match is None:
        raise InvalidVariant(
            "Genomic input must look like 21-25891784-C-T (GRCh38 chromosome, position, reference, alternate)."
        )
    chrom = match.group("chrom").upper()
    if chrom in {"M", "MT"}:
        raise UnsupportedVariant("Mitochondrial variants are not supported by this agent in v1.")
    accession = GRCH38_CHROMOSOMES.get(str(int(chrom)) if chrom.isdigit() else chrom)
    if accession is None:
        raise InvalidVariant(f"Unknown GRCh38 chromosome {chrom!r}.")
    pos, ref, alt = int(match.group("pos")), match.group("ref").upper(), match.group("alt").upper()
    if ref == alt:
        raise InvalidVariant("Reference and alternate alleles are the same: that is not a variant.")
    return f"{accession}:g.{_vcf_to_hgvs_g(pos, ref, alt)}"


def _vcf_to_hgvs_g(pos: int, ref: str, alt: str) -> str:
    """The g. description of a VCF-style allele (left anchor base dropped); normalisers shift it 3'."""
    if len(ref) == 1 and len(alt) == 1:
        return f"{pos}{ref}>{alt}"
    if len(alt) == 1 and ref[0] == alt:  # deletion after the anchor base
        start, end = pos + 1, pos + len(ref) - 1
        return f"{start}del" if start == end else f"{start}_{end}del"
    if len(ref) == 1 and alt[0] == ref:  # insertion after the anchor base
        return f"{pos}_{pos + 1}ins{alt[1:]}"
    end = pos + len(ref) - 1
    return f"{pos}delins{alt}" if end == pos else f"{pos}_{end}delins{alt}"


def check_hgvs(text: str) -> str:
    """The HGVS string if it is a versioned GRCh38 c./g./n. description; refuses anything else."""
    hgvs = text.strip()
    match = _HGVS_RE.fullmatch(hgvs)
    if match is None:
        if re.search(r":p\.", hgvs):
            raise InvalidVariant(
                "A protein HGVS cannot be traced to one genomic allele. Give the c. or g. description, or a "
                "legacy protein name with gene and numbering='legacy_protein'."
            )
        if _LOOKS_LEGACY_RE.fullmatch(hgvs):
            raise InvalidVariant(
                f"{hgvs!r} looks like a legacy protein name: pass gene and numbering='legacy_protein'."
            )
        raise InvalidVariant(
            "Not a supported HGVS description. Use a versioned RefSeq or Ensembl reference, e.g. "
            "NM_000484.4:c.2149G>A or NC_000021.9:g.25891784C>T."
        )
    if match.group("ver") is None:
        raise InvalidVariant(f"Give the reference sequence version (e.g. {match.group('acc')}.N): it decides the numbering.")
    if match.group("kind") not in {"c", "g", "n"}:
        raise InvalidVariant("Only c., g. and n. descriptions are accepted.")
    accession = match.group("ref")
    if accession.startswith("NC_"):
        if accession.startswith(MITOCHONDRIAL_ACCESSION):
            raise UnsupportedVariant("Mitochondrial variants are not supported by this agent in v1.")
        if accession not in GRCH38_ACCESSIONS:
            raise InvalidVariant(f"{accession} is not a GRCh38 chromosome accession: this agent works on GRCh38 only.")
    return hgvs


# ----------------------------------------------------------------------------- service readings


@dataclass
class _Reading:
    """What one normaliser said about the variant."""

    service: str
    hgvs_g: str | None = None  # GRCh38 genomic HGVS on the RefSeq chromosome: the comparison key
    descriptions: set[str] = field(default_factory=set)  # every equivalent description it listed
    hgvs_c: str | None = None  # MANE Select
    hgvs_p: str | None = None
    gene_hgnc_id: str | None = None
    gene_symbol: str | None = None
    ca_id: str | None = None
    rsids: list[str] = field(default_factory=list)
    gnomad_id: str | None = None
    clinvar_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rejected: str | None = None  # the service answered and said the description is wrong
    down: str | None = None  # the service could not be reached or answered something unusable


def _clingen_reading(http: GenomicsHTTPClient, hgvs: str) -> _Reading:
    """ClinGen Allele Registry's canonical allele for an HGVS description."""
    reading = _Reading(SERVICE_CLINGEN)
    try:
        doc = http.get_json(CLINGEN_ALLELE_URL, _hgvs_query(hgvs))
    except LLMBadRequestError as exc:
        reading.rejected = _clip(str(exc))
        return reading
    except (LLMError, ValueError) as exc:
        reading.down = f"{type(exc).__name__}: {_clip(str(exc))}"
        return reading
    if not isinstance(doc, dict) or doc.get("errorType"):
        reading.rejected = _clip(str(doc.get("message") or doc.get("errorType"))) if isinstance(doc, dict) else "unexpected body"
        return reading
    identifier = str(doc.get("@id") or "").rsplit("/", 1)[-1]
    reading.ca_id = identifier if re.fullmatch(r"CA[0-9]+", identifier) else None
    for allele in doc.get("genomicAlleles") or []:
        if not isinstance(allele, dict) or allele.get("referenceGenome") != BUILD:
            continue
        for text in allele.get("hgvs") or []:
            if isinstance(text, str) and text.split(":", 1)[0] in GRCH38_ACCESSIONS:
                reading.hgvs_g = text
                reading.descriptions.add(text)
        coords = allele.get("coordinates") or []
        if reading.hgvs_g and len(coords) == 1 and isinstance(coords[0], dict):
            ref, alt = coords[0].get("referenceAllele"), coords[0].get("allele")
            chrom = GRCH38_ACCESSIONS.get(reading.hgvs_g.split(":", 1)[0])
            if isinstance(ref, str) and isinstance(alt, str) and len(ref) == 1 and len(alt) == 1 and chrom:
                reading.gnomad_id = f"{chrom}-{coords[0].get('end')}-{ref}-{alt}"  # SNV only: no anchor base needed
    for allele in doc.get("transcriptAlleles") or []:
        if not isinstance(allele, dict):
            continue
        reading.descriptions.update(t for t in allele.get("hgvs") or [] if isinstance(t, str))
        mane = allele.get("MANE")
        if isinstance(mane, dict) and mane.get("maneStatus") == "MANE Select" and reading.hgvs_c is None:
            reading.hgvs_c = ((mane.get("nucleotide") or {}).get("RefSeq") or {}).get("hgvs")
            reading.hgvs_p = ((mane.get("protein") or {}).get("RefSeq") or {}).get("hgvs")
            reading.gene_symbol = allele.get("geneSymbol") if isinstance(allele.get("geneSymbol"), str) else None
    external = doc.get("externalRecords") if isinstance(doc.get("externalRecords"), dict) else {}
    reading.rsids = [f"rs{r['rs']}" for r in external.get("dbSNP") or [] if isinstance(r, dict) and r.get("rs")]
    reading.clinvar_ids = [
        str(r["variationId"]) for r in external.get("ClinVarVariations") or [] if isinstance(r, dict) and r.get("variationId")
    ]
    gnomad = [r.get("id") for r in external.get("gnomAD_4") or [] if isinstance(r, dict) and isinstance(r.get("id"), str)]
    if gnomad:
        reading.gnomad_id = gnomad[0]
    if reading.hgvs_g is None:
        reading.rejected = "ClinGen returned no GRCh38 genomic allele"
    return reading


def _vv_record(doc: dict[str, Any]) -> dict[str, Any] | None:
    """The MANE Select record of a VariantValidator answer, else its first record."""
    records = [v for k, v in doc.items() if k not in {"flag", "metadata"} and isinstance(v, dict)]
    for record in records:
        annotations = record.get("annotations")
        if isinstance(annotations, dict) and annotations.get("mane_select") is True:
            return record
    return records[0] if records else None


def _vv_reading(http: GenomicsHTTPClient, hgvs: str) -> _Reading:
    """VariantValidator's GRCh38 reading of an HGVS description, on the MANE Select transcript."""
    reading = _Reading(SERVICE_VV)
    try:
        doc = http.get_json(f"{VARIANTVALIDATOR_BASE}/{BUILD}/{encode_hgvs(hgvs)}/mane_select")
    except LLMBadRequestError as exc:
        reading.rejected = _clip(str(exc))
        return reading
    except (LLMError, ValueError) as exc:
        reading.down = f"{type(exc).__name__}: {_clip(str(exc))}"
        return reading
    record = _vv_record(doc) if isinstance(doc, dict) else None
    if record is None:
        reading.down = "VariantValidator returned no record"
        return reading
    warnings = [_clip(w, 200) for w in record.get("validation_warnings") or [] if isinstance(w, str)]
    if doc.get("flag") == "warning":
        reading.rejected = "; ".join(warnings[:3]) or "VariantValidator flagged the description"
        return reading
    loci = (record.get("primary_assembly_loci") or {}).get("grch38") or {}
    reading.hgvs_g = loci.get("hgvs_genomic_description") if isinstance(loci.get("hgvs_genomic_description"), str) else None
    vcf = loci.get("vcf") if isinstance(loci.get("vcf"), dict) else {}
    if all(isinstance(vcf.get(k), str) and vcf.get(k) for k in ("chr", "pos", "ref", "alt")):
        chrom = str(vcf["chr"]).removeprefix("chr")
        reading.gnomad_id = f"{chrom}-{vcf['pos']}-{vcf['ref']}-{vcf['alt']}"
        if abs(len(vcf["ref"]) - len(vcf["alt"])) >= STRUCTURAL_VARIANT_MIN_BP or len(vcf["alt"]) >= STRUCTURAL_VARIANT_MIN_BP:
            raise UnsupportedVariant(
                f"This allele spans {STRUCTURAL_VARIANT_MIN_BP} bp or more: structural variants are not supported in v1."
            )
    annotations = record.get("annotations") if isinstance(record.get("annotations"), dict) else {}
    transcript_variant = record.get("hgvs_transcript_variant")
    if isinstance(transcript_variant, str) and transcript_variant:
        reading.descriptions.add(transcript_variant)
        if annotations.get("mane_select") is True:
            reading.hgvs_c = transcript_variant
            tlr = (record.get("hgvs_predicted_protein_consequence") or {}).get("tlr")
            reading.hgvs_p = tlr if isinstance(tlr, str) and tlr else None
    refseqgene = record.get("hgvs_refseqgene_variant")
    if isinstance(refseqgene, str) and refseqgene:
        reading.descriptions.add(refseqgene)
    hgnc = (record.get("gene_ids") or {}).get("hgnc_id")
    reading.gene_hgnc_id = hgnc if isinstance(hgnc, str) and hgnc.startswith("HGNC:") else None
    reading.gene_symbol = record.get("gene_symbol") or None
    reading.warnings = [f"VariantValidator: {w}" for w in warnings[:5]]
    if reading.hgvs_g:
        reading.descriptions.add(reading.hgvs_g)
    else:
        reading.rejected = "VariantValidator returned no GRCh38 genomic description"
    return reading


def _mutalyzer_requests(hgvs: str, chromosomes: set[str]) -> list[str]:
    """The descriptions to send Mutalyzer so that its answer carries a GRCh38 genomic allele.

    Verified live 2026-11-03: a bare transcript input (`NM_000484.4:c.2149G>A`) returns no genomic form at
    all, while the same change with the chromosome as reference and the transcript as selector
    (`NC_000021.9(NM_000484.4):c.2149G>A`) lists `equivalent_descriptions.g[]` ("NC_000021.9:g.25891784C>T").
    A chromosome that does not carry the transcript, or an Ensembl selector, answers 422 ENOSELECTORFOUND, so
    Ensembl and RefSeqGene (NG_) inputs get no request and the tie stays a disagreement. A genomic input is
    sent as it is: its `normalized_description` is the normalised g. form.
    """
    match = _HGVS_RE.fullmatch(hgvs)
    if match is None:
        return []
    accession = match.group("ref")
    if accession in GRCH38_ACCESSIONS:  # already on a GRCh38 chromosome (with or without a selector)
        return [hgvs]
    if match.group("sel") is None and accession.startswith(("NM_", "NR_")):
        change = f"{match.group('kind')}.{match.group('desc')}"
        return [f"{chromosome}({accession}):{change}" for chromosome in sorted(chromosomes)]
    return []


def _genomic_alleles(doc: Any) -> set[str]:
    """The GRCh38 genomic descriptions in one Mutalyzer answer (normalised form and listed equivalents)."""
    if not isinstance(doc, dict):
        return set()
    candidates: list[Any] = [doc.get("normalized_description")]
    equivalents = doc.get("equivalent_descriptions")
    group = equivalents.get("g") if isinstance(equivalents, dict) else None
    candidates += [item.get("description") for item in group or [] if isinstance(item, dict)]
    return {
        text for text in candidates
        if isinstance(text, str) and ":g." in text and text.split(":", 1)[0] in GRCH38_ACCESSIONS
    }


def _mutalyzer_genomic(http: GenomicsHTTPClient, hgvs: str, chromosomes: set[str]) -> set[str]:
    """Every GRCh38 genomic allele Mutalyzer maps the input to; empty when it maps it to none."""
    found: set[str] = set()
    for description in _mutalyzer_requests(hgvs, chromosomes):
        try:
            doc = http.get_json(f"{MUTALYZER_NORMALIZE_URL}/{encode_hgvs(description)}")
        except (LLMError, ValueError) as exc:  # a 422 for the wrong chromosome is expected here
            logger.info("Mutalyzer did not map %s (%s)", _clip(description, 120), type(exc).__name__)
            continue
        found |= _genomic_alleles(doc)
    return found


# ----------------------------------------------------------------------------- agreement


def _single(reading: _Reading, other: _Reading, warnings: list[str]) -> NormalisedVariant:
    """A variant read by one service only, the other being unreachable."""
    warnings.append(
        f"single source: only {reading.service} answered ({other.service} unavailable: {other.down}); "
        "this reading is not cross-checked."
    )
    return _build(reading, None, "single_source", [reading.service], warnings)


def _build(
    primary: _Reading, secondary: _Reading | None, agreement: str, services: list[str], warnings: list[str]
) -> NormalisedVariant:
    """Assemble the variant from the agreed reading(s): IDs from ClinGen, MANE fields from VariantValidator."""
    readings = [r for r in (primary, secondary) if r is not None]
    clingen = next((r for r in readings if r.service == SERVICE_CLINGEN), None)
    vv = next((r for r in readings if r.service == SERVICE_VV), None)
    mane_source = vv if vv is not None and vv.hgvs_c else clingen
    hgvs_c = mane_source.hgvs_c if mane_source else None
    if vv is not None and clingen is not None and vv.hgvs_c and clingen.hgvs_c and vv.hgvs_c != clingen.hgvs_c:
        warnings.append(f"MANE c. differs: {SERVICE_VV} {vv.hgvs_c}, {SERVICE_CLINGEN} {clingen.hgvs_c}")
    transcript = hgvs_c.split(":", 1)[0] if hgvs_c else None
    if transcript is not None and not re.search(r"\.[0-9]+$", transcript):
        warnings.append(f"MANE transcript {transcript} came without a version and is not reported")
        transcript, hgvs_c = None, None
    if hgvs_c is None:
        warnings.append("no MANE Select transcript for this allele (intergenic, non-coding or not annotated)")
    gnomad_id = (clingen.gnomad_id if clingen and clingen.gnomad_id else None) or (vv.gnomad_id if vv else None)
    return NormalisedVariant(
        clingen_ca_id=clingen.ca_id if clingen else None,
        hgvs_g=str(primary.hgvs_g),
        hgvs_c=hgvs_c,
        hgvs_p=mane_source.hgvs_p if mane_source and hgvs_c else None,
        transcript=transcript,
        gene_hgnc_id=(vv.gene_hgnc_id if vv else None),
        rsids=list(clingen.rsids) if clingen else [],
        gnomad_id=gnomad_id,
        clinvar_variation_ids=list(clingen.clinvar_ids) if clingen else [],
        agreement=agreement,  # type: ignore[arg-type]
        services=services,
        warnings=warnings + [w for r in readings for w in r.warnings],
    )


def _describe(reading: _Reading) -> str:
    """One service's answer in words, for a warning or refusal."""
    if reading.hgvs_g:
        return f"reads {reading.hgvs_g}"
    if reading.rejected:
        return f"rejected it ({reading.rejected})"
    return f"was unavailable ({reading.down})"


def _disagree(clingen: _Reading, vv: _Reading, note: str, warnings: list[str], services: list[str]) -> NormalisedVariant:
    """The fail-closed result: both readings named, no allele handed on."""
    warnings.append(f"disagreement: {SERVICE_CLINGEN} {_describe(clingen)}; {SERVICE_VV} {_describe(vv)}; {note}.")
    return NormalisedVariant(
        clingen_ca_id=None, hgvs_g="", hgvs_c=None, hgvs_p=None, transcript=None, gene_hgnc_id=None,
        rsids=[], gnomad_id=None, clinvar_variation_ids=[], agreement="disagree", services=services,
        warnings=warnings,
    )


def _tie_break(
    http: GenomicsHTTPClient, hgvs: str, clingen: _Reading, vv: _Reading, warnings: list[str]
) -> NormalisedVariant:
    """Mutalyzer decides between two different readings; no clear winner means `disagree`.

    Mutalyzer is asked for the chromosomal mapping (see `_mutalyzer_requests`) and only GENOMIC alleles are
    compared: a side counts only if its GRCh38 g. description is one Mutalyzer maps the input to. Transcript
    descriptions are never compared, because every service echoes the input transcript HGVS.
    """
    services = [SERVICE_CLINGEN, SERVICE_VV, SERVICE_MUTALYZER]
    chromosomes = {
        r.hgvs_g.split(":", 1)[0] for r in (clingen, vv)
        if r.hgvs_g and r.hgvs_g.split(":", 1)[0] in GRCH38_ACCESSIONS
    }
    mutalyzer = _mutalyzer_genomic(http, hgvs, chromosomes)
    if not mutalyzer:
        return _disagree(clingen, vv, "Mutalyzer gave no GRCh38 genomic mapping to break the tie", warnings, services)
    sides = [r for r in (clingen, vv) if r.hgvs_g and r.hgvs_g in mutalyzer]
    if len(sides) != 1:
        return _disagree(clingen, vv, "Mutalyzer did not side with exactly one of them", warnings, services)
    winner = sides[0]
    loser = vv if winner is clingen else clingen
    warnings.append(
        f"tie-break: {SERVICE_MUTALYZER} agrees with {winner.service} ({winner.hgvs_g}); {loser.service} "
        f"{_describe(loser)}"
    )
    # Only the winner's reading is used: the loser's IDs belong to a different allele. Only the two services
    # that agreed are named.
    return _build(winner, None, "agree", [winner.service, SERVICE_MUTALYZER], warnings)


def _normalise_hgvs(http: GenomicsHTTPClient, hgvs: str, warnings: list[str]) -> NormalisedVariant:
    """Two-service normalisation of a checked HGVS string (contract 15.1)."""
    _refuse_unsupported_hgvs(hgvs)
    clingen = _clingen_reading(http, hgvs)
    vv = _vv_reading(http, hgvs)
    if clingen.down and vv.down:
        raise LLMError(f"both normalisers are unavailable: {clingen.down}; {vv.down}")
    if clingen.rejected and vv.rejected:
        raise InvalidVariant(
            f"Both normalisers rejected {hgvs!r}: {SERVICE_CLINGEN}: {clingen.rejected}. {SERVICE_VV}: {vv.rejected}"
        )
    if (clingen.down and vv.rejected) or (vv.down and clingen.rejected):
        raise InvalidVariant(
            f"{hgvs!r} could not be cross-checked: {SERVICE_CLINGEN} {_describe(clingen)}; {SERVICE_VV} {_describe(vv)}"
        )
    if clingen.down and vv.hgvs_g:
        return _single(vv, clingen, warnings)
    if vv.down and clingen.hgvs_g:
        return _single(clingen, vv, warnings)
    if clingen.hgvs_g and clingen.hgvs_g == vv.hgvs_g:
        return _build(clingen, vv, "agree", [SERVICE_CLINGEN, SERVICE_VV], warnings)
    return _tie_break(http, hgvs, clingen, vv, warnings)


# ----------------------------------------------------------------------------- gene and legacy protein


def _mane_translation(http: GenomicsHTTPClient, ensembl_gene: str) -> tuple[str, str, str | None]:
    """(MANE Select ENST.version, its ENSP.version, RefSeq match) for an Ensembl gene."""
    doc = http.get_json(f"{ENSEMBL_BASE}/lookup/id/{quote(ensembl_gene, safe='')}", {"expand": 1, "mane": 1})
    for transcript in (doc.get("Transcript") or []) if isinstance(doc, dict) else []:
        if not isinstance(transcript, dict):
            continue
        mane = [m for m in transcript.get("MANE") or [] if isinstance(m, dict) and m.get("type") == "MANE_Select"]
        translation = transcript.get("Translation")
        if mane and isinstance(translation, dict) and translation.get("id") and translation.get("version"):
            return (
                f"{transcript['id']}.{transcript['version']}",
                f"{translation['id']}.{translation['version']}",
                mane[0].get("refseq_match"),
            )
    raise InvalidVariant(f"Ensembl lists no protein-coding MANE Select transcript for {ensembl_gene}.")


def _uniprot_accession(http: GenomicsHTTPClient, identity: GeneIdentity) -> str:
    """The one UniProt accession HGNC records for the gene, as its canonical entry.

    HGNC is the authority for gene -> UniProt. Ensembl's xref for the MANE protein is not used: for MAPT
    the MANE protein is the 2N4R isoform and Ensembl links it to no Swiss-Prot entry (checked 2026-11-03).
    `GeneIdentity` does not carry the UniProt ids, so the HGNC record is read again by its stable id.
    """
    payload = http.get_json(f"{HGNC_BASE}/fetch/hgnc_id/{quote(identity.hgnc_id, safe='')}", accept="application/json")
    docs = ((payload.get("response") or {}).get("docs") or []) if isinstance(payload, dict) else []
    raw = docs[0].get("uniprot_ids") if len(docs) == 1 and isinstance(docs[0], dict) else None
    accessions: set[str] = set()
    for value in raw if isinstance(raw, list) else []:
        try:
            # Canonical entry on purpose: an isoform suffix is dropped, so the guard checks UniProt canonical.
            accessions.add(split_accession(str(value))[0])
        except ValueError:
            continue
    if len(accessions) != 1:
        raise InvalidVariant(
            f"HGNC records {len(accessions)} UniProt entries for {identity.symbol} ({identity.hgnc_id}); the "
            "canonical sequence for the numbering check is ambiguous."
        )
    return accessions.pop()


def _ensembl_protein_sequence(http: GenomicsHTTPClient, ensp: str) -> str:
    """The amino-acid sequence of an Ensembl protein (the endpoint takes the unversioned id)."""
    doc = http.get_json(f"{ENSEMBL_BASE}/sequence/id/{quote(ensp.split('.', 1)[0], safe='')}", {"type": "protein"})
    sequence = doc.get("seq") if isinstance(doc, dict) else None
    if not isinstance(sequence, str) or not sequence:
        raise InvalidVariant(f"Ensembl returned no sequence for {ensp}.")
    return sequence.strip().upper()


def _one_letter(residue: str) -> str:
    """One-letter code for a one- or three-letter residue ("Asn" -> "N", "Ter"/"*" -> "*")."""
    if residue in {"*", "Ter"}:
        return "*"
    return residue if len(residue) == 1 else THREE_TO_ONE[residue.upper()]


def _registered_transcript_allele(http: GenomicsHTTPClient, protein_hgvs: str) -> str | None:
    """The single registered nucleotide change ClinGen links to a protein change, or None if none."""
    try:
        doc = http.get_json(CLINGEN_ALLELE_URL, _hgvs_query(protein_hgvs))
    except LLMBadRequestError as exc:
        raise InvalidVariant(f"ClinGen rejected {protein_hgvs}: {_clip(str(exc))}") from None
    matches: list[str] = []
    for allele in (doc.get("aminoAcidAlleles") or []) if isinstance(doc, dict) else []:
        for item in allele.get("matchingRegisteredTranscripts") or [] if isinstance(allele, dict) else []:
            hgvs = item.get("hgvs") if isinstance(item, dict) else None
            if isinstance(hgvs, str) and hgvs not in matches:
                matches.append(hgvs)
    if len(matches) > 1:
        raise AmbiguousVariant(
            f"{protein_hgvs} can arise from several registered nucleotide changes ({', '.join(matches[:5])}"
            f"{', ...' if len(matches) > 5 else ''}); give the c. description you mean."
        )
    return matches[0] if matches else None


class LegacyFrame(BaseModel):
    """The numbering frame a legacy protein name was read in, and where its residue sits on the MANE protein.

    `frame` is "canonical" when UniProt canonical holds the stated wild type at that position, "isoform" when
    the name was read in a UniProt isoform, "mature" when it was read on the mature protein (canonical position
    = legacy position + `offset`). `convention` says why that frame: canonical passed, the gene's documented
    frame (contract 17.7, `legacy_frames.py`, with its `source`), or the only named isoform holding the residue.
    `mane_position` is the number used in the protein change handed to ClinGen; `canonical_position` is None
    when the window rule could not place it.
    """

    legacy_name: str
    frame: Literal["canonical", "isoform", "mature"]
    convention: Literal["uniprot_canonical", "documented_table", "unique_isoform"]
    frame_id: str  # the UniProt accession or isoform id whose numbering was used, e.g. P10636-8
    offset: int | None = None  # mature frames only: canonical position = legacy position + offset
    source: str  # where the frame comes from (the table entry's source for documented frames)
    wild_type: str  # one letter
    position: int  # as written in the legacy name
    mane_protein: str  # Ensembl ENSP.version of the MANE Select transcript
    mane_position: int
    canonical_id: str
    canonical_position: int | None
    sequence_version: int
    release: str
    mapping_detail: str
    statement: str  # e.g. "P301L read in isoform P10636-8 numbering; MANE protein position P693; canonical P618"


class LegacyNormalisedVariant(NormalisedVariant):
    """A normalised variant that started as a legacy protein name, with the numbering frame it was read in."""

    numbering_frame: LegacyFrame


def _legacy_protein(
    http: GenomicsHTTPClient, structure_http: StructureHttp, gene: str
) -> tuple[GeneIdentity, Protein] | None:
    """(gene identity, UniProt canonical) for a legacy name's gene, or None when HGNC lists no Ensembl gene."""
    identity = resolve_gene_identity(http, gene)
    if identity is None or not identity.ensembl_id:
        return None
    return identity, fetch_protein(structure_http, _uniprot_accession(http, identity))


def _canonical_frame(
    http: GenomicsHTTPClient, identity: GeneIdentity, protein: Protein, name: str, wild_type: str, position: int
) -> LegacyFrame:
    """Canonical holds the stated residue: the MANE protein must be identical to canonical to carry it over."""
    _transcript, ensp, _refseq = _mane_translation(http, str(identity.ensembl_id))
    if _ensembl_protein_sequence(http, ensp) != protein.sequence:
        raise InvalidVariant(
            f"The MANE Select protein {ensp} differs from UniProt canonical {protein.uniprot_id}, so the checked "
            "numbering cannot be carried over. Give the c. description instead."
        )
    return LegacyFrame(
        legacy_name=name, frame="canonical", convention="uniprot_canonical", frame_id=protein.uniprot_id,
        source=f"UniProt canonical {protein.uniprot_id} holds {wild_type}{position}", wild_type=wild_type,
        position=position,
        mane_protein=ensp, mane_position=position, canonical_id=protein.uniprot_id, canonical_position=position,
        sequence_version=protein.sequence_version, release=protein.release,
        mapping_detail=f"the MANE Select protein {ensp} is identical to UniProt canonical {protein.uniprot_id}, so "
        "the numbering is the same",
        statement=f"{name} read in UniProt canonical {protein.uniprot_id} numbering; MANE protein position "
        f"{wild_type}{position}; canonical {wild_type}{position}",
    )


def _isoform_frame_lines(isoforms: list[Protein], wild_type: str, position: int) -> list[str]:
    """One candidate-frame line per fetched isoform: the residue at `position`, or that it is out of range."""
    lines: list[str] = []
    for isoform in isoforms:
        size = len(isoform.sequence)
        if position > size:
            lines.append(f"isoform {isoform.uniprot_id} ({size} aa): position {position} is beyond its end")
            continue
        residue = isoform.sequence[position - 1]
        verdict = "matches" if residue == wild_type else f"no match, that position is {residue}"
        lines.append(f"isoform {isoform.uniprot_id} ({size} aa): position {position} is {residue} ({verdict})")
    return lines


def _ambiguous_frame_lines(
    matching: list[Protein], mane_sequence: str, mane_label: str, wild_type: str, position: int, flank: int
) -> list[str]:
    """What each of several matching isoform readings would mean on the MANE protein; shown, never used."""
    lines: list[str] = []
    for isoform in matching:
        mapped, how = _window_map(isoform.sequence, f"isoform {isoform.uniprot_id}", mane_sequence, mane_label,
                                  position, flank)
        reading = f"{wild_type}{position} would be MANE protein position {mapped}" if mapped is not None else how
        lines.append(f"isoform {isoform.uniprot_id} reading: {reading}")
    return lines


_GUARD_TAIL = (
    " Nothing was looked up for the variant itself. Use one of the candidate frames, or cite the paper's own "
    "numbering statement and give the variant in that numbering (or as a c. description)."
)


def _guard_head(canonical: Protein, check: NumberingCheck, name: str) -> str:
    """The first sentence of every legacy refusal: what canonical holds where the name expects its residue."""
    return (
        f"Numbering check failed: {canonical.uniprot_id} (canonical, sequence version {canonical.sequence_version}, "
        f"release {canonical.release}) has {check.found or 'no residue'} where {name} expects {check.expected}."
    )


def _fetched_isoforms(structure_http: StructureHttp, canonical: Protein) -> list[Protein] | None:
    """Every named UniProt isoform of canonical, or None when there are too many to compare."""
    # UniProt only: an empty MANE sequence makes _mane_isoform just fetch.
    try:
        _identical, _notes, fetched = _mane_isoform(structure_http, canonical, "")
    except NumberingMismatch:
        return None
    return fetched


def _canonical_position(
    source: Protein, label: str, canonical: Protein, wild_type: str, position: int, flank: int
) -> tuple[int | None, str]:
    """(canonical position, how) for an isoform position by the window rule; None unless canonical holds the residue."""
    mapped, detail = _window_map(source.sequence, label, canonical.sequence, f"canonical {canonical.uniprot_id}",
                                 position, flank)
    if mapped is not None and canonical.sequence[mapped - 1] != wild_type:
        return None, (f"{detail}, but canonical has {canonical.sequence[mapped - 1]} there, so no canonical "
                      "position is given")
    return mapped, detail


def _isoform_frame(
    http: GenomicsHTTPClient,
    structure_http: StructureHttp,
    identity: GeneIdentity,
    canonical: Protein,
    check: NumberingCheck,
    name: str,
    wild_type: str,
    position: int,
    flank: int | None = None,
) -> LegacyFrame:
    """Canonical failed the guard: read the name in the ONE named isoform holding the stated residue, or refuse.

    Used only for genes without a documented frame (contract 17.7). The isoform position is carried to the
    MANE protein by the exact, unique +-`flank` window rule (default ISOFORM_MAP_FLANK) and the MANE residue
    must equal the stated wild type. Zero or several matching isoforms, a non-unique window or a different MANE
    residue all refuse with every candidate frame. Nothing about the variant is looked up first.
    """
    flank = ISOFORM_MAP_FLANK if flank is None else flank
    head, tail = _guard_head(canonical, check, name), _GUARD_TAIL
    fetched = _fetched_isoforms(structure_http, canonical)
    if fetched is None:  # too many isoforms to compare: a unique match could not be shown
        raise NumberingMismatch(
            f"{head} UniProt names more than {MAX_ISOFORMS_COMPARED} isoforms for {canonical.uniprot_id}, so a "
            f"single isoform frame cannot be shown.{tail}",
            candidate_frames=check.candidate_frames,
        )
    # The "fetch the isoform" hints are answered by the residue lines now, so only the other frames are kept.
    frames = [f for f in check.candidate_frames if not f.startswith(("isoform ", "canonical "))]
    frames += _isoform_frame_lines(fetched, wild_type, position)
    matching = [iso for iso in fetched if position <= len(iso.sequence) and iso.sequence[position - 1] == wild_type]
    if not matching:
        raise NumberingMismatch(
            f"{head} No named UniProt isoform of {canonical.uniprot_id} has {wild_type} at position {position} "
            f"either.{tail}",
            candidate_frames=frames,
        )
    _transcript, ensp, _refseq = _mane_translation(http, str(identity.ensembl_id))
    mane_sequence = _ensembl_protein_sequence(http, ensp)
    mane_label = f"the MANE Select protein {ensp}"
    if len(matching) > 1:
        ids = ", ".join(iso.uniprot_id for iso in matching)
        raise NumberingMismatch(
            f"{head} {len(matching)} named UniProt isoforms have {wild_type}{position} ({ids}), so the numbering "
            f"frame is ambiguous and none is chosen.{tail}",
            candidate_frames=[*frames, *_ambiguous_frame_lines(matching, mane_sequence, mane_label, wild_type,
                                                               position, flank)],
        )
    isoform = matching[0]
    isoform_check = check_residue_numbering(isoform, wild_type, position, isoform=isoform.uniprot_id)
    if not isoform_check.ok:  # cannot happen after the residue match above; kept so the guard always runs
        raise NumberingMismatch(head + tail, candidate_frames=frames)
    label = f"isoform {isoform.uniprot_id}"
    mane_position, detail = _window_map(isoform.sequence, label, mane_sequence, mane_label, position, flank)
    if mane_position is None:
        raise NumberingMismatch(
            f"{head} Only {label} has {wild_type}{position}, but it could not be placed on {mane_label}: {detail}. "
            f"The MANE position is never guessed.{tail}",
            candidate_frames=frames,
        )
    if mane_sequence[mane_position - 1] != wild_type:
        raise NumberingMismatch(
            f"{head} {label} {wild_type}{position} maps to {mane_label} position {mane_position} ({detail}), but "
            f"the MANE protein has {mane_sequence[mane_position - 1]} there.{tail}",
            candidate_frames=frames,
        )
    canonical_position, canonical_detail = _canonical_position(isoform, label, canonical, wild_type, position, flank)
    in_canonical = f"{wild_type}{canonical_position}" if canonical_position is not None else "not placed"
    logger.info("legacy %s read in %s: MANE %s %d, canonical %s", name, isoform.uniprot_id, ensp, mane_position,
                in_canonical)
    return LegacyFrame(
        legacy_name=name, frame="isoform", convention="unique_isoform", frame_id=isoform.uniprot_id,
        source=f"the only named UniProt isoform of {canonical.uniprot_id} with {wild_type}{position} "
        "(not a documented frame)", wild_type=wild_type, position=position,
        mane_protein=ensp, mane_position=mane_position, canonical_id=canonical.uniprot_id,
        canonical_position=canonical_position, sequence_version=canonical.sequence_version, release=canonical.release,
        mapping_detail=f"canonical {canonical.uniprot_id} has {check.found or f'no residue at {position}'}; of "
        f"{len(fetched)} named isoforms only {isoform.uniprot_id} has {wild_type}{position}; {detail}; "
        f"canonical: {canonical_detail}",
        statement=f"{name} read in isoform {isoform.uniprot_id} numbering; MANE protein position "
        f"{wild_type}{mane_position}; canonical {in_canonical}",
    )


# ----------------------------------------------------------------------------- documented frames (contract 17.7)


def _documented_label(entry: DocumentedFrame) -> str:
    """How a documented frame is named in statements and candidate frames."""
    return f"the documented {entry.symbol} frame ({entry.description})"


def _documented_refusal(
    structure_http: StructureHttp,
    canonical: Protein,
    check: NumberingCheck,
    name: str,
    wild_type: str,
    position: int,
    why: str,
    documented_line: str,
) -> NumberingMismatch:
    """A refusal after the documented frame failed: the table frame, canonical, mature offsets and every isoform."""
    try:
        fetched = _fetched_isoforms(structure_http, canonical)
    except (LLMError, ValueError):  # an isoform UniProt did not serve (404, timeout, 5xx): the guard's own frames only
        fetched = None
    if fetched is None:
        frames = list(check.candidate_frames)
    else:
        frames = [f for f in check.candidate_frames if not f.startswith(("isoform ", "canonical "))]
        frames += _isoform_frame_lines(fetched, wild_type, position)
    why = why[:1].upper() + why[1:]  # `why` may open with the frame label ("the documented ...")
    return NumberingMismatch(
        f"{_guard_head(canonical, check, name)} {why} The documented frame is not applied.{_GUARD_TAIL}",
        candidate_frames=[documented_line, *frames],
    )


def _documented_isoform_frame(
    http: GenomicsHTTPClient,
    structure_http: StructureHttp,
    identity: GeneIdentity,
    canonical: Protein,
    check: NumberingCheck,
    entry: DocumentedFrame,
    name: str,
    wild_type: str,
    position: int,
    flank: int,
) -> LegacyFrame:
    """Read the name in the table's isoform: residue must match there, then the exact window to the MANE protein."""
    label = _documented_label(entry)

    def refuse(why: str, line: str) -> NumberingMismatch:
        return _documented_refusal(structure_http, canonical, check, name, wild_type, position, why, line)

    isoform_id = str(entry.isoform)
    if split_accession(isoform_id)[0] != canonical.uniprot_id:
        raise refuse(f"The table names {isoform_id}, which is not an isoform of {canonical.uniprot_id} (the "
                     "table needs review).", f"{label}: not an isoform of {canonical.uniprot_id}")
    try:
        isoform = fetch_protein(structure_http, isoform_id)
    except (LLMError, ValueError) as exc:  # fail closed on any fetch failure (contract 17.8, piece 5.13)
        logger.warning("documented isoform %s not fetched (%s)", isoform_id, type(exc).__name__)
        reason = ("UniProt HTTP 404" if isinstance(exc, ResourceNotFound)
                  else f"{type(exc).__name__}: {_clip(masked_foreign(exc), 200)}")
        raise refuse(f"UniProt did not serve {isoform_id} ({reason}), so the documented frame's isoform could not "
                     "be fetched and none is chosen.", f"{label}: the documented frame's isoform {isoform_id} could "
                     f"not be fetched ({reason})") from None
    iso_check = check_residue_numbering(isoform, wild_type, position, isoform=isoform.uniprot_id)
    if not iso_check.ok:
        found = iso_check.found or f"no residue at {position}"
        raise refuse(f"In {label} the position holds {found}, not {wild_type}{position}.",
                     f"{label}: {isoform.uniprot_id} ({len(isoform.sequence)} aa) has {found} (no match)")
    matched_line = f"{label}: {isoform.uniprot_id} position {position} is {wild_type} (matches)"
    _transcript, ensp, _refseq = _mane_translation(http, str(identity.ensembl_id))
    mane_sequence = _ensembl_protein_sequence(http, ensp)
    mane_label = f"the MANE Select protein {ensp}"
    iso_label = f"isoform {isoform.uniprot_id}"
    mane_position, detail = _window_map(isoform.sequence, iso_label, mane_sequence, mane_label, position, flank)
    if mane_position is None:
        raise refuse(f"{label} holds {wild_type}{position}, but it could not be placed on {mane_label}: {detail}. "
                     "The MANE position is never guessed.", matched_line)
    if mane_sequence[mane_position - 1] != wild_type:
        raise refuse(f"{label} {wild_type}{position} maps to {mane_label} position {mane_position} ({detail}), but "
                     f"the MANE protein has {mane_sequence[mane_position - 1]} there.", matched_line)
    canonical_position, canonical_detail = _canonical_position(
        isoform, iso_label, canonical, wild_type, position, flank)
    in_canonical = f"{wild_type}{canonical_position}" if canonical_position is not None else "not placed"
    logger.info("legacy %s read in the documented %s frame %s: MANE %s %d, canonical %s", name, entry.symbol,
                isoform.uniprot_id, ensp, mane_position, in_canonical)
    return LegacyFrame(
        legacy_name=name, frame="isoform", convention="documented_table", frame_id=isoform.uniprot_id,
        source=entry.source, wild_type=wild_type, position=position, mane_protein=ensp, mane_position=mane_position,
        canonical_id=canonical.uniprot_id, canonical_position=canonical_position,
        sequence_version=canonical.sequence_version, release=canonical.release,
        mapping_detail=f"canonical {canonical.uniprot_id} has {check.found or f'no residue at {position}'}; "
        f"{label} has {wild_type}{position}; {detail}; canonical: {canonical_detail}",
        statement=f"{name} read in {label}; MANE protein position {wild_type}{mane_position}; canonical "
        f"{in_canonical}",
    )


def _canonical_to_mane(
    http: GenomicsHTTPClient, identity: GeneIdentity, canonical: Protein, wild_type: str, position: int, flank: int
) -> tuple[str, int | None, str]:
    """(MANE ENSP, MANE position or None, how) for a checked canonical position: identical, or the exact window."""
    _transcript, ensp, _refseq = _mane_translation(http, str(identity.ensembl_id))
    mane_sequence = _ensembl_protein_sequence(http, ensp)
    mane_label = f"the MANE Select protein {ensp}"
    if mane_sequence == canonical.sequence:
        return ensp, position, (f"{mane_label} is identical to UniProt canonical {canonical.uniprot_id}, so the "
                                "numbering is the same")
    mapped, detail = _window_map(canonical.sequence, f"canonical {canonical.uniprot_id}", mane_sequence, mane_label,
                                 position, flank)
    if mapped is not None and mane_sequence[mapped - 1] != wild_type:
        return ensp, None, f"{detail}, but the MANE protein has {mane_sequence[mapped - 1]} there"
    return ensp, mapped, detail


def _documented_mature_frame(
    http: GenomicsHTTPClient,
    structure_http: StructureHttp,
    identity: GeneIdentity,
    canonical: Protein,
    check: NumberingCheck,
    entry: DocumentedFrame,
    name: str,
    wild_type: str,
    position: int,
    flank: int,
) -> LegacyFrame:
    """Read the name on the mature protein: position + offset on canonical must match, then canonical -> MANE."""
    label = _documented_label(entry)
    offset = int(entry.offset or 0)
    shifted = position + offset

    def refuse(why: str, line: str) -> NumberingMismatch:
        return _documented_refusal(structure_http, canonical, check, name, wild_type, position, why, line)

    if canonical.signal_peptide_end != offset:
        # The table's offset came from UniProt's signal peptide; if UniProt changed it, the table is stale.
        live = canonical.signal_peptide_end
        raise refuse(f"UniProt {canonical.uniprot_id} release {canonical.release} gives the signal peptide end as "
                     f"{live if live is not None else 'not stated'}, but the table's offset is {offset} (the table "
                     "needs review).", f"{label}: offset {offset} differs from UniProt's signal peptide end {live}")
    canonical_check = check_residue_numbering(canonical, wild_type, shifted)
    if not canonical_check.ok:
        found = canonical_check.found or f"no residue at {shifted}"
        raise refuse(f"{label} puts {wild_type}{position} at canonical position {shifted}, which has {found}.",
                     f"{label}: {canonical.uniprot_id} position {shifted} has {found} (no match)")
    matched_line = f"{label}: {canonical.uniprot_id} position {shifted} is {wild_type} (matches)"
    ensp, mane_position, detail = _canonical_to_mane(http, identity, canonical, wild_type, shifted, flank)
    if mane_position is None:
        raise refuse(f"{label} gives canonical {wild_type}{shifted}, but it could not be placed on the MANE Select "
                     f"protein {ensp}: {detail}. The MANE position is never guessed.", matched_line)
    logger.info("legacy %s read in the documented %s frame (+%d): MANE %s %d, canonical %d", name, entry.symbol,
                offset, ensp, mane_position, shifted)
    return LegacyFrame(
        legacy_name=name, frame="mature", convention="documented_table", frame_id=canonical.uniprot_id,
        offset=offset, source=entry.source, wild_type=wild_type, position=position, mane_protein=ensp,
        mane_position=mane_position, canonical_id=canonical.uniprot_id, canonical_position=shifted,
        sequence_version=canonical.sequence_version, release=canonical.release,
        mapping_detail=f"canonical {canonical.uniprot_id} has {check.found or f'no residue at {position}'}; "
        f"legacy {position} + {offset} = canonical {shifted}, which has {wild_type}; {detail}",
        statement=f"{name} read in {label}; legacy {position} + {offset} = canonical {shifted}; MANE protein "
        f"position {wild_type}{mane_position}; canonical {wild_type}{shifted}",
    )


def _documented_frame_reading(
    http: GenomicsHTTPClient,
    structure_http: StructureHttp,
    identity: GeneIdentity,
    canonical: Protein,
    check: NumberingCheck,
    entry: DocumentedFrame,
    name: str,
    wild_type: str,
    position: int,
    flank: int | None = None,
) -> LegacyFrame:
    """Canonical failed the guard and the gene has a documented frame: apply it with every check, or refuse."""
    flank = ISOFORM_MAP_FLANK if flank is None else flank
    reader = _documented_isoform_frame if entry.kind == "isoform" else _documented_mature_frame
    return reader(http, structure_http, identity, canonical, check, entry, name, wild_type, position, flank)


def _documented_holds_residue(
    structure_http: StructureHttp, canonical: Protein, entry: DocumentedFrame, wild_type: str, position: int
) -> bool | str:
    """Whether the gene's documented frame also has the stated wild type at the stated position (residue only).

    A string instead of a bool means "cannot check": the documented isoform could not be fetched, and the string
    says why (contract 17.8, piece 5.13). The caller fails closed on it.
    """
    if entry.kind == "mature":
        shifted = position + int(entry.offset or 0)
        return shifted <= len(canonical.sequence) and canonical.sequence[shifted - 1] == wild_type
    try:
        isoform = fetch_protein(structure_http, str(entry.isoform))
    except (LLMError, ValueError) as exc:  # fetch_protein's failures: HTTP errors (404 included), bad documents
        logger.warning("documented isoform %s not fetched (%s)", entry.isoform, type(exc).__name__)
        return f"{type(exc).__name__}: {_clip(masked_foreign(exc), 200)}"
    return position <= len(isoform.sequence) and isoform.sequence[position - 1] == wild_type


def _check_documented_alternative(
    http: GenomicsHTTPClient,
    structure_http: StructureHttp,
    identity: GeneIdentity,
    canonical: Protein,
    check: NumberingCheck,
    entry: DocumentedFrame,
    chosen: LegacyFrame,
    wild_type: str,
    position: int,
) -> str | None:
    """Canonical passed: if the documented frame also holds the residue, both readings must reach one MANE position.

    Coordinator's decision 2026-11-05: different MANE positions (or a documented reading that cannot be placed
    on the MANE protein) refuse as ambiguous with both readings listed; the same MANE position is accepted and
    stated (the returned warning). None when the documented frame does not hold the residue.
    """
    holds = _documented_holds_residue(structure_http, canonical, entry, wild_type, position)
    if holds is False:
        return None
    name = chosen.legacy_name
    canonical_line = (f"UniProt canonical reading: {canonical.uniprot_id} {wild_type}{position} -> MANE protein "
                      f"{chosen.mane_protein} position {wild_type}{chosen.mane_position}")
    if isinstance(holds, str):  # fail closed: an unchecked documented alternative cannot be ruled out
        raise NumberingMismatch(
            f"{name} holds {wild_type}{position} in UniProt canonical {canonical.uniprot_id}, but the isoform "
            f"{entry.isoform} of {_documented_label(entry)} could not be fetched ({holds}), so whether that frame "
            "also holds the residue cannot be checked; the documented alternative cannot be ruled out and none is "
            f"chosen.{_GUARD_TAIL}",
            candidate_frames=[
                canonical_line,
                f"{_documented_label(entry)} reading: not checked, its isoform {entry.isoform} could not be fetched "
                f"({holds}); source: {entry.source}",
            ],
        )
    try:
        documented = _documented_frame_reading(http, structure_http, identity, canonical, check, entry, name,
                                               wild_type, position)
    except NumberingMismatch as exc:
        detail = exc.candidate_frames[0] if exc.candidate_frames else "no detail"
        documented_line = (f"{_documented_label(entry)} reading: holds {wild_type}{position} but was not placed on "
                           f"the MANE protein ({_clip(detail, 200)}); source: {entry.source}")
        raise NumberingMismatch(
            f"{name} holds {wild_type}{position} both in UniProt canonical {canonical.uniprot_id} and in "
            f"{_documented_label(entry)}, and the documented reading could not be placed on the MANE protein, so "
            f"the two readings cannot be shown to agree and none is chosen.{_GUARD_TAIL}",
            candidate_frames=[canonical_line, documented_line],
        ) from None
    documented_line = (f"{_documented_label(entry)} reading: -> MANE protein {documented.mane_protein} position "
                       f"{wild_type}{documented.mane_position}; source: {entry.source}")
    same = (documented.mane_protein, documented.mane_position) == (chosen.mane_protein, chosen.mane_position)
    if not same:
        raise NumberingMismatch(
            f"{name} holds {wild_type}{position} both in UniProt canonical {canonical.uniprot_id} (MANE protein "
            f"position {wild_type}{chosen.mane_position}) and in {_documented_label(entry)} (MANE protein position "
            f"{wild_type}{documented.mane_position}), so the numbering frame is ambiguous and none is chosen."
            f"{_GUARD_TAIL}",
            candidate_frames=[canonical_line, documented_line],
        )
    logger.info("legacy %s: canonical and documented %s frame agree on MANE %d", name, entry.symbol,
                chosen.mane_position)
    return (f"{name} also holds in {_documented_label(entry)}, and both readings reach the same MANE protein "
            f"position {wild_type}{chosen.mane_position}")


def _normalise_legacy(
    http: GenomicsHTTPClient, query: VariantQuery, structure_http: StructureHttp | None, warnings: list[str]
) -> NormalisedVariant | None:
    """A legacy protein name: guard on canonical, else the documented frame, else exactly one isoform; one allele."""
    match = _LEGACY_RE.fullmatch(query.text.strip())
    if match is None:
        raise InvalidVariant("A legacy protein name must look like N370S, p.Asn370Ser or P301L.")
    if structure_http is None:
        raise InvalidVariant("Legacy protein names need UniProt access for the numbering check; none was configured.")
    wild_type, position, mutant = _one_letter(match.group("wt")), int(match.group("pos")), _one_letter(match.group("mut"))
    if mutant == wild_type:
        raise InvalidVariant("A synonymous protein change cannot be traced to one nucleotide change.")
    found = _legacy_protein(http, structure_http, str(query.gene))
    if found is None:
        return None
    identity, protein = found
    name = query.text.strip()
    entry = documented_frame(identity.hgnc_id)
    # The guard runs before anything about the variant itself is looked up (contract 15.1).
    check = check_residue_numbering(protein, wild_type, position)
    if check.ok:
        frame = _canonical_frame(http, identity, protein, name, wild_type, position)
        if entry is not None:
            agreed = _check_documented_alternative(http, structure_http, identity, protein, check, entry, frame,
                                                   wild_type, position)
            if agreed:
                warnings.append(agreed)
    elif entry is not None:
        frame = _documented_frame_reading(http, structure_http, identity, protein, check, entry, name, wild_type,
                                          position)
    else:
        frame = _isoform_frame(http, structure_http, identity, protein, check, name, wild_type, position)
    mutant3 = "Ter" if mutant == "*" else ONE_TO_THREE[mutant]
    protein_hgvs = f"{frame.mane_protein}:p.{ONE_TO_THREE[wild_type]}{frame.mane_position}{mutant3}"
    registered = _registered_transcript_allele(http, protein_hgvs)
    if registered is None:
        return None
    # VariantValidator's RefSeq mode rejects an Ensembl transcript (checked 2026-11-03), so both services are
    # given the RefSeq MANE description ClinGen lists for the registered allele, when it lists one.
    _refuse_unsupported_hgvs(registered)
    refseq = _clingen_reading(http, registered).hgvs_c
    described = refseq or registered
    warnings.append(f"numbering frame: {frame.statement} ({frame.mapping_detail})")
    if frame.convention == "documented_table":
        warnings.append(f"documented frame source: {frame.source}")
    warnings.append(
        f"legacy name {name!r}: numbering checked against UniProt {frame.frame_id} (sequence version "
        f"{protein.sequence_version}, release {protein.release}); traced through {protein_hgvs} to the "
        f"one registered nucleotide change {described} in {SERVICE_CLINGEN}. Other nucleotide changes giving "
        "the same protein change are not registered there."
    )
    variant = _normalise_hgvs(http, check_hgvs(described), warnings)
    if variant.agreement != "disagree" and variant.gene_hgnc_id and variant.gene_hgnc_id != identity.hgnc_id:
        raise InvalidVariant(
            f"The traced allele lies in {variant.gene_hgnc_id}, not in {identity.hgnc_id} ({identity.symbol})."
        )
    return LegacyNormalisedVariant(**variant.model_dump(), numbering_frame=frame)


def _check_named_gene(http: GenomicsHTTPClient, gene: str, variant: NormalisedVariant) -> None:
    """Warn when the user's gene is not the gene the normalised allele lies in."""
    if variant.agreement == "disagree":
        return
    try:
        identity: GeneIdentity | None = resolve_gene_identity(http, gene)
    except (LLMError, ValueError) as exc:
        variant.warnings.append(f"could not resolve the gene {gene!r} to check it ({type(exc).__name__})")
        return
    if identity is None:
        variant.warnings.append(f"the gene {gene!r} was not found in HGNC; it was not used")
    elif variant.gene_hgnc_id is None:
        # Never filled in from the user's word alone: only a normaliser may place the allele in a gene.
        variant.warnings.append(f"no normaliser named a gene, so {identity.symbol} ({identity.hgnc_id}) is unchecked")
    elif variant.gene_hgnc_id != identity.hgnc_id:
        variant.warnings.append(
            f"the allele lies in {variant.gene_hgnc_id}, not in {identity.symbol} ({identity.hgnc_id}) as given"
        )


# ----------------------------------------------------------------------------- protein site (piece 5.2)

_PROTEIN_CHANGE_RE = re.compile(rf"^p\.\(?(?P<wt>{_AA3})(?P<pos>[1-9][0-9]{{0,4}})(?P<rest>[^()]*)\)?$")


# Residues on each side of the site that must match canonical exactly (and only once) when an isoform position
# is carried over to canonical. A definition of what counts as an unambiguous mapping, not an evidence
# threshold; protein_site takes it as a keyword so it can be changed without editing this file.
ISOFORM_MAP_FLANK = 15
# Most UniProt isoforms compared with the MANE protein. More than this is refused rather than half-searched,
# because a match among the unread ones would make the one we found non-unique.
MAX_ISOFORMS_COMPARED = 40

SiteMapping = Literal["mane_identical_to_canonical", "isoform_flanking_window_exact", "mane_flanking_window_exact"]


class ProteinSite(BaseModel):
    """The UniProt canonical residue a variant's MANE Select protein change sits on, numbering checked.

    `uniprot_id` and `position` are always the CANONICAL frame, which structures and AlphaFold DB are indexed
    on. `mane_position` is the number in `hgvs_p`. When the MANE protein is a non-canonical UniProt isoform,
    `isoform_id` / `isoform_position` name it; when it is identical to no UniProt isoform, `mane_check` holds
    the guard in the MANE frame. `mapping` / `mapping_detail` say how the frames were related, and
    `isoform_positions` lists other UniProt isoforms where the same window occurs exactly once. A window match
    is an exact local sequence correspondence, not a statement that the frames share an exon.
    """

    uniprot_id: str  # canonical accession, e.g. P10636
    sequence_version: int
    release: str
    wild_type: str  # one letter
    position: int  # UniProt canonical numbering
    hgvs_p: str
    mane_protein: str  # Ensembl ENSP.version of the MANE Select transcript
    check: NumberingCheck  # the guard in the canonical frame, at `position`
    isoform_id: str | None = None  # e.g. P10636-8, the UniProt isoform identical to the MANE protein
    isoform_position: int | None = None  # the position in `hgvs_p`, numbered on that isoform
    isoform_check: NumberingCheck | None = None  # the guard in the isoform frame, at `isoform_position`
    mapping: SiteMapping = "mane_identical_to_canonical"
    mapping_detail: str = ""
    mane_position: int | None = None  # the position in `hgvs_p`, numbered on the MANE Select protein
    mane_check: NumberingCheck | None = None  # the guard in the MANE frame, when no UniProt isoform equals it
    isoform_positions: dict[str, int] = {}  # other UniProt isoform -> position, exact unique window match only


def protein_change(hgvs_p: str | None) -> tuple[str, int, str] | None:
    """(one-letter wild type, position, rest) of a protein HGVS such as "NP_000475.1:p.(Val717Ile)".

    None for "p.?", "p.0", "p.=" and anything that does not start at one standard residue.
    """
    if not hgvs_p or ":" not in hgvs_p:
        return None
    match = _PROTEIN_CHANGE_RE.fullmatch(hgvs_p.split(":", 1)[1].strip())
    if match is None:
        return None
    return _one_letter(match.group("wt")), int(match.group("pos")), match.group("rest")


def _mane_isoform(
    structure_http: StructureHttp, canonical: Protein, mane_sequence: str
) -> tuple[list[Protein], list[str], list[Protein]]:
    """(isoforms byte-identical to the MANE protein, one frame note per isoform, every isoform fetched)."""
    names = [iso for iso in canonical.isoforms if iso.upper() != canonical.uniprot_id.upper()]
    if len(names) > MAX_ISOFORMS_COMPARED:
        raise NumberingMismatch(
            f"UniProt {canonical.uniprot_id} names {len(names)} isoforms, more than the {MAX_ISOFORMS_COMPARED} "
            "this tool compares, so a unique match with the MANE protein cannot be shown. No structure was looked up.",
        )
    matches: list[Protein] = []
    notes: list[str] = []
    fetched: list[Protein] = []
    for name in names:
        isoform = fetch_protein(structure_http, name)
        fetched.append(isoform)
        same = isoform.sequence == mane_sequence
        notes.append(
            f"isoform {isoform.uniprot_id}: {len(isoform.sequence)} aa, "
            f"{'identical to' if same else 'not identical to'} the MANE protein ({len(mane_sequence)} aa)"
        )
        if same:
            matches.append(isoform)
    return matches, notes, fetched


def _occurrences(text: str, window: str) -> list[int]:
    """Every 0-based start of `window` in `text`, overlapping ones included."""
    starts: list[int] = []
    start = text.find(window)
    while start != -1:
        starts.append(start)
        start = text.find(window, start + 1)
    return starts


def _window_map(
    source: str, source_label: str, target: str, target_label: str, position: int, flank: int
) -> tuple[int | None, str]:
    """(target position, how) for a source position, from an exact and unique flanking-window match.

    The window is the residue plus `flank` residues each side, cut only where the source itself ends. It must
    occur exactly once in the target; anything else returns (None, why). Nothing is aligned with gaps or
    scored. A match says the local sequence is identical, not that the two frames share an exon.
    """
    if not 1 <= position <= len(source):
        return None, f"position {position} is outside {source_label} ({len(source)} aa)"
    start, end = max(0, position - 1 - flank), min(len(source), position + flank)
    window = source[start:end]
    if len(window) < flank + 1:
        return None, f"{source_label} is too short for a {flank}-residue flanking window"
    hits = _occurrences(target, window)
    where = f"the {len(window)}-residue window {start + 1}-{end} of {source_label} (+-{flank} around {position}"
    where += ", cut at the sequence end)" if len(window) < 2 * flank + 1 else ")"
    if len(hits) != 1:
        return None, f"{where} occurs {len(hits)} times in {target_label}, not exactly once"
    mapped = hits[0] + (position - start)
    return mapped, (
        f"{where} occurs exactly once in {target_label}, at {hits[0] + 1}-{hits[0] + len(window)}, so position "
        f"{position} corresponds to {target_label} position {mapped} by an exact local sequence match"
    )


def _isoform_positions(
    source: str, source_label: str, isoforms: list[Protein], wild_type: str, position: int, flank: int,
    skip: str | None = None,
) -> dict[str, int]:
    """Each UniProt isoform where the source window occurs exactly once and holds the same residue; never guessed."""
    found: dict[str, int] = {}
    for isoform in isoforms:
        if skip is not None and isoform.uniprot_id == skip:
            continue
        mapped, _detail = _window_map(source, source_label, isoform.sequence, f"isoform {isoform.uniprot_id}",
                                      position, flank)
        if mapped is not None and isoform.sequence[mapped - 1] == wild_type:
            found[isoform.uniprot_id] = mapped
    return found


def _canonical_from_window(
    source: str, source_label: str, canonical: Protein, variant: NormalisedVariant, wild_type: str,
    position: int, flank: int, frames: list[str],
) -> tuple[int, NumberingCheck, str]:
    """Carry a checked source position to canonical by the window rule, then run the canonical guard, or refuse."""
    mapped, detail = _window_map(source, source_label, canonical.sequence, f"canonical {canonical.uniprot_id}",
                                 position, flank)
    in_source = f"{wild_type}{position} in {source_label}"
    if mapped is None:
        raise NumberingMismatch(
            f"{in_source} could not be placed in canonical {canonical.uniprot_id}: {detail}. The canonical position "
            f"is never guessed, so {variant.hgvs_p} is not handed over. No structure was looked up.",
            candidate_frames=[f"{source_label}: position {position} is {wild_type} (matches)", *frames],
        )
    canonical_check = check_residue_numbering(canonical, wild_type, mapped)
    if not canonical_check.ok:
        raise NumberingMismatch(
            f"{in_source} maps to canonical {canonical.uniprot_id} position {mapped} ({detail}), but canonical has "
            f"{canonical_check.found or 'no residue'} there, not {wild_type}. No structure was looked up.",
            candidate_frames=canonical_check.candidate_frames,
        )
    return mapped, canonical_check, detail


def _mane_frame_check(ensp: str, mane_sequence: str, canonical: Protein, wild_type: str, position: int) -> NumberingCheck:
    """The numbering guard run on the MANE protein itself (held as a Protein labelled with its ENSP id)."""
    mane = Protein(uniprot_id=ensp, sequence=mane_sequence, sequence_version=canonical.sequence_version,
                   release=canonical.release)
    return check_residue_numbering(mane, wild_type, position)


def _isoform_site(
    structure_http: StructureHttp,
    canonical: Protein,
    variant: NormalisedVariant,
    ensp: str,
    mane_sequence: str,
    wild_type: str,
    position: int,
    canonical_as_given: NumberingCheck,
    flank: int,
) -> ProteinSite:
    """The MANE protein differs from canonical: go through the one identical UniProt isoform if there is one,
    else map the MANE-protein position itself; either way by the exact unique window rule, or refuse."""
    matches, notes, fetched = _mane_isoform(structure_http, canonical, mane_sequence)
    # The old "fetch the isoform" hints are answered by the notes now, so only the other frames are kept.
    frames = [f for f in canonical_as_given.candidate_frames if not f.startswith(("isoform ", "canonical "))]
    if len(matches) > 1:
        raise NumberingMismatch(
            f"The MANE Select protein {ensp} ({len(mane_sequence)} aa) is not identical to UniProt canonical "
            f"{canonical.uniprot_id}, and {len(matches)} UniProt isoforms are identical to it, so position {position} "
            f"of {variant.hgvs_p} is not handed over. No structure was looked up.",
            candidate_frames=[*frames, *notes],
        )
    if not matches:
        return _mane_window_site(canonical, variant, ensp, mane_sequence, wild_type, position, flank,
                                 [*frames, *notes], fetched)
    isoform = matches[0]
    isoform_check = check_residue_numbering(isoform, wild_type, position, isoform=isoform.uniprot_id)
    if not isoform_check.ok:
        raise NumberingMismatch(
            f"Numbering check failed: isoform {isoform.uniprot_id} (identical to the MANE Select protein {ensp}) has "
            f"{isoform_check.found or 'no residue'} where {variant.hgvs_p} expects {isoform_check.expected}. No "
            "structure was looked up.",
            candidate_frames=isoform_check.candidate_frames,
        )
    label = f"isoform {isoform.uniprot_id} (identical to the MANE Select protein {ensp})"
    mapped, canonical_check, detail = _canonical_from_window(
        isoform.sequence, label, canonical, variant, wild_type, position, flank, notes,
    )
    logger.info("isoform site %s %s%d -> canonical %s %d", isoform.uniprot_id, wild_type, position,
                canonical.uniprot_id, mapped)
    return ProteinSite(
        uniprot_id=canonical.uniprot_id, sequence_version=canonical.sequence_version, release=canonical.release,
        wild_type=wild_type, position=mapped, hgvs_p=str(variant.hgvs_p), mane_protein=ensp, check=canonical_check,
        isoform_id=isoform.uniprot_id, isoform_position=position, isoform_check=isoform_check,
        mapping="isoform_flanking_window_exact", mapping_detail=detail, mane_position=position,
        isoform_positions=_isoform_positions(isoform.sequence, label, fetched, wild_type, position, flank,
                                             skip=isoform.uniprot_id),
    )


def _mane_window_site(
    canonical: Protein,
    variant: NormalisedVariant,
    ensp: str,
    mane_sequence: str,
    wild_type: str,
    position: int,
    flank: int,
    frames: list[str],
    isoforms: list[Protein],
) -> ProteinSite:
    """No UniProt isoform equals the MANE protein: guard the MANE frame, then map it straight to canonical."""
    mane_check = _mane_frame_check(ensp, mane_sequence, canonical, wild_type, position)
    if not mane_check.ok:
        raise NumberingMismatch(
            f"Numbering check failed: the MANE Select protein {ensp} has {mane_check.found or 'no residue'} where "
            f"{variant.hgvs_p} expects {mane_check.expected}. No structure was looked up.",
            candidate_frames=frames,
        )
    label = f"the MANE Select protein {ensp} (identical to no UniProt isoform)"
    mapped, canonical_check, detail = _canonical_from_window(
        mane_sequence, label, canonical, variant, wild_type, position, flank, frames,
    )
    logger.info("MANE site %s %s%d -> canonical %s %d", ensp, wild_type, position, canonical.uniprot_id, mapped)
    return ProteinSite(
        uniprot_id=canonical.uniprot_id, sequence_version=canonical.sequence_version, release=canonical.release,
        wild_type=wild_type, position=mapped, hgvs_p=str(variant.hgvs_p), mane_protein=ensp, check=canonical_check,
        mapping="mane_flanking_window_exact", mapping_detail=detail, mane_position=position, mane_check=mane_check,
        isoform_positions=_isoform_positions(mane_sequence, label, isoforms, wild_type, position, flank),
    )


def protein_site(
    http: GenomicsHTTPClient,
    structure_http: StructureHttp,
    variant: NormalisedVariant,
    *,
    flank: int = ISOFORM_MAP_FLANK,
) -> ProteinSite:
    """Carry a normalised variant's MANE protein position over to UniProt canonical, or refuse.

    When the MANE Select protein is identical to UniProt canonical the numbering is the same and
    `check_residue_numbering` must pass at that position. Otherwise the one named UniProt isoform that is
    byte-identical to the MANE protein is found, the guard runs in that isoform's frame, and the position is
    carried to canonical by an exact, unique +-`flank` window match; canonical must then hold the same
    wild-type residue. When no UniProt isoform equals the MANE protein (MAPT), the guard runs on the MANE
    protein itself and its position is carried to canonical by the same window rule. Other UniProt isoforms
    where the window occurs exactly once are listed. Several identical isoforms, a non-unique window or a
    different residue all refuse with candidate frames: no position is ever guessed.
    """
    if isinstance(flank, bool) or not isinstance(flank, int) or flank < 1:
        raise ValueError("flank must be an integer >= 1")
    require_agreement(variant)
    change = protein_change(variant.hgvs_p)
    if change is None:
        raise NotQueryable("The variant has no single-residue protein change on MANE Select; nothing to hand over.")
    wild_type, position, _rest = change
    if not variant.gene_hgnc_id:
        raise NotQueryable("No normaliser placed the allele in a gene, so no UniProt entry can be chosen.")
    identity = resolve_gene_identity(http, variant.gene_hgnc_id)
    if identity is None or not identity.ensembl_id:
        raise NotQueryable(f"{variant.gene_hgnc_id} has no Ensembl gene in HGNC; the MANE protein cannot be read.")
    protein = fetch_protein(structure_http, _uniprot_accession(http, identity))
    _transcript, ensp, refseq = _mane_translation(http, identity.ensembl_id)
    if not refseq or not variant.transcript:
        raise NotQueryable(
            f"Ensembl's MANE Select refseq_match ({refseq or 'none given'}) cannot be compared with the transcript "
            f"the normalisers used ({variant.transcript or 'none given'}); the protein position is not handed over."
        )
    if refseq != variant.transcript:
        raise InvalidVariant(
            f"Ensembl's MANE Select ({refseq}) is not the transcript the normalisers used ({variant.transcript}); "
            "the protein position is not handed over."
        )
    check = check_residue_numbering(protein, wild_type, position)
    mane_sequence = _ensembl_protein_sequence(http, ensp)
    if mane_sequence != protein.sequence:
        # Even a matching residue at `position` of canonical may be coincidence: the two number differently.
        return _isoform_site(structure_http, protein, variant, ensp, mane_sequence, wild_type, position, check, flank)
    if not check.ok:
        raise NumberingMismatch(
            f"Numbering check failed: {protein.uniprot_id} has {check.found or 'no residue'} where {variant.hgvs_p} "
            f"expects {check.expected}. No structure was looked up.",
            candidate_frames=check.candidate_frames,
        )
    return ProteinSite(
        uniprot_id=protein.uniprot_id, sequence_version=protein.sequence_version, release=protein.release,
        wild_type=wild_type, position=position, hgvs_p=str(variant.hgvs_p), mane_protein=ensp, check=check,
        mapping="mane_identical_to_canonical", mane_position=position,
        mapping_detail=f"the MANE Select protein {ensp} is identical to UniProt canonical {protein.uniprot_id}, so "
        "the numbering is the same",
    )


# ----------------------------------------------------------------------------- entry point


def normalise_variant(
    http: GenomicsHTTPClient, query: VariantQuery, *, structure_http: StructureHttp | None = None
) -> NormalisedVariant | None:
    """Normalise a variant to one GRCh38 allele read by two services, or refuse.

    Returns None when the variant is not found (an rsID dbSNP does not hold, a gene HGNC does not know, a
    protein change with no registered nucleotide change). Raises a `VariantRefusal` subclass for unsupported
    classes, a numbering mismatch (with candidate frames), invalid or ambiguous input. A `disagree` result is
    returned, not raised, so the caller can show both readings; nothing downstream will use it.
    """
    reason = unsupported_reason(query)
    if reason is not None:
        raise UnsupportedVariant(reason)
    warnings: list[str] = []
    if query.numbering == "legacy_protein":
        return _normalise_legacy(http, query, structure_http, warnings)
    if query.numbering == "rsid":
        resolved = resolve_rsid(http, query.text.strip())
        if resolved is None:
            return None
        current, alleles, build = resolved
        if current.lower() != query.text.strip().lower():
            warnings.append(f"{query.text.strip()} was merged into {current} in dbSNP")
        if len(alleles) != 1:
            raise AmbiguousVariant(
                f"{current} names {len(alleles)} alleles on GRCh38 ({', '.join(alleles[:6])}"
                f"{', ...' if len(alleles) > 6 else ''}); give the HGVS of the one you mean."
            )
        warnings.append(f"{current} resolved through dbSNP build {build} to {alleles[0]}")
        hgvs = check_hgvs(alleles[0])
    elif query.numbering == "genomic":
        hgvs = hgvs_from_genomic(query.text)
    else:
        hgvs = check_hgvs(query.text)
    variant = _normalise_hgvs(http, hgvs, warnings)
    if query.gene:
        _check_named_gene(http, query.gene, variant)
    if query.numbering == "rsid" and variant.agreement != "disagree" and current not in variant.rsids:
        variant.rsids.append(current)
    return variant
