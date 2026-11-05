"""Map a normalised variant onto every Ensembl transcript of its gene and join with GTEx isoform usage
(contract 17.3, piece 5.9).

VEP on ALL transcripts, verified live 2026-11-05 (rule 10): `GET https://rest.ensembl.org/vep/human/hgvs/
NC_000021.9%3Ag.25891784C%3ET?hgvs=1&numbers=1&canonical=1&mane=1` (APP V717I) returned 41
`transcript_consequences`, all with `gene_id` ENSG00000142192, one per overlapping APP transcript: 31 missense
(MANE ENST00000346798, `exon` "17/18", `hgvsc` "ENST00000346798.8:c.2149G>A", `hgvsp`
"ENSP00000284981.4:p.Val717Ile", `cdna_start` 2299, `cds_start` 2149, `protein_start` 717), 4 intron_variant
(`intron` "16/16", no `exon`), 4 non_coding_transcript_exon_variant and 2 "3_prime_UTR_variant" +
"NMD_transcript_variant". VEP REST reports every overlapping Ensembl transcript unless a filtering option
(`pick`, `pick_allele`, `per_gene`, `most_severe`, `summary`, ...) is sent; none is sent here. `mane=1` and
`canonical=1` only ADD flags (`mane_select`, `canonical`) and filter nothing; `numbers=1` adds `exon`/`intron`
("n/total"). Predictor scores (AlphaMissense, CADD, SpliceAI) are deliberately NOT requested: they are agent 7's
job (`variants.vep`), with their own licences.

VEP lists only transcripts the variant overlaps or lies within 5 kb of, so the full transcript list comes from
the Ensembl gene lookup (`regions.list_transcripts`, same server and release) and a transcript VEP does not
report is "outside" (the variant does not fall in it).

Definitions (stated in every result):

* `hit` = the variant falls in an exon of the transcript (VEP gives an `exon` number) or at its canonical splice
  donor / acceptor site (`splice_donor_variant`, `splice_acceptor_variant`, the intronic +/-1-2 positions that
  define the mature RNA). Intronic, upstream and downstream positions are not hits.
* GTEx isoforms are matched to Ensembl transcripts by stable id (GTEx v10 is GENCODE v39, older than the live
  Ensembl release, so versions often differ and newer transcripts are not in GTEx). A GTEx isoform with no
  current Ensembl transcript is "unmatched", never counted as hit or not hit. Each matched row carries
  `version_differs` (GTEx version vs current Ensembl version; None when either has no version): a different
  version can be a different exon model, so the hit computed on the current model may not hold for the structure
  GTEx measured.
* Per tissue, `hit_fraction` = the summed GTEx isoform fractions (ratios of medians) of isoforms the variant hits;
  `not_hit_fraction` likewise for isoforms it does not hit; `unmatched_fraction` for unmatched ones. These sums are
  our computation (tier computational_prediction). "Mainly uses" a set of isoforms is decided by the tissue's
  dominant isoform (a GTEx fact), so no threshold is involved.
* `dominant_hit` is stated only when the dominant isoform's GTEx version equals the current Ensembl version.
  When the versions differ (or cannot be compared) it is None, `dominant_version_differs` says so and `note`
  states it plainly: no hit is ever claimed across a version change.
"""
from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.transcripts.isoforms import IsoformUsage
from bioagents.transcripts.models import Transcript
from bioagents.variants.normalise import ENSEMBL_BASE, encode_hgvs

logger = logging.getLogger(__name__)

# No filtering option is sent, so every overlapping transcript is reported (see the module docstring).
VEP_ALL_TRANSCRIPTS_OPTIONS: dict[str, int] = {"hgvs": 1, "numbers": 1, "canonical": 1, "mane": 1}
JSON_ACCEPT = "application/json"

CODING_TERMS = frozenset({
    "missense_variant", "synonymous_variant", "stop_gained", "stop_lost", "start_lost", "start_retained_variant",
    "stop_retained_variant", "frameshift_variant", "inframe_insertion", "inframe_deletion",
    "protein_altering_variant", "coding_sequence_variant", "incomplete_terminal_codon_variant",
})
SPLICE_SITE_TERMS = frozenset({"splice_donor_variant", "splice_acceptor_variant"})
HIT_LOCATIONS = frozenset({"cds", "utr5", "utr3", "noncoding_exon", "exon", "splice_site"})

Location = Literal[
    "cds", "utr5", "utr3", "noncoding_exon", "exon", "splice_site", "intron", "upstream", "downstream",
    "outside", "other",
]
ProteinChange = Literal["changed", "unchanged", "none"]


class IsoformHit(BaseModel):
    """Where the variant falls in one Ensembl transcript of the gene (VEP consequence, tier database)."""

    transcript_id: str  # versioned
    biotype: str
    is_mane_select: bool
    is_canonical: bool
    reported_by_vep: bool
    hit: bool
    location: Location
    consequence_terms: list[str] = []
    exon: str | None = None
    intron: str | None = None
    hgvsc: str | None = None
    hgvsp: str | None = None
    protein_change: ProteinChange = "none"
    cdna_position: int | None = None
    cds_position: int | None = None
    protein_position: int | None = None
    gtex_transcript_id: str | None = None  # the GTEx isoform with the same stable id, when GTEx lists one
    version_differs: bool | None = None  # GTEx version != current Ensembl version; None: no GTEx id or no version


class TissueUse(BaseModel):
    """How one GTEx tissue splits its expression of the gene between isoforms the variant hits and the rest."""

    tissue: str
    brain: bool
    total_median_tpm: float
    dominant: str | None
    dominant_fraction: float | None
    dominant_hit: bool | None  # None: no dominant isoform, no current Ensembl transcript, or a version change
    hit_fraction: float | None
    not_hit_fraction: float | None
    unmatched_fraction: float | None
    dominant_version_differs: bool | None = None  # None: no matched dominant isoform, or a version is missing
    note: str | None = None


class VariantIsoformMap(BaseModel):
    """Per-isoform hits plus the tissue join; `other_genes` names genes VEP also reported at this position."""

    vep_assembly: str | None
    vep_most_severe: str | None
    isoforms: list[IsoformHit]
    other_genes: list[str]
    vep_only_transcripts: list[str]  # VEP rows for this gene that the gene lookup did not list
    tissues: list[TissueUse]
    gtex_unmatched_isoforms: list[str]


def vep_all_transcripts(http: GenomicsHTTPClient, hgvs_g: str) -> dict[str, Any] | None:
    """VEP's answer for one GRCh38 genomic HGVS on every overlapping transcript; None when VEP returns nothing."""
    if not hgvs_g:
        raise ValueError("no GRCh38 genomic HGVS to send to VEP")
    payload = http.get_json(
        f"{ENSEMBL_BASE}/vep/human/hgvs/{encode_hgvs(hgvs_g)}", VEP_ALL_TRANSCRIPTS_OPTIONS, accept=JSON_ACCEPT
    )
    if not isinstance(payload, list) or not payload:
        return None
    if not isinstance(payload[0], dict):
        raise ValueError("VEP answered with an unexpected shape (not a list of result objects)")
    return payload[0]


def classify_location(terms: list[str], exon: str | None, intron: str | None) -> tuple[Location, bool]:
    """(location, hit) of one VEP consequence from its terms and exon/intron numbers."""
    term_set = set(terms)
    if exon:
        if term_set & CODING_TERMS:
            location: Location = "cds"
        elif "5_prime_UTR_variant" in term_set:
            location = "utr5"
        elif "3_prime_UTR_variant" in term_set:
            location = "utr3"
        elif "non_coding_transcript_exon_variant" in term_set:
            location = "noncoding_exon"
        else:
            location = "exon"
    elif term_set & SPLICE_SITE_TERMS:
        location = "splice_site"
    elif intron or "intron_variant" in term_set:
        location = "intron"
    elif "upstream_gene_variant" in term_set:
        location = "upstream"
    elif "downstream_gene_variant" in term_set:
        location = "downstream"
    else:
        location = "other"
    return location, location in HIT_LOCATIONS


def _int(value: Any) -> int | None:
    """An integer field, else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _protein_change(hgvsp: str | None) -> ProteinChange:
    """`unchanged` for a synonymous HGVS (VEP may write "=" as %3D), `changed` for any other, `none` without one."""
    if not hgvsp:
        return "none"
    return "unchanged" if hgvsp.replace("%3D", "=").endswith("=") else "changed"


def _versioned_id(consequence: dict[str, Any]) -> str:
    """The transcript id with version, from `hgvsc` when VEP gives one."""
    hgvsc = consequence.get("hgvsc")
    if isinstance(hgvsc, str) and ":" in hgvsc:
        return hgvsc.split(":", 1)[0]
    return str(consequence.get("transcript_id") or "")


def _version(transcript_id: str | None) -> str | None:
    """The version part of a versioned transcript id, else None."""
    if not transcript_id or "." not in transcript_id:
        return None
    return transcript_id.split(".", 1)[1] or None


def versions_differ(current_id: str, gtex_id: str | None) -> bool | None:
    """Whether GTEx's version of a transcript differs from the current Ensembl one; None when either is unknown."""
    current, gtex = _version(current_id), _version(gtex_id)
    if gtex_id is None or current is None or gtex is None:
        return None
    return current != gtex


def _gtex_by_stable(usage: IsoformUsage | None) -> dict[str, str]:
    """GTEx isoform ids keyed by stable id."""
    if usage is None or not usage.found:
        return {}
    return {transcript.split(".", 1)[0]: transcript for transcript in usage.transcripts}


def _hit_from_consequence(
    consequence: dict[str, Any], transcript: Transcript | None, gtex: dict[str, str]
) -> IsoformHit:
    """One transcript VEP reported."""
    terms = [str(t) for t in consequence.get("consequence_terms") or []]
    exon = consequence.get("exon") if isinstance(consequence.get("exon"), str) else None
    intron = consequence.get("intron") if isinstance(consequence.get("intron"), str) else None
    location, hit = classify_location(terms, exon, intron)
    stable = str(consequence.get("transcript_id") or "")
    hgvsp = consequence.get("hgvsp") if isinstance(consequence.get("hgvsp"), str) else None
    versioned = f"{transcript.transcript_id}.{transcript.version}" if transcript else _versioned_id(consequence)
    return IsoformHit(
        transcript_id=versioned,
        biotype=transcript.biotype if transcript else str(consequence.get("biotype") or ""),
        is_mane_select=transcript.is_mane_select if transcript else bool(consequence.get("mane_select")),
        is_canonical=transcript.is_canonical if transcript else consequence.get("canonical") == 1,
        reported_by_vep=True, hit=hit, location=location, consequence_terms=terms, exon=exon, intron=intron,
        hgvsc=consequence.get("hgvsc") if isinstance(consequence.get("hgvsc"), str) else None,
        hgvsp=hgvsp.replace("%3D", "=") if hgvsp else None, protein_change=_protein_change(hgvsp),
        cdna_position=_int(consequence.get("cdna_start")), cds_position=_int(consequence.get("cds_start")),
        protein_position=_int(consequence.get("protein_start")), gtex_transcript_id=gtex.get(stable),
        version_differs=versions_differ(versioned, gtex.get(stable)),
    )


def isoform_hits(
    vep: dict[str, Any], transcripts: list[Transcript], ensembl_gene_id: str, usage: IsoformUsage | None
) -> tuple[list[IsoformHit], list[str], list[str]]:
    """(one row per transcript of the gene, other genes VEP reported, VEP-only transcript ids). Pure.

    Rows: hits first (MANE Select first among them), then the rest; a transcript VEP does not report is "outside".
    """
    gene = ensembl_gene_id.split(".", 1)[0].upper()
    consequences = [c for c in vep.get("transcript_consequences") or [] if isinstance(c, dict)]
    mine = {str(c.get("transcript_id")): c for c in consequences if str(c.get("gene_id") or "").upper() == gene}
    other_genes = sorted({str(c.get("gene_symbol") or c.get("gene_id")) for c in consequences
                          if str(c.get("gene_id") or "").upper() != gene})
    gtex = _gtex_by_stable(usage)
    listed = {t.transcript_id: t for t in transcripts}
    rows: list[IsoformHit] = []
    for transcript in transcripts:
        consequence = mine.get(transcript.transcript_id)
        if consequence is not None:
            rows.append(_hit_from_consequence(consequence, transcript, gtex))
            continue
        versioned = f"{transcript.transcript_id}.{transcript.version}"
        rows.append(IsoformHit(
            transcript_id=versioned, biotype=transcript.biotype,
            is_mane_select=transcript.is_mane_select, is_canonical=transcript.is_canonical, reported_by_vep=False,
            hit=False, location="outside", gtex_transcript_id=gtex.get(transcript.transcript_id),
            version_differs=versions_differ(versioned, gtex.get(transcript.transcript_id)),
        ))
    vep_only = [stable for stable in mine if stable not in listed]
    rows.extend(_hit_from_consequence(mine[stable], None, gtex) for stable in vep_only)
    rows.sort(key=lambda r: (not r.hit, not r.is_mane_select, r.location, r.transcript_id))
    return rows, other_genes, vep_only


def _tissue_use(view: Any, hit_stable: set[str], current_by_stable: dict[str, str]) -> TissueUse:
    """One tissue of 15.4's isoform usage split by hit / not hit / unmatched (`current_by_stable`: stable id ->
    the versioned id Ensembl serves now)."""
    fractions: dict[str, float] = view.fractions or {}
    sums = {"hit": 0.0, "not_hit": 0.0, "unmatched": 0.0}
    for transcript, fraction in fractions.items():
        stable = transcript.split(".", 1)[0]
        key = "hit" if stable in hit_stable else ("not_hit" if stable in current_by_stable else "unmatched")
        sums[key] += fraction
    dominant_stable = view.dominant.split(".", 1)[0] if view.dominant else None
    dominant_differs: bool | None = None
    note: str | None = None
    if dominant_stable is None or dominant_stable not in current_by_stable:
        dominant_hit = None
    else:
        current = current_by_stable[dominant_stable]
        dominant_differs = versions_differ(current, view.dominant)
        if dominant_differs is False:
            dominant_hit = dominant_stable in hit_stable
        else:
            dominant_hit = None  # never claim a hit across a version change
            note = (
                f"The versions differ: GTEx measured {view.dominant}, Ensembl now serves {current}. The exon "
                "model may differ, so whether the variant falls in the isoform GTEx measured is not stated."
                if dominant_differs else
                f"The versions of {view.dominant} (GTEx) and {current} (Ensembl now) cannot be compared, so whether "
                "the variant falls in the isoform GTEx measured is not stated."
            )
    has = bool(fractions)
    return TissueUse(
        tissue=view.tissue, brain=view.brain, total_median_tpm=view.total_median_tpm, dominant=view.dominant,
        dominant_fraction=view.dominant_fraction, dominant_hit=dominant_hit,
        hit_fraction=round(sums["hit"], 4) if has else None,
        not_hit_fraction=round(sums["not_hit"], 4) if has else None,
        unmatched_fraction=round(sums["unmatched"], 4) if has else None,
        dominant_version_differs=dominant_differs, note=note,
    )


def map_variant(
    vep: dict[str, Any], transcripts: list[Transcript], ensembl_gene_id: str, usage: IsoformUsage | None
) -> VariantIsoformMap:
    """Per-isoform hits and, when GTEx isoform usage is given, the per-tissue split. Pure."""
    rows, other_genes, vep_only = isoform_hits(vep, transcripts, ensembl_gene_id, usage)
    hit_stable = {r.transcript_id.split(".", 1)[0] for r in rows if r.hit}
    current_by_stable = {r.transcript_id.split(".", 1)[0]: r.transcript_id for r in rows}
    tissues: list[TissueUse] = []
    unmatched: list[str] = []
    if usage is not None and usage.found:
        tissues = [_tissue_use(view, hit_stable, current_by_stable) for view in usage.per_tissue]
        unmatched = [t for t in usage.transcripts if t.split(".", 1)[0] not in current_by_stable]
    return VariantIsoformMap(
        vep_assembly=vep.get("assembly_name") if isinstance(vep.get("assembly_name"), str) else None,
        vep_most_severe=vep.get("most_severe_consequence") if isinstance(vep.get("most_severe_consequence"), str) else None,
        isoforms=rows, other_genes=other_genes, vep_only_transcripts=vep_only, tissues=tissues,
        gtex_unmatched_isoforms=unmatched,
    )
