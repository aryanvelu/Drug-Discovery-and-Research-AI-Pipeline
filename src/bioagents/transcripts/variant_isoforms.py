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
* `dominant_hit` is stated when the dominant isoform's GTEx version equals the current Ensembl version, or when
  the versions differ but GTEx's own exon model of its version is identical to Ensembl's current one (contract
  17.8: same chromosome, same strand and exactly the same set of exon start/end pairs; `exon_model_identical`
  True, and `note` names both versions), or when the two models agree AT THE VARIANT (coordinator's amendment
  of 17.8 item 1, 2026-11-06; `variant_exon_identical` True): either (a) the variant lies inside an exon of the
  current model and GTEx's model has an exon with exactly the same chromosome, strand, start and end (which then
  also contains it), so it falls in the transcript GTEx measured; or (b) the variant lies outside every exon of
  BOTH models, and outside each exon's 2-base canonical splice window in both (a splice site of GTEx's model is
  a hit there that VEP, reading only the current model, cannot see), and VEP reports no hit on the current one
  (no splice-site hit either), so it does not. When the
  full models differ but the variant's exon matches, `exon_model_difference` names what differs. Anything else
  (the variant's exon boundaries differ, it overlaps an exon only partly, no GTEx exon model, a failed fetch):
  `dominant_hit` is None, `dominant_version_differs` says so and `note` states it plainly. A coding consequence
  (hgvsc/hgvsp, missense and so on) is always VEP's reading of the CURRENT Ensembl model: identical exons do not
  imply an identical CDS.

GTEx exon models, verified live 2026-11-06 (rule 10): `GET https://gtexportal.org/api/v2/reference/exon?gencodeId=
ENSG00000142192.21&gencodeVersion=v39&genomeBuild=GRCh38%2Fhg38&itemsPerPage=1000&page=0` returned 174 exon rows
for APP (17 transcripts, one page), each with `chromosome` ("chr21"), `strand` ("-"), `start`, `end` (1-based,
inclusive, the same convention as Ensembl's lookup), `transcriptId` (versioned, GENCODE v39) and `exonNumber`. An
unversioned or wrongly versioned gencodeId returns `data: []`. Live on APP, every version-differing transcript
differed from Ensembl release 116 in one exon boundary (the 5'-most exon), so none was identical.
"""
from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GTEX_API_BASE, gtex_dataset_gencode_version, gtex_response_data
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
SPLICE_SITE_WINDOW = 2  # canonical splice donor / acceptor: the 2 intronic bases next to each exon end

GTEX_EXON_URL = f"{GTEX_API_BASE}/reference/exon"
GTEX_GENOME_BUILD = "GRCh38/hg38"
EXON_ITEMS_PER_PAGE = 1000
EXON_MAX_PAGES = 50  # 50,000 exon rows over all transcripts; more means a wrong id, not a real gene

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
    # Only for a version change: GTEx's exon model of its version equals Ensembl's current one (True), differs
    # (False), or could not be compared (None: no model on either side, or the fetch failed).
    exon_model_identical: bool | None = None
    # Only for a version change: the two models agree at the variant (same exon contains it, or it lies outside
    # every exon of both with no hit), False when they do not, None when not compared.
    variant_exon_identical: bool | None = None
    exon_model_difference: str | None = None  # what differs, when the full models differ but the variant exon matches
    protein_length_aa: int | None = None  # Ensembl translation length of the current version; None: non-coding or unknown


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
    dominant_exon_model_identical: bool | None = None  # set only when the versions differ (see IsoformHit)
    dominant_variant_exon_identical: bool | None = None  # likewise
    dominant_protein_length_aa: int | None = None  # current Ensembl translation length of the dominant isoform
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


class ExonModel(BaseModel):
    """One transcript's exon model: chromosome (no "chr"), strand (1 or -1) and its sorted (start, end) pairs."""

    model_config = ConfigDict(frozen=True)

    chromosome: str
    strand: int
    exons: tuple[tuple[int, int], ...]


def _chromosome(value: Any) -> str | None:
    """`chr21` and `21` both as "21"; None when missing."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    return text[3:] if text.lower().startswith("chr") else text


def _strand(value: Any) -> int | None:
    """GTEx's "+"/"-" or Ensembl's 1/-1 as 1/-1; None for anything else."""
    if value in ("+", 1) and not isinstance(value, bool):
        return 1
    if value in ("-", -1) and not isinstance(value, bool):
        return -1
    return None


def _build_models(rows: dict[str, list[tuple[Any, Any, Any, Any]]]) -> dict[str, ExonModel]:
    """(chromosome, strand, start, end) rows per transcript -> exon models; a transcript with any unreadable or
    inconsistent row is left out (it then cannot be compared, which never states a hit)."""
    models: dict[str, ExonModel] = {}
    for transcript, exons in rows.items():
        chromosomes = {_chromosome(c) for c, _, _, _ in exons}
        strands = {_strand(s) for _, s, _, _ in exons}
        # Plain ints only, checked before hashing: a JSON list/object coordinate would make the set raise TypeError.
        readable = all(_int(a) is not None and _int(b) is not None and a <= b for _, _, a, b in exons)
        pairs = {(start, end) for _, _, start, end in exons} if readable else set()
        if len(chromosomes) != 1 or len(strands) != 1 or None in chromosomes or None in strands or not readable:
            logger.info("exon model of %s is unreadable or inconsistent; it is not compared", transcript)
            continue
        models[transcript] = ExonModel(chromosome=chromosomes.pop() or "", strand=strands.pop() or 0,
                                       exons=tuple(sorted(pairs)))
    return models


def gtex_exon_models(http: GenomicsHTTPClient, gencode_id: str, dataset_id: str) -> dict[str, ExonModel]:
    """GTEx's own exon model of every transcript of one gene (keyed by versioned ENST), all pages, one fetch per
    gene (each page is cached by the client). {} when GTEx lists no exons for this versioned id."""
    version = gtex_dataset_gencode_version(dataset_id)
    if "." not in gencode_id or not gencode_id.upper().startswith("ENSG"):
        raise ValueError("gencode_id must be the versioned GENCODE id of this dataset, e.g. ENSG00000142192.21")
    rows: dict[str, list[tuple[Any, Any, Any, Any]]] = {}
    for page in range(EXON_MAX_PAGES):
        payload = http.get_json(GTEX_EXON_URL, {
            "gencodeId": gencode_id, "gencodeVersion": version, "genomeBuild": GTEX_GENOME_BUILD,
            "itemsPerPage": EXON_ITEMS_PER_PAGE, "page": page,
        })
        for row in gtex_response_data(payload):
            transcript = row.get("transcriptId")
            if row.get("featureType", "exon") != "exon" or not isinstance(transcript, str) or "." not in transcript:
                continue
            rows.setdefault(transcript, []).append((row.get("chromosome"), row.get("strand"), row.get("start"),
                                                     row.get("end")))
        paging = payload.get("paging_info") if isinstance(payload, dict) else None
        pages = paging.get("numberOfPages") if isinstance(paging, dict) else None  # anything else: one page
        if not isinstance(pages, int) or page + 1 >= pages:
            return _build_models(rows)
    raise ValueError(f"GTEx listed more than {EXON_MAX_PAGES} pages of exons for {gencode_id}; refusing to guess")


def ensembl_exon_models(gene_record: dict[str, Any] | None) -> dict[str, ExonModel]:
    """The current Ensembl exon model of every transcript in a `lookup/id?expand=1` gene record, keyed by
    versioned ENST. Pure."""
    rows: dict[str, list[tuple[Any, Any, Any, Any]]] = {}
    for record in (gene_record or {}).get("Transcript") or []:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or _int(record.get("version")) is None:
            continue
        exons = [e for e in record.get("Exon") or [] if isinstance(e, dict)]
        if not exons:
            continue
        chromosome = record.get("seq_region_name") or (gene_record or {}).get("seq_region_name")
        strand = record.get("strand", (gene_record or {}).get("strand"))
        rows[f"{record['id']}.{record['version']}"] = [
            (exon.get("seq_region_name", chromosome), exon.get("strand", strand), exon.get("start"), exon.get("end"))
            for exon in exons
        ]
    return _build_models(rows)


def exon_models_identical(
    current_id: str, gtex_id: str | None, current: dict[str, ExonModel] | None, gtex: dict[str, ExonModel] | None
) -> bool | None:
    """Whether GTEx's exon model of `gtex_id` equals Ensembl's current model of `current_id`; None when either
    model is missing (not fetched, fetch failed, or not listed)."""
    if not gtex_id or current is None or gtex is None:
        return None
    mine, theirs = current.get(current_id), gtex.get(gtex_id)
    if mine is None or theirs is None:
        return None
    return mine == theirs


VariantSpan = tuple[str, int, int]  # (chromosome without "chr", lowest position, highest position)


def variant_span(vep: dict[str, Any]) -> VariantSpan | None:
    """The variant's genomic span from VEP's top-level `seq_region_name`/`start`/`end` (an insertion has
    start = end + 1, so the span is the two flanking bases); None when VEP gives no usable position."""
    chromosome, start, end = _chromosome(vep.get("seq_region_name")), _int(vep.get("start")), _int(vep.get("end"))
    if chromosome is None or start is None or end is None:
        return None
    return chromosome, min(start, end), max(start, end)


def variant_exon_matches(
    current: ExonModel | None, gtex: ExonModel | None, span: VariantSpan | None, current_hit: bool
) -> bool | None:
    """Whether the two models agree at the variant (coordinator's amendment of 17.8): True when the current exon
    containing the variant exists with exactly the same chromosome, strand, start and end in GTEx's model (and VEP
    calls it a hit), or when the variant lies outside every exon of both models, each exon widened by its 2-base
    canonical splice window (a splice site is a hit, HIT_LOCATIONS), and VEP reports no hit; False
    otherwise; None when a model or the position is missing."""
    if current is None or gtex is None or span is None:
        return None
    chromosome, low, high = span
    if (current.chromosome, current.strand) != (gtex.chromosome, gtex.strand) or chromosome != current.chromosome:
        return False
    containing = [exon for exon in current.exons if exon[0] <= low and high <= exon[1]]
    if containing:
        return current_hit and containing[0] in gtex.exons
    window = SPLICE_SITE_WINDOW
    touches = any(
        start - window <= high and low <= end + window for model in (current, gtex) for start, end in model.exons
    )
    return not touches and not current_hit


def _five_prime_order(model: ExonModel) -> list[tuple[int, int]]:
    """Exons in transcript order (5' to 3'): descending coordinates on the minus strand."""
    return sorted(model.exons, reverse=model.strand < 0)


def describe_exon_difference(
    current: ExonModel, gtex: ExonModel, labels: tuple[str, str] = ("GTEx", "Ensembl now"), limit: int = 2
) -> str:
    """A short statement of how two exon models differ, e.g. "exon 1 end 26170767 (GTEx v39) vs 26170830
    (Ensembl 116)"; exons are numbered 5' to 3'."""
    gtex_label, current_label = labels
    if (current.chromosome, current.strand) != (gtex.chromosome, gtex.strand):
        return f"chromosome or strand differs ({gtex_label} vs {current_label})"
    theirs, mine = _five_prime_order(gtex), _five_prime_order(current)
    if len(theirs) != len(mine):
        return f"{len(theirs)} exons ({gtex_label}) vs {len(mine)} ({current_label})"
    parts: list[str] = []
    for number, (old, new) in enumerate(zip(theirs, mine, strict=True), start=1):
        for side, index in (("start", 0), ("end", 1)):
            if old[index] != new[index]:
                parts.append(f"exon {number} {side} {old[index]} ({gtex_label}) vs {new[index]} ({current_label})")
    shown = "; ".join(parts[:limit])
    return shown + (f"; and {len(parts) - limit} more" if len(parts) > limit else "")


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


class _ModelContext(BaseModel):
    """What the exon-model comparison needs besides the row: both models, the variant span and display labels."""

    current_exons: dict[str, ExonModel] | None = None
    gtex_exons: dict[str, ExonModel] | None = None
    span: VariantSpan | None = None
    labels: tuple[str, str] = ("GTEx", "Ensembl now")


def _with_gene_model_facts(row: IsoformHit, transcript: Transcript | None, models: _ModelContext) -> IsoformHit:
    """The row with its current protein length and, across a version change only, the exon-model comparisons."""
    length = transcript.protein_length_aa if transcript is not None else None
    if not row.version_differs:
        return row.model_copy(update={"protein_length_aa": length})
    identical = exon_models_identical(row.transcript_id, row.gtex_transcript_id, models.current_exons, models.gtex_exons)
    mine = (models.current_exons or {}).get(row.transcript_id)
    theirs = (models.gtex_exons or {}).get(row.gtex_transcript_id or "")
    at_variant = True if identical else variant_exon_matches(mine, theirs, models.span, row.hit)
    difference = (describe_exon_difference(mine, theirs, models.labels)
                  if at_variant and identical is False and mine is not None and theirs is not None else None)
    return row.model_copy(update={"exon_model_identical": identical, "variant_exon_identical": at_variant,
                                  "exon_model_difference": difference, "protein_length_aa": length})


def isoform_hits(
    vep: dict[str, Any], transcripts: list[Transcript], ensembl_gene_id: str, usage: IsoformUsage | None,
    *, current_exons: dict[str, ExonModel] | None = None, gtex_exons: dict[str, ExonModel] | None = None,
    labels: tuple[str, str] = ("GTEx", "Ensembl now"),
) -> tuple[list[IsoformHit], list[str], list[str]]:
    """(one row per transcript of the gene, other genes VEP reported, VEP-only transcript ids). Pure.

    Rows: hits first (MANE Select first among them), then the rest; a transcript VEP does not report is "outside".
    `current_exons` / `gtex_exons` (keyed by versioned ENST) fill `exon_model_identical`, `variant_exon_identical`
    and `exon_model_difference` on version-changed rows; `labels` name the two models in that difference.
    """
    models = _ModelContext(current_exons=current_exons, gtex_exons=gtex_exons, span=variant_span(vep), labels=labels)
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
            row = _hit_from_consequence(consequence, transcript, gtex)
        else:
            versioned = f"{transcript.transcript_id}.{transcript.version}"
            row = IsoformHit(
                transcript_id=versioned, biotype=transcript.biotype,
                is_mane_select=transcript.is_mane_select, is_canonical=transcript.is_canonical, reported_by_vep=False,
                hit=False, location="outside", gtex_transcript_id=gtex.get(transcript.transcript_id),
                version_differs=versions_differ(versioned, gtex.get(transcript.transcript_id)),
            )
        rows.append(_with_gene_model_facts(row, transcript, models))
    vep_only = [stable for stable in mine if stable not in listed]
    rows.extend(_with_gene_model_facts(_hit_from_consequence(mine[stable], None, gtex), None, models)
                for stable in vep_only)
    rows.sort(key=lambda r: (not r.hit, not r.is_mane_select, r.location, r.transcript_id))
    return rows, other_genes, vep_only


def _version_note(gtex_id: str, current: str, identical: bool | None, row: IsoformHit | None = None) -> str:
    """The per-tissue note for a dominant isoform whose GTEx version differs from Ensembl's current one."""
    if not identical and row is not None and row.variant_exon_identical:
        where = ("lies in an exon with the same chromosome, strand, start and end in both" if row.hit else
                 "lies outside every exon of both")
        return (
            f"The versions differ: GTEx measured {gtex_id}, Ensembl now serves {current}. Their exon models differ "
            f"({row.exon_model_difference or 'not identical'}), but the variant {where}, so whether it falls in the "
            "isoform GTEx measured is stated. Any coding consequence is from the current Ensembl model only."
        )
    if identical:
        return (
            f"The versions differ: GTEx measured {gtex_id}, Ensembl now serves {current}. GTEx's exon model of "
            f"{gtex_id} is identical to Ensembl's current exon model of {current} (same chromosome, strand and every "
            "exon start/end), so whether the variant falls in that isoform is stated. Any coding consequence is "
            "from the current Ensembl model only."
        )
    if identical is False:
        at_variant = ("differs from the current one at the variant"
                      if row is not None and row.variant_exon_identical is False
                      else "differs from the current one, and the two could not be compared at the variant")
        return (
            f"The versions differ: GTEx measured {gtex_id}, Ensembl now serves {current}, and GTEx's exon model of "
            f"{gtex_id} {at_variant}, so whether the variant falls in the isoform GTEx measured is not stated."
        )
    return (  # not compared: the 17.3 note, unchanged
        f"The versions differ: GTEx measured {gtex_id}, Ensembl now serves {current}. The exon "
        "model may differ, so whether the variant falls in the isoform GTEx measured is not stated."
    )


def _tissue_use(
    view: Any, hit_stable: set[str], current_by_stable: dict[str, str],
    rows_by_stable: dict[str, IsoformHit] | None = None,
) -> TissueUse:
    """One tissue of 15.4's isoform usage split by hit / not hit / unmatched (`current_by_stable`: stable id ->
    the versioned id Ensembl serves now; `rows_by_stable`: the isoform rows, for the exon-model comparison)."""
    fractions: dict[str, float] = view.fractions or {}
    sums = {"hit": 0.0, "not_hit": 0.0, "unmatched": 0.0}
    for transcript, fraction in fractions.items():
        stable = transcript.split(".", 1)[0]
        key = "hit" if stable in hit_stable else ("not_hit" if stable in current_by_stable else "unmatched")
        sums[key] += fraction
    dominant_stable = view.dominant.split(".", 1)[0] if view.dominant else None
    row = (rows_by_stable or {}).get(dominant_stable or "")
    dominant_differs: bool | None = None
    identical: bool | None = None
    at_variant: bool | None = None
    note: str | None = None
    if dominant_stable is None or dominant_stable not in current_by_stable:
        dominant_hit = None
    else:
        current = current_by_stable[dominant_stable]
        dominant_differs = versions_differ(current, view.dominant)
        compared = dominant_differs and row is not None and row.gtex_transcript_id == view.dominant
        if compared and row is not None:  # compared against GTEx's model of exactly this GTEx version
            identical, at_variant = row.exon_model_identical, row.variant_exon_identical
        if dominant_differs is False or identical is True or at_variant is True:
            dominant_hit = dominant_stable in hit_stable
        else:
            dominant_hit = None  # never across a version change unless the models agree at the variant
        if dominant_differs:
            note = _version_note(view.dominant, current, identical, row if compared else None)
        elif dominant_differs is None:
            note = (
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
        dominant_version_differs=dominant_differs, dominant_exon_model_identical=identical,
        dominant_variant_exon_identical=at_variant, dominant_protein_length_aa=row.protein_length_aa if row is not None else None, note=note,
    )


def map_variant(
    vep: dict[str, Any], transcripts: list[Transcript], ensembl_gene_id: str, usage: IsoformUsage | None,
    *, current_exons: dict[str, ExonModel] | None = None, gtex_exons: dict[str, ExonModel] | None = None,
    labels: tuple[str, str] = ("GTEx", "Ensembl now"),
) -> VariantIsoformMap:
    """Per-isoform hits and, when GTEx isoform usage is given, the per-tissue split. Pure.

    Without both exon-model maps (keyed by versioned ENST) no version change is bridged: the 17.3 behaviour.
    """
    rows, other_genes, vep_only = isoform_hits(vep, transcripts, ensembl_gene_id, usage, current_exons=current_exons,
                                               gtex_exons=gtex_exons, labels=labels)
    hit_stable = {r.transcript_id.split(".", 1)[0] for r in rows if r.hit}
    current_by_stable = {r.transcript_id.split(".", 1)[0]: r.transcript_id for r in rows}
    rows_by_stable = {r.transcript_id.split(".", 1)[0]: r for r in rows}
    tissues: list[TissueUse] = []
    unmatched: list[str] = []
    if usage is not None and usage.found:
        tissues = [_tissue_use(view, hit_stable, current_by_stable, rows_by_stable) for view in usage.per_tissue]
        unmatched = [t for t in usage.transcripts if t.split(".", 1)[0] not in current_by_stable]
    return VariantIsoformMap(
        vep_assembly=vep.get("assembly_name") if isinstance(vep.get("assembly_name"), str) else None,
        vep_most_severe=vep.get("most_severe_consequence") if isinstance(vep.get("most_severe_consequence"), str) else None,
        isoforms=rows, other_genes=other_genes, vep_only_transcripts=vep_only, tissues=tissues,
        gtex_unmatched_isoforms=unmatched,
    )
