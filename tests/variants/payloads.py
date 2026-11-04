"""Payload builders and fixture constants for the bioagents.variants tests (contract 15.1, 15.8).

Fixture care (from the brief and contract 15.1):

* APP V717I is NM_000484.4:c.2149G>A = NC_000021.9:g.25891784C>T, ClinGen CA127791, ClinVar variation 18088
  ("Pathogenic", "criteria provided, multiple submitters, no conflicts" = 2 stars), dbSNP rs63750264.
* The gnomAD values in contract 15.1 (21-25891796-C-T, exome 63/1,461,846, genome 10/152,300, rs63750066)
  belong to a DIFFERENT nearby variant. They are kept under NEARBY_* names and never labelled V717I. Any
  gnomAD counts attached to V717I in these tests are synthetic and say so.
* ALT_G is a deliberately wrong reading of V717I (one base over), used only to make the normalisers disagree.
* Every other value (trait names, SCV ids, GBA1 genomic coordinate) is synthetic test data, not a fact.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from bioagents.variants.models import NormalisedVariant

# --------------------------------------------------------------------------- APP V717I (verified fixture)
V717I_C = "NM_000484.4:c.2149G>A"
V717I_G = "NC_000021.9:g.25891784C>T"
V717I_P_REFSEQ = "NP_000475.1:p.Val717Ile"
V717I_CA = "CA127791"
V717I_CLINVAR = "18088"
V717I_RSID = "rs63750264"
V717I_GNOMAD_ID = "21-25891784-C-T"  # ClinGen's gnomAD_4 id for V717I; its counts below are synthetic
APP_HGNC = "HGNC:620"
APP_ENSG = "ENSG00000142192"

# A wrong reading (one position over), for disagreement tests only.
ALT_G = "NC_000021.9:g.25891785C>T"
ALT_C = "NM_000484.4:c.2148G>A"
ALT_GNOMAD_ID = "21-25891785-C-T"

# --------------------------------------------------------------------------- the DIFFERENT nearby variant
NEARBY_GNOMAD_ID = "21-25891796-C-T"  # contract 15.1 gnomAD fixture; NOT V717I
NEARBY_RSID = "rs63750066"
NEARBY_EXOME = (63, 1_461_846)
NEARBY_GENOME = (10, 152_300)

# --------------------------------------------------------------------------- ClinVar release (contract)
CLINVAR_BUILD = "Build261101-1245.1"
CLINVAR_LASTUPDATE = "2026/11/01 16:09"

# --------------------------------------------------------------------------- genes for the legacy tests
GBA1 = {"symbol": "GBA1", "hgnc_id": "HGNC:4177", "ensembl_gene_id": "ENSG00000177628", "uniprot_ids": ["P04062"]}
APOE = {"symbol": "APOE", "hgnc_id": "HGNC:613", "ensembl_gene_id": "ENSG00000130203", "uniprot_ids": ["P02649"]}
MAPT = {"symbol": "MAPT", "hgnc_id": "HGNC:6893", "ensembl_gene_id": "ENSG00000186868", "uniprot_ids": ["P10636"]}
APP = {"symbol": "APP", "hgnc_id": APP_HGNC, "ensembl_gene_id": APP_ENSG, "uniprot_ids": ["P05067"]}

GBA_ENST, GBA_ENST_VERSION = "ENST00000368373", 8
GBA_ENSP, GBA_ENSP_VERSION = "ENSP00000357357", 3
GBA_REGISTERED_ENST_C = "ENST00000368373.8:c.1226A>G"
GBA_REFSEQ_C = "NM_000157.4:c.1226A>G"
GBA_G = "NC_000001.11:g.155235843T>C"  # synthetic coordinate for these tests only


# --------------------------------------------------------------------------- ClinGen Allele Registry
def clingen_allele(
    ca_id: str | None,
    hgvs_g: str | None,
    *,
    hgvs_c: str | None = None,
    hgvs_p: str | None = None,
    gene: str | None = None,
    extra_transcript_hgvs: Sequence[str] = (),
    clinvar_ids: Iterable[str] = (),
    rsids: Iterable[int] = (),
    gnomad_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """A ClinGen `GET /allele?hgvs=` document with the fields normalise.py reads."""
    doc: dict[str, Any] = {}
    if ca_id:
        doc["@id"] = f"http://reg.genome.network/allele/{ca_id}"
    if hgvs_g:
        doc["genomicAlleles"] = [
            {"referenceGenome": "GRCh38", "hgvs": [hgvs_g, "CM000683.2:" + hgvs_g.split(":", 1)[1]]},
            {"referenceGenome": "GRCh37", "hgvs": ["NC_000021.8:g.27264096C>T"]},
        ]
    if hgvs_c:
        transcript: dict[str, Any] = {"hgvs": [hgvs_c, *extra_transcript_hgvs]}
        if gene:
            transcript["geneSymbol"] = gene
        transcript["MANE"] = {
            "maneStatus": "MANE Select",
            "nucleotide": {"RefSeq": {"hgvs": hgvs_c}},
            "protein": {"RefSeq": {"hgvs": hgvs_p}} if hgvs_p else {},
        }
        doc["transcriptAlleles"] = [transcript]
    doc["externalRecords"] = {
        "ClinVarVariations": [{"variationId": int(v)} for v in clinvar_ids],
        "dbSNP": [{"rs": r} for r in rsids],
        "gnomAD_4": [{"id": g} for g in gnomad_ids],
    }
    return doc


def clingen_v717i() -> dict[str, Any]:
    return clingen_allele(
        V717I_CA, V717I_G, hgvs_c=V717I_C, hgvs_p=V717I_P_REFSEQ, gene="APP",
        extra_transcript_hgvs=["ENST00000346798.8:c.2149G>A"],
        clinvar_ids=[V717I_CLINVAR], rsids=[63750264], gnomad_ids=[V717I_GNOMAD_ID],
    )


def clingen_error(error_type: str = "IncorrectReferenceAllele") -> dict[str, Any]:
    return {"errorType": error_type, "message": "the reference allele does not match", "description": "x"}


# --------------------------------------------------------------------------- VariantValidator
def vv_doc(
    hgvs_g: str | None,
    hgvs_c: str | None,
    *,
    tlr: str | None = None,
    hgnc_id: str | None = APP_HGNC,
    gene_symbol: str = "APP",
    vcf: tuple[str, str, str, str] | None = None,
    mane: bool = True,
    flag: str = "gene_variant",
    warnings: Sequence[str] = (),
) -> dict[str, Any]:
    """A VariantValidator `/variantvalidator/GRCh38/{hgvs}/mane_select` answer."""
    record: dict[str, Any] = {
        "primary_assembly_loci": {"grch38": {}},
        "hgvs_transcript_variant": hgvs_c or "",
        "hgvs_predicted_protein_consequence": {"tlr": tlr or ""},
        "gene_ids": {"hgnc_id": hgnc_id} if hgnc_id else {},
        "gene_symbol": gene_symbol,
        "annotations": {"mane_select": mane},
        "validation_warnings": list(warnings),
    }
    if hgvs_g:
        record["primary_assembly_loci"]["grch38"]["hgvs_genomic_description"] = hgvs_g
    if vcf:
        chrom, pos, ref, alt = vcf
        record["primary_assembly_loci"]["grch38"]["vcf"] = {"chr": chrom, "pos": pos, "ref": ref, "alt": alt}
    return {"flag": flag, "metadata": {"variantvalidator_version": "test"}, (hgvs_c or "record"): record}


def vv_v717i() -> dict[str, Any]:
    return vv_doc(V717I_G, V717I_C, tlr="NP_000475.1:p.(Val717Ile)", vcf=("21", "25891784", "C", "T"))


def vv_reference_mismatch() -> dict[str, Any]:
    return vv_doc(
        None, None, flag="warning", hgnc_id=None,
        warnings=["ReferenceMismatchError: NM_000484.4:c.2149C>A: Variant reference (C) does not agree"],
    )


# --------------------------------------------------------------------------- Mutalyzer
# Contract 15.9 (Mutalyzer bullet) and normalise.py, verified live 2026-11-03: the tie-break asks Mutalyzer for
# the chromosome-as-reference form, e.g. NC_000021.9(NM_000484.4):c.2149G>A (percent-encoded on the wire). That
# answer keeps the c. form as `normalized_description` and lists the genomic allele in
# `equivalent_descriptions.g` ([{"description": "NC_000021.9:g.25891784C>T"}]).
V717I_CHROMOSOME = "NC_000021.9"


def mutalyzer_key(hgvs: str, chromosome: str = V717I_CHROMOSOME) -> str:
    """The description the tie-break sends Mutalyzer for `hgvs` (as VariantApi sees it, percent-decoded).

    A bare RefSeq transcript description is re-written with the chromosome as reference and the transcript as
    selector; anything else (a genomic description) is sent as it is.
    """
    accession, change = hgvs.split(":", 1)
    if accession.startswith(("NM_", "NR_")) and "(" not in accession:
        return f"{chromosome}({accession}):{change}"
    return hgvs


def mutalyzer_doc(normalized: str, *equivalents: str, g: Sequence[str] = ()) -> dict[str, Any]:
    """A Mutalyzer `/api/normalize` answer: c. equivalents positionally, genomic equivalents in `g`."""
    groups: dict[str, Any] = {"c": [{"description": e} for e in equivalents]}
    if g:
        groups["g"] = [{"description": allele} for allele in g]
    return {"normalized_description": normalized, "equivalent_descriptions": groups}


def mutalyzer_selector_doc(*g_alleles: str, hgvs_c: str = V717I_C, chromosome: str = V717I_CHROMOSOME) -> dict[str, Any]:
    """The live shape of a chromosome-selector answer: the c. form normalised, genomic alleles in `g`."""
    return mutalyzer_doc(mutalyzer_key(hgvs_c, chromosome), g=g_alleles)


# --------------------------------------------------------------------------- E-utilities (ClinVar)
def einfo(build: str | None = CLINVAR_BUILD, lastupdate: str | None = CLINVAR_LASTUPDATE) -> dict[str, Any]:
    info: dict[str, Any] = {"dbname": "clinvar"}
    if build:
        info["dbbuild"] = build
    if lastupdate:
        info["lastupdate"] = lastupdate
    return {"einforesult": {"dbinfo": [info]}}


def clinvar_doc(
    uid: str,
    *,
    classification: str | None = "Pathogenic",
    review_status: str = "criteria provided, multiple submitters, no conflicts",
    title: str = "NM_000484.4(APP):c.2149G>A (p.Val717Ile)",
    accession_version: str | None = None,
    traits: Sequence[str] = ("Alzheimer disease (synthetic trait name)",),
    scv: Sequence[str] = ("SCV000001", "SCV000002", "SCV000003"),
    last_evaluated: str = "2025/11/28 00:00",
    clingen_ca: str | None = V717I_CA,
) -> dict[str, Any]:
    """One esummary `result[uid]` document for db=clinvar."""
    doc: dict[str, Any] = {
        "uid": uid,
        "accession": f"VCV{int(uid):09d}",
        "accession_version": accession_version or f"VCV{int(uid):09d}.61",
        "title": title,
        "supporting_submissions": {"scv": list(scv), "rcv": []},
        "variation_set": [
            {"variation_xrefs": ([{"db_source": "ClinGen", "db_id": clingen_ca}] if clingen_ca else [])}
        ],
    }
    if classification is not None:
        doc["germline_classification"] = {
            "description": classification,
            "review_status": review_status,
            "last_evaluated": last_evaluated,
            "trait_set": [{"trait_name": t} for t in traits],
        }
    else:
        doc["germline_classification"] = {"description": "", "review_status": "", "trait_set": []}
    return doc


# --------------------------------------------------------------------------- gnomAD GraphQL
def gnomad_block(
    ac: int,
    an: int,
    *,
    homozygotes: int = 0,
    faf95: float | None = None,
    populations: Sequence[dict[str, Any]] = (),
    filters: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "ac": ac,
        "an": an,
        "af": (ac / an) if an else None,
        "homozygote_count": homozygotes,
        "filters": list(filters),
        "faf95": {"popmax": faf95, "popmax_population": "amr" if faf95 is not None else None},
        "populations": list(populations),
    }


def gnomad_variant(variant_id: str, *, exome: dict | None, genome: dict | None, rsids: Sequence[str] = ()) -> dict:
    return {"data": {"variant": {"variant_id": variant_id, "rsids": list(rsids), "exome": exome, "genome": genome}}}


def gnomad_not_found() -> dict[str, Any]:
    return {"errors": [{"message": "Variant not found"}], "data": {"variant": None}}


# --------------------------------------------------------------------------- Ensembl VEP
def vep_consequence(
    *,
    transcript_id: str,
    hgvsc: str | None,
    hgvsp: str | None,
    terms: Sequence[str],
    mane_select: str | None = None,
    canonical: bool = False,
    alphamissense: dict[str, Any] | None = None,
    cadd_phred: float | None = None,
    spliceai: dict[str, Any] | None = None,
    impact: str = "MODERATE",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "transcript_id": transcript_id,
        "consequence_terms": list(terms),
        "impact": impact,
    }
    if hgvsc:
        item["hgvsc"] = hgvsc
    if hgvsp:
        item["hgvsp"] = hgvsp
    if mane_select:
        item["mane_select"] = mane_select
        item["mane"] = ["MANE_Select"]
    if canonical:
        item["canonical"] = 1
    if alphamissense is not None:
        item["alphamissense"] = alphamissense
    if cadd_phred is not None:
        item["cadd_phred"] = cadd_phred
    if spliceai is not None:
        item["spliceai"] = spliceai
    return item


V717I_SPLICEAI = {"DS_AG": 0, "DS_AL": 0, "DS_DG": 0, "DS_DL": 0, "DP_AG": -24, "DP_AL": 3, "DP_DG": 1, "DP_DL": -2,
                  "SYMBOL": "APP"}


def vep_v717i(*, mane_first: bool = False) -> list[dict[str, Any]]:
    """VEP for V717I: a non-MANE transcript listed first, then the MANE Select one (contract values)."""
    other = vep_consequence(
        transcript_id="ENST00000357903", hgvsc="ENST00000357903.7:c.1981G>A",
        hgvsp="ENSP00000350578.3:p.Val661Ile", terms=["missense_variant"],
        alphamissense={"am_pathogenicity": 0.9, "am_class": "likely_pathogenic"}, cadd_phred=1.0,
    )
    mane = vep_consequence(
        transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
        hgvsp="ENSP00000284981.4:p.Val717Ile", terms=["missense_variant"], mane_select="NM_000484.4",
        alphamissense={"am_pathogenicity": 0.1028, "am_class": "likely_benign"}, cadd_phred=26.8,
        spliceai=dict(V717I_SPLICEAI),
    )
    consequences = [mane, other] if mane_first else [other, mane]
    return [{
        "input": V717I_G,
        "assembly_name": "GRCh38",
        "most_severe_consequence": "missense_variant",
        "transcript_consequences": consequences,
        "colocated_variants": [{"id": V717I_RSID}],
    }]


# --------------------------------------------------------------------------- dbSNP
def refsnp(
    number: int | str,
    alleles: Sequence[str],
    *,
    build: int = 157,
    merged_into: Sequence[str] = (),
    citations: Sequence[int] = (),
    seq_id: str = "NC_000021.9",
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "refsnp_id": str(number),
        "create_date": "2006-01-01T00:00Z",
        "last_update_date": "2026-01-01T00:00Z",
        "last_update_build_id": str(build),
        "citations": list(citations),
        "mane_select_ids": ["NM_000484.4"],
        "primary_snapshot_data": {
            "variant_type": "snv",
            "placements_with_allele": [{
                "seq_id": seq_id,
                "placement_annot": {"seq_id_traits_by_assembly": [{"assembly_name": "GRCh38.p14"}]},
                "alleles": [{"hgvs": f"{seq_id}:g.25891784="}, *[{"hgvs": a} for a in alleles]],
            }],
        },
    }
    if merged_into:
        doc["merged_snapshot_data"] = {"merged_into": list(merged_into)}
    return doc


# --------------------------------------------------------------------------- hand-built variants
def agreed_variant(**overrides: Any) -> NormalisedVariant:
    """V717I as two agreeing normalisers would hand it on."""
    fields: dict[str, Any] = {
        "clingen_ca_id": V717I_CA,
        "hgvs_g": V717I_G,
        "hgvs_c": V717I_C,
        "hgvs_p": "NP_000475.1:p.(Val717Ile)",
        "transcript": "NM_000484.4",
        "gene_hgnc_id": APP_HGNC,
        "rsids": [V717I_RSID],
        "gnomad_id": V717I_GNOMAD_ID,
        "clinvar_variation_ids": [V717I_CLINVAR],
        "agreement": "agree",
        "services": ["ClinGen Allele Registry", "VariantValidator"],
        "warnings": [],
    }
    fields.update(overrides)
    return NormalisedVariant(**fields)


def disagree_variant() -> NormalisedVariant:
    return NormalisedVariant(
        clingen_ca_id=None, hgvs_g="", hgvs_c=None, hgvs_p=None, transcript=None, gene_hgnc_id=None, rsids=[],
        gnomad_id=None, clinvar_variation_ids=[], agreement="disagree",
        services=["ClinGen Allele Registry", "VariantValidator", "Mutalyzer"],
        warnings=[f"disagreement: ClinGen Allele Registry reads {V717I_G}; VariantValidator reads {ALT_G}; x."],
    )
