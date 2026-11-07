"""Ensembl VEP consequence and predictor scores (contract 15.1).

`GET https://rest.ensembl.org/vep/human/hgvs/{encoded GRCh38 g. HGVS}` with `mane=1`, `canonical=1`,
`AlphaMissense=1`, `CADD=1`, `SpliceAI=2` (contract options) and `hgvs=1` (needed for the `hgvsp` field).
The MANE Select consequence is reported; other transcripts are counted. The query uses the agreed genomic
HGVS, never the user's text.

Verified live 2026-11-03 for `NC_000021.9:g.25891784C>T` (APP V717I): `most_severe_consequence`
"missense_variant"; the MANE transcript consequence has `mane_select` "NM_000484.4", `mane`
["MANE_Select"], `hgvsc` "ENST00000346798.8:c.2149G>A", `hgvsp` "ENSP00000284981.4:p.Val717Ile",
`consequence_terms` ["missense_variant"], `alphamissense` {am_pathogenicity 0.1028, am_class
"likely_benign"}, `cadd_phred` 26.8, `spliceai` {DS_AG 0, DS_AL 0, DS_DG 0, DS_DL 0, DP_AG -24, ...,
SYMBOL "APP"}; 41 transcript consequences in all. Ensembl intermittently answered with an HTML page
instead of JSON during the check; that is surfaced as an error, never parsed.

AlphaMissense is trained on missense substitutions only, so its score is dropped for any other
consequence. Licences per predictor live in `models.LICENCES`.
"""
from __future__ import annotations

import logging
from typing import Any

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.variants.models import NormalisedVariant, NotQueryable, VepAnnotation, masked_foreign, require_agreement
from bioagents.variants.normalise import ENSEMBL_BASE, encode_hgvs

logger = logging.getLogger(__name__)

VEP_OPTIONS: dict[str, int] = {"mane": 1, "canonical": 1, "AlphaMissense": 1, "CADD": 1, "SpliceAI": 2, "hgvs": 1}
MISSENSE = "missense_variant"


def _number(value: Any) -> float | None:
    """A finite numeric field as float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _transcript_ids(item: dict[str, Any]) -> set[str]:
    """Every id VEP gives for a consequence's transcript (Ensembl with and without version, MANE RefSeq)."""
    ids = {_versioned_transcript(item), str(item.get("transcript_id") or "")}
    if isinstance(item.get("mane_select"), str):
        ids.add(item["mane_select"])
    return {i for i in ids if i}


def _hgnc_id(item: dict[str, Any]) -> str | None:
    """The consequence's gene as "HGNC:n" (VEP may give the number alone)."""
    raw = item.get("hgnc_id")
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw)
    return text if text.startswith("HGNC:") else f"HGNC:{text}"


def _pick_transcript(
    consequences: list[dict[str, Any]], variant: NormalisedVariant
) -> tuple[dict[str, Any] | None, str, str | None]:
    """(consequence, kind, warning): the MANE Select consequence on the variant's own transcript, else on its
    gene, else Ensembl canonical.

    MANE Select is per gene, so an allele in overlapping genes has several MANE consequences; taking the first
    could report another gene's. A MANE consequence matching neither the transcript nor the gene is labelled
    `mane_select_unmatched` and warned about.
    """
    mane = [c for c in consequences if c.get("mane_select") or "MANE_Select" in (c.get("mane") or [])]
    if mane:
        if variant.transcript:
            for item in mane:
                if variant.transcript in _transcript_ids(item):
                    return item, "mane_select", None
        if variant.gene_hgnc_id:
            for item in mane:
                if _hgnc_id(item) == variant.gene_hgnc_id:
                    return item, "mane_select", None
        item = mane[0]
        # Our template; only the provider values in it are masked (17.8, 5.13), so the template itself stays
        # subject to the banned-word check when the tool embeds it.
        gene = masked_foreign(item.get("gene_symbol") or _hgnc_id(item) or "an unnamed gene")
        transcript = masked_foreign(_versioned_transcript(item) or "an unnamed transcript")
        warning = (
            f"VEP's MANE Select consequence on {transcript} ({gene}) "
            f"could not be matched to the normalised transcript ({masked_foreign(variant.transcript or 'none')}) or "
            f"gene ({masked_foreign(variant.gene_hgnc_id or 'none')}); it may belong to an overlapping gene"
            f"{f' (one of {len(mane)} MANE Select consequences)' if len(mane) > 1 else ''}."
        )
        return item, "mane_select_unmatched", warning
    for item in consequences:
        if item.get("canonical") == 1:
            return item, "canonical", None
    return None, "none", None


def _versioned_transcript(item: dict[str, Any]) -> str:
    """The transcript id with its version, taken from `hgvsc` when VEP gives one."""
    hgvsc = item.get("hgvsc")
    if isinstance(hgvsc, str) and ":" in hgvsc:
        return hgvsc.split(":", 1)[0]
    return str(item.get("transcript_id") or "")


def _spliceai(item: dict[str, Any]) -> dict[str, float] | None:
    """SpliceAI delta scores and positions as numbers (the gene symbol it echoes is dropped)."""
    raw = item.get("spliceai")
    if not isinstance(raw, dict):
        return None
    scores = {str(k): v for k, v in ((k, _number(v)) for k, v in raw.items()) if v is not None}
    return scores or None


def vep_lookup(http: GenomicsHTTPClient, variant: NormalisedVariant) -> tuple[VepAnnotation | None, dict[str, Any]]:
    """(annotation, details: transcript kind, MANE RefSeq id, transcript count, colocated ids)."""
    require_agreement(variant)
    if not variant.hgvs_g:
        raise NotQueryable("No GRCh38 genomic HGVS, so VEP was not asked.")
    payload = http.get_json(f"{ENSEMBL_BASE}/vep/human/hgvs/{encode_hgvs(variant.hgvs_g)}", VEP_OPTIONS)
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        return None, {}
    result = payload[0]
    consequences = [c for c in result.get("transcript_consequences") or [] if isinstance(c, dict)]
    chosen, kind, warning = _pick_transcript(consequences, variant)
    details: dict[str, Any] = {
        "transcript_kind": kind,
        "warnings": [warning] if warning else [],
        "transcript_consequence_count": len(consequences),
        "assembly": result.get("assembly_name"),
        "colocated_ids": [
            str(c.get("id")) for c in result.get("colocated_variants") or [] if isinstance(c, dict) and c.get("id")
        ][:20],
    }
    most_severe = str(result.get("most_severe_consequence") or "")
    if chosen is None:
        intergenic = [c for c in result.get("intergenic_consequences") or [] if isinstance(c, dict)]
        terms = [str(t) for c in intergenic for t in c.get("consequence_terms") or []]
        return VepAnnotation(
            most_severe_consequence=most_severe, transcript="", consequence_terms=terms, hgvs_p=None,
            alphamissense=None, alphamissense_class=None, cadd_phred=None, spliceai=None,
        ), details
    terms = [str(t) for t in chosen.get("consequence_terms") or []]
    details["mane_select_refseq"] = chosen.get("mane_select") if isinstance(chosen.get("mane_select"), str) else None
    details["impact"] = chosen.get("impact")
    am = chosen.get("alphamissense") if isinstance(chosen.get("alphamissense"), dict) else {}
    missense = MISSENSE in terms
    if am and not missense:
        logger.info("AlphaMissense score dropped: consequence is %s, not missense", terms)
    return VepAnnotation(
        most_severe_consequence=most_severe,
        transcript=_versioned_transcript(chosen),
        consequence_terms=terms,
        hgvs_p=chosen.get("hgvsp") if isinstance(chosen.get("hgvsp"), str) else None,
        alphamissense=_number(am.get("am_pathogenicity")) if missense else None,
        alphamissense_class=str(am["am_class"]) if missense and isinstance(am.get("am_class"), str) else None,
        cadd_phred=_number(chosen.get("cadd_phred")),
        spliceai=_spliceai(chosen),
    ), details


def vep_annotation(http: GenomicsHTTPClient, variant: NormalisedVariant) -> VepAnnotation | None:
    """VEP's MANE Select consequence and predictor scores for a normalised variant (refuses `disagree`)."""
    return vep_lookup(http, variant)[0]


def ensembl_release(http: GenomicsHTTPClient) -> str:
    """The Ensembl data release the REST server is answering from, e.g. "Ensembl 116"."""
    try:
        payload = http.get_json(f"{ENSEMBL_BASE}/info/data", use_cache=False)
    except Exception as exc:  # the release is provenance, not a reason to fail the lookup
        logger.info("Ensembl release unavailable (%s)", type(exc).__name__)
        return "Ensembl (release not available)"
    releases = payload.get("releases") if isinstance(payload, dict) else None
    if isinstance(releases, list) and releases:
        return "Ensembl " + ", ".join(str(r) for r in releases)
    return "Ensembl (release not stated)"
