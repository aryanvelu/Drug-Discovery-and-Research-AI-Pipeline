"""dbSNP through NCBI Variation Services: rsID history and GRCh38 alleles (contract 15.1).

Endpoint verified live 2026-11-03: `GET https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/{number}` returns
`refsnp_id`, `create_date`, `last_update_date`, `last_update_build_id` (157), `dbsnp1_merges`,
`merged_snapshot_data`, `citations` (PMIDs), `mane_select_ids` and `primary_snapshot_data` with
`placements_with_allele`; an unknown id answers HTTP 404 `{"error": {"message": "RefSNP not found"}}`.
rs63750264 (APP V717) is multi-allelic on GRCh38: NC_000021.9:g.25891784C>A, C>G and C>T, so an rsID alone
does not name one allele.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMBadRequestError

logger = logging.getLogger(__name__)

DBSNP_HOST = "api.ncbi.nlm.nih.gov"
DBSNP_BASE = f"https://{DBSNP_HOST}/variation/v0/refsnp"
RSID_RE = re.compile(r"^rs([1-9][0-9]{0,11})$", re.IGNORECASE)
_MAX_LISTED = 20  # citations and merges echoed; the rest are counted


def parse_rsid(rsid: str) -> str:
    """The numeric part of an rsID ("rs63750264" -> "63750264"); ValueError if it is not one."""
    match = RSID_RE.fullmatch((rsid or "").strip())
    if match is None:
        raise ValueError(f"not an rsID: {rsid!r} (expected e.g. rs63750264)")
    return match.group(1)


def _fetch_refsnp(http: GenomicsHTTPClient, number: str) -> dict[str, Any] | None:
    """The RefSNP document, or None when dbSNP has no such id (HTTP 404)."""
    try:
        payload = http.get_json(f"{DBSNP_BASE}/{number}")
    except LLMBadRequestError as exc:
        # The shared client maps every 4xx to one error type; its message carries the status code.
        if "HTTP 404" in str(exc):
            return None
        raise
    return payload if isinstance(payload, dict) else None


def _merged_into(doc: dict[str, Any]) -> list[str]:
    """rsIDs this record was merged into (empty when it is current)."""
    merged = doc.get("merged_snapshot_data")
    targets = merged.get("merged_into") if isinstance(merged, dict) else None
    return [f"rs{t}" for t in targets if isinstance(t, (str, int))] if isinstance(targets, list) else []


def grch38_alleles(doc: dict[str, Any]) -> list[str]:
    """GRCh38 chromosome HGVS for every non-reference allele of a RefSNP document."""
    snapshot = doc.get("primary_snapshot_data")
    placements = snapshot.get("placements_with_allele") if isinstance(snapshot, dict) else None
    found: list[str] = []
    for placement in placements if isinstance(placements, list) else []:
        if not isinstance(placement, dict) or not str(placement.get("seq_id", "")).startswith("NC_0000"):
            continue
        annot = placement.get("placement_annot")
        traits = annot.get("seq_id_traits_by_assembly") if isinstance(annot, dict) else None
        on_grch38 = any(
            isinstance(t, dict) and str(t.get("assembly_name", "")).startswith("GRCh38") for t in traits or []
        )
        if not on_grch38:
            continue
        for allele in placement.get("alleles") or []:
            hgvs = allele.get("hgvs") if isinstance(allele, dict) else None
            if isinstance(hgvs, str) and not hgvs.endswith("=") and hgvs not in found:
                found.append(hgvs)
    return found


def resolve_rsid(http: GenomicsHTTPClient, rsid: str) -> tuple[str, list[str], str] | None:
    """(current rsID, GRCh38 alt-allele HGVS list, dbSNP build) following one merge; None if not in dbSNP."""
    number = parse_rsid(rsid)
    doc = _fetch_refsnp(http, number)
    if doc is None:
        return None
    merged = _merged_into(doc)
    if merged:
        logger.info("rs%s was merged into %s; following the merge", number, merged[0])
        doc = _fetch_refsnp(http, parse_rsid(merged[0]))
        if doc is None:
            return None
    current = f"rs{doc.get('refsnp_id', number)}"
    return current, grch38_alleles(doc), str(doc.get("last_update_build_id") or "unknown")


def dbsnp_history(http: GenomicsHTTPClient, rsid: str) -> dict:
    """An rsID's history in dbSNP: merges, withdrawal, dates, build, GRCh38 alleles and cited PMIDs.

    `found=False` means dbSNP has no such id, nothing more.
    """
    number = parse_rsid(rsid)
    doc = _fetch_refsnp(http, number)
    if doc is None:
        return {"rsid": f"rs{number}", "found": False}
    merges = [
        {"merged_rsid": f"rs{m.get('merged_rsid')}", "revision": m.get("revision"), "merge_date": m.get("merge_date")}
        for m in doc.get("dbsnp1_merges") or []
        if isinstance(m, dict)
    ]
    citations = [str(c) for c in doc.get("citations") or [] if isinstance(c, (int, str))]
    snapshot = doc.get("primary_snapshot_data")
    merged_into = _merged_into(doc)
    return {
        "rsid": f"rs{number}",
        "found": True,
        "current_rsid": merged_into[0] if merged_into else f"rs{doc.get('refsnp_id', number)}",
        "merged": bool(merged_into),
        "merged_into": merged_into,
        "withdrawn": isinstance(doc.get("withdrawn_snapshot_data"), dict),
        "create_date": doc.get("create_date"),
        "last_update_date": doc.get("last_update_date"),
        "dbsnp_build": doc.get("last_update_build_id"),
        "variant_type": snapshot.get("variant_type") if isinstance(snapshot, dict) else None,
        "grch38_alleles": grch38_alleles(doc),
        "mane_select_ids": [m for m in doc.get("mane_select_ids") or [] if isinstance(m, str)],
        "merge_history": merges[:_MAX_LISTED],
        "merge_history_count": len(merges),
        "citation_pmids": citations[:_MAX_LISTED],
        "citation_count": len(citations),
    }
