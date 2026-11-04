"""ClinVar records through NCBI E-utilities (contract 15.1).

`esearch` + `esummary` on `db=clinvar` with `tool` and `email` (and the API key when present; the shared
client adds them). The ClinVar release is read from `einfo` (`dbbuild` and `lastupdate`) in the same call
sequence, uncached, so a record and the release it is quoted from cannot drift apart.

Verified live 2026-11-03: `esummary.fcgi?db=clinvar&id=18088&retmode=json` -> `result["18088"]` with
`accession_version` "VCV000018088.61", `title` "NM_000484.4(APP):c.2149G>A (p.Val717Ile)",
`germline_classification` {description "Pathogenic", review_status "criteria provided, multiple
submitters, no conflicts", last_evaluated "2025/11/28 00:00", trait_set[].trait_name},
`supporting_submissions.scv` and `variation_set[].variation_xrefs` (ClinGen CA127791, dbSNP 63750264).
`einfo.fcgi?db=clinvar` -> `dbbuild` "Build261101-1245.1", `lastupdate` "2026/11/01 16:09".
`esearch` with term `NM_000484.4:c.2149G>A` -> idlist ["18088"].

Stars come from a fixed table of review-status strings (https://www.ncbi.nlm.nih.gov/clinvar/docs/review_status/,
research/01 [V]); an unknown string raises, never guesses. Records with 0-1 stars are "limited review".
"""
from __future__ import annotations

import logging
import re
from typing import Any

from bioagents.genomics.cache import EUTILS_HOST, GenomicsHTTPClient
from bioagents.variants.models import ClinVarRecord, NormalisedVariant, require_agreement

logger = logging.getLogger(__name__)

EUTILS_BASE = f"https://{EUTILS_HOST}/entrez/eutils"
MAX_RECORDS = 20
LIMITED_REVIEW_MAX_STARS = 1  # ClinVar's own scale: 0-1 stars is a single submitter, conflicts or no criteria
LIMITED_REVIEW_LABEL = "limited review"

# ClinVar review status -> gold stars. Current wording plus the older wording still found in records.
REVIEW_STATUS_STARS: dict[str, int] = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, conflicting interpretations": 1,
    "criteria provided, single submitter": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no assertion provided": 0,
    "no classification for the single variant": 0,
    "no interpretation for the single variant": 0,
    "no classifications from unflagged records": 0,
}


class UnknownReviewStatus(ValueError):
    """A ClinVar review status that is not in the fixed table: stars are never guessed."""


def stars_for(review_status: str) -> int:
    """Gold stars for a ClinVar review-status string; raises UnknownReviewStatus for anything unlisted."""
    key = " ".join((review_status or "").strip().lower().split())
    if key not in REVIEW_STATUS_STARS:
        raise UnknownReviewStatus(f"unknown ClinVar review status {review_status!r}; stars are not guessed")
    return REVIEW_STATUS_STARS[key]


def is_limited_review(record: ClinVarRecord) -> bool:
    """True for 0-1 star records, which are never presented as settled."""
    return record.stars <= LIMITED_REVIEW_MAX_STARS


def clinvar_release(http: GenomicsHTTPClient) -> str:
    """The ClinVar build and last-update time, read now from einfo."""
    payload = http.get_json(f"{EUTILS_BASE}/einfo.fcgi", {"db": "clinvar", "retmode": "json"}, use_cache=False)
    info = ((payload.get("einforesult") or {}).get("dbinfo") or [{}]) if isinstance(payload, dict) else [{}]
    first = info[0] if isinstance(info, list) and info and isinstance(info[0], dict) else {}
    build, updated = first.get("dbbuild"), first.get("lastupdate")
    if not build:
        return "ClinVar (release not stated by einfo)"
    return f"ClinVar {build} (last update {updated})" if updated else f"ClinVar {build}"


def _search_ids(http: GenomicsHTTPClient, term: str) -> list[str]:
    """ClinVar variation ids matching a search term."""
    payload = http.get_json(
        f"{EUTILS_BASE}/esearch.fcgi",
        {"db": "clinvar", "term": term, "retmode": "json", "retmax": MAX_RECORDS},
        use_cache=False,
    )
    ids = ((payload.get("esearchresult") or {}).get("idlist") or []) if isinstance(payload, dict) else []
    return [str(i) for i in ids if str(i).isdigit()]


def _summaries(http: GenomicsHTTPClient, ids: list[str]) -> list[dict[str, Any]]:
    """esummary documents for variation ids, in the order asked."""
    payload = http.get_json(
        f"{EUTILS_BASE}/esummary.fcgi",
        {"db": "clinvar", "id": ",".join(ids[:MAX_RECORDS]), "retmode": "json"},
        use_cache=False,
    )
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        return []
    return [result[i] for i in ids if isinstance(result.get(i), dict) and not result[i].get("error")]


def _last_evaluated(raw: Any) -> str | None:
    """"2025/11/28 00:00" -> "2025-11-28"; ClinVar's placeholder "1/01/01 00:00" -> None."""
    match = re.match(r"^([0-9]{4})/([0-9]{2})/([0-9]{2})", str(raw or ""))
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}" if match else None


def _is_this_allele(doc: dict[str, Any], variant: NormalisedVariant) -> bool:
    """A searched record must point at this allele: its ClinGen CA id, or its MANE c. description."""
    for item in doc.get("variation_set") or []:
        for xref in item.get("variation_xrefs") or [] if isinstance(item, dict) else []:
            if isinstance(xref, dict) and xref.get("db_source") == "ClinGen" and xref.get("db_id") == variant.clingen_ca_id:
                return variant.clingen_ca_id is not None
    if variant.hgvs_c and variant.transcript:
        change = variant.hgvs_c.split(":", 1)[1]
        title = str(doc.get("title") or "")
        return title.startswith(f"{variant.transcript}(") and f"):{change}" in title
    return False


def _record(doc: dict[str, Any], release: str) -> ClinVarRecord | None:
    """One ClinVarRecord from an esummary document; None when it carries no germline classification."""
    germline = doc.get("germline_classification")
    if not isinstance(germline, dict) or not str(germline.get("description") or "").strip():
        return None
    review_status = str(germline.get("review_status") or "")
    classification = str(germline["description"]).strip()
    stars = stars_for(review_status)
    conditions = [
        str(t["trait_name"]) for t in germline.get("trait_set") or [] if isinstance(t, dict) and t.get("trait_name")
    ]
    submissions = (doc.get("supporting_submissions") or {}).get("scv")
    return ClinVarRecord(
        variation_id=str(doc.get("uid") or ""),
        accession=str(doc.get("accession_version") or doc.get("accession") or ""),
        title=str(doc.get("title") or ""),
        classification=classification,
        review_status=review_status,
        stars=stars,
        conflicting="conflicting" in review_status.lower() or classification.lower().startswith("conflicting"),
        conditions=conditions,
        last_evaluated=_last_evaluated(germline.get("last_evaluated")),
        submitter_count=len(set(submissions)) if isinstance(submissions, list) else None,
        release=release,
    )


def clinvar_lookup(http: GenomicsHTTPClient, variant: NormalisedVariant) -> tuple[list[ClinVarRecord], str, int]:
    """(records, release, records skipped for lacking a germline classification or not matching the allele)."""
    require_agreement(variant)
    release = clinvar_release(http)
    ids = list(variant.clinvar_variation_ids)
    searched = not ids
    if searched:
        term = variant.hgvs_c or variant.hgvs_g
        ids = _search_ids(http, term) if term else []
    if not ids:
        return [], release, 0
    records: list[ClinVarRecord] = []
    skipped = 0
    for doc in _summaries(http, ids):
        if searched and not _is_this_allele(doc, variant):
            logger.info("ClinVar search hit %s does not name this allele; dropped", doc.get("uid"))
            skipped += 1
            continue
        record = _record(doc, release)
        if record is None:
            skipped += 1
            continue
        records.append(record)
    return records, release, skipped


def clinvar_records(http: GenomicsHTTPClient, variant: NormalisedVariant) -> list[ClinVarRecord]:
    """ClinVar germline records for a normalised variant (refuses a `disagree` variant)."""
    return clinvar_lookup(http, variant)[0]
