"""Retraction status of a cited paper from Crossref and Europe PMC (contract 19.2).

Status is one of `retracted`, `expression_of_concern`, `corrected`, `none_found`, `unknown`.

* A notice from **either** source is enough for a positive status; when several notices exist the most
  serious wins (retracted > expression_of_concern > corrected).
* `none_found` needs **both** sources to have answered, both to have returned the record for this paper,
  and neither to show a notice. Anything less -- an HTTP error, a timeout, a malformed body, a DOI that a
  source does not hold, a PMID with no DOI to ask Crossref about -- is `unknown`, never `none_found`.
* Retraction status is evidence tier `database` (curated external records). Nothing here says a paper is
  wrong or that anyone misbehaved; it reports what the two registries record.

Field shapes verified live on 2026-11-07 (not taken from memory):

**Crossref** `GET https://api.crossref.org/v1/works/{DOI}?mailto=...` answers
`{"status": "ok", "message": {...work...}}`; an unknown DOI answers HTTP 404. Public pool headers seen:
`x-rate-limit-limit: 5`, `x-rate-limit-interval: 1s`, `x-concurrency-limit: 1`.

* On the **retracted work itself** the notices are in `message["updated-by"]` (NOT `update-to`), e.g. for
  10.1177/1758835919874651::

      "updated-by": [
        {"DOI": "10.1177/17588359211061903", "type": "retraction", "label": "Retraction",
         "source": "retraction-watch", "record-id": "34999",
         "updated": {"date-parts": [[2021, 12, 15]], "date-time": "2021-12-15T00:00:00Z", ...}},
        {"DOI": "10.1177/17588359211061903", "type": "retraction", "label": "Retraction",
         "source": "publisher", "updated": {...}}]

* `message["update-to"]` carries the same entry shape but appears on the **notice** and points at the
  work it updates (the `filter=update-type:retraction` listing returns notices). A queried DOI with
  `update-to` is therefore itself a notice; that is reported, not treated as the paper's own status.
* Observed `type` values: `retraction`, `expression_of_concern`, `correction`, `addendum`; the
  `update-type` filter also accepts `erratum` and `corrigendum`. `source` is `publisher` or
  `retraction-watch`.
* `message["relation"]` held only `has-preprint` / `has-review` on the works checked (or `{}`); no
  retraction information was seen there, so it is not read.

**Europe PMC** `GET https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:"..."&format=json
&resultType=core` (or `query=EXT_ID:<pmid> AND SRC:MED`) answers `{"hitCount": n, "resultList":
{"result": [...]}}`; an unknown DOI answers `hitCount: 0`. Each result has `pmid`, `doi`,
`pubTypeList: {"pubType": [...]}` and `commentCorrectionList: {"commentCorrection": [{"id", "source",
"reference", "type", "orderIn"}]}`. For PMID 31579114 (the same retracted paper):
`pubType: ["Retracted Publication", "research-article", "Journal Article"]` and a comment-correction of
type `"Retraction in"`. Other types seen: `"Expression of concern in"`, `"Erratum in"`, `"Comment in"`.
"""
from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMError
from bioagents.llm.retry import RetryPolicy
from bioagents.steplog.record import utcnow

logger = logging.getLogger(__name__)

CROSSREF_HOST = "api.crossref.org"
EUROPEPMC_HOST = "www.ebi.ac.uk"
CRITIC_HOSTS: frozenset[str] = frozenset({CROSSREF_HOST, EUROPEPMC_HOST})
CROSSREF_WORKS_URL = f"https://{CROSSREF_HOST}/v1/works/"
EUROPEPMC_SEARCH_URL = f"https://{EUROPEPMC_HOST}/europepmc/webservices/rest/search"

# Crossref's public pool allows 5 requests/s with a concurrency of 1 (headers seen live); 0.34 s keeps
# well inside that and inside the polite pool too.
CRITIC_MIN_INTERVAL_S = 0.34
# A status read today can change tomorrow (a retraction is issued later), so results are cached for one day.
DEFAULT_CACHE_TTL_S = 24 * 3600.0

DATABASE_TIER = "database"
TOOL_VERSION = "bioagents.critic.retraction/0.1"
CITE_CROSSREF = "Crossref"
CITE_CROSSREF_RW = "Crossref / Retraction Watch"
CITE_EUROPEPMC = "Europe PMC"

RetractionStatus = Literal["retracted", "expression_of_concern", "corrected", "none_found", "unknown"]
NoticeKind = Literal["retracted", "expression_of_concern", "corrected"]
_SEVERITY: dict[str, int] = {"retracted": 3, "expression_of_concern": 2, "corrected": 1}

# Crossref update types -> our status. A partial retraction, a withdrawal and a removal are counted as
# `retracted` (the stricter reading for a critic); the raw type travels with every notice so the
# difference stays visible. Addenda, clarifications and new versions are not notices about validity.
_CROSSREF_KINDS: dict[str, NoticeKind] = {
    "retraction": "retracted",
    "partial_retraction": "retracted",
    "withdrawal": "retracted",
    "removal": "retracted",
    "expression_of_concern": "expression_of_concern",
    "correction": "corrected",
    "erratum": "corrected",
    "corrigendum": "corrected",
}
# Europe PMC comment-correction types (lower-cased) -> our status.
_EPMC_COMMENT_KINDS: dict[str, NoticeKind] = {
    "retraction in": "retracted",
    "partial retraction in": "retracted",
    "expression of concern in": "expression_of_concern",
    "erratum in": "corrected",
    "correction in": "corrected",
    "corrected and republished in": "corrected",
}
_EPMC_RETRACTED_PUBTYPE = "retracted publication"
_EPMC_NOTICE_PUBTYPES = frozenset({"retraction of publication", "expression of concern", "published erratum"})

_DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")
BLANK_IDS = frozenset({"", "0", "-", "--", "n/a", "na", "none", "null", "unavailable", "not available", "unknown"})
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_PMID_RE = re.compile(r"^[1-9][0-9]{0,8}$")


class RetractionNotice(BaseModel):
    """One notice found in one source: what kind, the source's own label, and how to cite it."""

    source: Literal["crossref", "europepmc"]
    kind: NoticeKind
    raw_type: str
    label: str = ""
    notice_doi: str | None = None
    notice_id: str | None = None  # Europe PMC id of the notice, or Retraction Watch record id
    crossref_source: str | None = None  # "publisher" or "retraction-watch" (Crossref only)
    date: str | None = None
    cite_as: str


class SourceAnswer(BaseModel):
    """What one source said: did it answer, did it hold the record, which notices it listed."""

    source: Literal["crossref", "europepmc"]
    answered: bool = False
    found_record: bool = False
    notices: list[RetractionNotice] = Field(default_factory=list)
    error: str | None = None
    detail: str = ""


class RetractionResult(BaseModel):
    """The combined retraction status of one paper, with each source's answer kept beside it."""

    status: RetractionStatus
    message: str
    doi: str | None
    pmid: str | None
    cite_as: list[str] = Field(default_factory=list)
    notices: list[RetractionNotice] = Field(default_factory=list)
    crossref: SourceAnswer
    europepmc: SourceAnswer
    notes: list[str] = Field(default_factory=list)
    evidence_tier: Literal["database"] = DATABASE_TIER
    polite_pool: bool = False
    checked_at: str
    tool_version: str = TOOL_VERSION


def normalise_doi(value: Any) -> str | None:
    """A lower-cased bare DOI, or None for a blank, 'unavailable', 0 or anything that is not a DOI."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if text.lower() in BLANK_IDS:
        return None
    lowered = text.lower()
    for prefix in _DOI_PREFIXES:
        if lowered.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    text = text.lower()
    # A double quote would break Europe PMC's DOI:"..." query; such DOIs are vanishingly rare, so refuse.
    if '"' in text or not _DOI_RE.fullmatch(text):
        return None
    return text


def normalise_pmid(value: Any) -> str | None:
    """Digits of a PMID ('PMID: 123' -> '123'), or None for a blank, 0 or anything that is not a PMID."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if text.lower() in BLANK_IDS:
        return None
    text = re.sub(r"^pmid:?\s*", "", text, flags=re.IGNORECASE)
    return text if _PMID_RE.fullmatch(text) else None


def critic_http_client(
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 30.0,
    retry: RetryPolicy = RetryPolicy(),
    min_interval_s: float = CRITIC_MIN_INTERVAL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GenomicsHTTPClient:
    """The shared HTTP client restricted to Crossref and Europe PMC (retries with backoff on 429 and 5xx).

    No disk cache: results are cached per DOI in memory by `RetractionChecker`, so the contact address
    sent to Crossref never reaches the disk, not even inside a hashed cache key.
    """
    return GenomicsHTTPClient(
        None,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=min_interval_s,
        allowed_hosts=CRITIC_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


def _date_text(entry: Mapping[str, Any]) -> str | None:
    """The `updated.date-time` of a Crossref update entry, if present."""
    updated = entry.get("updated")
    if isinstance(updated, Mapping) and isinstance(updated.get("date-time"), str):
        return updated["date-time"]
    return None


def _crossref_notice(entry: Mapping[str, Any]) -> RetractionNotice | None:
    """One `updated-by` entry as a notice, or None when its type is not about validity."""
    raw_type = str(entry.get("type") or "").strip().lower()
    kind = _CROSSREF_KINDS.get(raw_type)
    if kind is None:
        return None
    source = str(entry.get("source") or "").strip().lower() or None
    record_id = entry.get("record-id")
    return RetractionNotice(
        source="crossref",
        kind=kind,
        raw_type=raw_type,
        label=str(entry.get("label") or ""),
        notice_doi=normalise_doi(entry.get("DOI")),
        notice_id=str(record_id) if record_id is not None else None,
        crossref_source=source,
        date=_date_text(entry),
        cite_as=CITE_CROSSREF_RW if source == "retraction-watch" else CITE_CROSSREF,
    )


def parse_crossref_work(payload: Any, doi: str) -> SourceAnswer:
    """Read a Crossref `works/{DOI}` body into a SourceAnswer; a malformed body raises ValueError."""
    if not isinstance(payload, Mapping) or payload.get("status") != "ok":
        raise ValueError("Crossref answered without status 'ok'")
    work = payload.get("message")
    if not isinstance(work, Mapping):
        raise ValueError("Crossref answered without a work record")
    returned = normalise_doi(work.get("DOI"))
    if returned != doi:
        raise ValueError("Crossref returned a record for a different DOI")
    updated_by = work.get("updated-by") or []
    if not isinstance(updated_by, list):
        raise ValueError("Crossref 'updated-by' is not a list")
    notices = [n for n in (_crossref_notice(e) for e in updated_by if isinstance(e, Mapping)) if n is not None]
    detail = ""
    update_to = work.get("update-to")
    if isinstance(update_to, list) and update_to:
        targets = sorted({normalise_doi(e.get("DOI")) or "?" for e in update_to if isinstance(e, Mapping)})
        detail = f"this DOI is itself an update notice (Crossref update-to) for: {', '.join(targets[:5])}"
    return SourceAnswer(source="crossref", answered=True, found_record=True, notices=notices, detail=detail)


def _as_list(value: Any) -> list[Any]:
    """A JSON field that may be a list, a single value or missing, as a list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _epmc_matching_record(results: list[Any], doi: str | None, pmid: str | None) -> Mapping[str, Any] | None:
    """The Europe PMC result whose DOI (or, when asked by PMID, whose PMID) equals the identifier asked."""
    for record in results:
        if not isinstance(record, Mapping):
            continue
        if doi is not None and normalise_doi(record.get("doi")) == doi:
            return record
        if doi is None and pmid is not None and normalise_pmid(record.get("pmid")) == pmid:
            return record
    return None


def _epmc_notices(record: Mapping[str, Any]) -> tuple[list[RetractionNotice], list[str]]:
    """Notices from a Europe PMC record's pubTypeList and commentCorrectionList, plus notes."""
    notices: list[RetractionNotice] = []
    notes: list[str] = []
    pub_types_raw = record.get("pubTypeList")
    pub_types = [
        str(t).strip() for t in _as_list(pub_types_raw.get("pubType") if isinstance(pub_types_raw, Mapping) else None)
    ]
    lowered = {t.lower() for t in pub_types}
    if _EPMC_RETRACTED_PUBTYPE in lowered:
        notices.append(
            RetractionNotice(
                source="europepmc", kind="retracted", raw_type="pubType: Retracted Publication",
                label="Retracted Publication", cite_as=CITE_EUROPEPMC,
            )
        )
    notice_types = sorted(lowered & _EPMC_NOTICE_PUBTYPES)
    if notice_types:
        notes.append(f"Europe PMC types this record itself as a notice ({', '.join(notice_types)}).")
    comments_raw = record.get("commentCorrectionList")
    comments = _as_list(comments_raw.get("commentCorrection") if isinstance(comments_raw, Mapping) else None)
    for comment in comments:
        if not isinstance(comment, Mapping):
            continue
        raw_type = str(comment.get("type") or "").strip()
        kind = _EPMC_COMMENT_KINDS.get(raw_type.lower())
        if kind is None:
            continue
        reference = str(comment.get("reference") or "")
        doi_match = re.search(r"doi:\s*(10\.\S+?)\.?$", reference)
        notices.append(
            RetractionNotice(
                source="europepmc", kind=kind, raw_type=f"commentCorrection: {raw_type}", label=raw_type,
                notice_doi=normalise_doi(doi_match.group(1)) if doi_match else None,
                notice_id=str(comment.get("id")) if comment.get("id") is not None else None,
                cite_as=CITE_EUROPEPMC,
            )
        )
    return notices, notes


def parse_europepmc_search(
    payload: Any, *, doi: str | None, pmid: str | None
) -> tuple[SourceAnswer, str | None, str | None, list[str]]:
    """Read a Europe PMC search body: (answer, record DOI, record PMID, notes). Malformed raises ValueError."""
    if not isinstance(payload, Mapping):
        raise ValueError("Europe PMC answered with a body that is not a JSON object")
    hit_count = payload.get("hitCount")
    result_list = payload.get("resultList")
    if isinstance(hit_count, bool) or not isinstance(hit_count, int) or not isinstance(result_list, Mapping):
        raise ValueError("Europe PMC answered without hitCount or resultList")
    results = result_list.get("result") or []
    if not isinstance(results, list):
        raise ValueError("Europe PMC resultList.result is not a list")
    record = _epmc_matching_record(results, doi, pmid)
    if record is None:
        detail = "Europe PMC holds no record with this identifier" if hit_count == 0 else (
            f"Europe PMC returned {hit_count} hit(s) but none carries exactly this identifier"
        )
        return SourceAnswer(source="europepmc", answered=True, found_record=False, detail=detail), None, None, []
    notices, notes = _epmc_notices(record)
    answer = SourceAnswer(source="europepmc", answered=True, found_record=True, notices=notices)
    return answer, normalise_doi(record.get("doi")), normalise_pmid(record.get("pmid")), notes


def _failure(source: Literal["crossref", "europepmc"], exc: Exception) -> SourceAnswer:
    """A source that did not answer: its error type and a short reason, never 'no notice'."""
    logger.warning("%s retraction lookup did not complete (%s)", source, type(exc).__name__)
    return SourceAnswer(source=source, answered=False, error=type(exc).__name__, detail=str(exc)[:300])


def combine(
    crossref: SourceAnswer,
    europepmc: SourceAnswer,
    *,
    doi: str | None,
    pmid: str | None,
    notes: list[str],
    polite_pool: bool,
    checked_at: str,
) -> RetractionResult:
    """Decide the status from two source answers: a notice from either wins; none_found needs both records."""
    notices = [*crossref.notices, *europepmc.notices]
    cite_as = sorted({n.cite_as for n in notices})
    if notices:
        status: RetractionStatus = max((n.kind for n in notices), key=lambda kind: _SEVERITY[kind])
        sources = " and ".join(sorted({"Crossref" if n.source == "crossref" else "Europe PMC" for n in notices}))
        message = f"{status.replace('_', ' ')}: recorded by {sources} ({', '.join(cite_as)})."
    elif crossref.found_record and europepmc.found_record:
        status = "none_found"
        cite_as = [CITE_CROSSREF, CITE_EUROPEPMC]
        message = (
            "none_found: both Crossref and Europe PMC hold this paper and neither lists a retraction, "
            "expression of concern or correction. This is what the two registries record today, not a "
            "statement about the paper's findings."
        )
    else:
        status = "unknown"
        missing = [
            f"{answer.source}: {answer.error or answer.detail or 'no record'}"
            for answer in (crossref, europepmc)
            if not answer.found_record
        ]
        message = (
            "unknown: the status could not be read from both sources, so no absence of notices is "
            f"reported ({'; '.join(missing)})."
        )
    return RetractionResult(
        status=status, message=message, doi=doi, pmid=pmid, cite_as=cite_as, notices=notices,
        crossref=crossref, europepmc=europepmc, notes=notes, polite_pool=polite_pool, checked_at=checked_at,
    )


class RetractionChecker:
    """Checks retraction status against Crossref and Europe PMC, caching each finished answer per DOI."""

    def __init__(
        self,
        http: GenomicsHTTPClient,
        *,
        mailto: str | None,
        cache_ttl_s: float = DEFAULT_CACHE_TTL_S,
        now: Callable[[], datetime] = utcnow,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        allowed = getattr(http, "_allowed_hosts", None)
        if allowed is not None and not CRITIC_HOSTS <= allowed:
            raise ValueError("http cannot reach Crossref and Europe PMC: build it with critic_http_client")
        if cache_ttl_s <= 0:
            raise ValueError("cache_ttl_s must be > 0")
        self._http = http
        self._mailto = (mailto or "").strip() or None
        self._ttl_s = cache_ttl_s
        self._now = now
        self._clock = clock
        self._cache: dict[str, tuple[float, RetractionResult]] = {}
        self._lock = threading.Lock()
        if self._mailto is None:
            logger.warning("no NCBI_EMAIL set: Crossref is queried in the public pool, not the polite pool")

    @classmethod
    def from_settings(cls, settings: Settings, **kw: Any) -> RetractionChecker:
        """A checker on a fresh restricted client, with Crossref's mailto taken from `NCBI_EMAIL`."""
        return cls(critic_http_client(), mailto=settings.ncbi_email, **kw)

    def check(self, doi: Any = None, pmid: Any = None) -> RetractionResult:
        """Retraction status for a DOI and/or PMID; cached per identifier, `unknown` is never cached."""
        clean_doi, clean_pmid = normalise_doi(doi), normalise_pmid(pmid)
        notes: list[str] = []
        if doi is not None and str(doi).strip() and clean_doi is None:
            notes.append(f"the DOI given ({str(doi)[:80]!r}) is blank, a placeholder or not a DOI; it was ignored")
        if pmid is not None and str(pmid).strip() and clean_pmid is None:
            notes.append(f"the PMID given ({str(pmid)[:40]!r}) is blank, a placeholder or not a PMID; it was ignored")
        if clean_doi is None and clean_pmid is None:
            raise ValueError("a valid DOI or PMID is needed to check retraction status")
        key = f"doi:{clean_doi}" if clean_doi else f"pmid:{clean_pmid}"
        cached = self._cached(key)
        # A caller's PMID is only served from cache when the cached answer carries that same PMID; an entry
        # with no PMID never had it checked, so it is looked up afresh.
        if cached is not None and (clean_pmid is None or cached.pmid == clean_pmid):
            return cached.model_copy(update={"notes": [*cached.notes, "served from this process's cache", *notes]})
        result = self._lookup(clean_doi, clean_pmid, notes)
        if result.status != "unknown":  # a failure is retried next time, never remembered
            with self._lock:
                self._cache[key] = (self._clock(), result)
                if result.doi and key != f"doi:{result.doi}":
                    self._cache[f"doi:{result.doi}"] = (self._clock(), result)
        return result

    def _cached(self, key: str) -> RetractionResult | None:
        """A cached result younger than the TTL, or None."""
        with self._lock:
            hit = self._cache.get(key)
            if hit is None:
                return None
            stored_at, result = hit
            if self._clock() - stored_at > self._ttl_s:
                del self._cache[key]
                return None
            return result

    def _lookup(self, doi: str | None, pmid: str | None, notes: list[str]) -> RetractionResult:
        """Europe PMC first (it can supply the DOI for a PMID), then Crossref on the DOI."""
        europepmc, record_doi, record_pmid, epmc_notes = self._ask_europepmc(doi, pmid)
        notes = [*notes, *epmc_notes]
        if doi is None and record_doi is not None:
            doi = record_doi
            notes.append(f"DOI {record_doi} taken from the Europe PMC record for PMID {pmid}")
        if pmid is not None and record_pmid is not None and record_pmid != pmid:
            notes.append(f"the PMID given ({pmid}) differs from Europe PMC's PMID for this DOI ({record_pmid})")
            europepmc = europepmc.model_copy(
                update={"found_record": False, "notices": [], "detail": "identifier mismatch: DOI and PMID name different records"}
            )
        if doi is None:
            crossref = SourceAnswer(
                source="crossref", answered=False, error="NoDOI",
                detail="no DOI was given or found, and Crossref is searched by DOI only",
            )
        else:
            crossref = self._ask_crossref(doi)
        if crossref.detail and crossref.found_record:
            notes.append(crossref.detail)
        return combine(
            crossref, europepmc, doi=doi, pmid=pmid or record_pmid, notes=notes,
            polite_pool=self._mailto is not None, checked_at=self._now().isoformat(),
        )

    def _ask_crossref(self, doi: str) -> SourceAnswer:
        """One Crossref works lookup; any failure becomes an unanswered SourceAnswer."""
        url = CROSSREF_WORKS_URL + quote(doi, safe="/")
        params = {"mailto": self._mailto} if self._mailto else None
        try:
            return parse_crossref_work(self._http.get_json(url, params, use_cache=False), doi)
        except (LLMError, ValueError, TypeError, OSError) as exc:
            return _failure("crossref", exc)

    def _ask_europepmc(
        self, doi: str | None, pmid: str | None
    ) -> tuple[SourceAnswer, str | None, str | None, list[str]]:
        """One Europe PMC search by DOI (or by PMID when no DOI); failures become an unanswered answer."""
        query = f'DOI:"{doi}"' if doi is not None else f"EXT_ID:{pmid} AND SRC:MED"
        params = {"query": query, "format": "json", "resultType": "core", "pageSize": "25"}
        try:
            payload = self._http.get_json(EUROPEPMC_SEARCH_URL, params, use_cache=False)
            return parse_europepmc_search(payload, doi=doi, pmid=pmid)
        except (LLMError, ValueError, TypeError, OSError) as exc:
            return _failure("europepmc", exc), None, None, []


def check_retraction(
    doi: Any = None,
    pmid: Any = None,
    *,
    checker: RetractionChecker | None = None,
    settings: Settings | None = None,
) -> RetractionResult:
    """Retraction status of one paper (contract 19.2); pass a shared `checker` to reuse its cache."""
    if checker is None:
        if settings is None:
            from bioagents.config import load_settings  # read at call time, never at import

            settings = load_settings()
        checker = RetractionChecker.from_settings(settings)
    return checker.check(doi=doi, pmid=pmid)
