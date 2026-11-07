"""Reactome Content Service client for agent 13's pathway context (contract 18.1).

What Reactome answers and what it does not: Reactome says which curated events a protein is a participant
in. **A pathway membership is not a mechanism** (contract 18.0). "Reactome v98 lists APP in R-HSA-114608
(Platelet degranulation)" is allowed; "APP drives platelet degranulation" is not, and no function in this
module produces wording of that kind. Everything here is `database` tier, licence CC0, human only.

Verified live on 2026-11-05 from this machine against the running service, not from memory:

* `GET /data/database/version` -> the bare string `98`, `Content-Type: text/plain`. So the release is read
  as text, not JSON, and `/data/database/name` returns `reactome`.
* `GET /data/mapping/UniProt/P05067/pathways?species=9606` -> a JSON **array** of 20 objects, camelCase,
  each with `dbId`, `displayName`, `stId`, `stIdVersion` ("R-HSA-114608.5"), `isInDisease`, `isInferred`,
  `releaseDate`, `speciesName`, `maxDepth`, `schemaClass` and `name` (a **list**). `displayName` and the
  entries of `name` can carry **trailing whitespace** ("Platelet degranulation "), which is stripped here.
* **Absence is HTTP 404, not an empty array.** `/data/mapping/UniProt/A6NFQ2/pathways?species=9606` ->
  404 with `{"code":404,"reason":"NOT_FOUND","url":...,"messages":["No pathways found for UniProt:A6NFQ2"],
  "targets":null}`. The shared GET client maps every 4xx to `LLMBadRequestError`, so reading that 404 as a
  failure is exactly the absence/failure inversion of wave 6. `ReactomeHTTPClient.get_json_or_absence`
  therefore inspects a 404 body: a Reactome `reason: NOT_FOUND` body is **`not_found`, a real answer**
  ("Reactome v98 lists no pathway for this protein"), and anything else - including a *wrong path* 404,
  which answers Spring's `{"timestamp","status","error","path"}` body with no `reason` (checked live on
  `/data/mapping/UniProt/P05067/bogus`) - stays an error, because our paths are fixed and a wrong-path 404
  means the API moved under us. A timeout, a connection failure, a 429 or a 5xx is an error and says so.
* `GET /data/query/R-HSA-114608` -> the event's own record plus `summation` (a list whose `text` is the
  curators' description), `hasEvent` (child events), `goBiologicalProcess`, `literatureReference`,
  `reviewStatus`, `orthologousEvent`. An unknown id -> 404 with `reason: NOT_FOUND`.
* `GET /data/event/R-HSA-114608/ancestors` -> a list of **branches**, each ordered from the event itself up
  to its top-level pathway: R-HSA-114608 -> R-HSA-76005 -> R-HSA-76002 -> R-HSA-109582 (Hemostasis,
  `schemaClass: TopLevelPathway`). A versioned id (`R-HSA-114608.5`) works on both detail endpoints.
* **The field names differ between endpoints**: the mapping and `/data/query` records use `isInferred` /
  `isInDisease`, while the `ancestors` records use `inferred` / `inDisease`. Both spellings are read.
* `isInferred` marks an electronically inferred event, which is weaker evidence than a curated one. No
  starter gene returned one on 2026-11-05 (APP, APOE, SNCA, LRRK2, TREM2, MAPT: 0 inferred), but the flag
  is kept and reported on every row and never used to drop a row.

Rate limit: Reactome publishes none, so one request per second is self-imposed in the client and bodies are
cached on disk. The release is read once per client (per run) and is part of the cache key of every other
read, so a release bump can never label a cached body from the previous release with the new release.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from bioagents.genomics.cache import (
    MAX_BODY_BYTES,
    GenomicsHTTPClient,
    HttpCache,
    QueryValue,
    cache_key,
)
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
)
from bioagents.llm.retry import RetryPolicy

logger = logging.getLogger(__name__)

# The model never supplies a URL (contract 18.0): only this host can be reached at all.
REACTOME_HOST = "reactome.org"
REACTOME_HOSTS: frozenset[str] = frozenset({REACTOME_HOST})
CONTENT_SERVICE = f"https://{REACTOME_HOST}/ContentService"
VERSION_URL = f"{CONTENT_SERVICE}/data/database/version"
UNIPROT_PATHWAYS_URL = f"{CONTENT_SERVICE}/data/mapping/UniProt/{{accession}}/pathways"
EVENT_QUERY_URL = f"{CONTENT_SERVICE}/data/query/{{st_id}}"
EVENT_ANCESTORS_URL = f"{CONTENT_SERVICE}/data/event/{{st_id}}/ancestors"

REACTOME_SOURCE = "Reactome Content Service (reactome.org/ContentService)"
REACTOME_LICENCE = (
    "Reactome data: CC0 1.0 (public domain dedication), https://reactome.org/license; citation requested. "
    "Reactome's code is Apache 2.0 and its illustrations are CC BY 4.0; neither is used here."
)
REACTOME_COMMERCIAL_USE_OK = True
DATABASE_TIER = "database"

# Human only (CLAUDE.md scope, contract 18.1): the species argument is fixed to this taxon id.
HUMAN_TAXON_ID = 9606
HUMAN_SPECIES_NAME = "Homo sapiens"

# Reactome publishes no rate limit, so we self-impose one request per second (contract 18.0). Just above a
# second so timing jitter cannot push a second request into the same second.
DEFAULT_MIN_INTERVAL_S = 1.05
# A Reactome release changes about quarterly; the release string itself is read live once per run and is
# part of every other read's cache key, so a stale body can never be labelled with a new release.
REACTOME_CACHE_TTL_S = 7 * 24 * 3600.0

MAX_CHILD_EVENTS = 50  # a pathway can hold hundreds of reactions; the total is always reported beside them
MAX_ANCESTOR_BRANCHES = 10
MAX_CHAIN_DEPTH = 50  # Reactome's hierarchy is a handful of levels deep; this is a safety bound
MAX_PUBMED_IDS = 20
MAX_SUMMARY_CHARS = 2_000
MAX_NAMES = 10

_UNIPROT_RE = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$")
# Human stable ids only: R-HSA-114608, optionally versioned (R-HSA-114608.5). Validated before it reaches a
# URL path, so no model argument can steer the request anywhere else.
_STABLE_ID_RE = re.compile(r"^R-HSA-[0-9]{1,12}(\.[0-9]{1,6})?$")
_RELEASE_RE = re.compile(r"^[0-9]{1,4}(\.[0-9]{1,4})?$")

# ------------------------------------------------------------------------------------------- wording

MEMBERSHIP_NOTE = (
    "Reactome lists which curated events a protein participates in. Membership is not a mechanism: it does "
    "not say the protein drives the pathway, acts through it, or is required for it."
)
INFERRED_NOTE = (
    "Flagged is_inferred: Reactome inferred this event electronically rather than curating it from "
    "experiments for this species, so it is weaker evidence than a curated event."
)
DISEASE_NOTE = (
    "Flagged is_in_disease: Reactome models this event in a disease context. That is how Reactome "
    "annotates the event, not a statement that this protein causes a disease."
)
RELEASE_NOTE = (
    "Reactome is a curated snapshot that changes with every release, so the release is recorded with every "
    "row. A pathway Reactome does not list may still exist in the literature."
)
NOT_FOUND_NOTE = (
    "Not found in this source: Reactome lists no such record. Reactome is curated and incomplete, so this "
    "is an absence in Reactome and NOT a negative result about the biology."
)


def not_found_statement(accession: str, release: str) -> str:
    """The sentence for a real absence: Reactome lists no pathway for this protein (a true answer)."""
    return (
        f"Reactome v{release} lists no pathway for UniProt {accession} in {HUMAN_SPECIES_NAME} "
        f"(taxon {HUMAN_TAXON_ID}). {NOT_FOUND_NOTE} It is not evidence that the protein has no pathway "
        "role."
    )


def membership_statement(accession: str, pathway: Pathway) -> str:
    """One membership as a fixed-template sentence, with the membership-is-not-mechanism caveat attached."""
    text = (
        f"Reactome v{pathway.reactome_release} lists UniProt {accession} in {pathway.st_id} "
        f'("{pathway.display_name}", {pathway.st_id_version or "unversioned"}). {MEMBERSHIP_NOTE}'
    )
    if pathway.is_inferred:
        text = f"{text} {INFERRED_NOTE}"
    if pathway.is_in_disease:
        text = f"{text} {DISEASE_NOTE}"
    return text


# -------------------------------------------------------------------------------------------- models


class Pathway(BaseModel):
    """One Reactome event a protein participates in, with the release it was read from.

    `is_inferred` and `is_in_disease` are carried on every row and no row is ever dropped for either
    (contract 18.1): an inferred event is kept and flagged so a reader can weigh it.
    """

    model_config = ConfigDict(extra="forbid")

    st_id: str = Field(min_length=1, max_length=32)
    st_id_version: str = Field(default="", max_length=48)
    db_id: int | None = None
    display_name: str = Field(min_length=1, max_length=500)
    is_in_disease: bool = False
    is_inferred: bool = False
    release_date: str = Field(default="", max_length=32)
    species_name: str = Field(default="", max_length=120)
    names: list[str] = Field(default_factory=list)
    schema_class: str = Field(default="", max_length=64)
    max_depth: int | None = None
    reactome_release: str = Field(min_length=1, max_length=32)
    evidence_tier: str = DATABASE_TIER


class EventRef(BaseModel):
    """A reference to another Reactome event: an ancestor in the hierarchy, or a child of a pathway."""

    model_config = ConfigDict(extra="forbid")

    st_id: str = Field(min_length=1, max_length=32)
    display_name: str = Field(default="", max_length=500)
    schema_class: str = Field(default="", max_length=64)
    is_inferred: bool = False
    is_in_disease: bool = False
    species_name: str = Field(default="", max_length=120)


class PathwayLookup(BaseModel):
    """Every pathway Reactome lists for one UniProt accession, with provenance; `database` tier.

    `status` is `"not_found"` when Reactome lists none (a real answer, never an error). An HTTP or
    transport failure does not produce this model at all: it raises, so a caller can never read a failure
    as an absence.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "not_found"] = "ok"
    reasons: list[str] = Field(default_factory=list)
    uniprot_accession: str = Field(min_length=1, max_length=16)
    species: int = HUMAN_TAXON_ID
    pathways: list[Pathway] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    source: str = REACTOME_SOURCE
    reactome_release: str = Field(min_length=1, max_length=32)
    retrieved_at: datetime
    evidence_tier: str = DATABASE_TIER
    licence: str = REACTOME_LICENCE
    commercial_use_ok: bool = REACTOME_COMMERCIAL_USE_OK
    notes: list[str] = Field(default_factory=list)


class PathwayDetail(BaseModel):
    """One Reactome event with its place in the event hierarchy; `database` tier.

    `ancestor_chains` runs from the event itself up to its top-level pathway, as Reactome returns it.
    `status` is `"not_found"` when Reactome has no such stable id.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "not_found"] = "ok"
    reasons: list[str] = Field(default_factory=list)
    st_id: str = Field(min_length=1, max_length=32)
    pathway: Pathway | None = None
    ancestor_chains: list[list[EventRef]] = Field(default_factory=list)
    top_level_pathways: list[EventRef] = Field(default_factory=list)
    child_events: list[EventRef] = Field(default_factory=list)
    child_events_total: int = Field(default=0, ge=0)
    summary_text: str = ""
    go_biological_process: str = ""
    pubmed_ids: list[int] = Field(default_factory=list)
    review_status: str = ""
    source: str = REACTOME_SOURCE
    reactome_release: str = Field(min_length=1, max_length=32)
    retrieved_at: datetime
    evidence_tier: str = DATABASE_TIER
    licence: str = REACTOME_LICENCE
    commercial_use_ok: bool = REACTOME_COMMERCIAL_USE_OK
    notes: list[str] = Field(default_factory=list)


class ReactomeAnswer(BaseModel):
    """One Content Service answer: either a parsed body, or Reactome's own "no such record" 404.

    `found=False` is an answer, not a failure. The `messages` are Reactome's own wording, kept verbatim.
    """

    model_config = ConfigDict(extra="forbid")

    found: bool
    payload: Any | None = None
    messages: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------------------------- HTTP


def reactome_absence_messages(body: bytes) -> list[str] | None:
    """Reactome's own "not found" messages from a 404 body, or None when the 404 is not one of those.

    None means the 404 did not come from Reactome's `NOT_FOUND` handler (a wrong path answers Spring's
    `{"timestamp","status","error","path"}` body instead), and the caller must treat it as an error.
    """
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or str(parsed.get("reason") or "").upper() != "NOT_FOUND":
        return None
    raw = parsed.get("messages")
    return [str(message)[:300] for message in raw if isinstance(message, str)] if isinstance(raw, list) else []


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric Retry-After in seconds, or None (the same rule as the shared GET client)."""
    raw = response.headers.get("retry-after")
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


class ReactomeHTTPClient(GenomicsHTTPClient):
    """The shared genomics client plus one GET that tells Reactome's "no such record" 404 from a failure.

    `genomics/cache.py` belongs to another piece, so this follows `targets/opentargets.py` and
    `singlecell/expression_atlas.py`: the extra method reuses the parent's host allow-list (`_check_url`),
    per-host spacing and lock (`_wait_for_slot`), retry policy with Retry-After (`_sleep_before_retry`),
    the same mapping onto `bioagents.llm.errors`, the same body cap and the same disk cache.
    """

    release_memo: str | None = None  # the release this client read, so it is fetched once per run

    def get_json_or_absence(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        key_extra: Mapping[str, Any] | None = None,
        use_cache: bool = True,
    ) -> ReactomeAnswer:
        """GET an allow-listed Reactome URL; a `NOT_FOUND` 404 comes back as `found=False`, not an error.

        `key_extra` adds values to the cache key without sending them (the release goes in there, so a
        cached body from an older release is never served as the new one). An absence is deliberately not
        cached: it is cheap to re-ask and a later release may list the record.
        """
        host = self._check_url(url)
        key = cache_key(url, {**dict(params or {}), **dict(key_extra or {})})
        if use_cache and self._cache is not None:
            cached = self._cache.read(key)
            if cached is not None:
                try:
                    return ReactomeAnswer(found=True, payload=json.loads(cached))
                except ValueError:
                    logger.warning("cached body for %s is not valid JSON; fetching again", host)
        attempt = 1
        while True:
            try:
                raw, messages = self._get_once(host, url, self._request_params(host, params))
                break
            except RetryableLLMError as exc:
                attempt = self._sleep_before_retry(host, exc, attempt)
        if raw is None:
            return ReactomeAnswer(found=False, messages=messages)
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise ValueError(f"{host} returned a body that is not valid JSON") from None
        if use_cache and self._cache is not None:
            self._cache.write(key, raw)
        return ReactomeAnswer(found=True, payload=parsed)

    def _get_once(
        self, host: str, url: str, params: Mapping[str, QueryValue]
    ) -> tuple[bytes | None, list[str]]:
        """One spaced GET: (body, []) on success, (None, messages) for Reactome's `NOT_FOUND` 404.

        Every other failure raises, mapped exactly as the parent maps a GET, so a transport problem can
        never look like an empty result.
        """
        self._wait_for_slot(host)
        try:
            response = self._http.get(
                url, params=dict(params), headers={"Accept": "application/json"}, follow_redirects=True
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{host} request timed out ({type(exc).__name__})") from None
        except httpx.TransportError as exc:
            raise LLMConnectionError(f"{host} connection failed ({type(exc).__name__})") from None
        status = response.status_code
        logger.debug("GET %s -> %d", host, status)
        if status == 429:
            raise LLMRateLimitError(f"{host} rate limit (HTTP 429)", retry_after_s=_retry_after_seconds(response))
        if status >= 500:
            raise LLMServerError(f"{host} server error (HTTP {status})", retry_after_s=_retry_after_seconds(response))
        if status in (401, 403):
            raise LLMAuthError(f"{host} refused the request (HTTP {status})")
        if status == 404:
            messages = reactome_absence_messages(response.content)
            if messages is not None:
                logger.info("Reactome has no such record: %s", "; ".join(messages) or "(no message given)")
                return None, messages
        if status >= 400:
            # Our paths are fixed, so a 4xx that is not Reactome's NOT_FOUND means the API moved under us.
            raise LLMBadRequestError(f"{host} rejected the request (HTTP {status})")
        if len(response.content) > MAX_BODY_BYTES:
            raise LLMBadRequestError(f"{host} returned {len(response.content)} bytes, more than this client accepts")
        return response.content, []


def reactome_http_client(
    cache: HttpCache | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> ReactomeHTTPClient:
    """Reactome's own client: that host only, one request per second, retries and the shared disk cache."""
    return ReactomeHTTPClient(
        cache,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=min_interval_s,
        allowed_hosts=REACTOME_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


# --------------------------------------------------------------------------------- argument checks


def check_uniprot_accession(value: str) -> str:
    """A UniProt accession, upper-cased; raises ValueError for anything else (isoforms included).

    An isoform accession (P05067-2) is refused rather than silently trimmed to the canonical protein: the
    two are different sequences and Reactome's answer for one is not the answer for the other.
    """
    cleaned = (value or "").strip().upper()
    if not _UNIPROT_RE.fullmatch(cleaned):
        raise ValueError(f"not a UniProt accession: {value!r} (expected e.g. P05067; isoforms are refused)")
    return cleaned


def check_species(value: int) -> int:
    """The species taxon id, which must be human 9606 (CLAUDE.md scope); raises ValueError otherwise."""
    if isinstance(value, bool):
        raise ValueError(f"species must be the taxon id {HUMAN_TAXON_ID}, not {value!r}")
    try:
        taxon = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"species must be the taxon id {HUMAN_TAXON_ID}, not {value!r}") from None
    if taxon != HUMAN_TAXON_ID:
        raise ValueError(
            f"species must be {HUMAN_TAXON_ID} ({HUMAN_SPECIES_NAME}): this project is human only"
        )
    return taxon


def check_stable_id(value: str) -> str:
    """A human Reactome stable id (R-HSA-114608, optionally versioned); raises ValueError otherwise."""
    cleaned = (value or "").strip().upper()
    if not _STABLE_ID_RE.fullmatch(cleaned):
        raise ValueError(f"not a human Reactome stable id: {value!r} (expected e.g. R-HSA-114608)")
    return cleaned


# ---------------------------------------------------------------------------------------- the release


def reactome_version(http: ReactomeHTTPClient, *, refresh: bool = False) -> str:
    """The Reactome release behind every row we quote (e.g. "98"), read once per client.

    Read live and uncached (`/data/database/version` is `text/plain`), then memoised on the client, so one
    run makes one request and every row in that run names the same release.
    """
    if not isinstance(http, ReactomeHTTPClient):
        raise TypeError("Reactome needs a ReactomeHTTPClient (see reactome_http_client)")
    if http.release_memo and not refresh:
        return http.release_memo
    text = http.get_text(VERSION_URL, accept="text/plain", use_cache=False).strip()
    if not _RELEASE_RE.fullmatch(text):
        raise ValueError(f"Reactome did not report a release number: {text[:80]!r}")
    http.release_memo = text
    return text


# -------------------------------------------------------------------------------------------- parsing


def _utcnow() -> datetime:
    """Current UTC time (injectable, so a test can fix the retrieval timestamp)."""
    return datetime.now(UTC)


def _text(value: Any, *, limit: int = 500) -> str:
    """A Reactome string field, trailing whitespace stripped and length-capped ("" when absent)."""
    if value is None or isinstance(value, (dict, list, bool)):
        return ""
    return " ".join(str(value).split())[:limit]


def _flag(record: Mapping[str, Any], *keys: str) -> bool:
    """A boolean flag under any of its spellings (`isInferred` on one endpoint, `inferred` on another)."""
    return any(record.get(key) is True for key in keys)


def _int_or_none(value: Any) -> int | None:
    """A JSON number as an int, or None when the field is absent or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _names(value: Any) -> list[str]:
    """Reactome's `name` list, stripped and capped; duplicates of the display name are kept as given."""
    if not isinstance(value, list):
        return []
    return [name for name in (_text(item) for item in value[:MAX_NAMES]) if name]


def _pathway_from(record: Any, release: str) -> Pathway | None:
    """One Pathway from a Reactome event record, or None when it names no stable id or display name."""
    if not isinstance(record, dict):
        return None
    st_id = _text(record.get("stId"), limit=32).upper()
    display_name = _text(record.get("displayName"))
    if not st_id or not display_name:
        return None
    return Pathway(
        st_id=st_id,
        st_id_version=_text(record.get("stIdVersion"), limit=48),
        db_id=_int_or_none(record.get("dbId")),
        display_name=display_name,
        is_in_disease=_flag(record, "isInDisease", "inDisease"),
        is_inferred=_flag(record, "isInferred", "inferred"),
        release_date=_text(record.get("releaseDate"), limit=32),
        species_name=_text(record.get("speciesName"), limit=120),
        names=_names(record.get("name")),
        schema_class=_text(record.get("schemaClass"), limit=64),
        max_depth=_int_or_none(record.get("maxDepth")),
        reactome_release=release,
    )


def _event_ref(record: Any) -> EventRef | None:
    """One EventRef from an ancestor or child-event record, or None when it names no stable id."""
    if not isinstance(record, dict):
        return None
    st_id = _text(record.get("stId"), limit=32).upper()
    if not st_id:
        return None
    return EventRef(
        st_id=st_id,
        display_name=_text(record.get("displayName")),
        schema_class=_text(record.get("schemaClass"), limit=64),
        is_inferred=_flag(record, "isInferred", "inferred"),
        is_in_disease=_flag(record, "isInDisease", "inDisease"),
        species_name=_text(record.get("speciesName"), limit=120),
    )


# --------------------------------------------------------------------------------------- public reads


def uniprot_pathways(
    http: ReactomeHTTPClient,
    accession: str,
    *,
    species: int = HUMAN_TAXON_ID,
    now: Callable[[], datetime] = _utcnow,
) -> PathwayLookup:
    """Every pathway Reactome lists for one UniProt accession, with release, licence and timestamp.

    Status `"not_found"` means Reactome lists no pathway for this protein, which is a true answer and is
    never an error; a transport or HTTP failure raises instead. Inferred and disease-context pathways are
    kept and flagged, and nothing is dropped: a record that cannot be read at all makes the whole read
    fail rather than shrink the list silently.
    """
    acc = check_uniprot_accession(accession)
    taxon = check_species(species)
    release = reactome_version(http)
    answer = http.get_json_or_absence(
        UNIPROT_PATHWAYS_URL.format(accession=acc),
        {"species": taxon},
        key_extra={"reactome_release": release},
    )
    retrieved_at = now()
    base: dict[str, Any] = {
        "uniprot_accession": acc,
        "species": taxon,
        "reactome_release": release,
        "retrieved_at": retrieved_at,
    }
    if not answer.found:
        return PathwayLookup(
            status="not_found",
            reasons=[not_found_statement(acc, release), *answer.messages],
            counts={"pathways": 0, "inferred": 0, "in_disease": 0},
            notes=[MEMBERSHIP_NOTE, RELEASE_NOTE],
            **base,
        )
    records = answer.payload
    if not isinstance(records, list):
        raise ValueError("Reactome returned a pathway mapping that is not a JSON array")
    pathways = [pathway for pathway in (_pathway_from(record, release) for record in records) if pathway]
    if records and not pathways:
        # Records arrived but none could be read: that is a changed response shape, not an absence.
        raise ValueError(
            f"Reactome returned {len(records)} pathway record(s) for {acc}, none of them with a readable "
            "stId and displayName"
        )
    if len(pathways) != len(records):
        raise ValueError(
            f"Reactome returned {len(records)} pathway record(s) for {acc} but only {len(pathways)} could "
            "be read; refusing to return a silently shortened list"
        )
    inferred = sum(1 for pathway in pathways if pathway.is_inferred)
    in_disease = sum(1 for pathway in pathways if pathway.is_in_disease)
    notes = [MEMBERSHIP_NOTE, RELEASE_NOTE]
    if inferred:
        notes.append(INFERRED_NOTE)
    if in_disease:
        notes.append(DISEASE_NOTE)
    logger.info(
        "Reactome v%s lists %d pathway(s) for %s (%d inferred, %d in a disease context)",
        release, len(pathways), acc, inferred, in_disease,
    )
    return PathwayLookup(
        status="ok" if pathways else "not_found",
        reasons=[] if pathways else [not_found_statement(acc, release)],
        pathways=pathways,
        counts={"pathways": len(pathways), "inferred": inferred, "in_disease": in_disease},
        notes=notes,
        **base,
    )


def pathways_for_uniprot(
    http: ReactomeHTTPClient, accession: str, *, species: int = HUMAN_TAXON_ID
) -> list[Pathway]:
    """The pathways Reactome lists for one UniProt accession (contract 18.1); empty means `not_found`.

    An empty list is Reactome's real answer "no pathway for this protein", never a failure: a failure
    raises. `uniprot_pathways` returns the same rows with the status, counts, notes and provenance, which
    is what a tool or an answer should carry.
    """
    return uniprot_pathways(http, accession, species=species).pathways


def _summary_text(record: Mapping[str, Any]) -> str:
    """Reactome's curator-written summation for an event, verbatim and capped ("" when it has none)."""
    summations = record.get("summation")
    for item in summations if isinstance(summations, list) else []:
        if isinstance(item, dict):
            text = _text(item.get("text"), limit=MAX_SUMMARY_CHARS)
            if text:
                return text
    return ""


def _go_biological_process(record: Mapping[str, Any]) -> str:
    """The GO biological process Reactome attaches to an event, as "GO:0002576 platelet degranulation"."""
    block = record.get("goBiologicalProcess")
    if not isinstance(block, dict):
        return ""
    accession = _text(block.get("accession"), limit=32)
    name = _text(block.get("displayName") or block.get("name"), limit=200)
    if not accession:
        return name
    return f"GO:{accession} {name}".strip()


def _pubmed_ids(record: Mapping[str, Any]) -> list[int]:
    """The PubMed ids of an event's literature references, capped (Reactome's own curation trail)."""
    out: list[int] = []
    references = record.get("literatureReference")
    for item in references if isinstance(references, list) else []:
        if not isinstance(item, dict):
            continue
        pmid = _int_or_none(item.get("pubMedIdentifier"))
        if pmid is not None and pmid > 0 and pmid not in out:
            out.append(pmid)
        if len(out) >= MAX_PUBMED_IDS:
            break
    return out


def _review_status(record: Mapping[str, Any]) -> str:
    """Reactome's review status for an event ("five stars (externally reviewed)"), quoted from the record.

    `reviewStatus` is an object, not a string (checked live), so the two readable parts are joined here.
    """
    block = record.get("reviewStatus")
    if not isinstance(block, dict):
        return _text(block, limit=64)
    label = _text(block.get("displayName"), limit=64)
    definition = _text(block.get("definition"), limit=100)
    if label and definition:
        return f"{label} ({definition})"
    return label or definition


def _taxon_ids(record: Mapping[str, Any]) -> list[int]:
    """The NCBI taxon ids Reactome records for an event, from its `species` list ([] when it has none)."""
    out: list[int] = []
    for item in record.get("species") if isinstance(record.get("species"), list) else []:
        if not isinstance(item, dict):
            continue
        raw = _text(item.get("taxId"), limit=16)
        if raw.isdigit() and int(raw) not in out:
            out.append(int(raw))
    return out


def _refs(records: Any, limit: int) -> list[EventRef]:
    """At most `limit` EventRefs from a JSON list of event records."""
    rows = records if isinstance(records, list) else []
    return [ref for ref in (_event_ref(record) for record in rows[:limit]) if ref]


def _ancestor_chains(http: ReactomeHTTPClient, st_id: str, release: str) -> tuple[list[list[EventRef]], list[str]]:
    """(the event-hierarchy branches for one event, notes); an absent hierarchy is a note, not a failure."""
    answer = http.get_json_or_absence(
        EVENT_ANCESTORS_URL.format(st_id=st_id), key_extra={"reactome_release": release}
    )
    if not answer.found:
        return [], [f"Reactome v{release} returns no event hierarchy for {st_id}. {NOT_FOUND_NOTE}"]
    branches = answer.payload
    if not isinstance(branches, list):
        raise ValueError("Reactome returned an event hierarchy that is not a JSON array")
    chains = [
        chain
        for chain in (_refs(branch, MAX_CHAIN_DEPTH) for branch in branches[:MAX_ANCESTOR_BRANCHES])
        if chain
    ]
    notes: list[str] = []
    if len(branches) > MAX_ANCESTOR_BRANCHES:
        notes.append(
            f"Reactome lists {len(branches)} hierarchy branches for {st_id}; the first "
            f"{MAX_ANCESTOR_BRANCHES} are shown."
        )
    return chains, notes


def pathway_detail(
    http: ReactomeHTTPClient, st_id: str, *, now: Callable[[], datetime] = _utcnow
) -> PathwayDetail:
    """One Reactome event and its place in the event hierarchy (contract 18.1), with provenance.

    Two reads: `/data/query/{stId}` for the event itself (its own record, the curators' summation, its
    child events, its GO process and its literature references) and `/data/event/{stId}/ancestors` for the
    hierarchy from the event up to its top-level pathway. Status `"not_found"` means Reactome has no such
    stable id, which is an answer; a transport or HTTP failure raises.
    """
    event_id = check_stable_id(st_id)
    release = reactome_version(http)
    answer = http.get_json_or_absence(
        EVENT_QUERY_URL.format(st_id=event_id), key_extra={"reactome_release": release}
    )
    base: dict[str, Any] = {
        "st_id": event_id,
        "reactome_release": release,
        "retrieved_at": now(),
    }
    if not answer.found:
        return PathwayDetail(
            status="not_found",
            reasons=[f"Reactome v{release} has no event {event_id}. {NOT_FOUND_NOTE}", *answer.messages],
            notes=[MEMBERSHIP_NOTE, RELEASE_NOTE],
            **base,
        )
    record = answer.payload
    if not isinstance(record, dict):
        raise ValueError("Reactome returned an event record that is not a JSON object")
    pathway = _pathway_from(record, release)
    if pathway is None:
        raise ValueError(f"Reactome returned an event record for {event_id} with no readable stId or name")
    children = record.get("hasEvent") if isinstance(record.get("hasEvent"), list) else []
    chains, notes = _ancestor_chains(http, event_id, release)
    notes = [MEMBERSHIP_NOTE, RELEASE_NOTE, *notes]
    if pathway.is_inferred:
        notes.append(INFERRED_NOTE)
    if pathway.is_in_disease:
        notes.append(DISEASE_NOTE)
    taxa = _taxon_ids(record)
    if (taxa and HUMAN_TAXON_ID not in taxa) or (
        pathway.species_name and pathway.species_name != HUMAN_SPECIES_NAME
    ):
        # Human only (CLAUDE.md scope). R-HSA ids are human by construction, so this says the record moved.
        notes.append(
            f"Reactome reports species {pathway.species_name or taxa or 'unknown'} for {event_id}, "
            f"not {HUMAN_SPECIES_NAME} (taxon {HUMAN_TAXON_ID})."
        )
    if len(children) > MAX_CHILD_EVENTS:
        notes.append(
            f"Reactome lists {len(children)} child event(s) for {event_id}; the first {MAX_CHILD_EVENTS} "
            "are shown and the total is reported beside them."
        )
    return PathwayDetail(
        pathway=pathway,
        ancestor_chains=chains,
        # The last entry of each branch is its top-level pathway (Reactome orders them event -> root).
        top_level_pathways=[chain[-1] for chain in chains if chain],
        child_events=_refs(children, MAX_CHILD_EVENTS),
        child_events_total=len([child for child in children if isinstance(child, dict)]),
        summary_text=_summary_text(record),
        go_biological_process=_go_biological_process(record),
        pubmed_ids=_pubmed_ids(record),
        review_status=_review_status(record),
        notes=notes,
        **base,
    )
