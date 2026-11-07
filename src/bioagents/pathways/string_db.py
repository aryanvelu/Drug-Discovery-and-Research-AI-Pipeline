"""STRING 12.5 client for agent 13: identifier resolution, networks and interaction partners (18.2).

The rule this module exists to enforce: **a STRING combined score is not a probability of physical binding
and not evidence of a direct interaction** (contract 18.0). An `Edge` therefore cannot exist without all
seven channel scores, and there is deliberately no accessor, helper or statement here that returns or
prints the combined `score` on its own. An edge whose score is carried by text mining is labelled
`text_mining_driven`, because text mining measures co-mention in papers, not biology - the same failure the
Open Targets datatype-breakdown rule of wave 6 exists to stop.

The module is named `string_db.py`, never `string.py`, which would shadow the standard library.

Every call goes to the **version-pinned** host `https://version-12-5.string-db.org`, never bare
`string-db.org`, so an upstream version bump cannot change our numbers under us, and every edge records the
version it came from (contract 18.0: edges from different STRING versions are never combined).
`caller_identity=bioagents_research` is attached by the client itself, and the client spaces requests one
second apart, as STRING's API documentation requires. STRING asks that the API be used for occasional
access only, so nothing here loops over a gene list.

Verified live on 2026-11-05 against the pinned host, not from memory:

* `/api/json/version` -> `[{"string_version": "12.5", "stable_address": "https://version-12-5.string-db.org"}]`.
* `/api/json/network?identifiers=LRRK2%0DSNCA&species=9606` -> one row: LRRK2 `9606.ENSP00000298910` /
  SNCA `9606.ENSP00000500990`, `score` 0.986, `escore` 0.802, `tscore` 0.93, `ascore` 0.085, and
  `nscore`/`fscore`/`pscore`/`dscore` 0. Its largest channel is text mining, so this module labels it
  text-mining driven and never reports 0.986 as measured binding.
* Identifiers are separated by a **carriage return** (`%0D`); httpx encodes `"\r"` that way.
* All score fields arrive as JSON numbers; ids and names as strings. `ncbiTaxonId` arrives as the string
  `"9606"` from `/network` and as the number `9606` from `/interaction_partners`, so it is coerced.
* `/get_string_ids` with a mix of real and fake symbols answers HTTP 200 and simply **omits** the rows that
  did not map (`echo_query=1` gives `queryIndex`/`queryItem`, which is how we know which input is missing).
  When *nothing* maps it answers **HTTP 404** with a JSON body `[{"Error": "nothing found", ...}]`, and
  `/network` with an unknown identifier answers HTTP 404 with `{"Error": "not found"}`. A plain client would
  turn that absence into a request failure, so `StringHTTPClient` reads those bodies instead.
* `/network` with a **single** identifier is expanded by STRING: one LRRK2 id returned 27 edges over 11
  nodes (10 interactors added). `network()` therefore requires at least two identifiers, so a caller can
  never mistake an expanded neighbourhood for "the network of the genes I asked about".
* An empty list at HTTP 200 is a real answer: "no edge at or above this threshold", never a failure.

STRING data is CC BY 4.0 with attribution required (`STRING_LICENCE`); the tier of an edge record is
`database`.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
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

EvidenceTier = Literal["literature", "database", "computational_prediction"]
DATABASE_TIER: EvidenceTier = "database"

# The version-pinned host (contract 18.0). Bare string-db.org is never used.
STRING_VERSION = "12.5"
STRING_HOST = "version-12-5.string-db.org"
STRING_API_BASE = f"https://{STRING_HOST}/api/json"
STRING_HOSTS: frozenset[str] = frozenset({STRING_HOST})
STRING_SOURCE = f"STRING v{STRING_VERSION} REST API ({STRING_API_BASE})"

# STRING's API documentation requires a caller identity on every call and one second between calls.
CALLER_IDENTITY = "bioagents_research"
DEFAULT_MIN_INTERVAL_S = 1.05  # a little over one second so timing jitter cannot make it two per second
IDENTIFIER_SEPARATOR = "\r"  # STRING's separator; httpx sends it as %0D

HUMAN_TAXON = 9606  # human biology only (CLAUDE.md scope); no other species is accepted

DEFAULT_REQUIRED_SCORE = 700  # contract 18.0
MAX_REQUIRED_SCORE = 1_000
DEFAULT_LIMIT = 20
MAX_LIMIT = 50  # contract 18.2
MAX_IDENTIFIERS = 100  # our own cap: the API is for occasional access, not bulk work
MAX_IDENTIFIER_LENGTH = 100
MAX_UNMAPPED_FRACTION = 0.1  # above this, resolution refuses instead of shrinking the list silently
MIN_NETWORK_IDENTIFIERS = 2  # one identifier makes STRING add 10 interactors of its own (verified live)

# The seven evidence channels behind a combined score, in STRING's own order.
CHANNELS: tuple[str, ...] = ("nscore", "fscore", "pscore", "ascore", "escore", "dscore", "tscore")
CHANNEL_LABELS: dict[str, str] = {
    "nscore": "neighbourhood (conserved gene neighbourhood)",
    "fscore": "fusion (gene fusion events)",
    "pscore": "co-occurrence (phylogenetic co-occurrence)",
    "ascore": "co-expression",
    "escore": "experiments (experimentally determined interactions)",
    "dscore": "databases (curated pathway databases)",
    "tscore": "text mining (co-mention in the literature)",
}
# A text-mining-dominated edge is flagged above these thresholds even when another channel is larger.
TEXT_MINING_SCORE_FLOOR = 0.7
HARD_EVIDENCE_CEILING = 0.4  # escore + dscore below this leaves little but co-mention

_STRING_PROTEIN_ID_RE = re.compile(rf"^{HUMAN_TAXON}\.ENSP[0-9]{{6,15}}$")
# A symbol or accession a human might type. The separator characters and URL punctuation are excluded so
# that no input can inject a second identifier or a second query parameter.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/+-]{0,99}$")


class Licence(BaseModel):
    """Licence text and whether commercial use is allowed, for one data source."""

    model_config = ConfigDict(frozen=True)

    licence: str
    commercial_use_ok: bool


STRING_LICENCE = Licence(
    licence=(
        "STRING data: CC BY 4.0 (attribution required: STRING v12.5, string-db.org); third-party material "
        "incorporated into STRING keeps its own terms"
    ),
    commercial_use_ok=True,
)
ATTRIBUTION = f"STRING v{STRING_VERSION} (string-db.org), CC BY 4.0."

SCORE_NOTE = (
    "A STRING combined score is a confidence that a functional association exists. It is not a probability "
    "of physical binding and not evidence of a direct interaction, so it is never reported without the "
    "seven channel scores that produced it."
)
TEXT_MINING_NOTE = (
    "Text mining (tscore) measures how often two proteins are co-mentioned in the literature, not biology. "
    "An edge carried mainly by text mining is evidence that papers mention both proteins together."
)
HUB_BIAS_NOTE = (
    "STRING has hub and literature bias: a well-studied protein has more and higher-scoring edges than a "
    "poorly studied one, so edge counts reflect research attention as well as biology."
)
DISCLAIMER = (
    "Research use only. Every number here is quoted from STRING v"
    f"{STRING_VERSION} as STRING computed it, not produced by this agent."
)


class StringIdentifierNotFound(ValueError):
    """STRING answered "not found" for an identifier that was sent to a network endpoint."""


class UnmappedIdentifiers(ValueError):
    """Too many of the submitted identifiers did not map to a STRING protein, so nothing was analysed."""

    def __init__(self, message: str, *, mapping: IdMapping) -> None:
        super().__init__(message)
        self.mapping = mapping


# ------------------------------------------------------------------------------------------ HTTP client


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric Retry-After in seconds, or None (the same rule as the shared GET client)."""
    raw = response.headers.get("retry-after")
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


def _string_error_message(body: bytes) -> str | None:
    """STRING's own "not found" message from a JSON error body, or None when this is not such a body.

    STRING reports an unknown identifier as HTTP 404 with a JSON `Error` object. Only that shape counts as
    absence; any other 404 (a wrong path, an HTML page) stays a request failure, so "STRING does not know
    this protein" can never be confused with "the call broke".
    """
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    record = parsed[0] if isinstance(parsed, list) and parsed else parsed
    if not isinstance(record, dict) or "Error" not in record:
        return None
    message = " ".join(str(record.get("Error") or "not found").split())
    return message[:200]


class StringHTTPClient(GenomicsHTTPClient):
    """The shared GET client pinned to STRING 12.5: caller identity on every call, one call a second.

    Two things the shared client cannot do are added here: `caller_identity` is attached to every request
    by the client (STRING's terms require it, so it is not left to each caller to remember), and STRING's
    HTTP 404 "not found" bodies are read rather than raised, so an unknown identifier stays absence instead
    of becoming a request failure.
    """

    def _request_params(self, host: str, params: Mapping[str, Any] | None) -> dict[str, QueryValue]:
        """Query parameters plus `caller_identity`, set last so a caller cannot drop or override it."""
        full = super()._request_params(host, params)
        full["caller_identity"] = CALLER_IDENTITY
        return full

    def get_json_or_not_found(
        self, url: str, params: Mapping[str, Any] | None = None, *, use_cache: bool = True
    ) -> tuple[Any, str | None]:
        """(parsed JSON, None) for an answer, or (parsed error body, STRING's message) for a 404 "not found".

        Only clean answers are cached, so an absence is asked again next time rather than frozen on disk.
        """
        host = self._check_url(url)
        caching = use_cache and self._cache is not None
        key = cache_key(url, params)
        if caching and self._cache is not None:
            cached = self._cache.read(key)
            if cached is not None:
                try:
                    return json.loads(cached), None
                except ValueError:
                    logger.warning("cached body for %s is not valid JSON; fetching again", host)
        request_params = self._request_params(host, params)
        attempt = 1
        while True:
            try:
                raw, not_found = self._get_once(host, url, request_params)
                break
            except RetryableLLMError as exc:
                attempt = self._sleep_before_retry(host, exc, attempt)
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise ValueError(f"{host} returned a body that is not valid JSON") from None
        if not_found is None and caching and self._cache is not None:
            self._cache.write(key, raw)
        return parsed, not_found

    def _get_once(self, host: str, url: str, params: dict[str, QueryValue]) -> tuple[bytes, str | None]:
        """One spaced GET; failures mapped exactly as the shared client maps them, 404 bodies returned."""
        self._wait_for_slot(host)
        try:
            response = self._http.get(
                url, params=params, headers={"Accept": "application/json"}, follow_redirects=True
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
            raise LLMServerError(
                f"{host} server error (HTTP {status})", retry_after_s=_retry_after_seconds(response)
            )
        if status in (401, 403):
            raise LLMAuthError(f"{host} refused the request (HTTP {status})")
        if len(response.content) > MAX_BODY_BYTES:
            raise LLMBadRequestError(f"{host} returned {len(response.content)} bytes, more than this client accepts")
        if status == 404:
            message = _string_error_message(response.content)
            if message is not None:
                return response.content, message
        if status >= 400:
            raise LLMBadRequestError(f"{host} rejected the request (HTTP {status})")
        return response.content, None


def string_http_client(
    cache: HttpCache | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> StringHTTPClient:
    """STRING's own client: the pinned host only, one request a second, retries and the shared disk cache."""
    return StringHTTPClient(
        cache,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=max(min_interval_s, 0.0),
        allowed_hosts=STRING_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


# ------------------------------------------------------------------------------- argument checks (rule 4)


def check_species(value: int) -> int:
    """The NCBI taxon id, which may only be human (9606); raises ValueError for anything else."""
    if isinstance(value, bool) or not isinstance(value, int) or value != HUMAN_TAXON:
        raise ValueError(f"species must be {HUMAN_TAXON} (human only, project scope), got {value!r}")
    return HUMAN_TAXON


def check_required_score(value: int) -> int:
    """A STRING threshold on the 0-1000 scale; raises ValueError outside that range."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"required_score must be an integer between 0 and {MAX_REQUIRED_SCORE}, got {value!r}")
    if not 0 <= value <= MAX_REQUIRED_SCORE:
        raise ValueError(f"required_score must be between 0 and {MAX_REQUIRED_SCORE}, got {value}")
    return value


def check_limit(value: int) -> int:
    """How many partners one call may return: an integer from 1 to 50; raises ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"limit must be an integer between 1 and {MAX_LIMIT}, got {value!r}")
    if not 1 <= value <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}, got {value}")
    return value


def check_identifiers(values: Sequence[str]) -> list[str]:
    """Clean, de-duplicated identifiers for one STRING call; raises ValueError on anything suspicious.

    The carriage return that separates identifiers, and the characters that would start a new query
    parameter, are rejected rather than stripped: a value that could smuggle in a second identifier is a
    bug in the caller, not something to repair silently.
    """
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise ValueError("identifiers must be a sequence of strings, not a single string")
    cleaned: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError(f"identifier must be a string, got {type(value).__name__}")
        text = value.strip()
        if not text:
            continue
        if len(text) > MAX_IDENTIFIER_LENGTH or not _IDENTIFIER_RE.fullmatch(text):
            raise ValueError(f"not a usable identifier: {value!r}")
        if text not in cleaned:
            cleaned.append(text)
    if not cleaned:
        raise ValueError("no identifier was given")
    if len(cleaned) > MAX_IDENTIFIERS:
        raise ValueError(
            f"{len(cleaned)} identifiers were given; this client sends at most {MAX_IDENTIFIERS} per call, "
            "because STRING's API is for occasional access and bulk work needs the download files"
        )
    return cleaned


def check_string_ids(values: Sequence[str]) -> list[str]:
    """Resolved human STRING protein ids (`9606.ENSP...`); raises ValueError for a symbol or other species.

    Identifier resolution comes first (contract 18.0): the network endpoints take ids that
    `resolve_string_ids` produced, so a symbol that STRING would silently map to another gene (GBA1 -> GBA
    is a verified example) cannot reach them.
    """
    cleaned = check_identifiers(values)
    bad = [value for value in cleaned if not _STRING_PROTEIN_ID_RE.fullmatch(value)]
    if bad:
        raise ValueError(
            f"not resolved STRING protein ids: {bad!r}; resolve symbols with resolve_string_ids first "
            f"(a human id looks like {HUMAN_TAXON}.ENSP00000298910)"
        )
    return cleaned


# -------------------------------------------------------------------------------------------- models


class StringVersion(BaseModel):
    """What the pinned host says it is serving, read live from `/version`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    string_version: str = Field(min_length=1, max_length=32)
    stable_address: str = Field(min_length=1, max_length=200)


class StringId(BaseModel):
    """One input identifier as STRING resolved it, with the input it came from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_item: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)
    query_index: int = Field(ge=0)
    string_id: str = Field(min_length=1, max_length=64)
    preferred_name: str = Field(min_length=1, max_length=64)
    ncbi_taxon_id: int
    annotation: str = Field(default="", max_length=600)
    string_version: str = Field(min_length=1, max_length=32)

    @property
    def renamed(self) -> bool:
        """True when STRING's preferred name differs from the submitted symbol (GBA1 -> GBA, verified)."""
        return self.query_item.upper() != self.preferred_name.upper()


class IdMapping(BaseModel):
    """What mapped, what did not, and which STRING version answered."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    queried: tuple[str, ...]
    mapped: tuple[StringId, ...] = ()
    unmapped: tuple[str, ...] = ()
    string_version: str = Field(min_length=1, max_length=32)

    @property
    def string_ids(self) -> list[str]:
        """The resolved STRING protein ids, in the order the inputs were submitted."""
        return [entry.string_id for entry in self.mapped]

    @property
    def unmapped_fraction(self) -> float:
        """What share of the submitted identifiers STRING did not recognise (0.0 when none were sent)."""
        return len(self.unmapped) / len(self.queried) if self.queried else 0.0

    @property
    def renamed(self) -> list[StringId]:
        """The entries STRING resolved under a different name than the one submitted."""
        return [entry for entry in self.mapped if entry.renamed]


class Edge(BaseModel):
    """One STRING association with every channel score that produced its combined score.

    All seven channels are required fields, so an `Edge` cannot be built from a combined score alone, and
    no property here returns `score` by itself (contract 18.2).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    string_id_a: str = Field(min_length=1, max_length=64)
    string_id_b: str = Field(min_length=1, max_length=64)
    preferred_name_a: str = Field(min_length=1, max_length=64)
    preferred_name_b: str = Field(min_length=1, max_length=64)
    score: float = Field(ge=0.0, le=1.0)
    nscore: float = Field(ge=0.0, le=1.0)
    fscore: float = Field(ge=0.0, le=1.0)
    pscore: float = Field(ge=0.0, le=1.0)
    ascore: float = Field(ge=0.0, le=1.0)
    escore: float = Field(ge=0.0, le=1.0)
    dscore: float = Field(ge=0.0, le=1.0)
    tscore: float = Field(ge=0.0, le=1.0)
    ncbi_taxon_id: int = HUMAN_TAXON
    string_version: str = Field(min_length=1, max_length=32)

    @property
    def channels(self) -> dict[str, float]:
        """Every channel score, in STRING's order: the breakdown that must travel with the edge."""
        return {name: float(getattr(self, name)) for name in CHANNELS}

    @property
    def dominant_channel(self) -> str:
        """The largest channel, or "none" when STRING reports no channel score above zero.

        A tie is resolved by STRING's channel order, and `text_mining_driven` is computed separately so a
        tie between experiments and text mining still counts as text-mining driven.
        """
        channels = self.channels
        best = max(channels.values())
        if best <= 0.0:
            return "none"
        return next(name for name in CHANNELS if channels[name] == best)

    @property
    def text_mining_driven(self) -> bool:
        """True when this edge mostly reflects co-mention in papers rather than other evidence.

        Two cases (contract 18.2): text mining is the largest channel, or it is at least 0.7 while
        experiments plus databases stay under 0.4. The second case catches an edge that looks
        experimentally supported because some other channel is marginally larger.
        """
        if self.tscore <= 0.0:
            return False
        if self.tscore >= max(self.channels.values()):
            return True
        return self.tscore >= TEXT_MINING_SCORE_FLOOR and (self.escore + self.dscore) < HARD_EVIDENCE_CEILING

    @property
    def has_experimental_channel(self) -> bool:
        """True when STRING reports any experimental evidence for this edge (`escore` above zero)."""
        return self.escore > 0.0

    @property
    def pair(self) -> tuple[str, str]:
        """The two preferred names, in the order STRING returned them."""
        return (self.preferred_name_a, self.preferred_name_b)


# -------------------------------------------------------------------------------------------- parsing


def _rows(payload: Any, *, what: str) -> list[dict[str, Any]]:
    """The JSON array STRING returns as a list of records; any other shape is an error."""
    if not isinstance(payload, list):
        raise ValueError(f"STRING {what} returned a body that is not a JSON array")
    return [row for row in payload if isinstance(row, dict)]


def _text(value: Any, *, limit: int) -> str:
    """A STRING string field, whitespace-collapsed and length-capped (empty when absent)."""
    if value is None:
        return ""
    return " ".join(str(value).split())[:limit]


def _taxon(value: Any) -> int:
    """`ncbiTaxonId`, which arrives as a number from one endpoint and as a string from another."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return HUMAN_TAXON


def _channel_scores(row: Mapping[str, Any]) -> dict[str, float]:
    """The seven channel scores of one row; a missing or non-numeric channel raises ValueError.

    There is no fallback to zero here on purpose: a channel silently read as 0 would make a text-mined edge
    look like experimental evidence, which is exactly the failure this module exists to prevent.
    """
    scores: dict[str, float] = {}
    missing: list[str] = []
    for name in CHANNELS:
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            missing.append(name)
            continue
        scores[name] = float(value)
    if missing:
        raise ValueError(
            f"STRING returned an edge without its channel score(s) {missing}; a combined score is never "
            "reported without the channels that produced it"
        )
    return scores


def _edge_from_row(row: Mapping[str, Any], *, version: str) -> Edge:
    """One `Edge` from a `/network` or `/interaction_partners` record; an unusable row raises ValueError."""
    score = row.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("STRING returned an edge without a combined score")
    try:
        return Edge(
            string_id_a=_text(row.get("stringId_A"), limit=64),
            string_id_b=_text(row.get("stringId_B"), limit=64),
            preferred_name_a=_text(row.get("preferredName_A"), limit=64),
            preferred_name_b=_text(row.get("preferredName_B"), limit=64),
            score=float(score),
            ncbi_taxon_id=_taxon(row.get("ncbiTaxonId")),
            string_version=version,
            **_channel_scores(row),
        )
    except ValueError as exc:
        raise ValueError(f"STRING returned an edge this client cannot use: {exc}") from None


def _edges(payload: Any, *, what: str, version: str) -> list[Edge]:
    """Every edge in a STRING network answer; an empty list means "nothing at this threshold"."""
    return [_edge_from_row(row, version=version) for row in _rows(payload, what=what)]


def _log_ids_without_edges(edges: Sequence[Edge], ids: Sequence[str], *, what: str) -> list[str]:
    """The requested ids that appear in no returned edge, logged so a shrunken answer is visible.

    STRING answers HTTP 404 only when *none* of the submitted ids maps; an id it does not know alongside a
    known one is simply absent from the answer (verified live). That absence is reported here, because
    "no edge at this threshold" and "STRING never looked at this protein" are different facts.
    """
    present = {name for edge in edges for name in (edge.string_id_a, edge.string_id_b)}
    missing = [value for value in ids if value not in present]
    if missing:
        logger.info("STRING %s returned no edge mentioning %s", what, ", ".join(missing))
    return missing


# ---------------------------------------------------------------------------------------- public reads


def string_version(http: StringHTTPClient, *, use_cache: bool = False) -> StringVersion:
    """What the pinned host is serving, read live; raises ValueError if it is no longer STRING 12.5.

    The host is version-pinned, so this is a drift check rather than a lookup: if `version-12-5` ever
    answers with another release, failing is correct, because edges from two STRING versions are never
    combined (contract 18.0). It is not cached by default so the check cannot be answered from disk.
    """
    payload, not_found = http.get_json_or_not_found(f"{STRING_API_BASE}/version", use_cache=use_cache)
    if not_found is not None:
        raise ValueError(f"STRING did not report a version: {not_found}")
    rows = _rows(payload, what="version")
    if not rows:
        raise ValueError("STRING did not report a version")
    reported = _text(rows[0].get("string_version"), limit=32)
    address = _text(rows[0].get("stable_address"), limit=200) or f"https://{STRING_HOST}"
    if not reported.startswith(STRING_VERSION):
        raise ValueError(
            f"the pinned host {STRING_HOST} reports STRING version {reported!r}, not {STRING_VERSION}; "
            "stopping rather than mixing versions"
        )
    return StringVersion(string_version=reported, stable_address=address)


def check_mapping_coverage(
    mapping: IdMapping, *, max_unmapped_fraction: float = MAX_UNMAPPED_FRACTION
) -> IdMapping:
    """Return the mapping, or raise `UnmappedIdentifiers` naming what did not map when too much is missing.

    Analysing a list that quietly shrank is worse than refusing: the result would look like an answer about
    the genes that were asked for (contract 18.0, more than 10% unmapped).
    """
    if mapping.unmapped and mapping.unmapped_fraction > max_unmapped_fraction:
        percent = 100.0 * mapping.unmapped_fraction
        raise UnmappedIdentifiers(
            f"Refused: STRING v{mapping.string_version} does not recognise {len(mapping.unmapped)} of "
            f"{len(mapping.queried)} identifiers ({percent:.0f}%, above the "
            f"{100.0 * max_unmapped_fraction:.0f}% limit): {', '.join(mapping.unmapped)}. Correct or drop "
            "them and ask again; the remaining identifiers were not analysed.",
            mapping=mapping,
        )
    return mapping


def resolve_string_ids(
    http: StringHTTPClient,
    symbols: Sequence[str],
    *,
    species: int = HUMAN_TAXON,
    max_unmapped_fraction: float = MAX_UNMAPPED_FRACTION,
) -> IdMapping:
    """Resolve gene symbols or accessions to human STRING protein ids, recording every input that failed.

    Raises `UnmappedIdentifiers` (carrying the partial mapping) when more than `max_unmapped_fraction` of
    the inputs did not map; pass `max_unmapped_fraction=1.0` to inspect a mapping without that refusal.
    `IdMapping.renamed` shows where STRING's preferred name differs from the submitted symbol, which is a
    real trap: STRING resolves `GBA1` to `GBA`.
    """
    queried = check_identifiers(symbols)
    taxon = check_species(species)
    payload, not_found = http.get_json_or_not_found(
        f"{STRING_API_BASE}/get_string_ids",
        {
            "identifiers": IDENTIFIER_SEPARATOR.join(queried),
            "species": taxon,
            "limit": 1,  # one best match per input, so a row maps to exactly one submitted identifier
            "echo_query": 1,  # returns queryIndex/queryItem: the only way to see what did NOT map
        },
    )
    rows = [] if not_found is not None else _rows(payload, what="get_string_ids")
    if not_found is not None:
        logger.info("STRING recognised none of the %d identifier(s): %s", len(queried), not_found)
    mapped: list[StringId] = []
    taken: set[int] = set()
    for row in rows:
        entry = _string_id_from_row(row, queried=queried)
        if entry is None or entry.query_index in taken:
            continue
        taken.add(entry.query_index)
        mapped.append(entry)
    mapped.sort(key=lambda entry: entry.query_index)
    unmapped = tuple(symbol for index, symbol in enumerate(queried) if index not in taken)
    mapping = IdMapping(
        queried=tuple(queried), mapped=tuple(mapped), unmapped=unmapped, string_version=STRING_VERSION
    )
    logger.info(
        "STRING v%s mapped %d of %d identifier(s); unmapped: %s",
        STRING_VERSION, len(mapped), len(queried), list(unmapped) or "none",
    )
    return check_mapping_coverage(mapping, max_unmapped_fraction=max_unmapped_fraction)


def _string_id_from_row(row: Mapping[str, Any], *, queried: Sequence[str]) -> StringId | None:
    """One resolved identifier, or None when the row names no protein or no submitted input."""
    string_id = _text(row.get("stringId"), limit=64)
    preferred = _text(row.get("preferredName"), limit=64)
    if not string_id or not preferred:
        return None
    index = row.get("queryIndex")
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(queried):
        item = _text(row.get("queryItem"), limit=MAX_IDENTIFIER_LENGTH).upper()
        matches = [i for i, value in enumerate(queried) if value.upper() == item]
        if not matches:
            logger.warning("STRING returned a row for %r, which was not submitted", preferred)
            return None
        index = matches[0]
    return StringId(
        query_item=_text(row.get("queryItem"), limit=MAX_IDENTIFIER_LENGTH) or queried[index],
        query_index=index,
        string_id=string_id,
        preferred_name=preferred,
        ncbi_taxon_id=_taxon(row.get("ncbiTaxonId")),
        annotation=_text(row.get("annotation"), limit=600),
        string_version=STRING_VERSION,
    )


def network(
    http: StringHTTPClient,
    string_ids: Sequence[str],
    *,
    required_score: int = DEFAULT_REQUIRED_SCORE,
) -> list[Edge]:
    """The edges STRING holds **between** the given proteins, each with all seven channel scores.

    At least two ids are required: with a single identifier STRING expands the network with ten interactors
    of its own choosing (verified live), and an expanded neighbourhood is not "the network of the genes I
    asked about". Use `interaction_partners` for one protein. An empty list means no edge reaches
    `required_score`, which is an answer.

    An id STRING does not know raises `StringIdentifierNotFound` only when *none* of the ids maps: beside a
    known id, an unknown one is silently absent from STRING's answer, which is why the ids must come from
    `resolve_string_ids` and why ids with no edge are logged.
    """
    ids = check_string_ids(string_ids)
    score = check_required_score(required_score)
    if len(ids) < MIN_NETWORK_IDENTIFIERS:
        raise ValueError(
            f"network() needs at least {MIN_NETWORK_IDENTIFIERS} STRING ids; with one identifier STRING "
            "adds ten interactors of its own. Use interaction_partners() for a single protein."
        )
    payload, not_found = http.get_json_or_not_found(
        f"{STRING_API_BASE}/network",
        {
            "identifiers": IDENTIFIER_SEPARATOR.join(ids),
            "species": HUMAN_TAXON,
            "required_score": score,
        },
    )
    if not_found is not None:
        raise StringIdentifierNotFound(
            f"STRING v{STRING_VERSION} does not know one of the ids {ids}: {not_found}"
        )
    edges = _edges(payload, what="network", version=STRING_VERSION)
    _log_ids_without_edges(edges, ids, what="network")
    logger.info(
        "STRING v%s network: %d edge(s) among %d protein(s) at required_score %d",
        STRING_VERSION, len(edges), len(ids), score,
    )
    return edges


def interaction_partners(
    http: StringHTTPClient,
    string_ids: Sequence[str],
    *,
    required_score: int = DEFAULT_REQUIRED_SCORE,
    limit: int = DEFAULT_LIMIT,
) -> list[Edge]:
    """The highest-scoring partners STRING lists for the given proteins, each with its channel scores.

    `limit` is STRING's cap on partners per submitted protein (at most 50 here). An empty list means STRING
    lists no partner at or above `required_score`; it is never evidence that the protein has no partners.
    An id STRING does not know raises `StringIdentifierNotFound` only when none of the ids maps, so the ids
    must come from `resolve_string_ids`; ids that appear in no returned edge are logged.
    """
    ids = check_string_ids(string_ids)
    score = check_required_score(required_score)
    how_many = check_limit(limit)
    payload, not_found = http.get_json_or_not_found(
        f"{STRING_API_BASE}/interaction_partners",
        {
            "identifiers": IDENTIFIER_SEPARATOR.join(ids),
            "species": HUMAN_TAXON,
            "required_score": score,
            "limit": how_many,
        },
    )
    if not_found is not None:
        raise StringIdentifierNotFound(
            f"STRING v{STRING_VERSION} does not know one of the ids {ids}: {not_found}"
        )
    edges = _edges(payload, what="interaction_partners", version=STRING_VERSION)
    _log_ids_without_edges(edges, ids, what="interaction_partners")
    logger.info(
        "STRING v%s partners: %d edge(s) for %d protein(s) at required_score %d, limit %d",
        STRING_VERSION, len(edges), len(ids), score, how_many,
    )
    return edges


# ---------------------------------------------------------------------------------------------- views


def experiments_only(edges: Sequence[Edge]) -> list[Edge]:
    """The edges with any experimental evidence (`escore` above zero), in the order they were given.

    This is the owner's "experiments-only view" (contract 18.2). It filters, it does not re-score: an edge
    that survives still carries its text-mining channel and may still be `text_mining_driven`.
    """
    return [edge for edge in edges if edge.has_experimental_channel]


def text_mining_driven_edges(edges: Sequence[Edge]) -> list[Edge]:
    """The edges whose score is carried by co-mention in the literature rather than by other evidence."""
    return [edge for edge in edges if edge.text_mining_driven]


def channel_text(edge: Edge) -> str:
    """The channel breakdown of one edge as text, e.g. "experiments 0.80, text mining 0.93"."""
    parts = [
        f"{CHANNEL_LABELS[name].split(' (')[0]} {value:.3g}"
        for name, value in edge.channels.items()
        if value > 0.0
    ]
    return ", ".join(parts) if parts else "no channel score above zero"


def edge_statement(edge: Edge) -> str:
    """One sentence about an edge that always carries its channels and its text-mining label.

    This is the only text helper in the module, and it cannot print the combined score without the
    breakdown: the two are built in the same string.
    """
    label = (
        "text-mining driven (co-mention in the literature, not measured interaction)"
        if edge.text_mining_driven
        else f"largest channel: {CHANNEL_LABELS.get(edge.dominant_channel, edge.dominant_channel)}"
    )
    return (
        f"STRING v{edge.string_version} scores {edge.preferred_name_a}-{edge.preferred_name_b} "
        f"({edge.string_id_a}, {edge.string_id_b}) at {edge.score:.3g} combined, from {channel_text(edge)}; "
        f"{label}. A combined score is a confidence of functional association, not of physical binding."
    )
