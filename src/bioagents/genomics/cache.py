"""Disk-cached, rate-limited, retrying HTTP GET client for the public genomics sources (contract 13.1).

Every response body is cached under a caller-supplied directory, keyed by a hash of the request URL.
The cache holds response bodies only, and the key is built from the URL with credential and contact
parameters removed, so no secret and no contact address ever reaches the disk (contract 13.1, rule 8).

Facts taken from `research/02-genomics-mrna-singlecell.md` (verified live on 2026-10-29/30), not from memory:

* NCBI E-utilities: 3 requests/s per IP without an API key, 10/s with one; `tool` and `email` must be sent
  on every request (https://www.ncbi.nlm.nih.gov/books/NBK25497/).
* GTEx Portal API v2 (https://gtexportal.org/api/v2/), GDC API (https://api.gdc.cancer.gov), HGNC REST
  (https://rest.genenames.org) and MyGene.info (https://mygene.info) document no rate limit, so the same
  polite spacing is used for them (research "Rate limit" column: unknown).

The spacing itself is not kept here: the interval for a host is enforced against the process-wide clock of
`bioagents.genomics.throttle`, so several clients that can reach one host (nine of these hosts are reachable
from more than one pooled client) cannot each start with a free, unspaced request to it.

Transient failures (timeouts, connection errors, 429, 5xx) are retried with the shared exponential backoff
of `bioagents.llm.retry`; the error types come from `bioagents.llm.errors` so the whole project maps
failures the same way (contract 9.3).
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx

from bioagents.genomics.throttle import HostThrottle, throttle_for_clock
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
)
from bioagents.llm.retry import RetryPolicy, retry_wait

logger = logging.getLogger(__name__)

TOOL_NAME = "bioagents-genomics"  # NCBI: software identifier with no internal spaces
USER_AGENT = "bioagents-genomics/0.1 (Drug Discovery and Research AI Pipeline)"

# The model never supplies a URL (contract 13.1): only these hosts can be reached at all.
HGNC_HOST = "rest.genenames.org"
MYGENE_HOST = "mygene.info"
EUTILS_HOST = "eutils.ncbi.nlm.nih.gov"
NCBI_WWW_HOST = "www.ncbi.nlm.nih.gov"
NCBI_FTP_HOST = "ftp.ncbi.nlm.nih.gov"
GTEX_HOST = "gtexportal.org"
GDC_HOST = "api.gdc.cancer.gov"
ALLOWED_HOSTS: frozenset[str] = frozenset(
    {HGNC_HOST, MYGENE_HOST, EUTILS_HOST, NCBI_WWW_HOST, NCBI_FTP_HOST, GTEX_HOST, GDC_HOST}
)
NCBI_HOSTS: frozenset[str] = frozenset({EUTILS_HOST, NCBI_WWW_HOST, NCBI_FTP_HOST})

# Parameters that identify or authenticate us: never part of a cache key, never written beside a cached body.
_CREDENTIAL_PARAMS: frozenset[str] = frozenset(
    {"api_key", "apikey", "key", "token", "access_token", "email", "tool", "password", "secret"}
)

# Just above 1/3 s (and 1/10 s with a key) so timing jitter cannot push a fourth request into one second.
DEFAULT_MIN_INTERVAL_S = 0.34
MIN_INTERVAL_WITH_NCBI_KEY_S = 0.11

MAX_BODY_BYTES = 32 * 1024 * 1024  # these endpoints return metadata; anything larger is a wrong URL

_API_KEY_IN_TEXT = re.compile(r"(api_key=|apikey=|token=)[^&\s\"']+", re.IGNORECASE)

# One query parameter's value: a single string, or several strings for a parameter sent repeated.
QueryValue = str | tuple[str, ...]


class _CredentialRedactor(logging.Filter):
    """Masks `api_key=...` in log records: httpx logs every request URL at INFO and the key travels in the URL."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "api_key=" in message.lower() or "token=" in message.lower():
            record.msg = _API_KEY_IN_TEXT.sub(r"\1***", message)
            record.args = ()
        return True


def protect_credentials_in_logs() -> None:
    """Attach the redactor to the httpx/httpcore loggers once (never log a key)."""
    for name in ("httpx", "httpcore"):
        target = logging.getLogger(name)
        if not any(isinstance(f, _CredentialRedactor) for f in target.filters):
            target.addFilter(_CredentialRedactor())


def _stringify(params: Mapping[str, Any] | None) -> dict[str, QueryValue]:
    """Query parameters as strings, dropping None values.

    A list or tuple value is kept as a tuple of strings, which `httpx` sends as that parameter
    **repeated** (`t=A&t=B`) rather than as one comma-joined value. GTEx validates
    `tissueSiteDetailId` one value at a time and answers HTTP 422 to the comma-joined form
    (verified live 2026-11-06), and the same is true of other enum-per-value parameters. An empty
    sequence is dropped here, before either the key or the request is built, so the two cannot
    diverge by construction -- a stronger guarantee than relying on `httpx` to drop it too.

    Only a list or tuple counts as a repeated parameter. Any other iterable raises: a `set` has no
    stable order, so `str(value)` would put `"{'A', 'B'}"` on the wire AND give the same logical
    query a different cache key on every process. That is silent -- a malformed request and a cache
    that never hits -- which is the failure this function exists to prevent.
    """
    if not params:
        return {}
    out: dict[str, QueryValue] = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            items = tuple(str(item) for item in value if item is not None)
            if items:
                out[str(key)] = items
            continue
        if isinstance(value, (set, frozenset)) or (
            isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray, Mapping))
        ):
            raise TypeError(
                f"query parameter {key!r} is a {type(value).__name__}: pass a list or tuple. A set or "
                "an iterator has no stable order, so the cache key would change between runs."
            )
        out[str(key)] = str(value)
    return out


def cache_key(url: str, params: Mapping[str, Any] | None = None) -> str:
    """SHA-256 of the request URL with credential/contact parameters removed, so no secret enters the key.

    Keys are sorted, but the values of a repeated parameter keep the caller's order: the key then
    hashes exactly the query string that was sent, so two unlike requests can never share a cached
    body. A caller whose parameter is a set normalises the order itself (see `gtex.py`), which is what
    makes one logical query reuse one cache entry.
    """
    safe = {k: v for k, v in sorted(_stringify(params).items()) if k.lower() not in _CREDENTIAL_PARAMS}
    full = url if not safe else f"{url}?{urlencode(safe, doseq=True)}"
    return hashlib.sha256(full.encode("utf-8")).hexdigest()


class HttpCache:
    """Response bodies on disk, one file per request URL hash; never holds credentials."""

    def __init__(self, directory: Path, ttl_s: float | None = None, now: Callable[[], float] = time.time) -> None:
        if ttl_s is not None and ttl_s <= 0:
            raise ValueError("ttl_s must be > 0 or None")
        self.directory = Path(directory)
        self.ttl_s = ttl_s
        self._now = now

    def path_for(self, key: str) -> Path:
        """Where the body for this key lives."""
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("cache key must be a sha256 hex digest")
        return self.directory / f"{key}.body"

    def read(self, key: str) -> bytes | None:
        """Cached body, or None when absent, unreadable or older than the TTL."""
        path = self.path_for(key)
        try:
            if self.ttl_s is not None and self._now() - path.stat().st_mtime > self.ttl_s:
                return None
            return path.read_bytes()
        except OSError:
            return None

    def write(self, key: str, body: bytes) -> None:
        """Store a body; a failure to write is logged and ignored (the cache is an optimisation)."""
        path = self.path_for(key)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(path)  # atomic, so a crash cannot leave a half-written body in the cache
        except OSError as exc:
            logger.warning("could not cache response (%s): %s", type(exc).__name__, exc)


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Read a numeric Retry-After header, or None if absent or not a number of seconds."""
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


class GenomicsHTTPClient:
    """GETs public genomics APIs: host allow-list, polite spacing per host, retries, disk cache."""

    def __init__(
        self,
        cache: HttpCache | None = None,
        *,
        contact_email: str | None = None,
        ncbi_api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = 30.0,
        retry: RetryPolicy = RetryPolicy(),
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
        allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        throttle: HostThrottle | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if min_interval_s < 0:
            raise ValueError("min_interval_s must be >= 0")
        self._cache = cache
        self._contact_email = (contact_email or "").strip() or None
        self._ncbi_api_key = ncbi_api_key or None
        if self._ncbi_api_key:
            protect_credentials_in_logs()
        self._retry = retry
        self._allowed_hosts = allowed_hosts
        self.min_interval_s = min_interval_s
        self.ncbi_min_interval_s = MIN_INTERVAL_WITH_NCBI_KEY_S if self._ncbi_api_key else DEFAULT_MIN_INTERVAL_S
        self._sleep = sleep
        self._clock = clock  # kept for subclasses; the spacing clock itself lives on the throttle
        self._rng = rng
        # The clock for each host is process-wide, not per client: the rate limit we promise a host
        # is per IP, and nine hosts are reachable from more than one pooled client (throttle.py).
        self._throttle = throttle if throttle is not None else throttle_for_clock(clock)
        self._http = httpx.Client(transport=transport, timeout=timeout_s, headers={"User-Agent": USER_AGENT})

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> GenomicsHTTPClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def get_bytes(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        accept: str | None = None,
        use_cache: bool = True,
    ) -> bytes:
        """Response body for an allow-listed https URL; served from the cache when present."""
        host = self._check_url(url)
        key = cache_key(url, params)
        if use_cache and self._cache is not None:
            cached = self._cache.read(key)
            if cached is not None:
                logger.debug("cache hit for %s", host)
                return cached
        body = self._get_with_retries(host, url, self._request_params(host, params), accept)
        if use_cache and self._cache is not None:
            self._cache.write(key, body)
        return body

    def get_text(self, url: str, params: Mapping[str, Any] | None = None, **kw: Any) -> str:
        """Response body decoded as UTF-8 (undecodable bytes are replaced, never raised)."""
        return self.get_bytes(url, params, **kw).decode("utf-8", errors="replace")

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        accept: str = "application/json",
        use_cache: bool = True,
    ) -> Any:
        """Response body parsed as JSON; a malformed body raises ValueError.

        Only a body that parses is written to the cache, so a transient HTML error page answered with
        HTTP 200 is never cached. A cached body that no longer parses is ignored and fetched again.
        """
        host = self._check_url(url)
        caching = use_cache and self._cache is not None
        key = cache_key(url, params)
        if caching:
            cached = self._cache.read(key)
            if cached is not None:
                try:
                    return json.loads(cached)
                except ValueError:
                    logger.warning("cached body for %s is not valid JSON; fetching again", host)
        raw = self.get_bytes(url, params, accept=accept, use_cache=False)
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise ValueError(f"{host} returned a body that is not valid JSON") from None
        if caching:
            self._cache.write(key, raw)
        return parsed

    def exists(self, url: str, params: Mapping[str, Any] | None = None) -> bool:
        """True if a HEAD on the URL answers 2xx; False for 403/404 (never cached, no body downloaded)."""
        host = self._check_url(url)
        request_params = self._request_params(host, params)
        attempt = 1
        while True:
            try:
                self._wait_for_slot(host)
                response = self._http.head(url, params=request_params, follow_redirects=True)
                if response.status_code == 429:
                    raise LLMRateLimitError(
                        f"{host} rate limit (HTTP 429)", retry_after_s=_retry_after_seconds(response)
                    )
                if response.status_code >= 500:
                    raise LLMServerError(
                        f"{host} server error (HTTP {response.status_code})",
                        retry_after_s=_retry_after_seconds(response),
                    )
                return response.is_success
            except httpx.TimeoutException:
                exc: RetryableLLMError = LLMTimeoutError(f"{host} request timed out")
            except httpx.TransportError:
                exc = LLMConnectionError(f"{host} connection failed")
            except RetryableLLMError as retryable:
                exc = retryable
            attempt = self._sleep_before_retry(host, exc, attempt)

    def _check_url(self, url: str) -> str:
        """Allow only https URLs on known hosts; returns the host."""
        parts = urlsplit(url)
        if parts.scheme != "https":
            raise ValueError("only https URLs are allowed")
        host = (parts.hostname or "").lower()
        if host not in self._allowed_hosts:
            raise ValueError(f"host not allowed: {host!r}")
        return host

    def _request_params(self, host: str, params: Mapping[str, Any] | None) -> dict[str, QueryValue]:
        """Query parameters plus NCBI's required identification (set last, so a caller cannot override it)."""
        full = _stringify(params)
        if host in NCBI_HOSTS:
            full["tool"] = TOOL_NAME
            if self._contact_email:
                full["email"] = self._contact_email
            if self._ncbi_api_key:
                full["api_key"] = self._ncbi_api_key
        return full

    def _get_with_retries(
        self, host: str, url: str, params: dict[str, QueryValue], accept: str | None
    ) -> bytes:
        """One GET with exponential-backoff retries on transient failures."""
        attempt = 1
        while True:
            try:
                return self._attempt(host, url, params, accept)
            except RetryableLLMError as exc:
                attempt = self._sleep_before_retry(host, exc, attempt)

    def _sleep_before_retry(self, host: str, exc: RetryableLLMError, attempt: int) -> int:
        """Wait before the next attempt, or re-raise when attempts are used up or the wait is too long."""
        if attempt >= self._retry.max_attempts:
            raise exc
        delay = retry_wait(self._retry, attempt, self._rng(), exc.retry_after_s)
        if delay is None:  # the server asked for longer than the policy allows: give up instead of waiting
            logger.warning(
                "%s failed (%s); server asked for %.0fs, longer than the %.0fs limit; not retrying",
                host, type(exc).__name__, exc.retry_after_s, self._retry.max_delay_s,
            )
            raise exc
        # Log the host and error type only: the query string can hold the API key.
        logger.warning(
            "%s failed (%s); retry %d/%d in %.2fs",
            host, type(exc).__name__, attempt, self._retry.max_attempts - 1, delay,
        )
        self._sleep(delay)
        return attempt + 1

    def _attempt(self, host: str, url: str, params: dict[str, QueryValue], accept: str | None) -> bytes:
        """One rate-limited request; maps failures onto the shared error types."""
        self._wait_for_slot(host)
        headers = {"Accept": accept} if accept else None
        try:
            response = self._http.get(url, params=params, headers=headers, follow_redirects=True)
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
        if status >= 400:
            raise LLMBadRequestError(f"{host} rejected the request (HTTP {status})")
        body = response.content
        if len(body) > MAX_BODY_BYTES:
            raise LLMBadRequestError(f"{host} returned {len(body)} bytes, more than this client accepts")
        if b"api rate limit exceeded" in body[:300].lower():
            # NCBI documents a JSON error body for exceeded rates; treat it like a 429 even at HTTP 200.
            raise LLMRateLimitError(f"{host} rate limit (error body)")
        return body

    def _wait_for_slot(self, host: str) -> None:
        """Sleep so that consecutive requests to one host are at least the minimum interval apart.

        The interval is this client's (unchanged: NCBI's tighter one with a key, the polite default
        otherwise); the clock it is measured against is shared with every other client in the
        process, so a second client cannot hand itself a free request to the same host.
        """
        interval = self.ncbi_min_interval_s if host in NCBI_HOSTS else self.min_interval_s
        self._throttle.wait_for_slot(host, interval, self._sleep)


def sha256_hex(data: bytes) -> str:
    """SHA-256 of raw bytes as hex: used for the `data_hash` of a metadata file (contract 13.1)."""
    return hashlib.sha256(data).hexdigest()
