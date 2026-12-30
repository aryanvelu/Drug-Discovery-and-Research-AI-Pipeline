"""Rate-limited, retrying HTTP client for NCBI E-utilities (contract section 9.3).

Facts below were read from NCBI's live documentation on 2026-10-29 (rule 10), not from memory:

* Base URL, usage limits, `tool`/`email`, `api_key`:
  https://www.ncbi.nlm.nih.gov/books/NBK25497/  ("A General Introduction to the E-utilities")
  - all requests go to https://eutils.ncbi.nlm.nih.gov/entrez/eutils/
  - "post no more than three URL requests per second" without an API key; with an API key a site "can
    post up to 10 requests per second by default" (higher rates only by request to NCBI)
  - `tool` (no internal spaces) and `email` (the developer's real address) should be sent on every request;
    the key goes in the `api_key` parameter. Over the limit NCBI answers with an error such as
    {"error":"API rate limit exceeded","count":"11"}
* Per-utility parameters (esearch retmax/datetype/mindate/maxdate, efetch db/id/retmode):
  https://www.nlm.nih.gov/dataguide/eutilities/utilities.html
* Large jobs should run off-peak (weekends, or 21:00-05:00 US Eastern on weekdays); ours are at most ~10
  papers per call, so no scheduling is needed.

The spacing itself is not implemented here. The documented limit is per IP, not per client object, and the
genomics clients reach this very host (`eutils.ncbi.nlm.nih.gov`) too, so the interval is enforced against
the process-wide clock of `bioagents.genomics.throttle` — the project's only implementation of request
spacing. A per-instance clock would hand every newly built client a free, unspaced request to NCBI.

Errors reuse bioagents.llm.errors so the shared backoff (bioagents.llm.retry.retry_wait) applies as is.
"""
from __future__ import annotations

import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from urllib.parse import urlsplit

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
from bioagents.config import is_usable_contact_email

logger = logging.getLogger(__name__)

EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
TOOL_NAME = "bioagents-literature"  # NCBI: a string with no internal spaces identifying this software

# The one host this client talks to, read from the base URL so the two cannot drift apart. Lower-cased,
# because the genomics clients key the shared throttle on the lower-cased hostname and the keys must be
# the same string for the spacing to actually be shared with them.
EUTILS_HOST = (urlsplit(EUTILS_BASE_URL).hostname or "").lower()

# Documented limits: 3 requests/s without a key, 10 requests/s with one. The intervals sit just above
# 1/3 s and 1/10 s so that timing jitter can never put a fourth (or eleventh) request inside one second.
MIN_INTERVAL_NO_KEY_S = 0.34
MIN_INTERVAL_WITH_KEY_S = 0.11

_PATH_RE = re.compile(r"[a-z]+\.(fcgi|cgi)")
_RATE_LIMIT_BODY = b"api rate limit exceeded"
_API_KEY_IN_TEXT = re.compile(r"(api_key=)[^&\s\"']+", re.IGNORECASE)


class _ApiKeyRedactor(logging.Filter):
    """Masks `api_key=...` in log records: httpx logs every request URL at INFO, and the key travels in the URL."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "api_key=" in message.lower():
            record.msg = _API_KEY_IN_TEXT.sub(r"\1***", message)
            record.args = ()
        return True


def _protect_api_key_in_logs() -> None:
    """Attach the redactor to the httpx/httpcore loggers once (never log the API key)."""
    for name in ("httpx", "httpcore"):
        target = logging.getLogger(name)
        if not any(isinstance(f, _ApiKeyRedactor) for f in target.filters):
            target.addFilter(_ApiKeyRedactor())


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


class NCBIClient:
    """Sends GET requests to E-utilities: adds tool/email/api_key, spaces requests, retries transient failures."""

    def __init__(
        self,
        email: str,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = 30.0,
        retry: RetryPolicy = RetryPolicy(),
        min_interval_s: float | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        throttle: HostThrottle | None = None,
    ) -> None:
        email = (email or "").strip()
        if not is_usable_contact_email(email):
            raise ValueError("NCBIClient needs a valid contact email (NCBI requires it)")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if min_interval_s is not None and min_interval_s < 0:
            raise ValueError("min_interval_s must be >= 0")
        self._email = email
        self._api_key = api_key or None
        if self._api_key:
            _protect_api_key_in_logs()
        self._retry = retry
        self._sleep = sleep
        self._clock = clock  # kept for subclasses; the spacing clock itself lives on the throttle
        self._rng = rng
        if min_interval_s is None:
            min_interval_s = MIN_INTERVAL_WITH_KEY_S if self._api_key else MIN_INTERVAL_NO_KEY_S
        self.min_interval_s: float = min_interval_s
        # The clock for this host is process-wide, not per client: NCBI's limit is per IP, and the
        # genomics clients reach the same host, so each new client must not get a free request.
        self._throttle = throttle if throttle is not None else throttle_for_clock(clock)
        self._http = httpx.Client(
            base_url=EUTILS_BASE_URL,
            transport=transport,
            timeout=timeout_s,
            headers={"User-Agent": TOOL_NAME},
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> NCBIClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def get(self, path: str, params: dict[str, str]) -> httpx.Response:
        """GET an E-utility (e.g. "esearch.fcgi"); retries 429/5xx/timeouts with backoff, raises on other 4xx."""
        if not _PATH_RE.fullmatch(path):
            raise ValueError(f"not an E-utilities script name: {path!r}")
        full = dict(params)
        full["tool"] = TOOL_NAME  # set last so callers cannot override identification or the key
        full["email"] = self._email
        if self._api_key:
            full["api_key"] = self._api_key
        attempt = 1
        while True:
            try:
                return self._attempt(path, full)
            except RetryableLLMError as exc:
                if attempt >= self._retry.max_attempts:
                    raise
                delay = retry_wait(self._retry, attempt, self._rng(), exc.retry_after_s)
                if delay is None:  # NCBI asked for longer than policy.max_delay_s: give up, do not wait
                    logger.warning(
                        "NCBI %s failed (%s); server asked for %.0fs, longer than the %.0fs limit; not retrying",
                        path, type(exc).__name__, exc.retry_after_s, self._retry.max_delay_s,
                    )
                    raise
                # Log the script name and error type only: never the query string, which holds the API key.
                logger.warning(
                    "NCBI %s failed (%s); retry %d/%d in %.2fs",
                    path, type(exc).__name__, attempt, self._retry.max_attempts - 1, delay,
                )
                self._sleep(delay)
                attempt += 1

    def _attempt(self, path: str, params: dict[str, str]) -> httpx.Response:
        """One rate-limited request; maps failures onto the shared error types."""
        self._wait_for_slot()
        try:
            response = self._http.get(path, params=params)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"NCBI request timed out ({type(exc).__name__})") from None
        except httpx.TransportError as exc:
            raise LLMConnectionError(f"NCBI connection failed ({type(exc).__name__})") from None
        status = response.status_code
        logger.debug("NCBI GET %s -> %d", path, status)
        if status == 429:
            raise LLMRateLimitError("NCBI rate limit (HTTP 429)", retry_after_s=_retry_after_seconds(response))
        if status >= 500:
            raise LLMServerError(f"NCBI server error (HTTP {status})", retry_after_s=_retry_after_seconds(response))
        if status in (401, 403):
            raise LLMAuthError(f"NCBI refused the request (HTTP {status}); check the registered tool/email/api_key")
        if status >= 400:
            raise LLMBadRequestError(f"NCBI rejected the request (HTTP {status})")
        if _RATE_LIMIT_BODY in response.content[:300].lower():
            # NCBI documents a JSON error body for exceeded rates; treat it like a 429 even if the status is 200.
            raise LLMRateLimitError("NCBI rate limit (error body)")
        return response

    def _wait_for_slot(self) -> None:
        """Sleep long enough that consecutive requests are at least `min_interval_s` apart.

        The interval is this client's (unchanged: NCBI's tighter one with a key, 3/s without); the clock
        it is measured against is shared with every other client in the process that talks to
        E-utilities, so a second client cannot hand itself an unspaced request to NCBI.
        """
        self._throttle.wait_for_slot(EUTILS_HOST, self.min_interval_s, self._sleep)


def local_name(tag: str) -> str:
    """Tag name without its XML namespace, e.g. "{http://www.niso.org/schemas/ali/1.0/}license_ref" -> "license_ref"."""
    return tag.rsplit("}", 1)[-1]


def xml_text(element: ET.Element, skip: frozenset[str] = frozenset()) -> str:
    """All text under `element` with inline markup (italics, sub/superscripts, links) flattened away.

    Children whose local tag name is in `skip` are dropped together with their content, but the text that
    follows them is kept. Whitespace runs collapse to single spaces.
    """
    parts: list[str] = [element.text or ""]
    # Iterative walk (hostile documents can nest thousands of levels deep): each stack entry is the element being
    # walked, whose tail is emitted once its children are exhausted, and an iterator over its children.
    stack: list[tuple[ET.Element | None, Iterator[ET.Element]]] = [(None, iter(element))]
    while stack:
        owner, children = stack[-1]
        child = next(children, None)
        if child is None:
            stack.pop()
            if owner is not None:
                parts.append(owner.tail or "")
        elif local_name(str(child.tag)) in skip:
            parts.append(child.tail or "")
        else:
            parts.append(child.text or "")
            stack.append((child, iter(child)))
    return " ".join("".join(parts).split())
