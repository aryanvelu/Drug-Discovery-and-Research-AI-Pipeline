"""On-disk cache for structure/sequence API responses (contract section 14.1).

Keyed by a hash of method, URL and request body. Only small metadata responses are cached (structure
coordinate files go straight to disk via `fetch_structure_file`). The cache never holds secrets: these
APIs need no credentials, response headers are filtered to a short allow-list, and a URL that looks like
it carries a key or token is not cached at all.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

# Headers worth keeping: the UniProt release is part of provenance, the rest help debugging.
CACHEABLE_HEADERS = frozenset(
    {"content-type", "etag", "last-modified", "date", "x-uniprot-release", "x-uniprot-release-date"}
)
MAX_CACHED_BYTES = 8_000_000  # a UniProt entry is ~0.5 MB; anything bigger is not metadata
_SECRET_IN_URL = re.compile(r"(?i)(api[_-]?key|apikey|token|secret|password|access[_-]?key|signature)=")


class CachedResponse(BaseModel):
    """One cached HTTP response: the body text plus the few headers we keep."""

    url: str
    status_code: int
    headers: dict[str, str] = {}
    text: str
    stored_at: float


def cache_key(method: str, url: str, body: bytes | None = None) -> str:
    """Stable cache key for one request (method, URL and body all take part)."""
    digest = hashlib.sha256()
    digest.update(f"{method.upper()} {url}".encode())
    digest.update(b"\n")
    digest.update(body or b"")
    return digest.hexdigest()


def filter_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Keep only the allow-listed response headers, lower-cased."""
    return {k.lower(): v for k, v in headers.items() if k.lower() in CACHEABLE_HEADERS}


class ResponseCache:
    """Reads and writes cached API responses under one caller-supplied directory."""

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        ttl_s: float | None = None,
        max_bytes: int = MAX_CACHED_BYTES,
        now: Callable[[], float] = time.time,
    ) -> None:
        if ttl_s is not None and ttl_s <= 0:
            raise ValueError("ttl_s must be > 0 or None")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        self.directory = Path(directory)
        self.ttl_s = ttl_s
        self.max_bytes = max_bytes
        self._now = now

    def path_for(self, key: str) -> Path:
        """Where the entry with this key lives."""
        return self.directory / f"{key}.json"

    def get(self, method: str, url: str, body: bytes | None = None) -> CachedResponse | None:
        """The cached response, or None on a miss, an expired entry or an unreadable file."""
        path = self.path_for(cache_key(method, url, body))
        try:
            raw = path.read_text(encoding="utf-8")
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            logger.warning("cache read failed for %s: %s", path.name, type(exc).__name__)
            return None
        try:
            entry = CachedResponse.model_validate_json(raw)
        except ValidationError:
            logger.warning("cache entry %s is not usable; ignoring it", path.name)
            return None
        if self.ttl_s is not None and self._now() - entry.stored_at > self.ttl_s:
            return None
        return entry

    def put(
        self,
        method: str,
        url: str,
        body: bytes | None,
        *,
        status_code: int,
        headers: Mapping[str, str],
        text: str,
    ) -> None:
        """Store one response; silently skips oversized bodies, secret-looking URLs and write failures."""
        if _SECRET_IN_URL.search(url):
            logger.debug("not caching a URL that appears to carry a credential")
            return
        if len(text.encode("utf-8")) > self.max_bytes:
            logger.debug("not caching %d-character response (over the cache size limit)", len(text))
            return
        entry = CachedResponse(
            url=url,
            status_code=status_code,
            headers=filter_headers(headers),
            text=text,
            stored_at=self._now(),
        )
        path = self.path_for(cache_key(method, url, body))
        temporary = path.with_suffix(".part")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(entry.model_dump()), encoding="utf-8")
            os.replace(temporary, path)  # atomic: a reader never sees a half-written entry
        except OSError as exc:
            logger.warning("cache write failed for %s: %s", path.name, type(exc).__name__)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
