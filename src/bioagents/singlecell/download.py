"""Streaming, size-capped, LRU-evicting H5AD downloader (contract 15.5).

The shared genomics client refuses bodies over 32 MB, and a per-cell-type SEA-AD file is 0.05-17 GB, so this
module streams to disk itself. Rules, in the order they are applied:

1. Licence gate first: a collection that is not on the owner's allow-list is refused before any byte moves.
2. The URL is the one the curation API returned in `assets[].url`, never built here. It must be https, on the
   asset host seen in the API (`datasets.cellxgene.cziscience.com`, verified 2026-11-03), and its file name must
   be `<dataset_version_id>.h5ad`, which is how every verified asset is named. Redirects are not followed.
3. The declared size must be at most `Settings.sc_max_file_gb` and fit the cache budget. Sizes are decimal GB:
   the API's 510,959,572 bytes is the "0.51 GB" Microglia-PVM MTG file.
4. Room is made first by evicting least-recently-used files this module created, then the body is streamed to
   a temp file in the cache directory, its final size is checked against the declared size, and it is renamed
   into place atomically.

Owner-approved bounded cache (rule 9): the owner set a 4 GB disk budget for single-cell files on 2026-11-03 and
asked for it to be enforced in code. Deleting our own cached copies to stay inside that budget is the approved
behaviour, so it does not need a per-file prompt. Eviction is limited to files this module recorded in its
manifest, inside its own cache directory (resolved paths compared, symlinks refused), with the recorded size.
Anything else in the directory is counted against the budget but never touched. The same rules apply when a
cache hit fails its re-check (size on every hit; SHA-256 when the file's mtime changed since it was recorded):
our own copy is removed from the manifest and deleted, and the file is downloaded again.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from bioagents.config import Settings
from bioagents.genomics.cache import USER_AGENT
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
from bioagents.singlecell.catalogue import CXG_ASSET_HOSTS, ScDataset
from bioagents.singlecell.licences import require_approved

logger = logging.getLogger(__name__)

BYTES_PER_GB = 1_000_000_000
MANIFEST_NAME = ".singlecell_cache_manifest.json"
CHUNK_BYTES = 1 << 20
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_CACHED_FILE_RE = re.compile(rf"^{_UUID}\.h5ad$")
_PART_SUFFIX = ".h5ad.part"

# One download or eviction at a time per process: tool calls run in worker threads, and a timed-out tool's
# thread keeps running, so two of them must never race on the manifest or the budget.
_CACHE_LOCK = threading.Lock()


class DownloadRefused(ValueError):
    """A download was refused before or during transfer (size, budget, URL or a file in the way)."""


def gb_to_bytes(gb: float) -> int:
    """Decimal gigabytes to bytes (the unit the curation API's sizes are quoted in)."""
    return int(gb * BYTES_PER_GB)


def check_asset_url(url: str, dataset_version_id: str) -> str:
    """The API-provided URL if it is https, on the allowed asset host and named after the version id."""
    parts = urlsplit(url or "")
    if parts.scheme != "https":
        raise DownloadRefused("Refused: the H5AD URL is not https")
    host = (parts.hostname or "").lower()
    if host not in CXG_ASSET_HOSTS:
        raise DownloadRefused(f"Refused: H5AD host {host!r} is not an allowed CELLxGENE asset host")
    if parts.query or parts.fragment or parts.username or parts.password or parts.port not in (None, 443):
        raise DownloadRefused("Refused: the H5AD URL carries parts an asset URL never has")
    if not re.fullmatch(_UUID, dataset_version_id or "") or parts.path != f"/{dataset_version_id}.h5ad":
        raise DownloadRefused("Refused: the H5AD URL does not name this dataset version's file")
    return url


def cached_file_name(dataset_version_id: str) -> str:
    """File name of a cached dataset version; raises for anything that is not a version id."""
    name = f"{dataset_version_id}.h5ad"
    if not _CACHED_FILE_RE.fullmatch(name):
        raise DownloadRefused("Refused: dataset_version_id is not a CELLxGENE version id")
    return name


# ------------------------------------------------------------------------------------------ manifest


def _manifest_path(cache_dir: Path) -> Path:
    return cache_dir / MANIFEST_NAME


def read_manifest(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """The files this module created in `cache_dir`, by name; empty when there is no readable manifest."""
    try:
        raw = json.loads(_manifest_path(cache_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, dict):
        return {}
    return {name: entry for name, entry in files.items() if isinstance(entry, dict) and _CACHED_FILE_RE.fullmatch(name)}


def _write_manifest(cache_dir: Path, files: dict[str, dict[str, Any]]) -> None:
    """Replace the manifest atomically."""
    tmp = cache_dir / f"{MANIFEST_NAME}.tmp"
    tmp.write_text(json.dumps({"files": files}, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(_manifest_path(cache_dir))


# ------------------------------------------------------------------------------------------ budget


def cache_usage_bytes(cache_dir: Path) -> int:
    """Bytes used by every H5AD and partial download directly in `cache_dir`, ours or not."""
    total = 0
    if not cache_dir.is_dir():
        return 0
    for path in cache_dir.iterdir():
        if path.name.endswith((".h5ad", _PART_SUFFIX)) and not path.is_symlink() and path.is_file():
            total += path.stat().st_size
    return total


def _owned_path(cache_dir: Path, name: str, entry: dict[str, Any]) -> Path | None:
    """The path of a file we created, or None when any ownership check fails (then it is never deleted)."""
    if not _CACHED_FILE_RE.fullmatch(name):
        return None
    path = cache_dir / name
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.resolve().parent != cache_dir.resolve():
            return None
        if path.stat().st_size != entry.get("bytes"):
            return None
    except OSError:
        return None
    return path


def evict_lru(cache_dir: Path, *, budget_bytes: int, reserve_bytes: int = 0, keep: frozenset[str] = frozenset()) -> list[str]:
    """Delete our least-recently-used files until usage + reserve fits the budget; returns the names deleted.

    Only manifest-listed files that pass `_owned_path` are candidates; files in `keep` are never deleted.
    """
    cache_dir = Path(cache_dir)
    files = read_manifest(cache_dir)
    deleted: list[str] = []
    order = sorted(files.items(), key=lambda item: float(item[1].get("last_used", 0.0)))
    for name, entry in order:
        if cache_usage_bytes(cache_dir) + reserve_bytes <= budget_bytes:
            break
        if name in keep:
            continue
        path = _owned_path(cache_dir, name, entry)
        if path is None:
            logger.warning("cache entry %s failed an ownership check; left in place", name)
            continue
        path.unlink()  # bounded, owner-approved cache: see the module docstring
        files.pop(name, None)
        deleted.append(name)
        logger.info("evicted cached single-cell file %s (%d bytes)", name, entry.get("bytes", 0))
    # Drop manifest rows whose file has gone, so they never count as ours again.
    files = {n: e for n, e in files.items() if (cache_dir / n).is_file()}
    if cache_dir.is_dir():
        _write_manifest(cache_dir, files)
    return deleted


# ------------------------------------------------------------------------------------------ streaming


def _retry_after(response: httpx.Response) -> float | None:
    """A numeric Retry-After header in seconds, or None."""
    try:
        value = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return value if value >= 0 else None


def _raise_for_status(response: httpx.Response, host: str) -> None:
    """Map an unsuccessful status onto the shared error types (429 and 5xx are retryable)."""
    status = response.status_code
    if status == 429:
        raise LLMRateLimitError(f"{host} rate limit (HTTP 429)", retry_after_s=_retry_after(response))
    if status >= 500:
        raise LLMServerError(f"{host} server error (HTTP {status})", retry_after_s=_retry_after(response))
    if status in (401, 403):
        raise LLMAuthError(f"{host} refused the download (HTTP {status})")
    if 300 <= status < 400:
        raise LLMBadRequestError(f"{host} answered with a redirect (HTTP {status}); redirects are not followed")
    if status >= 400:
        raise LLMBadRequestError(f"{host} rejected the download (HTTP {status})")


def _stream_once(
    client: httpx.Client, url: str, tmp: Path, declared: int, deadline: float, clock: Callable[[], float]
) -> str:
    """One streaming attempt into `tmp`; returns the SHA-256 of the body. Raises on any mismatch."""
    host = urlsplit(url).hostname or ""
    digest = hashlib.sha256()
    written = 0
    try:
        with client.stream("GET", url) as response:
            _raise_for_status(response, host)
            length = response.headers.get("content-length")
            if length is not None and length.isdigit() and int(length) != declared:
                raise DownloadRefused(
                    f"Refused: the server reports {int(length)} bytes but the API declared {declared}"
                )
            with tmp.open("wb") as handle:
                for chunk in response.iter_bytes(CHUNK_BYTES):
                    written += len(chunk)
                    if written > declared:
                        raise DownloadRefused("Refused: the body is larger than the declared size")
                    if clock() > deadline:
                        raise DownloadRefused("Refused: the download took longer than its time limit")
                    digest.update(chunk)
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
    except httpx.TimeoutException as exc:
        raise LLMTimeoutError(f"{host} download timed out ({type(exc).__name__})") from None
    except httpx.TransportError as exc:
        raise LLMConnectionError(f"{host} download failed ({type(exc).__name__})") from None
    if written != declared:  # a short body is a broken transfer: retry it
        raise LLMConnectionError(f"{host} sent {written} of {declared} bytes")
    return digest.hexdigest()


def _stream_with_retries(
    client: httpx.Client,
    url: str,
    tmp: Path,
    declared: int,
    *,
    retry: RetryPolicy,
    max_duration_s: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    rng: Callable[[], float],
) -> str:
    """Stream with the shared exponential backoff; transient failures restart the file from zero."""
    deadline = clock() + max_duration_s
    attempt = 1
    while True:
        try:
            return _stream_once(client, url, tmp, declared, deadline, clock)
        except RetryableLLMError as exc:
            if attempt >= retry.max_attempts:
                raise
            delay = retry_wait(retry, attempt, rng(), exc.retry_after_s)
            if delay is None or clock() + delay > deadline:
                raise
            logger.warning("H5AD download failed (%s); retry %d/%d in %.2fs",
                           type(exc).__name__, attempt, retry.max_attempts - 1, delay)
            sleep(delay)
            attempt += 1


def _refuse_if_too_big(dataset: ScDataset, settings: Settings) -> int:
    """The declared size in bytes, after the per-file cap and the cache budget are checked."""
    declared = dataset.h5ad_bytes
    if isinstance(declared, bool) or not isinstance(declared, int) or declared <= 0:
        raise DownloadRefused("Refused: the API declared no usable file size")
    cap = gb_to_bytes(settings.sc_max_file_gb)
    if declared > cap:
        raise DownloadRefused(
            f"Refused: the file is {declared / BYTES_PER_GB:.2f} GB, above the {settings.sc_max_file_gb:g} GB "
            "per-file limit (Settings.sc_max_file_gb)."
        )
    if declared > gb_to_bytes(settings.sc_cache_budget_gb):
        raise DownloadRefused("Refused: the file is larger than the whole single-cell cache budget")
    return declared


def _touch(cache_dir: Path, name: str, now: Callable[[], float]) -> None:
    """Mark a cached file as just used, for LRU order."""
    files = read_manifest(cache_dir)
    if name in files:
        files[name]["last_used"] = now()
        _write_manifest(cache_dir, files)


def download_h5ad(
    dataset: ScDataset,
    cache_dir: Path,
    *,
    settings: Settings,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
    max_duration_s: float = 3600.0,
    retry: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
    now: Callable[[], float] = time.time,
) -> Path:
    """The local path of a dataset's H5AD: from the cache, or streamed, size-checked and renamed into place."""
    require_approved(dataset.collection_id)  # licence gate before anything else
    url = check_asset_url(dataset.h5ad_url, dataset.dataset_version_id)
    declared = _refuse_if_too_big(dataset, settings)
    budget = gb_to_bytes(settings.sc_cache_budget_gb)
    if timeout_s <= 0 or max_duration_s <= 0:
        raise ValueError("timeout_s and max_duration_s must be > 0")
    cache_dir = Path(cache_dir)
    name = cached_file_name(dataset.dataset_version_id)
    final = cache_dir / name
    with _CACHE_LOCK:
        cache_dir.mkdir(parents=True, exist_ok=True)
        hit = _cache_hit(cache_dir, name, declared, now)
        if hit is not None:
            return hit
        evict_lru(cache_dir, budget_bytes=budget, reserve_bytes=declared)
        if cache_usage_bytes(cache_dir) + declared > budget:
            raise DownloadRefused(
                "Refused: the single-cell cache cannot make room inside its budget "
                f"({settings.sc_cache_budget_gb:g} GB, Settings.sc_cache_budget_gb) without touching files it "
                "did not create."
            )
        tmp = cache_dir / f".{dataset.dataset_version_id}{_PART_SUFFIX}"
        logger.info("downloading %s (%d bytes) from %s", name, declared, urlsplit(url).hostname)
        try:
            with httpx.Client(
                transport=transport, timeout=timeout_s, headers={"User-Agent": USER_AGENT}, follow_redirects=False
            ) as client:
                sha = _stream_with_retries(
                    client, url, tmp, declared, retry=retry, max_duration_s=max_duration_s,
                    sleep=sleep, clock=clock, rng=rng,
                )
            os.replace(tmp, final)  # atomic: a crash never leaves a half file under the final name
        finally:
            if tmp.exists():
                tmp.unlink()  # our own partial download, created above
        if final.stat().st_size != declared:
            final.unlink()  # our own file, just renamed into place
            raise DownloadRefused("Refused: the downloaded file does not have the declared size")
        files = read_manifest(cache_dir)
        stamp = now()
        files[name] = {
            "bytes": declared,
            "sha256": sha,
            "dataset_version_id": dataset.dataset_version_id,
            "created_at": stamp,
            "last_used": stamp,
            "mtime_ns": final.stat().st_mtime_ns,  # a later change of mtime triggers a SHA-256 re-check
        }
        _write_manifest(cache_dir, files)
        evict_lru(cache_dir, budget_bytes=budget, keep=frozenset({name}))
        return final


def _file_sha256(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _still_as_recorded(cache_dir: Path, name: str, entry: dict[str, Any], path: Path) -> bool:
    """True when a cached file still holds what was downloaded.

    Its size was already checked (`_owned_path`). The SHA-256 is re-computed only when the file's mtime differs
    from the recorded one (or none was recorded), so an unchanged file costs one stat per hit.
    """
    mtime_ns = path.stat().st_mtime_ns
    if entry.get("mtime_ns") == mtime_ns:
        return True
    if _file_sha256(path) != entry.get("sha256"):
        return False
    files = read_manifest(cache_dir)
    if name in files:
        files[name]["mtime_ns"] = mtime_ns  # same contents: remember the new mtime so the hash is not redone
        _write_manifest(cache_dir, files)
    return True


def _cache_hit(cache_dir: Path, name: str, declared: int, now: Callable[[], float]) -> Path | None:
    """The cached file when present with the declared size and its recorded contents; None when it must be
    (re)downloaded; refuses when a file we did not create is in the way."""
    final = cache_dir / name
    if not final.exists() and not final.is_symlink():
        return None
    entry = read_manifest(cache_dir).get(name)
    owned = _owned_path(cache_dir, name, entry) if entry is not None else None
    if entry is not None and owned is not None and entry.get("bytes") == declared:
        if _still_as_recorded(cache_dir, name, entry, owned):
            _touch(cache_dir, name, now)
            return final
        # Our own manifest-listed file, past the same ownership checks as eviction, with changed contents.
        logger.warning("cached %s no longer matches its recorded SHA-256; removing it and downloading again", name)
        owned.unlink()
        files = read_manifest(cache_dir)
        files.pop(name, None)
        _write_manifest(cache_dir, files)
        return None
    if entry is None and not final.is_symlink() and final.is_file() and final.stat().st_size == declared:
        # Same name and size but not in our manifest: use it read-only, never adopt it (so never evict it).
        logger.warning("using %s, which is not in the cache manifest, read-only", name)
        return final
    raise DownloadRefused(
        f"Refused: {name} already exists in the cache but does not match what this module recorded; it was "
        "left untouched. Ask the owner to inspect the cache directory."
    )


def cached_sha256(cache_dir: Path, dataset_version_id: str) -> str | None:
    """The SHA-256 recorded when a version was downloaded, or None."""
    entry = read_manifest(Path(cache_dir)).get(f"{dataset_version_id}.h5ad")
    value = entry.get("sha256") if entry else None
    return value if isinstance(value, str) else None
