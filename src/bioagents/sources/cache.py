"""The second cache for external source responses: `source_cache` in Postgres, behind the one on disk.

Two caches, at the same level and keyed the same way. `genomics.cache.HttpCache` keeps one file per
request URL under the cache directory; `SourceCache` keeps one row per request URL in Postgres. Both
hold response bodies only, under the SHA-256 of the request URL with credential and contact parameters
removed (`genomics.cache.cache_key`), so neither holds a secret.

`TieredCache` puts them in order for one source. A read asks the disk, then the database, and writes a
body the database answered back to the disk, so the next read of it is local. A write stores the body in
both. Nothing about a request changes: same hosts, same headers, same spacing, same retries.

What the database copy is for: a cache directory is local to one machine and is routinely cold -- a fresh
container, a second API worker, a laptop whose temporary files were cleared. The bodies for one gene cost
seconds of fetching (the sources are rate-limited to a few requests a second each), and a second question
about that gene should not pay them again. The row survives where the file does not.

**The lifetime is 24 hours, and nobody has measured it.** `docs/ACCURACY.md` records the on-disk
lifetimes as uncalibrated placeholders -- 24 h for ClinicalTrials.gov, 7 days for the rest -- and this is
the same kind of value: a choice, not a measurement. It is the *shortest* of them on purpose, so that the
database can never serve a body the disk cache beside it would have treated as expired. Calibrating it
means sampling each source over time and recording when a body's content changes, which nobody has done.

`install_source_caches` is how a run gets them: the HTTP client pool hands out one client per source per
process, built by the first caller that asks for that slot, so pre-building the slots with a `TieredCache`
gives every later caller -- every CLI command and every agent-19 specialist -- the database-backed cache
without any of them asking for it. A process with no pool, and a process with no reachable database, keep
the disk cache alone.
"""
from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

# UNCALIBRATED: see the module docstring. The shortest of the on-disk lifetimes, so a body read from the
# database is never older than the file cache would have allowed.
SOURCE_CACHE_TTL_S: Final = 24 * 3600.0

# The largest body this cache keeps a row for. The clients accept up to 32 MB, and a body that big belongs
# on disk alone: one oversized insert is slow enough to risk the statement timeout, which would cost every
# later request a reconnect. A body past this is simply not stored, which is a cache miss and nothing more.
MAX_CACHED_BODY_BYTES: Final = 8 * 1024 * 1024

# How long the cache stops asking the database after a statement has failed twice in a row. Long enough
# that a database which is down is not polled by every request, short enough that a run started after the
# trouble passed uses the cache again. A pause ends by itself; only a failed connect, and `close`, are final.
FAILURE_PAUSE_S: Final = 60.0

_READ_SQL: Final = (
    "SELECT body FROM source_cache WHERE source = %s AND cache_key = %s "
    "AND fetched_at > now() - (%s * interval '1 second')"
)
_WRITE_SQL: Final = (
    "INSERT INTO source_cache (source, cache_key, gene, body) VALUES (%s, %s, %s, %s) "
    "ON CONFLICT (source, cache_key) DO UPDATE SET body = EXCLUDED.body, fetched_at = now(), "
    "gene = coalesce(EXCLUDED.gene, source_cache.gene)"
)
_PURGE_SQL: Final = "DELETE FROM source_cache WHERE fetched_at <= now() - (%s * interval '1 second')"

# The gene a prefetch is fetching for, read by `TieredCache.write` so a stored body can be read back by
# gene. A worker thread starts with an empty context, so each prefetch job sets it for itself.
_GENE: contextvars.ContextVar[str | None] = contextvars.ContextVar("bioagents_prefetch_gene", default=None)


@contextmanager
def current_gene(symbol: str | None) -> Iterator[None]:
    """Attribute every body stored inside this block to `symbol` (for reading the table, not for lookup)."""
    token = _GENE.set((symbol or "").strip() or None)
    try:
        yield
    finally:
        _GENE.reset(token)


def _fetch_row(cursor: Any) -> Any:
    return cursor.fetchone()


def _fetch_count(cursor: Any) -> int:
    return int(cursor.rowcount or 0)


def _close_quietly(conn: Any) -> None:
    try:
        conn.close()
    except Exception as exc:  # noqa: BLE001 - shutting a cache connection down cannot fail a run
        logger.debug("closing a source cache connection failed (%s)", type(exc).__name__)


class SourceCache:
    """Response bodies in Postgres: one row per (source, request URL hash), all with one lifetime.

    Holds one connection, opened on first use, because a cache read is a sub-millisecond indexed lookup and
    opening a connection for each one would cost more than the lookup. The connection is opened **outside**
    the data lock, and a caller that finds another thread already opening one takes a cache miss instead of
    queueing behind it: a connect is a network round trip, and nothing should wait on it to go and fetch.

    Failure is graded, because this object outlives a run -- on the API it lives as long as the process:

    * a statement that fails drops the connection and is **retried once on a fresh one**, because the
      ordinary reason is a connection that died while the machine idled (a suspended serverless compute, a
      dropped TCP connection), and a cache that gave up there would stay off for the life of the machine;
    * a statement that fails twice pauses the cache for `FAILURE_PAUSE_S`, so a database that is really
      unwell is not asked by every request, and the pause then ends by itself;
    * a **connect** that fails switches the cache off for good: there is nothing to reconnect to, and a
      run must not pay the connect timeout again on every request because Postgres is not running.

    Every failure is logged with its exception type only, never a DSN.
    """

    def __init__(self, conn_factory: Callable[[], Any], *, ttl_s: float = SOURCE_CACHE_TTL_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")
        self._conn_factory = conn_factory
        self.ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.Lock()          # guards the connection and the two failure states
        self._connect_lock = threading.Lock()  # held only while opening a connection, never with _lock
        self._conn: Any | None = None
        self._off = False                      # final: a failed connect, or close()
        self._paused_until = 0.0               # temporary: two statement failures in a row

    @property
    def available(self) -> bool:
        """False while the database is not being asked: closed, a failed connect, or a pause after failures."""
        with self._lock:
            return self._usable()

    def read(self, source: str, key: str) -> bytes | None:
        """The stored body for this request, or None when there is none, it is too old, or the DB is off."""
        row = self._query(_READ_SQL, (source, key, self.ttl_s), read=_fetch_row)
        if not row:
            return None
        body = row.get("body") if isinstance(row, dict) else row[0]
        return bytes(body) if body is not None else None

    def write(self, source: str, key: str, body: bytes, *, gene: str | None = None) -> None:
        """Store (or refresh) the body for this request, unless it is past `MAX_CACHED_BODY_BYTES`."""
        if len(body) > MAX_CACHED_BODY_BYTES:
            logger.info("a %s body of %d bytes is past the source cache's row limit and is not stored",
                        source, len(body))
            return
        self._query(_WRITE_SQL, (source, key, gene, body))

    def purge_expired(self) -> int:
        """Delete every row past the lifetime; the number deleted, or 0 when the database was not asked.

        Nothing else deletes a row: the lifetime only hides a row from a read, so without this the table
        keeps every body ever fetched. A run calls it once, after its report is saved.
        """
        return int(self._query(_PURGE_SQL, (self.ttl_s,), read=_fetch_count) or 0)

    def close(self) -> None:
        """Close the connection this cache holds, and stop using the database.

        Final on purpose: a late thread that writes after the pool has closed must not open a connection
        that nothing is left to close.
        """
        with self._lock:
            self._off = True
            self._drop_connection()

    # ------------------------------------------------------------------------------- internals

    def _usable(self) -> bool:
        """Lock held. False when the cache is off for good, or inside a pause after two failures."""
        return not self._off and self._clock() >= self._paused_until

    def _query(self, sql: str, params: tuple[Any, ...],
               read: Callable[[Any], Any] | None = None) -> Any:
        """Run one statement, reconnecting once if it fails; `read`'s value, or None if it was not run."""
        for attempt in (1, 2):
            conn = self._acquire()
            if conn is None:
                return None
            with self._lock:
                if conn is not self._conn:  # another thread dropped or replaced it while we waited
                    continue
                try:
                    cursor = conn.execute(sql, params)
                    value = read(cursor) if read is not None else None
                    conn.commit()
                    return value
                except Exception as exc:  # noqa: BLE001 - the cache is an optimisation, never a failure
                    self._statement_failed(attempt, exc)
        return None

    def _acquire(self) -> Any | None:
        """The connection to use, opened here on first use. None when the database is not to be asked."""
        with self._lock:
            if not self._usable():
                return None
            if self._conn is not None:
                return self._conn
        # Outside the data lock, and only one thread at a time: a second thread takes a cache miss (which
        # costs it one HTTP request) rather than blocking for the length of a connect it did not start.
        if not self._connect_lock.acquire(blocking=False):
            return None
        try:
            with self._lock:
                if not self._usable():
                    return None
                if self._conn is not None:
                    return self._conn
            try:
                conn = self._conn_factory()
            except Exception as exc:  # noqa: BLE001 - no database: disk only, for the rest of the process
                with self._lock:
                    self._off = True
                    logger.warning("the Postgres source cache is off for this process: connect failed (%s)",
                                   type(exc).__name__)
                return None
            with self._lock:
                if self._off:  # closed while this connection was being opened
                    _close_quietly(conn)
                    return None
                self._conn = conn
                return conn
        finally:
            self._connect_lock.release()

    def _statement_failed(self, attempt: int, exc: BaseException) -> None:
        """Lock held. Drop the connection so the retry opens a fresh one; pause after the second failure."""
        self._drop_connection()
        if attempt == 1:
            logger.info("a Postgres source cache statement failed (%s); retrying on a new connection",
                        type(exc).__name__)
            return
        self._paused_until = self._clock() + FAILURE_PAUSE_S
        logger.warning("the Postgres source cache is paused for %.0f s: a statement failed twice (%s)",
                       FAILURE_PAUSE_S, type(exc).__name__)

    def _drop_connection(self) -> None:
        """Lock held."""
        conn, self._conn = self._conn, None
        if conn is not None:
            _close_quietly(conn)


class TieredCache:
    """One source's on-disk cache with `source_cache` behind it; what an HTTP client is given instead.

    The interface is `HttpCache`'s, because that is what every source client calls: `read(key)`,
    `write(key, body)` and `path_for(key)`.
    """

    def __init__(self, disk: Any, db: SourceCache, source: str) -> None:
        if not source:
            raise ValueError("a tiered cache needs the name of its source")
        self.disk = disk
        self.db = db
        self.source = source

    def read(self, key: str) -> bytes | None:
        """The body from the disk, else from Postgres (written back to the disk), else None."""
        body = self.disk.read(key)
        if body is not None:
            return body
        body = self.db.read(self.source, key)
        if body is not None:
            logger.debug("%s body served from the Postgres source cache", self.source)
            self.disk.write(key, body)
        return body

    def write(self, key: str, body: bytes) -> None:
        """Store the body in both caches."""
        self.disk.write(key, body)
        self.db.write(self.source, key, body, gene=_GENE.get())

    def path_for(self, key: str) -> Path:
        """Where the disk cache keeps this body."""
        return self.disk.path_for(key)


def _client_builders() -> dict[str, tuple[str, Callable[[Any, Any], Any]]]:
    """Pool slot -> (cache directory, how that slot's client is built from settings and a cache).

    One entry per construction `bioagents.cli` does for these sources, with the same factory function and
    the same cache directory; only the cache object differs. Imports are deferred, as the CLI's are, so
    asking for this mapping does not import every data layer.
    """
    def ctgov(_settings: Any, cache: Any) -> Any:
        from bioagents.trials.ctgov import ctgov_http_client

        return ctgov_http_client(cache=cache)

    def chembl(settings: Any, cache: Any) -> Any:
        from bioagents.compounds.chembl import compounds_http_client

        return compounds_http_client(settings, cache=cache)

    def opentargets(_settings: Any, cache: Any) -> Any:
        from bioagents.targets.opentargets import opentargets_http_client

        return opentargets_http_client(cache=cache)

    def string_db(_settings: Any, cache: Any) -> Any:
        from bioagents.pathways.string_db import string_http_client

        return string_http_client(cache=cache)

    def reactome_analysis(_settings: Any, cache: Any) -> Any:
        from bioagents.pathways.enrich import reactome_analysis_client

        return reactome_analysis_client(cache=cache)

    def reactome_content(_settings: Any, cache: Any) -> Any:
        from bioagents.pathways.reactome import reactome_http_client

        return reactome_http_client(cache=cache)

    def variants(settings: Any, cache: Any) -> Any:
        from bioagents.variants.normalise import variant_http_client

        return variant_http_client(settings, cache)

    def gnomad(settings: Any, cache: Any) -> Any:
        from bioagents.variants.gnomad import gnomad_http_client

        return gnomad_http_client(settings, cache)

    def genomics(settings: Any, cache: Any) -> Any:
        from bioagents.genomics.cache import GenomicsHTTPClient

        return GenomicsHTTPClient(cache=cache, contact_email=settings.ncbi_email,
                                  ncbi_api_key=settings.ncbi_api_key)

    def identity(settings: Any, cache: Any) -> Any:
        from bioagents.genomics.ids import identity_http_client

        return identity_http_client(settings=settings, cache=cache)

    return {
        "ctgov": ("ctgov", ctgov),
        "chembl": ("chembl", chembl),
        "opentargets": ("opentargets", opentargets),
        "string": ("string", string_db),
        # Both Reactome clients read and write the same cache directory, so they share one source name.
        "reactome_analysis": ("reactome", reactome_analysis),
        "reactome_content": ("reactome", reactome_content),
        "variants": ("variants", variants),
        "gnomad": ("gnomad", gnomad),
        "genomics:genomics": ("genomics", genomics),
        "identity": ("identity", identity),
    }


# The pool slots this module can pre-build, in the order it builds them. The names are the CLI's slot
# names: a slot the CLI asks for under a different name is built by the CLI's own factory instead, with
# the disk cache alone, which is the behaviour this module replaces rather than anything failing.
SOURCE_SLOTS: Final[tuple[str, ...]] = tuple(_client_builders())


# The pool slot the shared `SourceCache` itself is kept in. The pool is already this process's registry
# of things built once and closed once, and it closes whatever it holds that has a `close`, so keeping the
# cache there gives it exactly the lifetime of the clients that read through it.
SOURCE_CACHE_SLOT: Final = "source_cache:postgres"


def pooled_source_cache(deps: Any, conn_factory: Callable[[], Any], *,
                        ttl_s: float = SOURCE_CACHE_TTL_S) -> SourceCache | None:
    """This process's `SourceCache`, built on first use; None when `deps` has no pool to keep it in.

    None is the honest answer for a pool-less caller: its clients are built per call, so there is nothing
    to hang a shared cache (or a shared connection) on, and the disk cache is the whole cache.
    """
    pool = getattr(deps, "http", None)
    if pool is None:
        return None
    try:
        return pool.get(SOURCE_CACHE_SLOT, lambda: SourceCache(conn_factory, ttl_s=ttl_s))
    except Exception as exc:  # noqa: BLE001 - a closed or closing pool keeps the disk cache alone
        logger.warning("no Postgres source cache for this run (%s)", type(exc).__name__)
        return None


def install_source_caches(deps: Any, db: SourceCache) -> tuple[str, ...]:
    """Pre-build this process's source clients with `db` behind their disk caches; the slots built.

    Does nothing (and returns no slots) when `deps` has no client pool, because then every caller builds
    its own client and there is no shared slot to fill. A slot some earlier command already built keeps
    the client it was built with: a live client's cache is not swapped underneath its callers.
    """
    pool = getattr(deps, "http", None)
    if pool is None:
        return ()
    from bioagents.genomics.cache import HttpCache

    built: list[str] = []
    already = set(pool.names)
    for slot, (source, build) in _client_builders().items():
        if slot in already:
            continue
        directory = Path(deps.cache_dir) / source
        try:
            directory.mkdir(parents=True, exist_ok=True)
            cache = TieredCache(HttpCache(directory), db, source)
            pool.get(slot, lambda settings=deps.settings, build=build, cache=cache: build(settings, cache))
        except Exception as exc:  # noqa: BLE001 - a source that cannot be wired keeps the disk cache alone
            logger.warning("could not install the Postgres cache for %r (%s)", slot, type(exc).__name__)
            continue
        built.append(slot)
    logger.info("installed the Postgres source cache on %d client slot(s)", len(built))
    return tuple(built)


__all__ = [
    "FAILURE_PAUSE_S",
    "MAX_CACHED_BODY_BYTES",
    "SOURCE_CACHE_SLOT",
    "SOURCE_CACHE_TTL_S",
    "SOURCE_SLOTS",
    "SourceCache",
    "TieredCache",
    "current_gene",
    "install_source_caches",
    "pooled_source_cache",
]
