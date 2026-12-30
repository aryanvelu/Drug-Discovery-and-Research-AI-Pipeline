"""One HTTP client per data source per process, built on first use and closed exactly once (ticket T8).

Every CLI command and every agent-19 specialist used to build its own `GenomicsHTTPClient` /
`StructureHttp` / ... and never close it: an 8-specialist report opened 8+ independent `httpx`
connection pools, each paying TCP and TLS setup again against hosts a previous pool had warm, and
leaked every one of them (measured finding F3 in `docs/BENCHMARKS.md`).

This module holds the clients instead. It builds nothing itself: a caller asks for a *named* slot
and passes the factory that would have been called anyway, so the client is constructed from exactly
the same code, with the same cache, allow-list, throttle interval, retry policy and headers as
before. What changes is only *how many* of them exist.

Lifetime (requirement 4 of the ticket): the pool is reference-counted and the owner closes it.

* The process that creates the pool owns it. `bioagents.cli.main` creates one per command and closes
  it in a `with` block, so the clients live exactly as long as the command.
* Anything that must keep the clients alive for the length of a sub-run holds a `lease()`;
  `orchestrator.adapters.run_specialist` takes one for each specialist. `close()` on a pool with
  outstanding leases marks it closing and the real close happens when the last lease is released,
  so one run can never close a client another run is still using.
* `get` refuses to hand out a client once `close()` has been called, so a client cannot be handed to
  a caller that would outlive the pool, and closing twice is a no-op rather than an error.

Thread safety (requirement 3): `httpx.Client` is safe for concurrent requests, so the clients
themselves are shared freely across the loop's tool threads and the API's request threads. What
needs protecting is *construction* and the lease count, and both are done under one lock. The
factory runs while the lock is held, which is deliberate: these factories only construct objects
(and `mkdir` a cache directory), none of them does any network I/O, so the window is short and
"exactly one client per name, however many threads ask at once" is true by construction rather than
by luck.

Per-host rate limits are **not** owned here, and no longer depend on this pool either. They live in
`bioagents.genomics.throttle`, which holds **one** process-wide `HostThrottle` keyed by host, shared
by every client built on the default `time.monotonic` clock. So the polite interval this project
promises NCBI and the EBI now holds per host across the whole process: two clients for *different*
sources that both reach `eutils.ncbi.nlm.nih.gov` share that host's last-request time, and a client
built outside this pool is spaced against the pooled ones too. (A client given an **injected** clock
gets a private throttle instead, because timestamps from different time sources are not comparable;
that is how tests stay isolated.)

What pooling still buys is therefore connection reuse -- one `httpx` pool per source instead of
eight, with TCP and TLS setup paid once and the clients actually closed -- not request spacing. The
earlier version of this paragraph said each client kept its own per-host timestamp and that two
clients for different sources were independent "exactly as before"; both statements became false
when the shared throttle landed. See `genomics/throttle.py` for the rule and the ticket report.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)


class PoolClosedError(RuntimeError):
    """Raised when a client is asked of (or a lease taken on) a pool that is closing or closed."""


class HttpClientPool:
    """Named HTTP clients, built once per process and closed once, safely under threads."""

    def __init__(self) -> None:
        # One re-entrant lock covers the client table, the lease count and the close state: a close
        # that runs from inside `_release` would otherwise deadlock on itself.
        self._lock = threading.RLock()
        self._clients: dict[str, Any] = {}
        self._leases = 0
        self._closing = False
        self._closed = False

    # ----------------------------------------------------------------------------- the clients

    def get(self, name: str, factory: Callable[[], Any]) -> Any:
        """The client for `name`, built by `factory` the first time it is asked for."""
        if not name:
            raise ValueError("a pool slot needs a name")
        with self._lock:
            self._refuse_if_closed(f"cannot build the {name!r} HTTP client")
            client = self._clients.get(name)
            if client is None:
                client = factory()
                self._clients[name] = client
                logger.debug("built the %r HTTP client (pool now holds %d)", name, len(self._clients))
            return client

    @property
    def names(self) -> tuple[str, ...]:
        """The slots built so far, in build order (for logging and runtime checks)."""
        with self._lock:
            return tuple(self._clients)

    @property
    def is_closed(self) -> bool:
        """True once every client has been closed."""
        with self._lock:
            return self._closed

    @property
    def leases(self) -> int:
        """How many callers are currently holding the pool open."""
        with self._lock:
            return self._leases

    # ---------------------------------------------------------------------------- the lifetime

    @contextmanager
    def lease(self) -> Iterator[HttpClientPool]:
        """Keep the pool's clients alive for the length of this block, however `close()` is called."""
        with self._lock:
            self._refuse_if_closed("cannot lease")
            self._leases += 1
        try:
            yield self
        finally:
            self._release()

    def close(self) -> None:
        """Close every client, or arrange for that as soon as the last lease is released."""
        with self._lock:
            self._closing = True
            if self._leases:
                logger.debug("close deferred: %d lease(s) still hold the HTTP client pool", self._leases)
                return
            self._close_clients()

    def __enter__(self) -> HttpClientPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------------------- internals

    def _release(self) -> None:
        with self._lock:
            self._leases = max(0, self._leases - 1)
            if self._closing and not self._leases:
                self._close_clients()

    def _refuse_if_closed(self, what: str) -> None:
        """Called with the lock held: a pool that is closing hands out nothing new."""
        if self._closing or self._closed:
            raise PoolClosedError(f"{what}: the HTTP client pool is closed")

    def _close_clients(self) -> None:
        """Called with the lock held. Closing twice is a no-op; one bad `close` cannot skip the rest."""
        if self._closed:
            return
        self._closed = True
        for name, client in self._clients.items():
            close = getattr(client, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - shutting down; one stuck socket must not hide the others
                logger.warning("closing the %r HTTP client failed: %s", name, type(exc).__name__)
        logger.debug("closed %d HTTP client(s): %s", len(self._clients), ", ".join(self._clients) or "none")
        self._clients.clear()
