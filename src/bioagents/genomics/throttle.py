"""Process-wide, host-keyed request spacing: one clock per host, shared by every client in the process.

Why this is not an instance attribute. The polite interval this project promises third parties is
**per host and per IP**, not per client object (`CLAUDE.md`: NCBI is "10 req/s with the key, 3 req/s
without"). A per-instance clock spaces requests correctly inside one client and gives every newly
constructed client a free, unspaced request to the same host. Nine hosts are reachable from more
than one of the pooled clients (`eutils.ncbi.nlm.nih.gov` from the genomics, identity and variants
clients, and so on), so a per-instance clock multiplies the real request rate by the number of
clients that can see the host.

How the clock is chosen (and why tests do not interfere with each other):

* A client built with the default `time.monotonic` shares `shared_throttle()`, the one module-level
  `HostThrottle` for the process. That is every production client.
* A client built with an **injected** clock gets its own private `HostThrottle`, because timestamps
  taken from different time sources are not comparable: a fake clock starting at 1000.0 and
  `time.monotonic` measure different things, and mixing them in one dictionary would compute
  nonsense waits. Tests that inject a fake clock are therefore isolated by construction, with no
  fixture and no reset.

Isolating the shared clock in a test:

* `reset_shared_throttle()` forgets every host's last-request time. Clients hold a reference to the
  singleton, not a copy, so a reset is visible to clients constructed before it as well as after.
  An autouse fixture calling it gives each test a clean clock.
* Passing `throttle=HostThrottle(...)` to a client keeps that client off the shared clock entirely.

This module holds the **only** implementation of request spacing for the genomics HTTP clients.
Nothing is copied into the client classes: they all call one object (project rule, and `CLAUDE.md`
18.19 / 18.27 / 18.34 on logic duplicated across agents and then fixed in one copy only).
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

__all__ = ["HostThrottle", "reset_shared_throttle", "shared_throttle", "throttle_for_clock"]


class HostThrottle:
    """Last-request time per host, with a lock, so requests to one host stay a minimum interval apart."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._last_request_at: dict[str, float] = {}

    def wait_for_slot(
        self, host: str, interval_s: float, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        """Sleep so that consecutive requests to `host` are at least `interval_s` apart.

        The lock is held across the sleep: the next caller must see the slot this one has taken,
        otherwise two threads would both read the same `last` and both decide they may go now.
        Holding it does not serialise different hosts, because each host's wait is timed from its
        own last request and the waits overlap (measured, `docs/BENCHMARKS.md` section 2.2).
        """
        with self._lock:
            now = self._clock()
            last = self._last_request_at.get(host)
            if last is not None:
                remaining = last + interval_s - now
                if remaining > 0:
                    sleep(remaining)
                    now += remaining  # the slot is exactly last + interval; do not re-read the clock
            self._last_request_at[host] = now

    def last_request_at(self, host: str) -> float | None:
        """When this host was last requested on this throttle's clock, or None if never."""
        with self._lock:
            return self._last_request_at.get(host)

    def reset(self) -> None:
        """Forget every host's last-request time (test isolation; never called in production)."""
        with self._lock:
            self._last_request_at.clear()


# The one clock for the process. Built at import time: it holds no connection, reads no environment
# and makes no call, so importing this module stays free of side effects.
_SHARED_THROTTLE = HostThrottle(time.monotonic)


def shared_throttle() -> HostThrottle:
    """The process-wide throttle that every client on the default clock uses."""
    return _SHARED_THROTTLE


def throttle_for_clock(clock: Callable[[], float]) -> HostThrottle:
    """The shared throttle for the default clock; a private one for any injected clock."""
    return _SHARED_THROTTLE if clock is time.monotonic else HostThrottle(clock)


def reset_shared_throttle() -> None:
    """Forget the shared throttle's last-request times, so a test starts with every host free."""
    _SHARED_THROTTLE.reset()
