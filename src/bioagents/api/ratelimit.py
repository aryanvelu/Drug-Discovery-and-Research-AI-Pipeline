"""Inbound rate limiting, per API key. The thing being protected here is the model bill, not the CPU.

Two independent limits, because requests are cheap and runs are not:

1. **Requests per minute** -- a token bucket per caller, spent by *every* authenticated endpoint: the
   listings as well as the runs (`app._meter`), because an endpoint nobody charges for is an endpoint an
   authenticated caller can hammer. It stops a loop or a stuck UI from doing that, and it is the limit a
   normal caller notices. `/health` is the one exception, and it is unauthenticated: a liveness probe has
   no key, so it has no bucket, and it must answer while every bucket is empty.
2. **Concurrent runs per caller** -- the limit that actually protects the budget. One agent run takes
   minutes and costs cents to dollars (a reviewed report is $0.30-0.44); ten at once is ten times the
   spend, whatever the request rate was. A caller holds a slot from the moment a run starts until the
   agent returns, including when the HTTP request has already timed out, because the run goes on costing
   money after the client has stopped waiting.

**This limiter is per process.** It keeps its counters in memory, so two workers (or two Fly.io machines)
each allow the configured limits on their own: four concurrent runs across two processes with a limit of
two. Enforcing one global limit would need a shared backend such as Redis, which this project does not
have and which is deliberately not added here. Run a single worker if the configured numbers must be the
true numbers, and treat the limits as per-process otherwise.

Limits come from the environment:

* `BIOAGENTS_RATE_PER_MINUTE` (default 20)
* `BIOAGENTS_MAX_CONCURRENT_RUNS` (default 2)

An unparseable or non-positive value stops the app from starting rather than quietly falling back to a
default, because the one failure mode worth preventing is a deployment that believes it is limited.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

_log = logging.getLogger(__name__)

ENV_RATE_PER_MINUTE: Final = "BIOAGENTS_RATE_PER_MINUTE"
ENV_MAX_CONCURRENT_RUNS: Final = "BIOAGENTS_MAX_CONCURRENT_RUNS"
DEFAULT_RATE_PER_MINUTE: Final = 20
DEFAULT_MAX_CONCURRENT_RUNS: Final = 2
# A concurrency refusal cannot know when a slot frees: an agent run takes minutes. This is the hint sent
# in Retry-After, not a promise.
CONCURRENCY_RETRY_AFTER_S: Final = 60


class RateLimitConfigError(RuntimeError):
    """A rate-limit environment variable is not a positive whole number."""


class RateLimitExceeded(Exception):
    """A caller has gone past one of its limits; carries what to put in Retry-After and why."""

    def __init__(self, retry_after_s: int, detail: str, limit: str) -> None:
        super().__init__(detail)
        self.retry_after_s = max(1, int(retry_after_s))
        self.detail = detail
        self.limit = limit  # "requests_per_minute" or "concurrent_runs", for the error body and the logs


@dataclass(frozen=True)
class RateLimits:
    """How much one API key may do: requests a minute, and runs at the same time."""

    requests_per_minute: int = DEFAULT_RATE_PER_MINUTE
    max_concurrent_runs: int = DEFAULT_MAX_CONCURRENT_RUNS

    def __post_init__(self) -> None:
        for name, value in (("requests_per_minute", self.requests_per_minute),
                            ("max_concurrent_runs", self.max_concurrent_runs)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RateLimitConfigError(f"{name} must be a whole number of at least 1, not {value!r}")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RateLimits:
        """Read both limits from the environment; a bad value raises rather than falling back to a default."""
        source = environ if environ is not None else os.environ

        def read(name: str, default: int) -> int:
            raw = source.get(name)
            if raw is None or not raw.strip():
                return default
            try:
                return int(raw.strip())
            except ValueError:
                raise RateLimitConfigError(f"{name} must be a whole number, not {raw.strip()!r}") from None

        return cls(
            requests_per_minute=read(ENV_RATE_PER_MINUTE, DEFAULT_RATE_PER_MINUTE),
            max_concurrent_runs=read(ENV_MAX_CONCURRENT_RUNS, DEFAULT_MAX_CONCURRENT_RUNS),
        )


class RateLimiter:
    """Per-caller token bucket plus a per-caller concurrent-run count. Safe to call from several threads.

    One lock guards both counters: the critical sections are a few arithmetic operations, so there is
    nothing to gain from finer locking and a single lock is much easier to reason about.
    """

    def __init__(self, limits: RateLimits | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self._limits = limits if limits is not None else RateLimits()
        self._clock = clock
        self._lock = threading.Lock()
        self._tokens: dict[str, float] = {}
        self._checked_at: dict[str, float] = {}
        self._running: dict[str, int] = {}

    @property
    def limits(self) -> RateLimits:
        """The limits in force (per process)."""
        return self._limits

    def _refill(self, caller: str, now: float) -> float:
        """Top the caller's bucket up for the time since its last request and return the tokens it now has."""
        capacity = float(self._limits.requests_per_minute)
        per_second = capacity / 60.0
        last = self._checked_at.get(caller)
        tokens = self._tokens.get(caller, capacity) if last is not None else capacity
        if last is not None:
            tokens = min(capacity, tokens + max(0.0, now - last) * per_second)
        self._checked_at[caller] = now
        return tokens

    def check_request(self, caller: str) -> None:
        """Count one request for this caller; raise RateLimitExceeded when the bucket is empty."""
        with self._lock:
            now = self._clock()
            tokens = self._refill(caller, now)
            if tokens < 1.0:
                per_second = self._limits.requests_per_minute / 60.0
                wait = math.ceil((1.0 - tokens) / per_second) if per_second > 0 else CONCURRENCY_RETRY_AFTER_S
                self._tokens[caller] = tokens
                _log.warning("caller %s is over %d requests/minute", caller, self._limits.requests_per_minute)
                raise RateLimitExceeded(
                    wait,
                    f"at most {self._limits.requests_per_minute} requests a minute are allowed; "
                    f"wait {wait} second(s)",
                    "requests_per_minute",
                )
            self._tokens[caller] = tokens - 1.0

    def start_run(self, caller: str) -> None:
        """Take one of the caller's concurrent-run slots; raise RateLimitExceeded when they are all in use.

        Every successful call must be paired with `finish_run`, in a `finally` or a completion callback --
        a slot released when the HTTP request gives up, rather than when the run ends, would let a caller
        start an unbounded number of paid runs by timing out on purpose.
        """
        with self._lock:
            running = self._running.get(caller, 0)
            if running >= self._limits.max_concurrent_runs:
                _log.warning("caller %s already has %d run(s) in flight", caller, running)
                raise RateLimitExceeded(
                    CONCURRENCY_RETRY_AFTER_S,
                    f"at most {self._limits.max_concurrent_runs} agent run(s) may be in flight per API key; "
                    f"{running} are running now",
                    "concurrent_runs",
                )
            self._running[caller] = running + 1

    def finish_run(self, caller: str) -> None:
        """Give back a concurrent-run slot. Never raises, and never counts below zero."""
        with self._lock:
            running = self._running.get(caller, 0)
            if running <= 1:
                self._running.pop(caller, None)
            else:
                self._running[caller] = running - 1

    def running(self, caller: str) -> int:
        """How many runs this caller has in flight in this process (for diagnostics and tests)."""
        with self._lock:
            return self._running.get(caller, 0)


__all__ = [
    "CONCURRENCY_RETRY_AFTER_S",
    "DEFAULT_MAX_CONCURRENT_RUNS",
    "DEFAULT_RATE_PER_MINUTE",
    "ENV_MAX_CONCURRENT_RUNS",
    "ENV_RATE_PER_MINUTE",
    "RateLimitConfigError",
    "RateLimitExceeded",
    "RateLimiter",
    "RateLimits",
]
