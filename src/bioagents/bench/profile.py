"""The collector that measures a run, and the wrappers that attach it from outside (ticket T1).

Nothing in this module changes what a run does. A `Profiler` is a thread-safe box that collects
timings; `ProfilingLLMClient` wraps any existing `LLMClient` and returns its answers untouched;
`profiling_transport` wraps any `httpx` transport and returns its responses untouched. Agents, the
retrieval layer and the data layers are not edited to be measurable -- they are handed a wrapped
client or a wrapped transport by whoever runs them, and that is the whole instrumentation.

Three rules this module is built around:

* **Every clock is injectable.** All timing uses `time.monotonic` by default, which cannot run
  backwards when the system clock is adjusted, and every object takes a `clock` argument so a test can
  hand it a fake. A wall-clock reading (`time.time`) would let an NTP step turn a 2-second call into a
  negative one.
* **Every mutation holds a lock.** The agent loop runs tools in threads, so `record_llm`,
  `record_http`, `record_db` and `phase` can all be called concurrently; each takes the profiler's lock
  for the moment it touches the collected lists.
* **Nothing secret is collected.** HTTP requests are recorded as host, method, status and duration.
  The URL, its query string (which carries `api_key` and `email` for the NCBI hosts), the headers and
  both bodies are never read and never stored.

`current_profiler()` and `use_profiler()` exist so a caller deep in a call stack can find the profiler
without a global: the current profiler lives in a `contextvars.ContextVar`, so it is scoped to the
`with use_profiler(...)` block and cannot leak into another test. A `ContextVar` is *not* inherited by
a thread started with `threading.Thread` or a plain `ThreadPoolExecutor` worker, so threaded code
needs the `Profiler` passed to it explicitly (or the context copied with `contextvars.copy_context`).
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime

import httpx

from bioagents.config import ModelPrice
from bioagents.llm.types import LLMClient, LLMRequest, LLMResponse
from bioagents.orchestrator.models import call_cost_usd

from .record import DBRecord, HTTPRecord, LLMCallRecord, PhaseTiming, RunProfile, utcnow

logger = logging.getLogger(__name__)

# Stands in for a phase name that PhaseTiming would reject, so phase() never raises from its finally.
_UNNAMED_PHASE = "unnamed"

# USD per million tokens, as in `Settings.model_prices_usd_per_mtok`: each price is a flat
# `(input, output)` pair or a tiered `(input, output, threshold_tokens, input_above, output_above)`
# five-tuple (`bioagents.config.ModelPrice`). A price of any other shape is treated as no price at all by
# `call_cost_usd`, never raised out of `complete`: the profiler must not break the run it is watching.
Prices = Mapping[str, ModelPrice]


class Profiler:
    """Collects the timings of one run and hands back a `RunProfile`.

    Construction starts the clock; `snapshot()` can be called at any point and as often as wanted, and
    reports the wall time since construction together with everything recorded so far.
    """

    def __init__(
        self,
        agent: str,
        label: str = "",
        *,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = utcnow,
    ) -> None:
        self.agent = agent
        self.label = label
        self._clock = clock
        self._started_at = now()
        self._start = clock()
        self._lock = threading.Lock()
        self._llm_calls: list[LLMCallRecord] = []
        self._http: list[HTTPRecord] = []
        self._db: list[DBRecord] = []
        self._phases: dict[str, PhaseTiming] = {}

    # -- recording --------------------------------------------------------------------

    def record_llm(
        self,
        *,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        duration_ms: float = 0.0,
        stop_reason: str = "",
        cost_usd: float | None = None,
    ) -> LLMCallRecord:
        """Record one model call and return the stored record.

        A negative cost is clamped to 0.0 here, not rejected: LLMCallRecord.cost_usd is ge=0, and
        letting that validation raise would mean the profiler could break the run it is measuring.
        None is passed through untouched -- unknown is not zero.
        """
        if cost_usd is not None and cost_usd < 0:
            logger.warning("profiler given a negative cost (%.6f) for %s; recording 0.0", cost_usd, model)
            cost_usd = 0.0
        record = LLMCallRecord(
            model=model,
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
            cache_read_tokens=max(0, cache_read_tokens),
            cache_write_tokens=max(0, cache_write_tokens),
            duration_ms=max(0.0, duration_ms),
            stop_reason=stop_reason,
            cost_usd=cost_usd,
        )
        with self._lock:
            self._llm_calls.append(record)
        return record

    def record_http(
        self,
        *,
        host: str,
        method: str,
        status: int | None = None,
        duration_ms: float = 0.0,
        cache_hit: bool = False,
    ) -> HTTPRecord:
        """Record one HTTP request (host only -- never a URL, query string or body)."""
        record = HTTPRecord(
            host=host,
            method=method,
            status=status,
            duration_ms=max(0.0, duration_ms),
            cache_hit=cache_hit,
        )
        with self._lock:
            self._http.append(record)
        return record

    def record_db(self, *, operation: str, duration_ms: float = 0.0) -> DBRecord:
        """Record one database operation under a caller-chosen name (never the SQL or its parameters)."""
        record = DBRecord(operation=operation, duration_ms=max(0.0, duration_ms))
        with self._lock:
            self._db.append(record)
        return record

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Accumulate the wall time of the enclosed block under `name`, counting each entry.

        Re-entering the same name adds to the same total, from any thread, and a block that raises is
        still timed: the phase total is "time spent trying", which is what a before/after comparison
        needs. Nesting two phases is allowed and means the inner time is counted under both names.

        An unusable name is replaced here, at entry, rather than raising. `_add_phase` runs in this
        method's `finally`, where PhaseTiming's own min_length=1 validation would surface as a
        ValidationError at block exit -- out of a block that may well have succeeded, and *replacing*
        the exception of one that failed, leaving the real failure only as __context__. A profiler
        exists to watch a run, so it must not be able to break or misreport the run it is watching;
        every other recorder here clamps its input for the same reason.
        """
        if not name or not name.strip():
            logger.warning("profiler phase given an empty name; recording it as %r", _UNNAMED_PHASE)
            name = _UNNAMED_PHASE
        started = self._clock()
        try:
            yield
        finally:
            self._add_phase(name, self._elapsed_ms(started))

    def _add_phase(self, name: str, wall_ms: float) -> None:
        with self._lock:
            previous = self._phases.get(name)
            if previous is None:
                self._phases[name] = PhaseTiming(name=name, wall_ms=wall_ms, count=1)
            else:
                self._phases[name] = PhaseTiming(
                    name=name, wall_ms=previous.wall_ms + wall_ms, count=previous.count + 1
                )

    def _elapsed_ms(self, started: float) -> float:
        """Milliseconds from `started` to now, never negative."""
        elapsed = self._clock() - started
        if elapsed < 0:
            # Only possible with a non-monotonic injected clock; report 0 rather than a negative total.
            logger.warning("profiler clock went backwards (%.6fs); recording 0 ms", elapsed)
            return 0.0
        return elapsed * 1000.0

    # -- reading ----------------------------------------------------------------------

    @property
    def started_at(self) -> datetime:
        """When this profiler started, as a timezone-aware UTC datetime."""
        return self._started_at

    def elapsed_ms(self) -> float:
        """Milliseconds since this profiler was constructed."""
        return self._elapsed_ms(self._start)

    def snapshot(self, *, steps: int | None = None, label: str | None = None) -> RunProfile:
        """Build a `RunProfile` from everything recorded so far.

        `steps` defaults to the number of model calls, which is what `steps` means elsewhere in the
        project; a caller that counts loop steps differently can pass its own number.
        """
        wall_ms = self.elapsed_ms()
        with self._lock:
            llm_calls = list(self._llm_calls)
            http = list(self._http)
            db = list(self._db)
            phases = [self._phases[name] for name in sorted(self._phases)]
        return RunProfile(
            agent=self.agent,
            label=self.label if label is None else label,
            started_at=self._started_at,
            wall_ms=wall_ms,
            llm_calls=llm_calls,
            http=http,
            db=db,
            phases=phases,
            steps=len(llm_calls) if steps is None else max(0, steps),
        )


# The profiler of the current context, if a `use_profiler` block is open. Never a module global:
# a ContextVar is restored on exit, so one test cannot leave a profiler behind for the next.
_CURRENT_PROFILER: ContextVar[Profiler | None] = ContextVar("bioagents_bench_profiler", default=None)


def current_profiler() -> Profiler | None:
    """The profiler of the enclosing `use_profiler` block, or None when nothing is being profiled."""
    return _CURRENT_PROFILER.get()


@contextmanager
def use_profiler(profiler: Profiler | None) -> Iterator[Profiler | None]:
    """Make `profiler` the current one for the duration of the block, then restore what was there.

    Passing None switches profiling off inside the block, which is how a nested run opts out.
    """
    token = _CURRENT_PROFILER.set(profiler)
    try:
        yield profiler
    finally:
        _CURRENT_PROFILER.reset(token)


class ProfilingLLMClient:
    """An `LLMClient` that times the client it wraps and returns its response completely unchanged.

    This is what makes an existing agent measurable without editing it: hand the agent this object
    instead of its Claude client. Every call is timed with a monotonic clock, its token usage and stop
    reason are recorded, and its cost is estimated with the project's own
    `orchestrator.models.call_cost_usd` so a profile and an `AgentResult` cannot disagree about price.

    A call that raises is recorded too, with `stop_reason="error"`, zero tokens and no cost, and the
    exception is re-raised untouched: a run that failed after 40 seconds spent those 40 seconds.
    """

    def __init__(
        self,
        inner: LLMClient,
        profiler: Profiler,
        prices: Prices,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._profiler = profiler
        self._prices = prices
        self._clock = clock

    @property
    def inner(self) -> LLMClient:
        """The wrapped client, for code that needs the real object back."""
        return self._inner

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Call the wrapped client, record what the call cost in tokens, time and USD, and return it."""
        started = self._clock()
        try:
            response = self._inner.complete(request)
        except BaseException:
            self._profiler.record_llm(
                model=request.model,
                duration_ms=self._elapsed_ms(started),
                stop_reason="error",
            )
            raise
        duration_ms = self._elapsed_ms(started)
        usage = response.usage
        model = response.model or request.model
        self._profiler.record_llm(
            model=model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            duration_ms=duration_ms,
            stop_reason=response.stop_reason,
            cost_usd=call_cost_usd(model, usage.model_dump(), self._prices),
        )
        return response

    def _elapsed_ms(self, started: float) -> float:
        elapsed = self._clock() - started
        return max(0.0, elapsed) * 1000.0


class ProfilingTransport(httpx.BaseTransport):
    """An `httpx` transport that times each request and records host, method and status.

    It delegates to a real transport and returns its response object unchanged, so a data layer wired
    with `transport=profiling_transport(profiler)` behaves exactly as before. For a streamed response
    the duration covers sending the request and receiving the headers, not the download of the body,
    because that is all that has happened when the transport returns.

    What is recorded is deliberately only `request.url.host`. The full URL of an NCBI call carries
    `api_key` and `email`, so storing URLs would copy credentials into every profile.
    """

    def __init__(
        self,
        profiler: Profiler,
        inner_transport: httpx.BaseTransport | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._profiler = profiler
        self._inner = inner_transport if inner_transport is not None else httpx.HTTPTransport()
        self._clock = clock

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        """Time one request, record it, and return the wrapped transport's response unchanged."""
        started = self._clock()
        try:
            response = self._inner.handle_request(request)
        except BaseException:
            self._record(request, None, started, cache_hit=False)
            raise
        # `from_cache` is the convention a caching transport uses to mark a response it served itself;
        # a request that reached a real transport has no such marker and counts as a miss.
        self._record(request, response.status_code, started,
                     cache_hit=bool(response.extensions.get("from_cache", False)))
        return response

    def close(self) -> None:
        """Close the wrapped transport."""
        self._inner.close()

    def _record(self, request: httpx.Request, status: int | None, started: float, *, cache_hit: bool) -> None:
        elapsed = self._clock() - started
        self._profiler.record_http(
            host=request.url.host,
            method=request.method,
            status=status,
            duration_ms=max(0.0, elapsed) * 1000.0,
            cache_hit=cache_hit,
        )


def profiling_transport(
    profiler: Profiler,
    inner_transport: httpx.BaseTransport | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> ProfilingTransport:
    """A `ProfilingTransport` around `inner_transport` (a real `httpx.HTTPTransport` when None)."""
    return ProfilingTransport(profiler, inner_transport, clock=clock)
