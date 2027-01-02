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

**Two limiters, one interface.** `RateLimiter` holds its counters in this process's memory; it is what the
tests and a local `uvicorn` run use, and two workers running it each allow the configured limits on their
own (four concurrent runs across two processes with a limit of two). `PostgresRateLimiter` holds the same
counters in the two tables of migration 0011, so every worker and every machine spends from one bucket and
one set of concurrency slots per caller. `create_app` builds the Postgres one when the API is in production
mode (`BIOAGENTS_API_ENV=production`) and the in-memory one otherwise.

The shared limiter **fails closed**: when Postgres cannot be reached, `check_request` and `start_run` refuse
the request rather than allow it, because what is being protected is the model bill and an unmetered run
costs money whether or not the database is up. `finish_run` is the exception -- it never raises, and a slot
it could not delete is reclaimed by age instead. A slot row older than the run timeout belongs to a worker
that is gone, and the next `start_run` for that caller deletes it before it counts slots; the in-memory
limiter needed nothing like this, because a restart cleared its counters.

The caller a limiter is keyed on comes from `bucket_key` below: the **Clerk user id** when a person is
signed in, and otherwise the API key's **name** (the label from `BIOAGENTS_API_KEYS`, never the presented
key). Both are safe to write into a database row, and neither is a secret. Keying on the person is what
stops one deployment-wide key -- the UI's -- spending every researcher's allowance between them: without
it, two signed-in users sharing the UI share one bucket and one pair of concurrency slots, so one of them
running two reports locks the other out.

Limits come from the environment:

* `BIOAGENTS_RATE_PER_MINUTE` (default 20)
* `BIOAGENTS_MAX_CONCURRENT_RUNS` (default 2)

An unparseable or non-positive value stops the app from starting rather than quietly falling back to a
default, because the one failure mode worth preventing is a deployment that believes it is limited.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Protocol

_log = logging.getLogger(__name__)

ENV_RATE_PER_MINUTE: Final = "BIOAGENTS_RATE_PER_MINUTE"
ENV_MAX_CONCURRENT_RUNS: Final = "BIOAGENTS_MAX_CONCURRENT_RUNS"
DEFAULT_RATE_PER_MINUTE: Final = 20
DEFAULT_MAX_CONCURRENT_RUNS: Final = 2
# A concurrency refusal cannot know when a slot frees: an agent run takes minutes. This is the hint sent
# in Retry-After, not a promise.
CONCURRENCY_RETRY_AFTER_S: Final = 60
# How long a `PostgresRateLimiter` slot may sit before it is treated as abandoned. This must bound how
# long a RUN can live, not how long a client waits for one: a run deliberately outlives its HTTP request
# (the request answers 504 and the run keeps going), so an expiry set to the request timeout would reclaim
# the slot of a run that is still costing money, and a caller could hold unlimited paid runs by letting
# each request time out. Too long instead only means a crashed worker's slot is held until it expires,
# which refuses work rather than allowing it -- the safe direction.
DEFAULT_SLOT_TTL_S: Final = 3_600.0
ENV_RUN_SLOT_TTL_S: Final = "BIOAGENTS_RUN_SLOT_TTL_S"
# Every statement the shared limiter sends is a single-row read or write on an indexed key, so a few
# seconds is already a database in trouble (project rule 3: every call gets a timeout).
DEFAULT_LIMITER_TIMEOUT_MS: Final = 5_000
# What a caller is told to wait when the limiter itself could not be consulted.
UNAVAILABLE_RETRY_AFTER_S: Final = 5
# First key of the per-caller advisory lock, so `start_run`'s lock cannot collide with another use of
# Postgres advisory locks in this database.
ADVISORY_LOCK_NAMESPACE: Final = 0x52544C54  # "RTLT"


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


class Limiter(Protocol):
    """What the API needs of a rate limiter, implemented by `RateLimiter` and `PostgresRateLimiter`.

    `start_run` returns a handle naming the slot it took, or None from a limiter that has no rows to
    name; `finish_run` gives the slot back, taking that handle when there was one.
    """

    @property
    def limits(self) -> RateLimits:
        """The limits in force."""
        ...

    def check_request(self, caller: str) -> None:
        """Spend one request token, or raise RateLimitExceeded."""
        ...

    def start_run(self, caller: str) -> str | None:
        """Take one concurrent-run slot, or raise RateLimitExceeded."""
        ...

    def finish_run(self, caller: str, slot: str | None = None) -> None:
        """Give a concurrent-run slot back."""
        ...

    def running(self, caller: str) -> int:
        """How many runs this caller has in flight."""
        ...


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
        """The limits in force (this process only; the Postgres limiter shares them across machines)."""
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

        Returns None: this limiter counts slots rather than storing them, so there is no handle to hand
        back (see `Limiter`).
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

    def finish_run(self, caller: str, slot: str | None = None) -> None:
        """Give back a concurrent-run slot. Never raises, and never counts below zero.

        `slot` is accepted for the `Limiter` interface and ignored: this limiter holds a count, not rows.
        """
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


# --------------------------------------------------------------------------- the shared limiter's SQL

# One statement does the whole token-bucket decision, and that is what makes it safe for several workers.
# The refill is arithmetic on the stored row rather than a value read into Python, so there is no window
# between reading the tokens and spending one. Two workers hitting the same caller at the same instant
# both reach `ON CONFLICT DO UPDATE`, which takes a row lock: the second waits, and under READ COMMITTED
# its SET and WHERE are then re-evaluated against the first one's committed row, so it refills from the
# decremented value instead of the value it would have read a moment earlier. The WHERE is the decision:
# no row comes back when the refilled bucket holds less than one token, and nothing was written.
_SPEND_TOKEN_SQL: Final = """
INSERT INTO rate_limit_buckets (caller, tokens, checked_at)
VALUES (%(caller)s, %(capacity)s - 1, now())
ON CONFLICT (caller) DO UPDATE
   SET tokens = LEAST(%(capacity)s,
                      rate_limit_buckets.tokens
                      + EXTRACT(EPOCH FROM (now() - rate_limit_buckets.checked_at)) * %(per_second)s) - 1,
       checked_at = now()
 WHERE LEAST(%(capacity)s,
             rate_limit_buckets.tokens
             + EXTRACT(EPOCH FROM (now() - rate_limit_buckets.checked_at)) * %(per_second)s) >= 1
RETURNING tokens
"""

# Only on the refusal path, to say how long to wait. Same expression, same transaction, so `now()` is the
# same instant as the statement that refused: the number in Retry-After is the one that was refused on.
_REFILLED_TOKENS_SQL: Final = """
SELECT LEAST(%(capacity)s,
             tokens + EXTRACT(EPOCH FROM (now() - checked_at)) * %(per_second)s) AS tokens
  FROM rate_limit_buckets
 WHERE caller = %(caller)s
"""

# Counting rows takes no lock, so "count the slots, then insert if there is room" is not atomic on its
# own: two workers could both count one less than the limit and both insert. This lock serialises that
# sequence per caller and is released when the transaction ends, including when the worker dies.
_LOCK_CALLER_SQL: Final = "SELECT pg_advisory_xact_lock(%(namespace)s::int, %(lock)s::int)"

# Reclaim: a slot this old belongs to a worker that is gone (see the module docstring).
_RECLAIM_STALE_SQL: Final = """
DELETE FROM rate_limit_run_slots
 WHERE caller = %(caller)s
   AND started_at <= now() - make_interval(secs => %(ttl)s)
"""

# The decision and the write in one statement: the row is inserted only if the caller's live slots are
# under the limit, and `RETURNING` is empty when they are not.
_TAKE_SLOT_SQL: Final = """
INSERT INTO rate_limit_run_slots (slot_id, caller, started_at)
SELECT %(slot)s::uuid, %(caller)s, now()
 WHERE (SELECT count(*) FROM rate_limit_run_slots
         WHERE caller = %(caller)s
           AND started_at > now() - make_interval(secs => %(ttl)s)) < %(max_runs)s
RETURNING slot_id::text AS slot_id
"""

_COUNT_LIVE_SLOTS_SQL: Final = """
SELECT count(*) AS n
  FROM rate_limit_run_slots
 WHERE caller = %(caller)s
   AND started_at > now() - make_interval(secs => %(ttl)s)
"""

_RELEASE_SLOT_SQL: Final = """
DELETE FROM rate_limit_run_slots
 WHERE slot_id = %(slot)s::uuid
   AND caller = %(caller)s
"""

# Used when `finish_run` was given no handle. Under the same per-caller lock, so two releases cannot both
# pick the same oldest row and leave one slot held until it goes stale.
_RELEASE_OLDEST_SQL: Final = """
DELETE FROM rate_limit_run_slots
 WHERE slot_id = (SELECT slot_id FROM rate_limit_run_slots
                   WHERE caller = %(caller)s
                   ORDER BY started_at
                   LIMIT 1)
"""


USER_BUCKET_PREFIX: Final = "clerk:"


def user_label(user_id: str | None) -> str:
    """How a signed-in person is written in a log line and in `runs.config.api_caller`.

    The same spelling as their bucket key, but a separate function on purpose: the run row is a record
    and the bucket is a counter, and a change made to the prefix for the limiter's sake must not
    silently rewrite what past and future run rows say.
    """
    if user_id is None or not user_id.strip():
        raise ValueError("a user label needs a user id")
    return f"{USER_BUCKET_PREFIX}{user_id.strip()}"


def bucket_key(*, api_key_name: str | None, user_id: str | None) -> str:
    """The key this caller's allowance is counted under: the signed-in person, or else the API key.

    One person gets one bucket and one set of concurrency slots wherever they call from, and a machine
    key with no person behind it keeps the bucket it has always had.

    The prefix keeps the two namespaces apart. An API key's name is matched by `auth._NAME_PATTERN`,
    which allows letters, digits, `.`, `_` and `-` -- no colon -- so no key name can be written that
    collides with a user's key, and a Clerk user called `vercel-ui` cannot spend the UI's allowance.
    """
    if user_id is not None and user_id.strip():
        return f"{USER_BUCKET_PREFIX}{user_id.strip()}"
    if api_key_name is not None and api_key_name.strip():
        return api_key_name.strip()
    raise ValueError("a rate-limit key needs either an API key name or a user id")


def _validated_caller(caller: str) -> str:
    """The caller key, checked to be a non-empty string before it reaches a query (project rule 4)."""
    if not isinstance(caller, str) or not caller.strip():
        raise ValueError("a rate-limit caller must be a non-empty string")
    return caller


def _advisory_lock_key(caller: str) -> int:
    """A signed 32-bit key derived from the caller name, for `pg_advisory_xact_lock`."""
    digest = hashlib.sha256(caller.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big", signed=True)


class PostgresRateLimiter:
    """The `Limiter` interface over migration 0011's tables, so every worker shares one allowance.

    Each call runs in its own short transaction on a connection from `conn_factory` (the app's own
    factory, so there is one place that knows how to reach Postgres) and closes it again. A bucket check
    is one round trip, a run start is three, which is the price of a limit that several machines obey.
    """

    def __init__(
        self,
        conn_factory: Callable[[], Any],
        limits: RateLimits | None = None,
        *,
        slot_ttl_s: float = DEFAULT_SLOT_TTL_S,
        statement_timeout_ms: int = DEFAULT_LIMITER_TIMEOUT_MS,
        new_slot_id: Callable[[], str] = lambda: str(uuid.uuid4()),
    ) -> None:
        self._conn_factory = conn_factory
        self._limits = limits if limits is not None else RateLimits()
        if not isinstance(slot_ttl_s, (int, float)) or slot_ttl_s <= 0:
            raise RateLimitConfigError(f"slot_ttl_s must be a positive number of seconds, not {slot_ttl_s!r}")
        self._slot_ttl_s = float(slot_ttl_s)
        if not isinstance(statement_timeout_ms, int) or statement_timeout_ms <= 0:
            raise RateLimitConfigError(
                f"statement_timeout_ms must be a positive whole number, not {statement_timeout_ms!r}")
        # Built once from a checked integer, because it is sent without parameters: `SET LOCAL` does not
        # take one. It bounds every statement in the transaction that follows it, whatever timeout the
        # injected connection factory set (project rule 3).
        self._timeout_sql = f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}"
        self._new_slot_id = new_slot_id

    @property
    def limits(self) -> RateLimits:
        """The limits in force, shared by every worker that talks to this database."""
        return self._limits

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        """A connection with the limiter's statement timeout set, closed however the block ends."""
        conn = self._conn_factory()
        try:
            with conn.cursor() as cur:
                cur.execute(self._timeout_sql)
                yield cur
        finally:
            try:
                conn.close()  # psycopg rolls back anything uncommitted as it closes
            except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
                _log.warning("closing a rate-limiter connection failed: %s", type(exc).__name__)

    def _refused_for_outage(self, limit: str, exc: BaseException) -> RateLimitExceeded:
        """The refusal a database failure produces: fail closed, and log the exception's type only.

        An unreachable limiter cannot say how much allowance is left, and allowing the request would
        mean an unmetered paid run, so the request is refused. Only the type is logged: a driver error
        carries the DSN, and the DSN carries the Postgres password.
        """
        _log.error("the shared rate limiter could not be consulted for %s (%s); refusing the request",
                   limit, type(exc).__name__)
        return RateLimitExceeded(
            UNAVAILABLE_RETRY_AFTER_S,
            "the rate limiter could not be consulted, so this request was refused; try again shortly",
            limit,
        )

    def check_request(self, caller: str) -> None:
        """Spend one request token from this caller's shared bucket; raise when it is empty or unreachable."""
        key = _validated_caller(caller)
        capacity = float(self._limits.requests_per_minute)
        params = {"caller": key, "capacity": capacity, "per_second": capacity / 60.0}
        try:
            with self._transaction() as cur:
                cur.execute(_SPEND_TOKEN_SQL, params)
                spent = cur.fetchone()
                shortfall: float | None = None
                if spent is None:
                    cur.execute(_REFILLED_TOKENS_SQL, params)
                    row = cur.fetchone()
                    available = float(row["tokens"]) if row is not None else 0.0
                    shortfall = max(0.0, 1.0 - available)
                cur.connection.commit()
        except Exception as exc:  # noqa: BLE001 - every database failure is one refusal
            raise self._refused_for_outage("requests_per_minute", exc) from None
        if shortfall is None:
            return
        wait = math.ceil(shortfall / (capacity / 60.0))
        _log.warning("caller %s is over %d requests/minute", key, self._limits.requests_per_minute)
        raise RateLimitExceeded(
            wait,
            f"at most {self._limits.requests_per_minute} requests a minute are allowed; "
            f"wait {wait} second(s)",
            "requests_per_minute",
        )

    def start_run(self, caller: str) -> str:
        """Take one shared concurrent-run slot and return its handle; raise when they are all in use.

        Stale slots are reclaimed first: a row older than the run timeout was left behind by a worker
        that died mid-run, and counting it would cost that caller a slot for ever.

        The returned handle must be given back to `finish_run`, so the row this call inserted is the row
        that is deleted -- releasing "any slot of this caller" would, with several runs in flight, free
        one that is still running.
        """
        key = _validated_caller(caller)
        slot_id = self._new_slot_id()
        params = {
            "caller": key,
            "slot": slot_id,
            "ttl": self._slot_ttl_s,
            "max_runs": self._limits.max_concurrent_runs,
            "namespace": ADVISORY_LOCK_NAMESPACE,
            "lock": _advisory_lock_key(key),
        }
        try:
            with self._transaction() as cur:
                cur.execute(_LOCK_CALLER_SQL, params)
                cur.execute(_RECLAIM_STALE_SQL, params)
                reclaimed = cur.rowcount
                cur.execute(_TAKE_SLOT_SQL, params)
                taken = cur.fetchone()
                running: int | None = None
                if taken is None:
                    cur.execute(_COUNT_LIVE_SLOTS_SQL, params)
                    row = cur.fetchone()
                    running = int(row["n"]) if row is not None else self._limits.max_concurrent_runs
                cur.connection.commit()
        except Exception as exc:  # noqa: BLE001 - every database failure is one refusal
            raise self._refused_for_outage("concurrent_runs", exc) from None
        if reclaimed:
            _log.warning("reclaimed %d abandoned run slot(s) for caller %s, older than %gs",
                         reclaimed, key, self._slot_ttl_s)
        if running is not None:
            _log.warning("caller %s already has %d run(s) in flight", key, running)
            raise RateLimitExceeded(
                CONCURRENCY_RETRY_AFTER_S,
                f"at most {self._limits.max_concurrent_runs} agent run(s) may be in flight per API key; "
                f"{running} are running now",
                "concurrent_runs",
            )
        _log.info("caller %s took run slot %s", key, slot_id)
        return slot_id

    def finish_run(self, caller: str, slot: str | None = None) -> None:
        """Delete this caller's slot row. Never raises: a row left behind is reclaimed once it is stale.

        With a handle, the row that call inserted is deleted. Without one, the caller's oldest slot is,
        which is the best a count-shaped caller can ask for. Nothing here raises, including the argument
        check, because this runs in a run's completion callback where there is nobody left to answer.
        """
        key = str(caller)
        try:
            _validated_caller(caller)
            handle = self._validated_slot(slot)
            with self._transaction() as cur:
                if handle is None:
                    cur.execute(_LOCK_CALLER_SQL,
                                {"namespace": ADVISORY_LOCK_NAMESPACE, "lock": _advisory_lock_key(key)})
                    cur.execute(_RELEASE_OLDEST_SQL, {"caller": key})
                else:
                    cur.execute(_RELEASE_SLOT_SQL, {"caller": key, "slot": handle})
                deleted = cur.rowcount
                cur.connection.commit()
        except Exception as exc:  # noqa: BLE001 - a release must not turn into a failed response
            _log.error("could not release a run slot for caller %s (%s); it will be reclaimed after %gs",
                       key, type(exc).__name__, self._slot_ttl_s)
            return
        if not deleted:
            _log.warning("caller %s had no run slot to release", key)

    def _validated_slot(self, slot: str | None) -> str | None:
        """The handle as a UUID string, or None when there is none to use (project rule 4)."""
        if slot is None:
            return None
        try:
            return str(uuid.UUID(str(slot)))
        except ValueError:
            # Every handle this class issues is a UUID, so this is a wiring mistake rather than input.
            # Releasing the caller's oldest slot is better than leaving one held until it goes stale.
            _log.error("a run-slot handle was not a UUID; releasing the caller's oldest slot instead")
            return None

    def running(self, caller: str) -> int:
        """How many live slots this caller holds across every worker. Raises if the database cannot answer.

        Diagnostics, and the one method that does not fail closed: there is no honest number to return
        when the table cannot be read, and inventing one would be worse than the error.
        """
        key = _validated_caller(caller)
        with self._transaction() as cur:
            cur.execute(_COUNT_LIVE_SLOTS_SQL, {"caller": key, "ttl": self._slot_ttl_s})
            row = cur.fetchone()
            cur.connection.rollback()  # a read needs no transaction left open
        return int(row["n"]) if row is not None else 0


__all__ = [
    "ADVISORY_LOCK_NAMESPACE",
    "CONCURRENCY_RETRY_AFTER_S",
    "DEFAULT_LIMITER_TIMEOUT_MS",
    "DEFAULT_MAX_CONCURRENT_RUNS",
    "DEFAULT_RATE_PER_MINUTE",
    "DEFAULT_SLOT_TTL_S",
    "ENV_RUN_SLOT_TTL_S",
    "ENV_MAX_CONCURRENT_RUNS",
    "ENV_RATE_PER_MINUTE",
    "UNAVAILABLE_RETRY_AFTER_S",
    "USER_BUCKET_PREFIX",
    "user_label",
    "bucket_key",
    "Limiter",
    "PostgresRateLimiter",
    "RateLimitConfigError",
    "RateLimitExceeded",
    "RateLimiter",
    "RateLimits",
]
