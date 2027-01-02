"""One run's progress as server-sent events, read from the step log the run is already writing.

There is no second source of truth here. Every agent writes its steps through `StepLogger` into
`run_steps` (project rule 6: tool, inputs, duration, result), and the run row carries the status and
the finish stamp. This module reads those two tables and nothing else, so a progress event exists
only because a step was really recorded.

Why polling rather than an in-process event bus
-----------------------------------------------
A run holds one thread on the machine that accepted it, and the stream is a *separate* request the
Fly proxy may route to a different machine entirely. An in-memory queue would then deliver nothing
at all, and the failure would look like "the run is doing nothing" rather than like a routing
mistake. `run_steps` is the one place both machines can see, which is also why the production rate
limiter keeps its counters there (contract 22.3).

Why the stream is asynchronous, and why that is not a style choice
------------------------------------------------------------------
A stream spends nearly all of its life waiting. Written as a synchronous generator it was waiting
**on a thread**: Starlette iterates a sync body with `iterate_in_threadpool`, so every `next()` --
including the `sleep` between polls -- held one of anyio's forty process-wide tokens for the whole
240 s life of the stream. Forty open streams therefore held every token in the process, and `/health`
is a non-async endpoint too, so it queued behind them: the platform's health check times out, the
machine is replaced, and every paid run on it dies. One caller could do that within the published
request allowance, because nothing stops many streams being opened on one run id.

So the waiting is done on the event loop (`sleep`) and only the two database statements are handed to
a worker thread (`offload`), for the millisecond each takes. Both are injectable so a test can drive
a stream without a real clock, a real thread or a real database.

What the thread pool cannot fix is the **connection** each stream holds for its whole life, so
`StreamGate` caps how many may be open at once, per caller and in total. It counts in this process
because that is what the resource is: this process's worker threads and this process's connections.
Its entries expire, so a stream whose process died cannot lock its caller out of watching the next
one.

Why the stream ends before the run does
---------------------------------------
Vercel cuts a function at its configured `maxDuration`, streamed responses included, so a browser's
connection is not a place to keep state. Each `step` event carries its step index as the SSE `id`,
so a client that reconnects sends `Last-Event-ID` and is given only what it has not seen. The stream
therefore closes itself at `max_s` with a `stream_end` event naming the last index it sent, and a
reconnection resumes exactly there. Nothing about the run depends on the connection surviving.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from functools import partial
from typing import Any, Final

import anyio
import anyio.to_thread

_log = logging.getLogger(__name__)

ENV_SSE_POLL_S: Final = "BIOAGENTS_SSE_POLL_S"
ENV_SSE_MAX_S: Final = "BIOAGENTS_SSE_MAX_S"
ENV_SSE_MAX_STREAMS: Final = "BIOAGENTS_SSE_MAX_STREAMS"
ENV_SSE_MAX_STREAMS_PER_CALLER: Final = "BIOAGENTS_SSE_MAX_STREAMS_PER_CALLER"

#: How often the run store is asked for new steps. A step takes seconds at best, so a second is
#: already finer-grained than the thing being reported.
DEFAULT_SSE_POLL_S: Final = 1.0
#: How long one stream may live before it closes itself and asks to be reconnected. Under Vercel's
#: 300 s function ceiling, so the end of a stream is ours and carries the resume point.
DEFAULT_SSE_MAX_S: Final = 240.0
#: A comment line sent when nothing else has been, so an HTTP/1.1 client or an intermediary does not
#: treat a quiet run as a dead connection.
HEARTBEAT_S: Final = 15.0
#: The most steps one poll returns. A run that somehow recorded thousands is drained over several
#: polls rather than in one unbounded fetch.
MAX_STEPS_PER_POLL: Final = 200

#: How many progress streams may be open on this process at once, and how many of those one caller
#: may hold. Each stream holds a database connection for its whole life, which is what is being
#: rationed; the numbers are deliberately well under a small Postgres connection allowance.
DEFAULT_MAX_STREAMS: Final = 24
DEFAULT_MAX_STREAMS_PER_CALLER: Final = 4

SSE_MEDIA_TYPE: Final = "text/event-stream"

#: The sentences a client is given when the stream cannot continue. Written here, like every other
#: `detail` on this API, so no driver message or upstream body can reach a client.
NO_SUCH_RUN_DETAIL: Final = "no run with that id is recorded"
STORE_UNREADABLE_DETAIL: Final = "the run store could not be read, so progress cannot be followed"
STREAM_END_DETAIL: Final = (
    "this progress stream reached its time limit; reconnect to carry on from the last step id"
)
TOO_MANY_STREAMS_DETAIL: Final = (
    "too many progress streams are open; close one, or read the run at /v1/runs/{run_id} instead"
)

#: How long after `max_s` a gate entry may live before it is treated as abandoned. A running stream
#: releases its own entry, so this covers the entry whose stream never unwound -- see `UNSTARTED_TTL_S`
#: for the commoner case. Without it, a handful of those would cost a caller the ability to watch
#: anything until somebody noticed.
GATE_TTL_SLACK_S: Final = 30.0
#: How long a place lives before its stream has produced a single frame. A place is taken in the
#: handler but released in the generator's `finally`, and **closing an async generator that was never
#: started does not run its body** -- so a client that opens connections and drops them before the
#: first frame leaves places behind that no `finally` will ever release. They get seconds, not the
#: stream's whole lifetime; a stream that really starts asks for the full term with `started`.
UNSTARTED_TTL_S: Final = 10.0

# ------------------------------------------------------------------------------- scoping a run row
#
# The one copy of "which run may this caller see". `app.read_run` builds its own SELECT on these, so
# the page that reads a finished run and the stream that follows a running one cannot come to scope
# differently. A signed-in person reads the runs that are theirs whichever key started them; a
# machine key with nobody signed in reads the runs it started that belong to no person, and that
# `user_id IS NULL` is what stops the UI's one key reading every researcher's run.

RUN_SCOPE_BY_USER: Final = "WHERE id = %s::uuid AND user_id = %s"
RUN_SCOPE_BY_KEY: Final = "WHERE id = %s::uuid AND user_id IS NULL AND config->>'api_caller' = %s"
#: Tells migration 0012's row-level-security policies who is reading, for this transaction only.
SCOPE_TO_USER_SQL: Final = "SELECT set_config('bioagents.user_id', %s, true)"

_RUN_STATE_COLUMNS: Final = "SELECT agent, model, status, started_at, finished_at FROM runs "
_RUN_STATE_BY_USER: Final = _RUN_STATE_COLUMNS + RUN_SCOPE_BY_USER
_RUN_STATE_BY_KEY: Final = _RUN_STATE_COLUMNS + RUN_SCOPE_BY_KEY
_NEW_STEPS_SQL: Final = (
    "SELECT step_index, kind, name, duration_ms, error FROM run_steps "
    "WHERE run_id = %s::uuid AND step_index > %s ORDER BY step_index LIMIT %s"
)


class TooManyStreams(Exception):
    """This process, or this caller, already holds as many progress streams as it may."""


def sse_frame(event: str, data: Mapping[str, Any], *, event_id: str | None = None) -> str:
    """One server-sent event: an optional id line, the event name, and its JSON payload.

    The payload is JSON on a single `data:` line, which is safe because `json.dumps` escapes every
    newline inside a string: a step name with a line break in it cannot split one event into two.
    """
    body = json.dumps(dict(data), ensure_ascii=False, default=str)
    head = "" if event_id is None else f"id: {event_id}\n"
    return f"{head}event: {event}\ndata: {body}\n\n"


def heartbeat_frame() -> str:
    """A comment line: proof the connection is alive, carrying no event for a client to read."""
    return ": keep-alive\n\n"


def resume_after(raw: str | None) -> int:
    """The step index a reconnecting client has already seen, from `Last-Event-ID` or `?after=`.

    Anything that is not a whole number is read as "nothing seen yet" (-1), which replays the run's
    steps from the start rather than skipping them: a client that sends nonsense gets the whole
    story, never a gap it cannot tell is there. Negative values clamp to -1 for the same reason.
    """
    if raw is None or not raw.strip():
        return -1
    try:
        parsed = int(raw.strip())
    except ValueError:
        return -1
    return max(parsed, -1)


def checked_user_id(user_id: str | None) -> str | None:
    """`user_id` as a reader of the run tables may use it, refusing an empty one.

    Migration 0012's service policy matches an unset setting as `''`, so scoping a transaction to an
    empty string would re-open it to every row and leave the application's own WHERE clause as the
    only control. One copy, called by `app.read_run` and by the progress stream's handler, because
    both scope the same rows under the same policies.

    A plain function rather than a check inside the stream, because an async generator's body does not
    run until its first frame is asked for -- by which time the 200 has been sent and a refusal could
    only be an empty stream.
    """
    if user_id is not None and not user_id.strip():
        raise ValueError("a run reader was given an empty user id, which would unscope the transaction")
    return user_id


# ---------------------------------------------------------------------------- how many may be open


class StreamGate:
    """How many progress streams may be open at once, in this process and per caller.

    In this process on purpose: what is being rationed is this process's worker threads and this
    process's database connections, and a per-machine bound is the honest shape for a per-machine
    resource. It is not the run limiter and does not protect the model bill -- a stream runs no agent
    and spends nothing; it is charged one request token like every other authenticated call.

    Entries expire, which matters because a place is taken here but released in the stream's `finally`:
    a stream that is abandoned before its first frame never runs that `finally` at all. A new place
    therefore gets `UNSTARTED_TTL_S` only, and `started` promotes it to the full `ttl_s` once frames
    are really flowing. So an abandoned connection costs its caller seconds, and a stream that ends in
    any of the ordinary ways gives its place back at once.
    """

    def __init__(self, *, max_total: int = DEFAULT_MAX_STREAMS,
                 max_per_caller: int = DEFAULT_MAX_STREAMS_PER_CALLER,
                 ttl_s: float = DEFAULT_SSE_MAX_S + GATE_TTL_SLACK_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._max_total = max(1, int(max_total))
        self._max_per_caller = max(1, int(max_per_caller))
        self._ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        #: handle -> (caller, when it expires)
        self._open: dict[str, tuple[str, float]] = {}

    def _sweep(self, now: float) -> None:
        stale = [handle for handle, (_, expires) in self._open.items() if expires <= now]
        for handle in stale:
            caller, _ = self._open.pop(handle)
            _log.warning("a progress stream place held for caller %s was reclaimed: its stream never "
                         "ran, or ended without unwinding", caller)

    def acquire(self, caller: str) -> str:
        """Take one place and return its handle, or raise `TooManyStreams` when there is none."""
        now = self._clock()
        with self._lock:
            self._sweep(now)
            mine = sum(1 for held, _ in self._open.values() if held == caller)
            if len(self._open) >= self._max_total or mine >= self._max_per_caller:
                _log.warning("refused a progress stream for caller %s: %d open here, %d of them theirs",
                             caller, len(self._open), mine)
                raise TooManyStreams(TOO_MANY_STREAMS_DETAIL)
            handle = uuid.uuid4().hex
            self._open[handle] = (caller, now + UNSTARTED_TTL_S)
            return handle

    def started(self, handle: str) -> None:
        """This place's stream is really running: give it the full term. A no-op once it is gone."""
        with self._lock:
            held = self._open.get(handle)
            if held is not None:
                self._open[handle] = (held[0], self._clock() + self._ttl_s)

    def release(self, handle: str) -> None:
        """Give a place back. Safe to call twice: a stream may end more than one way."""
        with self._lock:
            self._open.pop(handle, None)

    def open_count(self) -> int:
        """How many places are held right now, expired ones excluded. Diagnostics and tests."""
        with self._lock:
            self._sweep(self._clock())
            return len(self._open)


# ------------------------------------------------------------------------------------ the polling


async def _default_sleep(seconds: float) -> None:
    await anyio.sleep(seconds)


async def _default_offload(func: Callable[[], Any]) -> Any:
    """Run one blocking call on a worker thread, holding it only for that call."""
    return await anyio.to_thread.run_sync(func)


def _poll(conn: Any, run_id: str, *, caller: str, user_id: str | None,
          after: int) -> tuple[Mapping[str, Any] | None, Sequence[Mapping[str, Any]]]:
    """This caller's view of the run row and the steps past `after`, in one read-only transaction.

    `(None, [])` means there is no such run *for this caller*, which is the same answer an id that
    was never issued gets: the stream cannot be used to tell real run ids apart.
    """
    with conn.cursor() as cur:
        if user_id is not None:
            cur.execute(SCOPE_TO_USER_SQL, (user_id,))
            cur.execute(_RUN_STATE_BY_USER, (run_id, user_id))
        else:
            cur.execute(_RUN_STATE_BY_KEY, (run_id, caller))
        row = cur.fetchone()
        if row is None:
            conn.rollback()
            return None, []
        cur.execute(_NEW_STEPS_SQL, (run_id, after, MAX_STEPS_PER_POLL))
        steps = list(cur.fetchall())
    conn.rollback()  # a read needs no transaction left open
    return row, steps


async def run_event_stream(
    conn_factory: Callable[[], Any],
    run_id: str,
    *,
    caller: str,
    user_id: str | None = None,
    after_index: int = -1,
    poll_s: float = DEFAULT_SSE_POLL_S,
    max_s: float = DEFAULT_SSE_MAX_S,
    heartbeat_s: float = HEARTBEAT_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = _default_sleep,
    offload: Callable[[Callable[[], Any]], Any] = _default_offload,
    on_start: Callable[[], None] | None = None,
    on_finish: Callable[[], None] | None = None,
) -> AsyncIterator[str]:
    """Yield SSE text for one run until it finishes, the stream's time is up, or it cannot be read.

    The event vocabulary, all of it from the two tables:

    * `run`    -- once, first: the agent, the model, the status the row holds and when it started.
    * `step`   -- one per recorded step, in step order, with the step index as the event id.
    * `done`   -- the run row has a `finished_at` **and** every recorded step has been sent.
    * `stream_end`   -- this connection's time is up; reconnect from the last index to carry on.
    * `stream_error` -- no such run for this caller, or the store could not be read. Terminal.

    `caller` and `user_id` scope the read exactly as `app.read_run` does; pass `user_id` through
    `checked_user_id` first, which refuses an empty one while a refusal is still possible.

    `on_start` is called once, when this generator's body really begins, and `on_finish` once when it
    ends however it ends; neither may raise. Together they are what a `StreamGate` place is held by:
    the place is taken in the handler, confirmed here, and given back in the `finally`, so a client
    that walks away releases it as soon as the server notices -- and one that never gets as far as a
    first frame, and so never runs this `finally`, holds only a short-lived place.
    """
    if on_start is not None:
        on_start()
    started = clock()
    last_index = int(after_index)
    last_sent = started
    described = False
    # The connection is deposited here rather than returned, because `anyio.to_thread.run_sync` waits
    # for its thread on cancellation and then raises `CancelledError`, discarding the return value: a
    # client that leaves while the connect is in flight would otherwise strand the one resource this
    # whole module rations.
    held: list[Any] = []
    try:
        try:
            await offload(lambda: held.append(conn_factory()))
        except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
            _log.warning("a progress stream for run %s could not open a connection: %s", run_id,
                         type(exc).__name__)
            yield sse_frame("stream_error", {"run_id": run_id, "detail": STORE_UNREADABLE_DETAIL})
            return
        conn = held[0]

        while True:
            read = partial(_poll, conn, run_id, caller=caller, user_id=user_id, after=last_index)
            try:
                state, steps = await offload(read)
            except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
                _log.warning("a progress stream for run %s could not read the run store: %s", run_id,
                             type(exc).__name__)
                yield sse_frame("stream_error", {"run_id": run_id, "detail": STORE_UNREADABLE_DETAIL})
                return
            if state is None:
                yield sse_frame("stream_error", {"run_id": run_id, "detail": NO_SUCH_RUN_DETAIL})
                return

            if not described:
                described = True
                yield sse_frame("run", {
                    "run_id": run_id,
                    "agent": str(state["agent"]),
                    "model": str(state["model"]),
                    "status": str(state["status"]),
                    "started_at": str(state["started_at"]),
                })
                last_sent = clock()

            for step in steps:
                last_index = int(step["step_index"])
                yield sse_frame("step", {
                    "run_id": run_id,
                    "step_index": last_index,
                    "kind": str(step["kind"]),
                    "name": str(step["name"]),
                    "duration_ms": int(step["duration_ms"]),
                    "failed": step["error"] is not None,
                }, event_id=str(last_index))
                last_sent = clock()

            # A full batch means there may be more already recorded. Saying `done` now would leave a
            # finished-looking stream with steps missing from it, which reads as a shorter run rather
            # than as a truncated feed -- so the rest is drained first, and only a batch that did not
            # fill can be the last word on a finished run.
            drained = len(steps) < MAX_STEPS_PER_POLL

            if drained and state["finished_at"] is not None:
                yield sse_frame("done", {
                    "run_id": run_id,
                    "status": str(state["status"]),
                    "last_step_index": last_index,
                })
                return

            now = clock()
            if now - started >= max_s:
                # Bounds the draining loop as well as the waiting one: a run with a huge step log is
                # handed on to the next connection rather than drained without limit on this one.
                yield sse_frame("stream_end", {
                    "run_id": run_id,
                    "last_step_index": last_index,
                    "detail": STREAM_END_DETAIL,
                })
                return
            if not drained:
                continue  # there is more to send; ask again at once rather than sleeping on it
            if now - last_sent >= heartbeat_s:
                yield heartbeat_frame()
                last_sent = now
            await sleep(poll_s)
    finally:
        if held:
            # Closed without awaiting: this runs on a cancelled task when a client walks away, and an
            # await there is cancelled in turn, which would leak the connection it is meant to close.
            try:
                held[0].close()
            except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
                _log.warning("closing a progress stream's connection failed: %s", type(exc).__name__)
        if on_finish is not None:
            try:
                on_finish()
            except Exception as exc:  # noqa: BLE001 - a release must not become a failed response
                _log.error("could not release a progress stream's place: %s", type(exc).__name__)


__all__ = [
    "DEFAULT_MAX_STREAMS",
    "DEFAULT_MAX_STREAMS_PER_CALLER",
    "DEFAULT_SSE_MAX_S",
    "DEFAULT_SSE_POLL_S",
    "ENV_SSE_MAX_S",
    "ENV_SSE_MAX_STREAMS",
    "ENV_SSE_MAX_STREAMS_PER_CALLER",
    "ENV_SSE_POLL_S",
    "GATE_TTL_SLACK_S",
    "HEARTBEAT_S",
    "MAX_STEPS_PER_POLL",
    "NO_SUCH_RUN_DETAIL",
    "RUN_SCOPE_BY_KEY",
    "RUN_SCOPE_BY_USER",
    "SCOPE_TO_USER_SQL",
    "SSE_MEDIA_TYPE",
    "STORE_UNREADABLE_DETAIL",
    "STREAM_END_DETAIL",
    "StreamGate",
    "TOO_MANY_STREAMS_DETAIL",
    "UNSTARTED_TTL_S",
    "TooManyStreams",
    "checked_user_id",
    "heartbeat_frame",
    "resume_after",
    "run_event_stream",
    "sse_frame",
]
