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
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Final

_log = logging.getLogger(__name__)

ENV_SSE_POLL_S: Final = "BIOAGENTS_SSE_POLL_S"
ENV_SSE_MAX_S: Final = "BIOAGENTS_SSE_MAX_S"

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

SSE_MEDIA_TYPE: Final = "text/event-stream"

#: The sentences a client is given when the stream cannot continue. Written here, like every other
#: `detail` on this API, so no driver message or upstream body can reach a client.
NO_SUCH_RUN_DETAIL: Final = "no run with that id is recorded"
STORE_UNREADABLE_DETAIL: Final = "the run store could not be read, so progress cannot be followed"
STREAM_END_DETAIL: Final = (
    "this progress stream reached its time limit; reconnect to carry on from the last step id"
)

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


def run_event_stream(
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
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[str]:
    """Yield SSE text for one run until it finishes, the stream's time is up, or it cannot be read.

    The event vocabulary, all of it from the two tables:

    * `run`    -- once, first: the agent, the model, the status the row holds and when it started.
    * `step`   -- one per recorded step, in step order, with the step index as the event id.
    * `done`   -- the run row has a `finished_at`: its final status, and the last index sent.
    * `stream_end`   -- this connection's time is up; reconnect from the last index to carry on.
    * `stream_error` -- no such run for this caller, or the store could not be read. Terminal.

    `caller` and `user_id` scope the read exactly as `app.read_run` does, and `user_id` is refused
    empty here as well: migration 0012's service policy matches an unset setting as `''`, so scoping
    a transaction to an empty string would re-open it to every row.
    """
    if user_id is not None and not user_id.strip():
        raise ValueError("run_event_stream was given an empty user id, which would unscope the transaction")

    started = clock()
    last_index = int(after_index)
    last_sent = started
    described = False
    conn: Any | None = None
    try:
        try:
            conn = conn_factory()
        except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
            _log.warning("a progress stream for run %s could not open a connection: %s", run_id,
                         type(exc).__name__)
            yield sse_frame("stream_error", {"run_id": run_id, "detail": STORE_UNREADABLE_DETAIL})
            return

        while True:
            try:
                state, steps = _poll(conn, run_id, caller=caller, user_id=user_id, after=last_index)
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

            if state["finished_at"] is not None:
                yield sse_frame("done", {
                    "run_id": run_id,
                    "status": str(state["status"]),
                    "last_step_index": last_index,
                })
                return

            now = clock()
            if now - started >= max_s:
                yield sse_frame("stream_end", {
                    "run_id": run_id,
                    "last_step_index": last_index,
                    "detail": STREAM_END_DETAIL,
                })
                return
            if now - last_sent >= heartbeat_s:
                yield heartbeat_frame()
                last_sent = now
            sleep(poll_s)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
                _log.warning("closing a progress stream's connection failed: %s", type(exc).__name__)


__all__ = [
    "DEFAULT_SSE_MAX_S",
    "DEFAULT_SSE_POLL_S",
    "ENV_SSE_MAX_S",
    "ENV_SSE_POLL_S",
    "HEARTBEAT_S",
    "MAX_STEPS_PER_POLL",
    "NO_SUCH_RUN_DETAIL",
    "RUN_SCOPE_BY_KEY",
    "RUN_SCOPE_BY_USER",
    "SCOPE_TO_USER_SQL",
    "SSE_MEDIA_TYPE",
    "STORE_UNREADABLE_DETAIL",
    "STREAM_END_DETAIL",
    "heartbeat_frame",
    "resume_after",
    "run_event_stream",
    "sse_frame",
]
