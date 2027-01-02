"""`GET /v1/runs/{run_id}/events`: one run's progress, streamed from its own step log.

The fake run store below answers the two queries `run_event_stream` makes -- the run row and the
steps past an index -- one snapshot per poll, which is what a run looks like while it is going. No
database and no sleeping: the clock, the sleep and the thread hand-off are injected for the unit
tests, and the route tests set the poll interval from the environment.

The stream is an async generator, so a unit test drains it with `collect`, which runs it to
completion on a throwaway event loop. That is the whole reason it is asynchronous: waiting on the
loop rather than on a thread is what stops open streams from taking every thread the process has.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from fastapi.testclient import TestClient

from bioagents.api import events
from bioagents.api.app import _RUN_BY_KEY_SQL, _RUN_BY_USER_SQL
from bioagents.api.events import (
    MAX_STEPS_PER_POLL,
    NO_SUCH_RUN_DETAIL,
    SSE_MEDIA_TYPE,
    STORE_UNREADABLE_DETAIL,
    STREAM_END_DETAIL,
    TOO_MANY_STREAMS_DETAIL,
    UNSTARTED_TTL_S,
    StreamGate,
    TooManyStreams,
    checked_user_id,
    resume_after,
    run_event_stream,
)
from tests.api.helpers import AUTH, CALLER, OTHER_AUTH, RUN_ID, build_app

EVENTS_PATH = f"/v1/runs/{RUN_ID}/events"


def state(status: str = "running", finished: bool = False) -> dict[str, Any]:
    """One `runs` row as the stream reads it."""
    return {
        "agent": "targets",
        "model": "claude-haiku-5-5",
        "status": status,
        "started_at": "2027-01-01 10:00:00+00",
        "finished_at": "2027-01-01 10:04:00+00" if finished else None,
    }


def step(index: int, kind: str = "tool", name: str = "vector_tool", *, failed: bool = False) -> dict[str, Any]:
    """One `run_steps` row as the stream reads it."""
    return {"step_index": index, "kind": kind, "name": name, "duration_ms": 120 * (index + 1),
            "error": "boom" if failed else None}


class FakeRunStore:
    """A connection factory whose polls walk a scripted list of snapshots.

    Each snapshot is `(run row or None, every step recorded so far)`. The last snapshot repeats, so a
    test that wants the stream to keep polling simply ends on a still-running one.
    """

    def __init__(self, snapshots: list[tuple[dict[str, Any] | None, list[dict[str, Any]]]],
                 *, fail_on_poll: int | None = None) -> None:
        self.snapshots = snapshots
        self.fail_on_poll = fail_on_poll
        self.polls = 0
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.closed = 0
        self.rollbacks = 0

    # -- the factory itself
    def __call__(self) -> FakeRunStore:
        return self

    # -- the connection surface `_poll` uses
    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed += 1

    # -- what a poll sees
    def take(self) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        index = min(self.polls, len(self.snapshots) - 1)
        self.polls += 1
        if self.fail_on_poll is not None and self.polls > self.fail_on_poll:
            raise RuntimeError("dbname=bioagents password=hunter2")  # a driver error carries the DSN
        return self.snapshots[index]


class _FakeCursor:
    def __init__(self, store: FakeRunStore) -> None:
        self._store = store
        self._mode = ""
        self._after = -1
        self._limit = 0
        self._state: dict[str, Any] | None = None
        self._steps: list[dict[str, Any]] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self._store.statements.append((sql, params))
        if "set_config" in sql:
            self._mode = "config"
        elif "FROM runs" in sql:
            self._mode = "state"
            self._state, self._steps = self._store.take()
        elif "FROM run_steps" in sql:
            self._mode = "steps"
            self._after = int(params[1])
            self._limit = int(params[2])   # honoured, so a full batch really is a full batch
        else:  # pragma: no cover - a new query would be a change this fake must be told about
            raise AssertionError(f"the stream ran a query this fake does not know: {sql}")

    def fetchone(self) -> dict[str, Any] | None:
        assert self._mode == "state"
        return self._state

    def fetchall(self) -> list[dict[str, Any]]:
        assert self._mode == "steps"
        later = [row for row in self._steps if int(row["step_index"]) > self._after]
        return later[:self._limit]


async def inline(func: Any) -> Any:
    """Do the stream's blocking work in place: these tests want no worker thread and no database."""
    return func()


def collect(stream: Any) -> list[str]:
    """Every frame an async stream yields, drained on a throwaway event loop."""

    async def go() -> list[str]:
        return [frame async for frame in stream]

    return asyncio.run(go())


def drain(stream: Any) -> list[tuple[str, dict[str, Any]]]:
    """Every event the stream yielded, as `(event name, payload)`. Comments are dropped."""
    out: list[tuple[str, dict[str, Any]]] = []
    for frame in stream:
        if frame.startswith(":"):
            continue
        name = ""
        payload: dict[str, Any] = {}
        for line in frame.strip().split("\n"):
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                payload = json.loads(line[len("data: "):])
        out.append((name, payload))
    return out


def comments(stream: Any) -> int:
    return sum(1 for frame in stream if frame.startswith(":"))


class Ticker:
    """A clock a test drives, advancing by `per_sleep` on every sleep the stream asks for."""

    def __init__(self, per_sleep: float = 1.0) -> None:
        self.now = 0.0
        self.per_sleep = per_sleep
        self.sleeps = 0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += self.per_sleep


# ------------------------------------------------------------------------------ the stream itself


def test_a_run_reports_itself_then_each_step_then_done() -> None:
    store = FakeRunStore([
        (state(), [step(0)]),
        (state(), [step(0), step(1, "llm", "claude-haiku-5-5")]),
        (state("ok", finished=True), [step(0), step(1, "llm", "claude-haiku-5-5")]),
    ])
    ticker = Ticker()
    frames = collect(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=3600.0,
                                   clock=ticker, sleep=ticker.sleep, offload=inline))
    seen = drain(frames)

    assert [name for name, _ in seen] == ["run", "step", "step", "done"]
    assert seen[0][1]["agent"] == "targets"
    assert seen[0][1]["status"] == "running"
    assert seen[1][1]["step_index"] == 0
    assert seen[1][1]["name"] == "vector_tool"
    assert seen[2][1]["kind"] == "llm"
    assert seen[3][1] == {"run_id": RUN_ID, "status": "ok", "last_step_index": 1}
    assert store.closed == 1, "the stream must close its own connection"


def test_each_step_event_carries_its_index_as_the_event_id_so_a_reconnect_can_resume() -> None:
    store = FakeRunStore([(state("ok", finished=True), [step(0), step(1), step(2)])])
    ticker = Ticker()
    frames = collect(run_event_stream(store, RUN_ID, caller=CALLER, clock=ticker,
                                      sleep=ticker.sleep, offload=inline))
    ids = [line[len("id: "):] for frame in frames for line in frame.split("\n") if line.startswith("id: ")]
    assert ids == ["0", "1", "2"]


def test_reconnecting_past_an_index_is_given_only_what_it_has_not_seen() -> None:
    store = FakeRunStore([(state("ok", finished=True), [step(0), step(1), step(2)])])
    ticker = Ticker()
    seen = drain(collect(run_event_stream(store, RUN_ID, caller=CALLER, after_index=1, clock=ticker,
                                          sleep=ticker.sleep, offload=inline)))
    assert [name for name, _ in seen] == ["run", "step", "done"]
    assert seen[1][1]["step_index"] == 2


def test_a_run_that_is_not_this_callers_is_reported_as_absent_and_the_stream_ends() -> None:
    store = FakeRunStore([(None, [])])
    ticker = Ticker()
    seen = drain(collect(run_event_stream(store, RUN_ID, caller=CALLER, clock=ticker,
                                          sleep=ticker.sleep, offload=inline)))
    assert seen == [("stream_error", {"run_id": RUN_ID, "detail": NO_SUCH_RUN_DETAIL})]
    # The same sentence an id that was never issued gets, so the stream cannot tell real ids apart.
    assert NO_SUCH_RUN_DETAIL == "no run with that id is recorded"


def test_a_store_that_cannot_be_read_ends_the_stream_without_quoting_the_driver() -> None:
    store = FakeRunStore([(state(), [])], fail_on_poll=1)
    ticker = Ticker()
    seen = drain(collect(run_event_stream(store, RUN_ID, caller=CALLER, clock=ticker,
                                          sleep=ticker.sleep, offload=inline)))

    assert [name for name, _ in seen] == ["run", "stream_error"]
    assert seen[-1][1]["detail"] == STORE_UNREADABLE_DETAIL
    assert "hunter2" not in json.dumps(seen), "a driver message carries the DSN; it must not be echoed"
    assert store.closed == 1


def test_the_stream_closes_itself_before_a_gateway_can_and_names_where_to_resume() -> None:
    store = FakeRunStore([(state(), [step(0)])])
    ticker = Ticker(per_sleep=1.0)
    seen = drain(collect(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=5.0,
                                          clock=ticker, sleep=ticker.sleep, offload=inline)))

    assert [name for name, _ in seen][:2] == ["run", "step"]
    assert seen[-1][0] == "stream_end"
    assert seen[-1][1] == {"run_id": RUN_ID, "last_step_index": 0, "detail": STREAM_END_DETAIL}
    assert "reconnect" in STREAM_END_DETAIL


def test_a_quiet_run_still_sends_something_so_the_connection_is_not_read_as_dead() -> None:
    store = FakeRunStore([(state(), [])])
    ticker = Ticker(per_sleep=5.0)
    frames = collect(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=5.0, max_s=60.0,
                                  heartbeat_s=15.0, clock=ticker, sleep=ticker.sleep, offload=inline))
    assert comments(frames) >= 3, "a run with no steps must still keep its connection alive"


def test_ACCEPTED_TWIN_a_busy_run_sends_its_steps_instead_of_heartbeats() -> None:
    store = FakeRunStore([
        (state(), [step(0)]),
        (state(), [step(0), step(1)]),
        (state("ok", finished=True), [step(0), step(1)]),
    ])
    ticker = Ticker(per_sleep=5.0)
    frames = collect(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=5.0, max_s=60.0,
                                  heartbeat_s=15.0, clock=ticker, sleep=ticker.sleep, offload=inline))
    assert comments(frames) == 0
    assert [name for name, _ in drain(frames)] == ["run", "step", "step", "done"]


def test_a_person_reading_their_own_run_scopes_the_transaction_to_themselves() -> None:
    store = FakeRunStore([(state("ok", finished=True), [])])
    ticker = Ticker()
    collect(run_event_stream(store, RUN_ID, caller=CALLER, user_id="user_abc", clock=ticker,
                          sleep=ticker.sleep, offload=inline))
    assert store.statements[0][0] == events.SCOPE_TO_USER_SQL
    assert store.statements[0][1] == ("user_abc",)
    assert "user_id = %s" in store.statements[1][0]


def test_an_empty_user_id_is_refused_before_a_response_has_begun() -> None:
    """An async generator's body does not run until its first frame is asked for, by which time the
    200 is already on the wire; so the check lives in a plain function the route calls first."""
    with pytest.raises(ValueError, match="empty user id"):
        checked_user_id("   ")


def test_ACCEPTED_TWIN_a_real_user_id_passes_the_same_check_unchanged() -> None:
    assert checked_user_id("user_abc") == "user_abc"
    assert checked_user_id(None) is None


def test_a_full_batch_of_steps_is_drained_before_the_run_is_called_done() -> None:
    """A poll that fills its limit may not be the last word: `done` would lose the rest for good.

    The feed is followed by "the highest index I have seen", so a client told the run finished at
    step 199 never asks for 200 again. The stream therefore polls again at once while a batch comes
    back full, and only a batch that did not fill can end it.
    """
    every = [step(index) for index in range(MAX_STEPS_PER_POLL + 5)]
    store = FakeRunStore([(state("ok", finished=True), every)])
    ticker = Ticker()
    seen = drain(collect(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=3600.0,
                                          clock=ticker, sleep=ticker.sleep, offload=inline)))

    indexes = [payload["step_index"] for name, payload in seen if name == "step"]
    assert indexes == list(range(MAX_STEPS_PER_POLL + 5)), "no step may be skipped over"
    assert seen[-1][0] == "done"
    assert seen[-1][1]["last_step_index"] == MAX_STEPS_PER_POLL + 4
    assert ticker.sleeps == 0, "draining a backlog must not wait between polls"


def test_ACCEPTED_TWIN_a_short_batch_on_a_finished_run_is_the_last_word() -> None:
    store = FakeRunStore([(state("ok", finished=True), [step(0), step(1)])])
    ticker = Ticker()
    seen = drain(collect(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=3600.0,
                                          clock=ticker, sleep=ticker.sleep, offload=inline)))
    assert [name for name, _ in seen] == ["run", "step", "step", "done"]
    assert store.polls == 1, "a run that is already finished is read once, not twice"


# ------------------------------------------------------------------ how many streams may be open


def test_a_caller_may_not_hold_more_streams_than_their_share_of_the_process() -> None:
    """Each stream holds a connection and a share of this process for its whole life.

    Unbounded, one caller's streams were enough to exhaust the process: every open stream is a reader
    the server keeps polling for, and nothing stopped many being opened on one run id.
    """
    gate = StreamGate(max_total=10, max_per_caller=2, ttl_s=100.0, clock=lambda: 0.0)
    first = gate.acquire("clerk:user_abc")
    gate.acquire("clerk:user_abc")
    with pytest.raises(TooManyStreams):
        gate.acquire("clerk:user_abc")
    # Somebody else is unaffected by their neighbour's streams, up to the process's own total.
    gate.acquire("clerk:user_xyz")

    gate.release(first)
    assert gate.acquire("clerk:user_abc"), "a released place is usable again"


def test_the_process_refuses_past_its_own_total_however_the_streams_are_shared_out() -> None:
    gate = StreamGate(max_total=2, max_per_caller=2, ttl_s=100.0, clock=lambda: 0.0)
    gate.acquire("one")
    gate.acquire("two")
    with pytest.raises(TooManyStreams, match="too many progress streams"):
        gate.acquire("three")
    assert gate.open_count() == 2


def test_a_place_held_by_a_stream_that_died_with_its_process_is_reclaimed() -> None:
    """Otherwise two crashed streams would cost a caller the ability to watch anything at all."""
    now = [0.0]
    gate = StreamGate(max_total=4, max_per_caller=1, ttl_s=10.0, clock=lambda: now[0])
    gate.acquire("ghost")  # never released: the process holding it went away
    with pytest.raises(TooManyStreams):
        gate.acquire("ghost")

    now[0] = 11.0
    assert gate.acquire("ghost"), "an expired place must not lock its caller out"
    assert gate.open_count() == 1


def test_a_stream_gives_its_place_back_when_it_ends() -> None:
    gate = StreamGate(max_total=4, max_per_caller=1, ttl_s=100.0, clock=lambda: 0.0)
    place = gate.acquire(CALLER)
    store = FakeRunStore([(state("ok", finished=True), [])])
    ticker = Ticker()
    collect(run_event_stream(store, RUN_ID, caller=CALLER, clock=ticker, sleep=ticker.sleep,
                             offload=inline, on_finish=lambda: gate.release(place)))
    assert gate.open_count() == 0


def test_the_route_publishes_the_stream_ceiling_as_a_refusal_not_as_a_silent_stall() -> None:
    gate = StreamGate(max_total=1, max_per_caller=1, ttl_s=100.0, clock=lambda: 0.0)
    gate.acquire(CALLER)
    store = FakeRunStore([(state(), [])])
    app = build_app(conn_factory=store, environ={"BIOAGENTS_SSE_POLL_S": "0.01"})
    app.state.stream_gate = gate
    with TestClient(app) as client:
        response = client.get(EVENTS_PATH, headers=AUTH)

    assert response.status_code == 429
    assert response.json()["detail"] == TOO_MANY_STREAMS_DETAIL
    assert store.polls == 0, "a refused stream must not touch the run store"


def test_ACCEPTED_TWIN_a_second_person_streams_while_the_first_holds_their_place() -> None:
    gate = StreamGate(max_total=4, max_per_caller=1, ttl_s=100.0, clock=lambda: 0.0)
    gate.acquire(CALLER)
    store = FakeRunStore([(state("ok", finished=True), [step(0)])])
    app = build_app(conn_factory=store, environ={"BIOAGENTS_SSE_POLL_S": "0.01"})
    app.state.stream_gate = gate
    with TestClient(app) as client:
        response = client.get(EVENTS_PATH, headers=OTHER_AUTH)

    assert response.status_code == 200
    assert "event: done" in response.text


def test_the_stream_and_the_run_reader_scope_on_the_same_predicate() -> None:
    """One copy of "which run may this caller see", used by both, so they cannot drift apart."""
    assert events.RUN_SCOPE_BY_USER in _RUN_BY_USER_SQL
    assert events.RUN_SCOPE_BY_KEY in _RUN_BY_KEY_SQL
    assert "user_id IS NULL" in events.RUN_SCOPE_BY_KEY
    assert "config->>'api_caller' = %s" in events.RUN_SCOPE_BY_KEY


# -------------------------------------------------------------------------------- resume parsing


def test_resume_after_reads_a_step_index_and_treats_anything_else_as_nothing_seen() -> None:
    assert resume_after("7") == 7
    assert resume_after(" 7 ") == 7
    assert resume_after("0") == 0
    assert resume_after(None) == -1
    assert resume_after("") == -1
    assert resume_after("not-a-number") == -1
    # Negative clamps to -1: a gap a client cannot see is worse than a replay it can.
    assert resume_after("-9") == -1


# ------------------------------------------------------------------------------------- the route


def test_the_route_streams_the_events_as_an_event_stream() -> None:
    store = FakeRunStore([
        (state(), [step(0)]),
        (state("ok", finished=True), [step(0)]),
    ])
    app = build_app(conn_factory=store, environ={"BIOAGENTS_SSE_POLL_S": "0.01"})
    with TestClient(app) as client:
        response = client.get(EVENTS_PATH, headers=AUTH)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(SSE_MEDIA_TYPE)
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    body = response.text
    assert "event: run" in body
    assert "event: step" in body
    assert "event: done" in body


def test_the_route_resumes_from_the_last_event_id_header_an_eventsource_resends() -> None:
    store = FakeRunStore([(state("ok", finished=True), [step(0), step(1)])])
    app = build_app(conn_factory=store, environ={"BIOAGENTS_SSE_POLL_S": "0.01"})
    with TestClient(app) as client:
        response = client.get(EVENTS_PATH, headers={**AUTH, "Last-Event-ID": "0"})

    assert response.status_code == 200
    assert "\"step_index\": 1" in response.text
    assert "\"step_index\": 0" not in response.text


def test_a_client_that_walks_away_mid_stream_closes_the_connection_and_frees_its_place() -> None:
    """The ordinary end of a watched run: the reader leaves and the server unwinds the generator."""
    gate = StreamGate(max_total=4, max_per_caller=1, ttl_s=100.0, clock=lambda: 0.0)
    place = gate.acquire(CALLER)
    store = FakeRunStore([(state(), [step(0)])])   # never finishes: only a disconnect can end it
    ticker = Ticker()

    async def watch_then_leave() -> None:
        stream = run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=3600.0,
                                  clock=ticker, sleep=ticker.sleep, offload=inline,
                                  on_start=lambda: gate.started(place),
                                  on_finish=lambda: gate.release(place))
        assert "event: run" in await stream.__anext__()
        await stream.aclose()          # what Starlette does when the client is gone

    asyncio.run(watch_then_leave())
    assert store.closed == 1, "the connection must not outlive the reader"
    assert gate.open_count() == 0, "the place must not be held by a stream that has ended"


def test_a_place_whose_stream_never_ran_is_reclaimed_in_seconds_not_minutes() -> None:
    """Closing an async generator that was never started does not run its body, so no `finally` ever
    releases that place. A connection opened and dropped before its first frame must therefore cost
    its caller seconds, not a whole stream lifetime."""
    now = [0.0]
    gate = StreamGate(max_total=4, max_per_caller=1, ttl_s=1000.0, clock=lambda: now[0])
    place = gate.acquire(CALLER)
    store = FakeRunStore([(state(), [])])
    stream = run_event_stream(store, RUN_ID, caller=CALLER, offload=inline,
                              on_start=lambda: gate.started(place),
                              on_finish=lambda: gate.release(place))
    asyncio.run(stream.aclose())       # closed before a single frame was asked for
    assert gate.open_count() == 1, "nothing ran, so nothing released it"

    now[0] = UNSTARTED_TTL_S + 0.1
    assert gate.open_count() == 0
    assert UNSTARTED_TTL_S < 1000.0, "an unstarted place must not hold the full term"


def test_ACCEPTED_TWIN_a_stream_that_really_starts_keeps_its_place_past_the_short_term() -> None:
    now = [0.0]
    gate = StreamGate(max_total=4, max_per_caller=1, ttl_s=1000.0, clock=lambda: now[0])
    place = gate.acquire(CALLER)
    store = FakeRunStore([(state(), [step(0)])])
    ticker = Ticker()

    async def start_and_hold() -> None:
        stream = run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=3600.0,
                                  clock=ticker, sleep=ticker.sleep, offload=inline,
                                  on_start=lambda: gate.started(place),
                                  on_finish=lambda: gate.release(place))
        await stream.__anext__()
        now[0] = UNSTARTED_TTL_S + 0.1
        assert gate.open_count() == 1, "a running stream must not lose its place to the short term"
        await stream.aclose()

    asyncio.run(start_and_hold())
    assert gate.open_count() == 0


def test_the_time_limit_bounds_the_draining_as_well_as_the_waiting() -> None:
    """A run recording steps faster than they can be drained still hands the rest to the next
    connection, rather than draining without limit on this one."""
    every = [step(index) for index in range(MAX_STEPS_PER_POLL * 20)]
    store = FakeRunStore([(state(), every)])

    class Running:
        """A clock that moves on every reading, so the drain cannot run free of the time limit."""

        def __init__(self) -> None:
            self.now = 0.0

        def __call__(self) -> float:
            self.now += 1.0
            return self.now

    ticker = Ticker()
    seen = drain(collect(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=10.0,
                                          clock=Running(), sleep=ticker.sleep, offload=inline)))
    assert seen[-1][0] == "stream_end"
    assert seen[-1][1]["last_step_index"] < MAX_STEPS_PER_POLL * 20 - 1, "it stopped short, as it must"
    assert seen[-1][1]["detail"] == STREAM_END_DETAIL


def test_the_route_refuses_an_id_that_is_not_a_uuid() -> None:
    store = FakeRunStore([(state(), [])])
    with TestClient(build_app(conn_factory=store)) as client:
        response = client.get("/v1/runs/not-a-uuid/events", headers=AUTH)
    assert response.status_code == 400
    assert store.polls == 0


def test_the_route_needs_a_credential() -> None:
    store = FakeRunStore([(state(), [])])
    with TestClient(build_app(conn_factory=store)) as client:
        response = client.get(EVENTS_PATH)
    assert response.status_code == 401
    assert store.polls == 0


def test_the_route_spends_a_request_token_like_every_other_authenticated_endpoint() -> None:
    from bioagents.api.ratelimit import RateLimits

    store = FakeRunStore([(state("ok", finished=True), [])])
    app = build_app(conn_factory=store, limits=RateLimits(requests_per_minute=1,
                                                          max_concurrent_runs=1),
                    environ={"BIOAGENTS_SSE_POLL_S": "0.01"})
    with TestClient(app) as client:
        assert client.get(EVENTS_PATH, headers=AUTH).status_code == 200
        assert client.get(EVENTS_PATH, headers=AUTH).status_code == 429
