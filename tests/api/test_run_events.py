"""`GET /v1/runs/{run_id}/events`: one run's progress, streamed from its own step log.

The fake run store below answers the two queries `run_event_stream` makes -- the run row and the
steps past an index -- one snapshot per poll, which is what a run looks like while it is going. No
database and no sleeping: the clock and the sleep are injected for the unit tests, and the route
tests set the poll interval from the environment.
"""
from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from bioagents.api import events
from bioagents.api.app import _RUN_BY_KEY_SQL, _RUN_BY_USER_SQL
from bioagents.api.events import (
    NO_SUCH_RUN_DETAIL,
    SSE_MEDIA_TYPE,
    STORE_UNREADABLE_DETAIL,
    STREAM_END_DETAIL,
    resume_after,
    run_event_stream,
)
from tests.api.helpers import AUTH, CALLER, RUN_ID, build_app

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
        else:  # pragma: no cover - a new query would be a change this fake must be told about
            raise AssertionError(f"the stream ran a query this fake does not know: {sql}")

    def fetchone(self) -> dict[str, Any] | None:
        assert self._mode == "state"
        return self._state

    def fetchall(self) -> list[dict[str, Any]]:
        assert self._mode == "steps"
        return [row for row in self._steps if int(row["step_index"]) > self._after]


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

    def sleep(self, seconds: float) -> None:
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
    frames = list(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=3600.0,
                                   clock=ticker, sleep=ticker.sleep))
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
    frames = list(run_event_stream(store, RUN_ID, caller=CALLER, clock=ticker, sleep=ticker.sleep))
    ids = [line[len("id: "):] for frame in frames for line in frame.split("\n") if line.startswith("id: ")]
    assert ids == ["0", "1", "2"]


def test_reconnecting_past_an_index_is_given_only_what_it_has_not_seen() -> None:
    store = FakeRunStore([(state("ok", finished=True), [step(0), step(1), step(2)])])
    ticker = Ticker()
    seen = drain(run_event_stream(store, RUN_ID, caller=CALLER, after_index=1, clock=ticker,
                                  sleep=ticker.sleep))
    assert [name for name, _ in seen] == ["run", "step", "done"]
    assert seen[1][1]["step_index"] == 2


def test_a_run_that_is_not_this_callers_is_reported_as_absent_and_the_stream_ends() -> None:
    store = FakeRunStore([(None, [])])
    ticker = Ticker()
    seen = drain(run_event_stream(store, RUN_ID, caller=CALLER, clock=ticker, sleep=ticker.sleep))
    assert seen == [("stream_error", {"run_id": RUN_ID, "detail": NO_SUCH_RUN_DETAIL})]
    # The same sentence an id that was never issued gets, so the stream cannot tell real ids apart.
    assert NO_SUCH_RUN_DETAIL == "no run with that id is recorded"


def test_a_store_that_cannot_be_read_ends_the_stream_without_quoting_the_driver() -> None:
    store = FakeRunStore([(state(), [])], fail_on_poll=1)
    ticker = Ticker()
    seen = drain(run_event_stream(store, RUN_ID, caller=CALLER, clock=ticker, sleep=ticker.sleep))

    assert [name for name, _ in seen] == ["run", "stream_error"]
    assert seen[-1][1]["detail"] == STORE_UNREADABLE_DETAIL
    assert "hunter2" not in json.dumps(seen), "a driver message carries the DSN; it must not be echoed"
    assert store.closed == 1


def test_the_stream_closes_itself_before_a_gateway_can_and_names_where_to_resume() -> None:
    store = FakeRunStore([(state(), [step(0)])])
    ticker = Ticker(per_sleep=1.0)
    seen = drain(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=1.0, max_s=5.0,
                                  clock=ticker, sleep=ticker.sleep))

    assert [name for name, _ in seen][:2] == ["run", "step"]
    assert seen[-1][0] == "stream_end"
    assert seen[-1][1] == {"run_id": RUN_ID, "last_step_index": 0, "detail": STREAM_END_DETAIL}
    assert "reconnect" in STREAM_END_DETAIL


def test_a_quiet_run_still_sends_something_so_the_connection_is_not_read_as_dead() -> None:
    store = FakeRunStore([(state(), [])])
    ticker = Ticker(per_sleep=5.0)
    frames = list(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=5.0, max_s=60.0,
                                  heartbeat_s=15.0, clock=ticker, sleep=ticker.sleep))
    assert comments(frames) >= 3, "a run with no steps must still keep its connection alive"


def test_ACCEPTED_TWIN_a_busy_run_sends_its_steps_instead_of_heartbeats() -> None:
    store = FakeRunStore([
        (state(), [step(0)]),
        (state(), [step(0), step(1)]),
        (state("ok", finished=True), [step(0), step(1)]),
    ])
    ticker = Ticker(per_sleep=5.0)
    frames = list(run_event_stream(store, RUN_ID, caller=CALLER, poll_s=5.0, max_s=60.0,
                                  heartbeat_s=15.0, clock=ticker, sleep=ticker.sleep))
    assert comments(frames) == 0
    assert [name for name, _ in drain(frames)] == ["run", "step", "step", "done"]


def test_a_person_reading_their_own_run_scopes_the_transaction_to_themselves() -> None:
    store = FakeRunStore([(state("ok", finished=True), [])])
    ticker = Ticker()
    list(run_event_stream(store, RUN_ID, caller=CALLER, user_id="user_abc", clock=ticker,
                          sleep=ticker.sleep))
    assert store.statements[0][0] == events.SCOPE_TO_USER_SQL
    assert store.statements[0][1] == ("user_abc",)
    assert "user_id = %s" in store.statements[1][0]


def test_an_empty_user_id_is_refused_rather_than_unscoping_the_transaction() -> None:
    import pytest

    store = FakeRunStore([(state(), [])])
    with pytest.raises(ValueError, match="empty user id"):
        list(run_event_stream(store, RUN_ID, caller=CALLER, user_id="   "))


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
