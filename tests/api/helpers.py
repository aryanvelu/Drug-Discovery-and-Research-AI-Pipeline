"""Shared fakes for the API tests: one key, one fake runner, an injected clock, nothing real.

No model, no database, no network and no `.env`: every app built here is given its `Settings`, its
key store and its whole `environ` explicitly, so a test can never pick up the keys of the machine it
runs on (`create_app` treats a passed `environ` as the entire environment, see `app.py`).

The runner is a fake rather than a stubbed `AgentRunner`, because the auth and rate-limit paths are
in front of the runner: what matters is *whether* it was called, and the fake can hold a run open so
a test can observe a concurrency slot that is still held after the HTTP request has given up.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from typing import Any

from fastapi import FastAPI

from bioagents.api.app import create_app
from bioagents.api.auth import ApiKeyStore
from bioagents.api.ratelimit import RateLimiter, RateLimits
from bioagents.api.runner import RunOutcome
from bioagents.api.schemas import REQUEST_MODELS, UsageSummary
from bioagents.config import Settings

# Caller names that appear nowhere in an error body by accident: a test asserts that no 401 names a
# configured caller, and a two-letter name like "ui" is a substring of the word "required".
CALLER = "vercel-ui"
API_KEY = "k" * 40
OTHER_CALLER = "owner-cli"
OTHER_KEY = "j" * 40
WRONG_KEY = "z" * 40
AUTH = {"Authorization": f"Bearer {API_KEY}"}
OTHER_AUTH = {"Authorization": f"Bearer {OTHER_KEY}"}
TWO_KEYS = f"{CALLER}:{API_KEY},{OTHER_CALLER}:{OTHER_KEY}"

RUN_ID = "00000000-0000-0000-0000-00000000beef"

# One agent is enough to exercise auth and the limiter, and its name is checked against the published
# models rather than trusted: a renamed agent fails here instead of quietly testing nothing.
RUN_AGENT = "targets"
assert RUN_AGENT in REQUEST_MODELS, "these tests post to an agent this API no longer serves"
RUN_PATH = f"/v1/agents/{RUN_AGENT}/run"


def payload_for(agent: str = RUN_AGENT) -> dict[str, Any]:
    """A minimal valid body for one agent, derived from the agent's own published schema."""
    model = REQUEST_MODELS[agent]
    schema = model.model_json_schema()
    values: dict[str, Any] = {}
    for field in schema.get("required", ()):
        declared = schema["properties"][field]
        assert declared.get("type") == "string", f"{agent}.{field} is no longer a string"
        values[field] = "TREM2" if field == "gene" else "Rank targets for Alzheimer disease"
    return model(**values).model_dump(mode="json")


class ManualClock:
    """A monotonic-style clock that moves only when a test moves it. No test ever sleeps."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def no_database() -> Any:
    raise AssertionError("these tests must not open a database connection")


class FakeRunner:
    """A `Runner` that runs no agent: it records the call and answers `ok`.

    `gate` holds the run open until a test releases it, which is how "the slot is released when the
    run really ends, not when the client gives up" can be observed. `fail_with` makes the run raise.
    """

    #: Every gate handed to a runner in this process, so a test that stops early (the mutation
    #: harness aborts mid-test on purpose) can release a held run instead of leaving it parked.
    live_gates: list[threading.Event] = []

    @classmethod
    def release_every_held_run(cls) -> None:
        for gate in list(cls.live_gates):
            gate.set()

    def __init__(
        self,
        *,
        gate: threading.Event | None = None,
        fail_with: BaseException | None = None,
        unavailable: Mapping[str, str] | None = None,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        # The user id each call named, in call order: None when a machine key called with nobody
        # signed in. Kept beside `calls` rather than widening it, so existing assertions still read.
        self.users: list[str | None] = []
        self.started = threading.Event()
        self._gate = gate
        if gate is not None:
            FakeRunner.live_gates.append(gate)
        self._fail_with = fail_with
        self._unavailable = dict(unavailable or {})

    def run(self, agent: str, payload: Any, *, caller: str, user_id: str | None = None,
            on_run_id: Callable[[str], None] | None = None) -> RunOutcome:
        self.calls.append((agent, caller))
        self.users.append(user_id)
        if on_run_id is not None:
            on_run_id(RUN_ID)
        self.started.set()
        if self._gate is not None:
            assert self._gate.wait(timeout=30), "the test never released the held run"
        if self._fail_with is not None:
            raise self._fail_with
        return RunOutcome(agent=agent, status="ok", result={"ran": agent}, usage=UsageSummary(),
                          run_id=RUN_ID)

    def unavailable_reason(self, agent: str) -> str | None:
        return self._unavailable.get(agent)


class RecordingLimiter(RateLimiter):
    """A real limiter that signals when a slot comes back, so a test can wait instead of sleeping."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.released = threading.Event()
        self.finished: list[str] = []

    def finish_run(self, caller: str, slot: str | None = None) -> None:
        super().finish_run(caller, slot)
        self.finished.append(caller)
        self.released.set()


def build_app(
    *,
    api_keys: ApiKeyStore | str | None = TWO_KEYS,
    runner: Any | None = None,
    limiter: RateLimiter | None = None,
    limits: RateLimits | None = None,
    environ: Mapping[str, str] | None = None,
    run_timeout_s: float | None = None,
    clock: Callable[[], float] | None = None,
    conn_factory: Callable[[], Any] = no_database,
    clerk: Any | None = None,
    max_run_threads: int | None = None,
    llm_factory: Any | None = None,
) -> FastAPI:
    """The whole app over explicit settings, keys and environment. `api_keys` may be the raw string.

    `conn_factory` defaults to `no_database`, which raises: these tests are about the layers in front of
    the database and must not open one. Ticket T19's run-scoping tests pass a factory onto a throw-away
    Postgres, because an access control written in SQL can only be proved by the database running it.
    """
    store = api_keys if isinstance(api_keys, ApiKeyStore) or api_keys is None else ApiKeyStore.parse(api_keys)
    extra: dict[str, Any] = {}
    if clock is not None:
        extra["clock"] = clock
    if max_run_threads is not None:
        extra["max_run_threads"] = max_run_threads
    return create_app(
        Settings(),
        runner=runner if runner is not None else FakeRunner(),
        conn_factory=conn_factory,
        api_keys=store,
        clerk=clerk,
        limiter=limiter,
        limits=limits,
        environ=dict(environ or {}),
        run_timeout_s=run_timeout_s,
        llm_factory=llm_factory,
        **extra,
    )
