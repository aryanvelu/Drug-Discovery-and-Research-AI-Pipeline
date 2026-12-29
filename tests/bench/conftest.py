"""Fixtures for the bioagents.bench tests: injected clocks, a scripted fake model, no network.

Same conventions as `tests/llm/` and `tests/agent/`: the model is the repo's own `FakeLLMClient`
replaying a script, every clock is handed in by the test (nothing reads the real time, nothing
sleeps), and an autouse socket guard makes a real connection fail loudly instead of reaching an API.
A measurement harness that needed real elapsed time to be tested would have flaky tests, and a flaky
measurement test is worse than none -- it trains the reader to ignore it.

Two clocks are offered because two kinds of assertion are wanted:

* `ManualClock` only moves when a test moves it, so a test chooses every duration it asserts on.
* `StepClock` advances a fixed step per read (`itertools.count`), for code paths whose number of
  clock reads is not interesting and only needs to be finite and non-negative.
"""
from __future__ import annotations

import itertools
import socket
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from bioagents.bench import Profiler, RunProfile, profiling_transport
from bioagents.llm import LLMRequest, LLMResponse, Message, Usage

# USD per million tokens, (input, output), shaped exactly like `Settings.model_prices_usd_per_mtok`.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}

# A model id deliberately absent from PRICES: its cost must come back as None ("unknown"), never 0.
UNPRICED_MODEL = "claude-model-with-no-price"

# A fixed start instant, so `started_at` is deterministic and a JSON round trip can be compared exactly.
FIXED_START = datetime(2026, 12, 29, 9, 30, 15, 123456, tzinfo=UTC)

# A URL shaped like a real NCBI E-utilities call: the key, a token and the contact address are all in
# the query string, which is exactly why `HTTPRecord` stores the host alone.
SECRET_URL = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    "?db=pubmed&term=APOE&api_key=SECRET123&token=TOK456&email=someone@example.com"
)
SECRET_HOST = "eutils.ncbi.nlm.nih.gov"

# Every substring that must never appear in anything a profile serialises or renders.
SECRET_SUBSTRINGS = (
    "SECRET123",
    "TOK456",
    "someone@example.com",
    "api_key",
    "token=",
    "email=",
    "esearch.fcgi",
    "term=APOE",
)


class ManualClock:
    """A monotonic-style clock that moves only when the test moves it."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class StepClock:
    """A clock that advances a fixed step on every read; thread-safe, and never the real time.

    A negative `step` makes it run backwards, which is how the "clock went backwards" guard is tested.
    """

    def __init__(self, start: float = 0.0, step: float = 0.5) -> None:
        self._values = itertools.count(start, step)
        self._lock = threading.Lock()
        self.reads = 0

    def __call__(self) -> float:
        with self._lock:
            self.reads += 1
            return next(self._values)


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a real socket in a bench test fails instead of reaching any API."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a bench test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def prices() -> dict[str, tuple[float, float]]:
    return dict(PRICES)


@pytest.fixture
def manual_clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def step_clock() -> type[StepClock]:
    """The class, so a test can give each object its own stepping clock."""
    return StepClock


@pytest.fixture
def make_profiler(manual_clock: ManualClock) -> Callable[..., Profiler]:
    """Factory: make_profiler(agent, label, clock=..., now=...) -> Profiler on an injected clock."""

    def _make(
        agent: str = "targets",
        label: str = "baseline",
        *,
        clock: Callable[[], float] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> Profiler:
        return Profiler(
            agent,
            label,
            clock=manual_clock if clock is None else clock,
            now=(lambda: FIXED_START) if now is None else now,
        )

    return _make


@pytest.fixture
def make_request() -> Callable[..., LLMRequest]:
    """Factory for an LLMRequest, same shape as tests/llm/conftest.py's."""

    def _make(**overrides: Any) -> LLMRequest:
        fields: dict[str, Any] = {
            "model": "claude-haiku-5-5",
            "system": "You are a careful research assistant.",
            "messages": [Message(role="user", content="Is APOE differentially expressed?")],
        }
        fields.update(overrides)
        return LLMRequest(**fields)

    return _make


@pytest.fixture
def make_response() -> Callable[..., LLMResponse]:
    """Factory for an LLMResponse with a chosen model, stop reason and token usage."""

    def _make(
        *,
        model: str = "claude-haiku-5-5",
        text: str = "done",
        stop_reason: str = "end_turn",
        **usage_fields: int,
    ) -> LLMResponse:
        return LLMResponse(
            text=text,
            stop_reason=stop_reason,
            model=model,
            usage=Usage(**usage_fields),
            assistant_content=[{"type": "text", "text": text}],
        )

    return _make


@pytest.fixture
def secret_url_profile(make_profiler: Callable[..., Profiler]) -> RunProfile:
    """A profile recorded from one request whose URL carries an API key, a token and a contact email."""
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True})),
        clock=StepClock(0.0, 0.25),
    )
    with httpx.Client(transport=transport) as client:
        client.get(SECRET_URL)
    return profiler.snapshot()
