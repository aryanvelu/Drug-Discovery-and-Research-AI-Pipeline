"""Fixtures for the bioagents.literature tests: no network, no NCBI key, real sleeping never happens.

Everything goes through `httpx.MockTransport` handed to `NCBIClient(transport=...)`. Time is a fake clock that
only moves when the code under test "sleeps", so rate-limit and backoff schedules can be asserted exactly.
"""
from __future__ import annotations

import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.literature.ncbi import NCBIClient

# Autouse: every test here starts with a clean process-wide request throttle. Without it, the one
# test that uses the real clock and a real sleep waits out an interval another test's request
# started (see tests/throttle_isolation.py).
from tests.throttle_isolation import fresh_shared_throttle  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures"

EMAIL = "tester@example.org"
FAKE_API_KEY = "KEY-0123456789abcdef-SECRET"


def xml_response(body: str | bytes, status: int = 200, headers: dict[str, str] | None = None) -> httpx.Response:
    """A canned HTTP response carrying XML."""
    h = {"content-type": "text/xml; charset=UTF-8"}
    h.update(headers or {})
    return httpx.Response(status, content=body.encode("utf-8") if isinstance(body, str) else body, headers=h)


class FakeTime:
    """Injectable clock and sleep: sleeping advances the clock instantly and is recorded."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Recorder:
    """MockTransport handler: records every request and answers from a script or a handler function.

    Script items are an httpx.Response, an Exception (raised, like a network failure) or a callable taking the
    request. Once the script is used up, `default` (if given) answers; otherwise the test fails loudly.
    """

    def __init__(
        self,
        script: list[Any] | None = None,
        *,
        default: httpx.Response | Callable[[httpx.Request], httpx.Response] | None = None,
        on_request: Callable[[httpx.Request], None] | None = None,
    ) -> None:
        self.script = list(script or [])
        self.default = default
        self.on_request = on_request
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.on_request is not None:
            self.on_request(request)
        if self.script:
            item = self.script.pop(0)
        elif self.default is not None:
            item = self.default
        else:
            raise AssertionError(f"unexpected extra request: {request.url.path}")
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(request)
        return item

    @property
    def params(self) -> list[dict[str, str]]:
        """Query parameters of each request, as plain dicts."""
        return [dict(r.url.params) for r in self.requests]

    @property
    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: any attempt to open a real socket in these tests fails loudly instead of reaching NCBI."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a literature test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def load_fixture() -> Callable[[str], bytes]:
    """Read a real NCBI sample from tests/literature/fixtures as bytes (exactly what httpx would hand over)."""

    def _load(name: str) -> bytes:
        return (FIXTURES / name).read_bytes()

    return _load


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def make_client(fake_time: FakeTime) -> Callable[..., tuple[NCBIClient, Recorder]]:
    """Factory: make_client(script_or_recorder, api_key=None, **client_kwargs) -> (client, recorder).

    Defaults: fake clock/sleep, rng fixed at 0.5 (jitter factor exactly 1), `min_interval_s=0` so that only the
    tests about the rate limiter see spacing (pass `min_interval_s=None` there to get the real defaults).
    """
    created: list[NCBIClient] = []

    def _make(script: list[Any] | Recorder | None = None, *, api_key: str | None = None, **kwargs: Any
              ) -> tuple[NCBIClient, Recorder]:
        recorder = script if isinstance(script, Recorder) else Recorder(script)
        kwargs.setdefault("min_interval_s", 0.0)
        kwargs.setdefault("sleep", fake_time.sleep)
        kwargs.setdefault("clock", fake_time.clock)
        kwargs.setdefault("rng", lambda: 0.5)
        client = NCBIClient(EMAIL, api_key=api_key, transport=httpx.MockTransport(recorder), **kwargs)
        created.append(client)
        return client, recorder

    yield _make
    for c in created:
        c.close()
