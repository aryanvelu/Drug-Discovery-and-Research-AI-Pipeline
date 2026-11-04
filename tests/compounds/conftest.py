"""Fixtures for the bioagents.compounds tests (contract 16, 16.0, 16.1, 16.2, 16.9, 16.10).

No network, no API key, no database, no real sleeping and no model. Every HTTP call goes through
`httpx.MockTransport`, a socket guard makes a real connection attempt fail loudly, and time is a fake clock
that only moves when the code under test sleeps, so backoff and request spacing can be asserted exactly.

RDKit runs for real: piece 6.2 is pure local computation, and a mocked RDKit would test nothing.
"""
from __future__ import annotations

import socket
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from bioagents.compounds.chembl import COMPOUND_HOSTS
from bioagents.compounds.property_tools import make_property_tools
from bioagents.compounds.tools import make_compound_tools
from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.llm.retry import RetryPolicy
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry
from tests.genomics.helpers import Router

CONTACT_EMAIL = "tester@example.org"
FROZEN_NOW = datetime(2026, 11, 3, 9, 30, 0, tzinfo=UTC)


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


class RecordingLoggers:
    """A `logger_factory` that keeps one StepLogger (and its sink) per run id, so a test can read them back."""

    def __init__(self) -> None:
        self.sinks: dict[str, MemorySink] = {}
        self.loggers: dict[str, StepLogger] = {}
        self.built: list[str] = []

    def __call__(self, run_id: str) -> StepLogger:
        self.built.append(run_id)
        sink = MemorySink()
        self.sinks[run_id] = sink
        self.loggers[run_id] = StepLogger(run_id=run_id, sinks=[sink])
        return self.loggers[run_id]

    def records(self, run_id: str) -> list[Any]:
        sink = self.sinks.get(run_id)
        return list(sink.records) if sink is not None else []

    def names(self, run_id: str) -> list[str]:
        return [record.name for record in self.records(run_id)]


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a real socket in a compound test fails instead of reaching EBI or NCBI."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a compounds test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-1")


@pytest.fixture
def make_http(fake_time: FakeTime) -> Iterator[Callable[..., tuple[GenomicsHTTPClient, Router]]]:
    """Factory: make_http(routes_or_router, **kwargs) -> (client, router).

    Defaults: the two compound hosts only, fake clock and sleep, rng fixed at 0.5 (so the jitter factor is
    exactly 1 and the delays are the bare exponential schedule), no spacing and no disk cache.
    """
    created: list[GenomicsHTTPClient] = []

    def _make(
        routes: Mapping[str, Any] | Router | None = None,
        *,
        cache: HttpCache | None = None,
        retry: RetryPolicy = RetryPolicy(),
        min_interval_s: float = 0.0,
        timeout_s: float = 30.0,
        allowed_hosts: frozenset[str] = COMPOUND_HOSTS,
    ) -> tuple[GenomicsHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        client = GenomicsHTTPClient(
            cache,
            contact_email=CONTACT_EMAIL,
            transport=httpx.MockTransport(router),
            timeout_s=timeout_s,
            retry=retry,
            min_interval_s=min_interval_s,
            allowed_hosts=allowed_hosts,
            sleep=fake_time.sleep,
            clock=fake_time.clock,
            rng=lambda: 0.5,
        )
        created.append(client)
        return client, router

    yield _make
    for client in created:
        client.close()


@pytest.fixture
def compound_registry(
    make_http: Callable[..., tuple[GenomicsHTTPClient, Router]]
) -> Callable[..., tuple[ToolRegistry, Router]]:
    """Factory: compound_registry(routes, settings=..., logger_factory=...) -> (registry, router)."""

    def _build(
        routes: Any = None,
        *,
        settings: Settings | None = None,
        logger_factory: Any = None,
        **kwargs: Any,
    ) -> tuple[ToolRegistry, Router]:
        http, router = make_http(routes, **kwargs)
        registry = ToolRegistry()
        for tool in make_compound_tools(
            http, settings=settings, logger_factory=logger_factory, now=lambda: FROZEN_NOW
        ):
            registry.register(tool)
        return registry, router

    return _build


@pytest.fixture
def property_registry() -> Callable[..., ToolRegistry]:
    """Factory: property_registry(logger_factory=...) -> a registry holding the three 6.2 tools."""

    def _build(*, logger_factory: Any = None) -> ToolRegistry:
        registry = ToolRegistry()
        for tool in make_property_tools(logger_factory=logger_factory, now=lambda: FROZEN_NOW):
            registry.register(tool)
        return registry

    return _build
