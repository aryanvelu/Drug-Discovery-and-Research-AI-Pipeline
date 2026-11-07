"""Fixtures for the bioagents.pathways tests (docs/CONTRACT.md 18.0, 18.1, 18.2, 18.17).

Same conventions as `tests/targets/` and `tests/genomics/`: every HTTP call goes through
`httpx.MockTransport` via the shared `Router`, a socket guard makes a real connection fail loudly, and
time is a fake clock that only moves when the code under test sleeps, so the one-request-per-second
spacing and the exponential backoff can both be asserted exactly.

Two clients, because the two data layers have one each: `make_reactome_http` (host allow-list:
reactome.org) and `make_string_http` (host allow-list: the version-pinned version-12-5.string-db.org).
Both factories default to `min_interval_s=0.0`, so only the rate-limit tests see spacing, and to
`rng=lambda: 0.5`, which makes the jitter factor exactly 1 and the retry delays the plain exponential
schedule.
"""
from __future__ import annotations

import socket
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.genomics.cache import HttpCache
from bioagents.llm.retry import RetryPolicy
from bioagents.pathways.enrich import ReactomeAnalysisHTTPClient, reactome_analysis_client
from bioagents.pathways.reactome import ReactomeHTTPClient, reactome_http_client
from bioagents.pathways.string_db import StringHTTPClient, string_http_client

from tests.genomics.helpers import Router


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


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a real socket in a pathways test fails instead of reaching Reactome or STRING."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a pathways test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    """A directory for cached response bodies."""
    directory = tmp_path / "pathways-cache"
    directory.mkdir()
    return directory


@pytest.fixture
def make_reactome_http(fake_time: FakeTime) -> Iterator[Callable[..., tuple[ReactomeHTTPClient, Router]]]:
    """Factory: make_reactome_http(routes_or_router, **kwargs) -> (Reactome client, router)."""
    created: list[ReactomeHTTPClient] = []

    def _make(
        routes: Mapping[str, Any] | Router | None = None,
        *,
        cache: HttpCache | None = None,
        retry: RetryPolicy = RetryPolicy(max_attempts=3, base_delay_s=1.0),
        min_interval_s: float = 0.0,
        timeout_s: float = 60.0,
    ) -> tuple[ReactomeHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        client = reactome_http_client(
            cache,
            transport=httpx.MockTransport(router),
            timeout_s=timeout_s,
            retry=retry,
            min_interval_s=min_interval_s,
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
def make_analysis_http(
    fake_time: FakeTime,
) -> Iterator[Callable[..., tuple[ReactomeAnalysisHTTPClient, Router]]]:
    """Factory for piece 7.3's client: Reactome's content *and* analysis service on one host slot.

    `reactome_overrepresentation` refuses anything that is not a `ReactomeAnalysisHTTPClient`, because the
    `text/plain` POST only exists on the subclass, so the enrichment tests cannot reuse `make_reactome_http`.
    """
    created: list[ReactomeAnalysisHTTPClient] = []

    def _make(
        routes: Mapping[str, Any] | Router | None = None,
        *,
        cache: HttpCache | None = None,
        retry: RetryPolicy = RetryPolicy(max_attempts=3, base_delay_s=1.0),
        min_interval_s: float = 0.0,
        timeout_s: float = 60.0,
    ) -> tuple[ReactomeAnalysisHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        client = reactome_analysis_client(
            cache,
            transport=httpx.MockTransport(router),
            timeout_s=timeout_s,
            retry=retry,
            min_interval_s=min_interval_s,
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
def make_string_http(fake_time: FakeTime) -> Iterator[Callable[..., tuple[StringHTTPClient, Router]]]:
    """Factory: make_string_http(routes_or_router, **kwargs) -> (STRING client, router)."""
    created: list[StringHTTPClient] = []

    def _make(
        routes: Mapping[str, Any] | Router | None = None,
        *,
        cache: HttpCache | None = None,
        retry: RetryPolicy = RetryPolicy(max_attempts=3, base_delay_s=1.0),
        min_interval_s: float = 0.0,
        timeout_s: float = 60.0,
    ) -> tuple[StringHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        client = string_http_client(
            cache,
            transport=httpx.MockTransport(router),
            timeout_s=timeout_s,
            retry=retry,
            min_interval_s=min_interval_s,
            sleep=fake_time.sleep,
            clock=fake_time.clock,
            rng=lambda: 0.5,
        )
        created.append(client)
        return client, router

    yield _make
    for client in created:
        client.close()
