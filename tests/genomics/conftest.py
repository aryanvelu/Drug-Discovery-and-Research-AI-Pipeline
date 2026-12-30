"""Fixtures for the bioagents.genomics tests (docs/CONTRACT.md sections 13, 13.1, 13.3, 1, 9.3, 10).

No network, no API key, no real sleeping: every HTTP call goes through `httpx.MockTransport` and time is a
fake clock that only moves when the code under test sleeps, so backoff and rate-limit schedules can be
asserted exactly. The only tests allowed near Postgres are the dossier-fallback tests, which are marked
`db`, use the throw-away database of `tests/db/conftest.py` and are skipped unless RUN_DB_TESTS=1.
"""
from __future__ import annotations

import socket
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.genomics.cache import ALLOWED_HOSTS, GenomicsHTTPClient, HttpCache
from bioagents.llm.retry import RetryPolicy
from tests.db.conftest import (  # noqa: F401  (imported so pytest can resolve the fixture chain)
    admin_dsn,
    migrated_conn,
    raw_conn,
    temp_db_dsn,
)
from tests.genomics.helpers import Router

# The clean process-wide request throttle this package needs per test is autouse for the whole suite,
# registered in tests/conftest.py (see tests/throttle_isolation.py). Nothing to import here.

CONTACT_EMAIL = "tester@example.org"
FAKE_NCBI_KEY = "KEY-0123456789abcdef-SECRET"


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
def _forbid_real_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: opening a real socket fails loudly. Skipped for `db` tests, which need Postgres."""
    if "db" in request.keywords:
        return

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a genomics test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    """A directory for cached response bodies and GEO metadata files."""
    directory = tmp_path / "genomics-cache"
    directory.mkdir()
    return directory


@pytest.fixture
def make_http(fake_time: FakeTime) -> Iterator[Callable[..., tuple[GenomicsHTTPClient, Router]]]:
    """Factory: make_http(routes_or_router, **kwargs) -> (client, router).

    Defaults: fake clock and sleep, rng fixed at 0.5 (so the jitter factor is exactly 1 and delays are the
    plain exponential schedule), `min_interval_s=0` so only the rate-limit tests see spacing, and no disk
    cache unless one is asked for.
    """
    created: list[GenomicsHTTPClient] = []

    def _make(
        routes: Mapping[str, Any] | Router | None = None,
        *,
        cache: HttpCache | None = None,
        cache_dir: Path | None = None,
        ncbi_api_key: str | None = None,
        contact_email: str | None = None,
        retry: RetryPolicy = RetryPolicy(),
        min_interval_s: float = 0.0,
        timeout_s: float = 30.0,
        allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
    ) -> tuple[GenomicsHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        if cache is None and cache_dir is not None:
            cache = HttpCache(cache_dir)
        client = GenomicsHTTPClient(
            cache,
            contact_email=contact_email,
            ncbi_api_key=ncbi_api_key,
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
