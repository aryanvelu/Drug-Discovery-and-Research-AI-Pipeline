"""Fixtures for the bioagents.ingest tests.

No-database tests use `FakeNCBI` + `httpx.MockTransport`, `FakeStore` and `FakeEmbedder`: no network, no API
keys, no real sleeping. Tests marked `db` run against a brand-new throw-away Postgres database (the
`temp_db_dsn` pattern from tests/db/conftest.py), because ingestion writes rows that other tests must not see
and that cannot always be cleaned up; they are skipped unless RUN_DB_TESTS=1.
"""
from __future__ import annotations

import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest

from bioagents.db import apply_migrations, connect
from bioagents.literature.ncbi import NCBIClient
from bioagents.retrieval.embedder import FakeEmbedder
from tests.db.conftest import admin_dsn, temp_db_dsn  # noqa: F401  (re-exported fixtures)
from tests.ingest.helpers import FakeNCBI

FIXTURES = Path(__file__).resolve().parents[1] / "literature" / "fixtures"
EMAIL = "tester@example.org"


@pytest.fixture(autouse=True)
def _forbid_real_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: no test may open a real socket. Skipped for `db` tests, which talk to local Postgres."""
    if request.node.get_closest_marker("db") is not None:
        return

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in an ingest test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def load_fixture() -> Callable[[str], bytes]:
    """Read a real NCBI sample from tests/literature/fixtures as bytes."""

    def _load(name: str) -> bytes:
        return (FIXTURES / name).read_bytes()

    return _load


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def make_ncbi() -> Iterator[Callable[..., tuple[NCBIClient, FakeNCBI]]]:
    """Factory: make_ncbi(**FakeNCBI kwargs) -> (client, fake service). No spacing waits, no real clock."""
    created: list[NCBIClient] = []

    def _make(service: FakeNCBI | None = None, **kwargs: Any) -> tuple[NCBIClient, FakeNCBI]:
        fake = service if service is not None else FakeNCBI(**kwargs)
        client = NCBIClient(
            EMAIL,
            transport=httpx.MockTransport(fake),
            min_interval_s=0.0,
            sleep=lambda seconds: None,
            clock=lambda: 0.0,
            rng=lambda: 0.5,
        )
        created.append(client)
        return client, fake

    yield _make
    for client in created:
        client.close()


# ------------------------------------------------------------------------------ Postgres fixtures


@pytest.fixture
def ingest_conn(temp_db_dsn: str) -> Iterator[psycopg.Connection[Any]]:
    """Connection to a fresh throw-away database with every migration applied (genes included)."""
    conn = connect(dsn=temp_db_dsn)
    try:
        apply_migrations(conn)
        yield conn
    finally:
        conn.rollback()
        conn.close()


@pytest.fixture
def second_conn(temp_db_dsn: str) -> Iterator[Callable[[], psycopg.Connection[Any]]]:
    """Factory for extra connections to the same throw-away database (to read what was really committed)."""
    opened: list[psycopg.Connection[Any]] = []

    def _open() -> psycopg.Connection[Any]:
        conn = connect(dsn=temp_db_dsn)
        opened.append(conn)
        return conn

    yield _open
    for conn in opened:
        conn.close()
