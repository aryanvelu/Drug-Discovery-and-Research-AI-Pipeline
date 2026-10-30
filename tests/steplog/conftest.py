"""Fixtures for the steplog tests: fake clock, fake DB connection, record builder, optional real Postgres."""
from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from bioagents.steplog import StepRecord

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


class FakeClock:
    """Callable clock that only moves when the test calls advance()."""

    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class FakeCursor:
    def __init__(self, conn: FakeConnection) -> None:
        self._conn = conn

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        if self._conn.execute_error is not None:
            raise self._conn.execute_error
        self._conn.executed.append((sql, params))
        self._conn.events.append("execute")


class FakeConnection:
    """Stand-in for a psycopg connection: records SQL, parameters and commit/rollback calls."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.events: list[str] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False
        self.execute_error: Exception | None = None
        self.commit_error: Exception | None = None
        self.rollback_error: Exception | None = None

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def close(self) -> None:
        self.closed = True
        self.events.append("close")

    def commit(self) -> None:
        if self.commit_error is not None:
            raise self.commit_error
        self.commits += 1
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")
        if self.rollback_error is not None:
            raise self.rollback_error
        self.rollbacks += 1


class FakeConnectionFactory:
    """Callable that hands out FakeConnections and remembers each one."""

    def __init__(self) -> None:
        self.connections: list[FakeConnection] = []
        self.error: Exception | None = None

    def __call__(self) -> FakeConnection:
        if self.error is not None:
            raise self.error
        conn = FakeConnection()
        self.connections.append(conn)
        return conn


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def fixed_now():
    return lambda: FIXED_NOW


@pytest.fixture
def fake_conn() -> FakeConnection:
    return FakeConnection()


@pytest.fixture
def conn_factory() -> FakeConnectionFactory:
    return FakeConnectionFactory()


@pytest.fixture
def make_record():
    """Build a StepRecord with sensible defaults; override any field by keyword."""

    def build(**overrides: Any) -> StepRecord:
        fields: dict[str, Any] = {
            "run_id": "00000000-0000-4000-8000-000000000001",
            "step_index": 0,
            "kind": "tool",
            "name": "vector_search",
            "inputs": {"query": "tau"},
            "output": {"n": 1},
            "error": None,
            "duration_ms": 12,
            "started_at": FIXED_NOW,
            "meta": {},
        }
        fields.update(overrides)
        return StepRecord(**fields)

    return build


# ---- real Postgres (database bioagents_test); skipped unless RUN_DB_TESTS=1 ----


@pytest.fixture(scope="session")
def db_dsn() -> str:
    if os.environ.get("RUN_DB_TESTS") != "1":
        pytest.skip("set RUN_DB_TESTS=1 to run tests against the local Postgres")
    from bioagents.config import load_settings

    parts = urlsplit(load_settings(".env").dsn())
    return urlunsplit(parts._replace(path="/bioagents_test"))


@pytest.fixture(scope="session")
def migrated_dsn(db_dsn: str) -> str:
    from bioagents.db import apply_migrations, connect

    conn = connect(dsn=db_dsn)
    try:
        apply_migrations(conn)
    finally:
        conn.close()
    return db_dsn


@pytest.fixture
def db_conn(migrated_dsn: str):
    from bioagents.db import connect

    conn = connect(dsn=migrated_dsn)
    yield conn
    conn.rollback()
    conn.close()


@pytest.fixture
def run_ids(migrated_dsn: str):
    """Collects run ids created by a test and deletes them (run_steps cascade) afterwards."""
    from bioagents.db import connect

    ids: list[str] = []
    yield ids
    if ids:
        cleanup = connect(dsn=migrated_dsn)
        try:
            cleanup.execute("DELETE FROM runs WHERE id = ANY(%s::uuid[])", (ids,))
            cleanup.commit()
        finally:
            cleanup.close()
