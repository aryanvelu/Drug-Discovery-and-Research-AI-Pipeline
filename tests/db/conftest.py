"""Fixtures for the bioagents.db tests.

No-database fixtures: `make_fake_conn`, `write_migrations`.
Postgres fixtures (only used by tests marked `db`, skipped unless RUN_DB_TESTS=1):
`temp_db_dsn` creates a throw-away database with a random name and drops it afterwards.
It never touches any other database.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from bioagents.config import load_settings
from bioagents.db import apply_migrations, connect
from tests.db.helpers import FakeConnection

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DB_NAME = "bioagents_test"
TEMP_DB_PREFIX = "bioagents_tmp_"


def db_tests_enabled() -> bool:
    return os.environ.get("RUN_DB_TESTS") == "1"


# --------------------------------------------------------------------------- no-database fixtures

@pytest.fixture
def make_fake_conn() -> Callable[..., FakeConnection]:
    """Factory: make_fake_conn(applied=[...], table_exists=..., fail_insert_for=...)."""
    return FakeConnection


@pytest.fixture
def write_migrations(tmp_path: Path) -> Callable[[dict[str, str]], Path]:
    """Write {filename: sql_text} into a fresh directory and return it."""
    def _write(files: dict[str, str]) -> Path:
        directory = tmp_path / "migrations"
        directory.mkdir(exist_ok=True)
        for name, text in files.items():
            (directory / name).write_text(text, encoding="utf-8")
        return directory
    return _write


# ------------------------------------------------------------------------------ Postgres fixtures

@pytest.fixture(scope="session")
def admin_dsn() -> str:
    """DSN of the `bioagents_test` database (used only to issue CREATE/DROP DATABASE for temp databases)."""
    if not db_tests_enabled():
        pytest.skip("set RUN_DB_TESTS=1 to run Postgres tests")
    settings = load_settings(REPO_ROOT / ".env")
    return make_conninfo(settings.dsn(), dbname=TEST_DB_NAME)


@pytest.fixture
def temp_db_dsn(admin_dsn: str) -> Iterator[str]:
    """A brand-new empty database (random name); dropped on teardown. Nothing else is ever dropped."""
    name = f"{TEMP_DB_PREFIX}{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(admin_dsn, dbname=name)
    finally:
        assert name.startswith(TEMP_DB_PREFIX)  # safety: only ever drop our own temp database
        with psycopg.connect(admin_dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def raw_conn(temp_db_dsn: str) -> Iterator[psycopg.Connection]:
    """Connection to a fresh, unmigrated temp database."""
    conn = connect(dsn=temp_db_dsn)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def migrated_conn(temp_db_dsn: str) -> Iterator[psycopg.Connection]:
    """Connection to a temp database with the default migrations applied."""
    conn = connect(dsn=temp_db_dsn)
    try:
        apply_migrations(conn)
        yield conn
    finally:
        conn.close()
