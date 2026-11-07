"""Fixtures for agent 19's ledger and adapter tests (contract 19.3).

The Postgres fixtures are reused from `tests/db/conftest.py`: ledger rows cannot be deleted (migration 0007),
so every database test works in a brand-new throw-away database and is skipped unless RUN_DB_TESTS=1.
"""
from __future__ import annotations

import os

import psycopg
import pytest

from tests.db.conftest import (  # noqa: F401  (imported so pytest can resolve the fixture chain)
    admin_dsn,
    migrated_conn,
    raw_conn,
    temp_db_dsn,
)
from tests.db.helpers import insert_run

requires_db = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]


@pytest.fixture
def run_id(migrated_conn: psycopg.Connection) -> str:
    """A committed `runs` row (ledger entries must reference one)."""
    value = insert_run(migrated_conn)
    migrated_conn.commit()
    return value


@pytest.fixture
def other_run_id(migrated_conn: psycopg.Connection) -> str:
    """A second committed run, for cross-run checks."""
    value = insert_run(migrated_conn)
    migrated_conn.commit()
    return value
