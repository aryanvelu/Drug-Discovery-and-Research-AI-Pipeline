"""Fixtures for the HTTP API tests.

Almost everything under `tests/api/` runs with no database at all (`helpers.no_database` raises if a
test opens one). The exception is ticket T19's run-scoping tests, whose whole subject is a predicate
written in SQL: `GET /v1/runs/{run_id}` matches `config->>'api_caller'` in the WHERE clause, so only
Postgres can say whether the control holds.

The Postgres fixtures are reused from `tests/db/conftest.py` -- the same `temp_db_dsn` /
`migrated_conn` chain every other database test in this repo uses, so each test works in a brand-new
database with a random name that is dropped on teardown, and nothing here touches `bioagents` or any
row in `bioagents_test`. They are skipped unless RUN_DB_TESTS=1 (set in CI, see
`.github/workflows/tests.yml`; not set in an agent worktree, which has no `.env`).
"""
from __future__ import annotations

import os

import pytest

from tests.db.conftest import (  # noqa: F401  (imported so pytest can resolve the fixture chain)
    admin_dsn,
    migrated_conn,
    raw_conn,
    temp_db_dsn,
)

requires_db = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]
