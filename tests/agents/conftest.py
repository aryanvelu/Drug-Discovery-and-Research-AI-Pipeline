"""Fixtures for the agent tests.

`fake_embedder` is the deterministic `FakeEmbedder` (no network, no API key). The Postgres fixtures
are reused from `tests/db/conftest.py`: dossier findings cannot be deleted, so every test that writes
one works in a brand-new throw-away database (docs/CONTRACT.md section 12.7).
"""
from __future__ import annotations

import pytest

from bioagents.retrieval.embedder import FakeEmbedder
from tests.db.conftest import (  # noqa: F401  (imported so pytest can resolve the fixture chain)
    admin_dsn,
    migrated_conn,
    raw_conn,
    temp_db_dsn,
)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
