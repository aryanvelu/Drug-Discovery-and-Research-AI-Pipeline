"""Fixtures for the gene dossier tests (docs/CONTRACT.md sections 12.1, 12.5, 12.7).

The Postgres fixtures are reused from `tests/db/conftest.py`: `migrated_conn` is a connection to a
brand-new database with a random name, created and dropped per test. Findings and graph edges are
append-only, so a test that writes one cannot clean up any other way (12.7). Tests that need Postgres
are marked `db` and skipped unless RUN_DB_TESTS=1; nothing here uses the network or an API key.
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
    """Deterministic embedder at the configured dimension (config.EMBEDDING_DIM); no network, no API key."""
    return FakeEmbedder()
