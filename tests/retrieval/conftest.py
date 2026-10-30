"""Fixtures for the bioagents.retrieval tests.

No-database tests use the fakes in `tests/retrieval/helpers.py`. Tests marked `db` use the real local Postgres
(database `bioagents_test`) and are skipped unless RUN_DB_TESTS=1. They create their own rows, tagged with a
unique random token (pmid starting with "T06-", gene IDs containing the token) and delete exactly the rows
they created, by ID, when the test ends.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import psycopg
import pytest
from pgvector import Vector
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from bioagents.config import load_settings
from bioagents.retrieval.embedder import FakeEmbedder

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DB_NAME = "bioagents_test"
_AUTO = object()  # "embed the chunk text with FakeEmbedder"


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


# ------------------------------------------------------------------------------ Postgres fixtures

@pytest.fixture(scope="session")
def migrated_dsn() -> str:
    """DSN of `bioagents_test` with all migrations applied (idempotent). Skips unless RUN_DB_TESTS=1."""
    if os.environ.get("RUN_DB_TESTS") != "1":
        pytest.skip("set RUN_DB_TESTS=1 to run Postgres tests")
    from bioagents.db import apply_migrations, connect

    settings = load_settings(REPO_ROOT / ".env")
    dsn = make_conninfo(settings.dsn(), dbname=TEST_DB_NAME)
    conn = connect(dsn=dsn)
    try:
        apply_migrations(conn)
    finally:
        conn.close()
    return dsn


class Seeder:
    """Inserts test documents and chunks (committed) and deletes exactly those documents on cleanup."""

    def __init__(self, dsn: str) -> None:
        from bioagents.db import connect

        self.conn = connect(dsn=dsn)
        self.token = uuid.uuid4().hex[:10]
        self.gene = f"T06G{self.token}"
        self.gene2 = f"T06H{self.token}"
        self.document_ids: list[int] = []
        self._count = 0
        self._embedder = FakeEmbedder()

    def vector(self, text: str) -> list[float]:
        return self._embedder.embed([text])[0]

    def add_document(
        self,
        *,
        title: str = "T06 test paper",
        pub_year: int = 2024,
        doi: str | None = None,
        journal: str | None = "Journal of T06 Tests",
        pmid: str | None = None,
        pmcid: str | None = None,
        authors: list[dict[str, str]] | None = None,
        pub_date: Any = None,
        license: str | None = None,
        url: str | None = None,
        source: str = "pubmed",
    ) -> int:
        self._count += 1
        if pmid is None and pmcid is None:
            pmid = f"T06-{self.token}-{self._count}"
        row = self.conn.execute(
            "INSERT INTO documents (source, pmid, pmcid, doi, title, authors, journal, pub_year, pub_date, license, url) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (source, pmid, pmcid, doi, title, Jsonb(authors or []), journal, pub_year, pub_date, license, url),
        ).fetchone()
        self.conn.commit()
        assert row is not None
        document_id = int(row["id"])
        self.document_ids.append(document_id)
        return document_id

    def add_chunk(
        self,
        document_id: int,
        index: int,
        text: str,
        *,
        tier: str = "literature",
        genes: Sequence[str] | None = None,
        embedding: Any = _AUTO,
        section: str = "abstract",
    ) -> int:
        if embedding is _AUTO:
            embedding = self.vector(text)
        vec = Vector(embedding) if embedding is not None else None
        row = self.conn.execute(
            "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (document_id, index, section, text, tier, list(genes if genes is not None else [self.gene]), vec),
        ).fetchone()
        self.conn.commit()
        assert row is not None
        return int(row["id"])

    def cleanup(self) -> None:
        try:
            self.conn.rollback()
            if self.document_ids:
                # Only the documents this seeder created, by ID; their chunks go with them (ON DELETE CASCADE).
                self.conn.execute("DELETE FROM documents WHERE id = ANY(%s::bigint[])", (self.document_ids,))
                self.conn.commit()
        finally:
            self.conn.close()


@pytest.fixture
def seeder(migrated_dsn: str) -> Iterator[Seeder]:
    s = Seeder(migrated_dsn)
    try:
        yield s
    finally:
        s.cleanup()


@pytest.fixture
def db_conn(migrated_dsn: str) -> Iterator[psycopg.Connection[Any]]:
    """A read connection for calling search functions on the rows a seeder committed."""
    from bioagents.db import connect

    conn = connect(dsn=migrated_dsn)
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()
