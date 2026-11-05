"""Seeding helpers for the gene dossier Postgres tests.

Every helper here writes to a *throw-away* database (the `temp_db_dsn` fixture in
`tests/db/conftest.py`), never to the shared `bioagents_test`: findings and graph edges can never be
deleted, so a test that writes one can only clean up by dropping the whole database
(docs/CONTRACT.md section 12.7).

Nothing here touches the network or any API. Embeddings are zero vectors or come from `FakeEmbedder`.
"""
from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import psycopg
import pytest
from pgvector import Vector
from psycopg.types.json import Jsonb

from bioagents.agents.claims import Provenance
from bioagents.config import EMBEDDING_DIM

# Genes seeded by migration 0002.
APOE = "HGNC:613"
TREM2 = "HGNC:17761"
MAPT = "HGNC:6893"
SNCA = "HGNC:11138"

PROVENANCE = Provenance(
    source="test-agent",
    tool_version="1.0.0",
    parameters={},
    timestamp="2026-10-31T00:00:00+00:00",
)


def zero_vector() -> Vector:
    """A valid vector of the configured dimension; the tests never compare embeddings for meaning."""
    return Vector([0.0] * EMBEDDING_DIM)


def new_run(conn: psycopg.Connection[Any], *, agent: str = "curator", model: str = "none") -> str:
    row = conn.execute("INSERT INTO runs (agent, model) VALUES (%s, %s) RETURNING id", (agent, model)).fetchone()
    assert row is not None
    return str(row["id"])


def new_document(
    conn: psycopg.Connection[Any],
    *,
    source: str = "pubmed",
    title: str | None = None,
    pmid: str | None = None,
    pmcid: str | None = None,
    doi: str | None = "10.1000/dossier.test",
    journal: str | None = "Journal of Dossier Tests",
    pub_year: int = 2023,
    url: str | None = None,
) -> int:
    token = uuid.uuid4().hex[:10]
    if title is None:
        title = f"A dossier test paper {token}"
    if source != "agent" and pmid is None and pmcid is None:
        pmid = f"D4-{token}"
    row = conn.execute(
        "INSERT INTO documents (source, pmid, pmcid, doi, title, journal, pub_year, url) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (source, pmid, pmcid, doi, title, journal, pub_year, url),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def new_chunk(
    conn: psycopg.Connection[Any],
    document_id: int,
    *,
    chunk_index: int = 0,
    section: str = "abstract",
    text: str = "APOE is expressed in astrocytes throughout the human cortex.",
    evidence_tier: str = "literature",
    gene_ids: Sequence[str] = (APOE,),
    embedding: Any = None,
) -> int:
    row = conn.execute(
        "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids, embedding) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (document_id, chunk_index, section, text, evidence_tier, list(gene_ids), embedding or zero_vector()),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def new_citation(
    conn: psycopg.Connection[Any],
    run_id: str,
    document_id: int,
    *,
    chunk_id: int | None = None,
    kind: str = "quote",
    claim: str = "APOE is expressed in astrocytes.",
    quote: str | None = "expressed in astrocytes",
    ref_number: int = 1,
    field: str | None = None,
) -> int:
    """A quote citation by default; pass kind='metadata' (and no chunk/quote) for a bibliographic fact."""
    words = len(quote.split()) if (kind == "quote" and quote) else None
    row = conn.execute(
        "INSERT INTO citations (run_id, document_id, chunk_id, kind, claim, quote, quote_word_count, ref_number) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (run_id, document_id, chunk_id, kind, claim, quote if kind == "quote" else None, words, ref_number),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def dossier_document(conn: psycopg.Connection[Any], symbol: str = "APOE", hgnc_id: str = APOE) -> int:
    """The synthetic per-gene write-back document the curator would create (12.1)."""
    return new_document(conn, source="agent", title=f"Gene dossier: {symbol} ({hgnc_id})", doi=None, journal=None)


def write_back_chunk(
    conn: psycopg.Connection[Any],
    *,
    evidence_tier: str = "computational_prediction",
    hgnc_id: str = APOE,
    symbol: str = "APOE",
    text: str = "A predicted statement about the gene.",
    document_id: int | None = None,
    chunk_index: int = 0,
) -> int:
    """A chunk on the gene's dossier document, as the curator writes for non-literature findings."""
    if document_id is None:
        document_id = dossier_document(conn, symbol, hgnc_id)
    return new_chunk(
        conn, document_id, chunk_index=chunk_index, section="other", text=text,
        evidence_tier=evidence_tier, gene_ids=(hgnc_id,),
    )


def raw_finding(
    conn: psycopg.Connection[Any],
    *,
    run_id: str,
    hgnc_id: str = APOE,
    kind: str = "literature_claim",
    evidence_tier: str = "literature",
    statement: str = "APOE is expressed in astrocytes.",
    citation_ids: Sequence[int] = (),
    chunk_id: int | None = None,
    source_agent: str = "test-agent",
    payload: dict[str, Any] | None = None,
) -> int:
    """Insert a finding with plain SQL, so a test can offer the database a row the curator would refuse."""
    row = conn.execute(
        "INSERT INTO dossier_findings (hgnc_id, kind, evidence_tier, statement, payload, source_agent, "
        "run_id, provenance, citation_ids, chunk_id) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s::uuid, %s, %s::bigint[], %s) RETURNING id",
        (
            hgnc_id, kind, evidence_tier, statement, Jsonb(payload or {}), source_agent, run_id,
            Jsonb(PROVENANCE.model_dump(mode="json")), list(citation_ids), chunk_id,
        ),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def raw_edge(
    conn: psycopg.Connection[Any],
    finding_id: int,
    subject: tuple[str, str],
    predicate: str,
    object_: tuple[str, str],
) -> int:
    row = conn.execute(
        "INSERT INTO graph_edges (subject_type, subject_id, predicate, object_type, object_id, finding_id) "
        "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
        (subject[0], subject[1], predicate, object_[0], object_[1], finding_id),
    ).fetchone()
    assert row is not None
    return int(row["id"])


@contextmanager
def must_fail(
    conn: psycopg.Connection[Any],
    *,
    error: type[BaseException] = psycopg.Error,
    message: str | None = None,
) -> Iterator[None]:
    """Assert the block is refused by Postgres, and leave the surrounding transaction usable.

    The block runs inside a savepoint, so the rows the test seeded before it survive the rollback and
    the test can go on to check that nothing changed.
    """
    with pytest.raises(error) as excinfo, conn.transaction():
        yield
    if message is not None:
        assert message in str(excinfo.value), f"expected {message!r} in {str(excinfo.value)!r}"


def count(conn: psycopg.Connection[Any], table: str, where: str = "TRUE", params: tuple[Any, ...] = ()) -> int:
    # `table` and `where` are literals written in the tests, never model or user input.
    row = conn.execute(f"SELECT count(*) AS n FROM {table} WHERE {where}", params).fetchone()  # noqa: S608
    assert row is not None
    return int(row["n"])
