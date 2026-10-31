"""Storing documents and chunks (contract 12.2), with a fake connection: arguments, SQL parameters, no commits.

The SQL itself is exercised against real Postgres in tests/ingest/test_store_db.py.
"""
from __future__ import annotations

from typing import Any

import pytest
from pgvector import Vector
from psycopg.types.json import Jsonb

from bioagents.config import EMBEDDING_DIM
from bioagents.ingest.chunker import ChunkDraft
from bioagents.ingest.store import document_has_chunks, insert_chunks, upsert_document
from bioagents.literature.models import Section
from tests.ingest.helpers import article
from tests.retrieval.helpers import FakeConnection

VECTOR = [0.0] * EMBEDDING_DIM
DRAFTS = [
    ChunkDraft(chunk_index=0, section="abstract", text="First chunk text.", token_count=3),
    ChunkDraft(chunk_index=1, section="results", text="Second chunk text.", token_count=3),
]


def responder(rows_by_prefix: dict[str, list[dict[str, Any]]]):
    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        for prefix, rows in rows_by_prefix.items():
            if sql.strip().startswith(prefix):
                return rows
        return []

    return respond


def params_for(conn: FakeConnection, prefix: str) -> dict[str, Any]:
    for sql, params in conn.executed:
        if sql.strip().startswith(prefix):
            return params
    raise AssertionError(f"no statement starting with {prefix!r}; got {[s.strip()[:30] for s in conn.statements]}")


# ------------------------------------------------------------------ upsert_document: validation


@pytest.mark.parametrize("source", ["agent", "PubMed", "", "pmid", None, 1, True])
def test_only_pubmed_and_pmc_are_accepted_as_a_source(source) -> None:
    conn = FakeConnection()
    with pytest.raises(ValueError, match="source must be"):
        upsert_document(conn, article(), source)
    assert conn.executed == []  # nothing is sent to the database


def test_an_article_without_any_identifier_is_refused() -> None:
    conn = FakeConnection()
    with pytest.raises(ValueError, match="PMID or a PMCID"):
        upsert_document(conn, article(pmid=None, pmcid=None), "pubmed")
    assert conn.executed == []


def test_an_article_with_only_a_pmcid_is_accepted() -> None:
    conn = FakeConnection(responder({"INSERT INTO documents": [{"id": 7}]}))
    assert upsert_document(conn, article(pmid=None, pmcid="PMC1"), "pmc") == (7, True)


# ------------------------------------------------------------------ upsert_document: parameters


def test_insert_parameters_carry_the_article_as_it_was_parsed() -> None:
    conn = FakeConnection(responder({"INSERT INTO documents": [{"id": 3}]}))
    paper = article(
        pmid="123",
        pmcid="PMC9",
        abstract=None,
        abstract_sections=[Section(name="BACKGROUND", text="Part one."), Section(name="METHODS", text="Part two.")],
        has_full_text=True,
        license="CC BY 4.0",
    )
    document_id, created = upsert_document(conn, paper, "pmc")
    assert (document_id, created) == (3, True)
    params = params_for(conn, "INSERT INTO documents")
    assert params["source"] == "pmc" and params["pmid"] == "123" and params["pmcid"] == "PMC9"
    assert params["abstract"] == "Part one.\n\nPart two."  # structured abstract parts joined, text untouched
    assert params["has_full_text"] is True and params["license"] == "CC BY 4.0"
    assert isinstance(params["authors"], Jsonb)


def test_an_article_without_an_abstract_stores_null_not_an_empty_string() -> None:
    conn = FakeConnection(responder({"INSERT INTO documents": [{"id": 1}]}))
    upsert_document(conn, article(abstract=None), "pubmed")
    assert params_for(conn, "INSERT INTO documents")["abstract"] is None


def test_a_conflicting_insert_updates_the_matching_row() -> None:
    conn = FakeConnection(responder({"SELECT id FROM documents": [{"id": 42}]}))
    assert upsert_document(conn, article(pmid="123"), "pubmed") == (42, False)
    assert params_for(conn, "UPDATE documents")["id"] == 42


def test_when_the_pmid_and_the_pmcid_sit_on_two_rows_neither_identifier_is_written() -> None:
    """Filling either id in would break a UNIQUE constraint, so the update leaves both alone."""
    conn = FakeConnection(responder({"SELECT id FROM documents": [{"id": 5}, {"id": 6}]}))
    assert upsert_document(conn, article(pmid="123", pmcid="PMC9"), "pubmed") == (5, False)
    update = params_for(conn, "UPDATE documents")
    assert update["id"] == 5 and update["pmid"] is None and update["pmcid"] is None


def test_the_update_writes_title_year_and_authors_unconditionally() -> None:
    """Documented behaviour: the NULL guard covers doi, journal, pub_date, abstract, license and url, but
    title, pub_year and authors are always overwritten with the fresher record. For authors that means a
    second ingest of a record whose author list did not parse would replace a known list with an empty one."""
    conn = FakeConnection(responder({"SELECT id FROM documents": [{"id": 8}]}))
    upsert_document(conn, article(authors=[]), "pubmed")
    update = params_for(conn, "UPDATE documents")
    assert update["authors"].obj == []
    assert "title = %(title)s" in [sql for sql, _ in conn.executed if "UPDATE documents" in sql][0]


def test_a_conflict_with_no_matching_row_is_an_error_not_a_silent_insert() -> None:
    conn = FakeConnection(responder({}))  # insert returns nothing, lookup finds nothing
    with pytest.raises(RuntimeError, match="conflicted"):
        upsert_document(conn, article(), "pubmed")


def test_upsert_document_never_commits() -> None:
    conn = FakeConnection(responder({"INSERT INTO documents": [{"id": 1}]}))
    upsert_document(conn, article(), "pubmed")
    assert conn.events == []  # the caller owns the transaction


def test_a_database_error_is_not_swallowed() -> None:
    conn = FakeConnection(execute_error=RuntimeError("connection lost"))
    with pytest.raises(RuntimeError, match="connection lost"):
        upsert_document(conn, article(), "pubmed")


# ------------------------------------------------------------------ document_has_chunks


@pytest.mark.parametrize("rows, expected", [([{"n": 1}], True), ([], False)])
def test_document_has_chunks_reports_what_the_query_found(rows, expected) -> None:
    conn = FakeConnection(lambda sql, params: rows)
    assert document_has_chunks(conn, "123", None) is expected
    assert conn.executed[0][1] == {"pmid": "123", "pmcid": None}
    assert conn.events == []


# ------------------------------------------------------------------ insert_chunks


def test_chunks_are_stored_as_literature_with_their_embeddings_and_genes() -> None:
    conn = FakeConnection(responder({"INSERT INTO chunks": [{"id": 11}]}))
    ids = insert_chunks(conn, 4, DRAFTS, [VECTOR, VECTOR], [["HGNC:613"], []])
    assert ids == [11, 11]  # the fake returns the same id twice; order follows the drafts
    inserts = [params for sql, params in conn.executed if sql.strip().startswith("INSERT INTO chunks")]
    assert [p["chunk_index"] for p in inserts] == [0, 1]
    assert [p["section"] for p in inserts] == ["abstract", "results"]
    assert [p["text"] for p in inserts] == ["First chunk text.", "Second chunk text."]
    assert all(p["evidence_tier"] == "literature" for p in inserts)
    assert [p["gene_ids"] for p in inserts] == [["HGNC:613"], []]
    assert all(isinstance(p["embedding"], Vector) for p in inserts)
    assert [p["token_count"] for p in inserts] == [3, 3]
    assert all(p["document_id"] == 4 for p in inserts)
    assert conn.events == []  # does not commit


@pytest.mark.parametrize("length", [0, 1, 8, EMBEDDING_DIM - 1, EMBEDDING_DIM + 1, 3072])
def test_an_embedding_of_the_wrong_length_is_refused_before_any_insert(length) -> None:
    conn = FakeConnection(responder({"INSERT INTO chunks": [{"id": 1}]}))
    with pytest.raises(ValueError, match=f"expected {EMBEDDING_DIM}"):
        insert_chunks(conn, 1, DRAFTS[:1], [[0.5] * length], [[]])
    assert conn.executed == []


def test_a_wrong_length_anywhere_in_the_batch_is_caught() -> None:
    conn = FakeConnection(responder({"INSERT INTO chunks": [{"id": 1}]}))
    with pytest.raises(ValueError, match="expected"):
        insert_chunks(conn, 1, DRAFTS, [VECTOR, [0.1] * 10], [[], []])
    assert conn.executed == []


@pytest.mark.parametrize(
    "drafts, embeddings, genes",
    [
        (DRAFTS, [VECTOR], [[], []]),
        (DRAFTS[:1], [VECTOR, VECTOR], [[]]),
        (DRAFTS, [VECTOR, VECTOR], [[]]),
        ([], [VECTOR], [[]]),
    ],
)
def test_mismatched_batch_lengths_are_refused(drafts, embeddings, genes) -> None:
    conn = FakeConnection()
    with pytest.raises(ValueError, match="same length"):
        insert_chunks(conn, 1, drafts, embeddings, genes)
    assert conn.executed == []


def test_nothing_to_insert_is_not_an_error() -> None:
    conn = FakeConnection()
    assert insert_chunks(conn, 1, [], [], []) == []
    assert conn.executed == []
