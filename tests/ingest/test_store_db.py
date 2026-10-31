"""The ingest SQL against REAL Postgres (contract 12.2). Skipped unless RUN_DB_TESTS=1.

Every test runs on its own throw-away database (`temp_db_dsn`, created and dropped by the fixture), so these
tests never read or modify any other database: ingestion writes documents and chunks that later pieces cite,
and a half-written row cannot always be cleaned up.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import psycopg
import pytest
from psycopg import errors

from bioagents.config import EMBEDDING_DIM
from bioagents.ingest.chunker import ChunkDraft
from bioagents.ingest.store import document_has_chunks, insert_chunks, upsert_document
from bioagents.literature.models import Author, Section
from tests.ingest.helpers import article

pytestmark = pytest.mark.db

VECTOR = [0.25] * EMBEDDING_DIM
DRAFT = ChunkDraft(chunk_index=0, section="abstract", text="A stored chunk about LRRK2.", token_count=5)


def row(conn: psycopg.Connection[Any], document_id: int) -> dict[str, Any]:
    found = conn.execute("SELECT * FROM documents WHERE id = %s", (document_id,)).fetchone()
    assert found is not None
    return found


FULL = article(
    pmid="40000001",
    pmcid=None,
    doi="10.1000/first",
    title="First title",
    journal="Journal of Tests",
    pub_year=2022,
    pub_date=date(2022, 3, 5),
    abstract="The first abstract.",
    license="CC BY 4.0",
    has_full_text=True,
    url="https://pubmed.ncbi.nlm.nih.gov/40000001/",
    authors=[Author(family="Smith", given="Ada")],
)
SPARSE = article(
    pmid="40000001",
    pmcid=None,
    doi=None,
    title="Second title",
    journal=None,
    pub_year=2022,
    pub_date=None,
    abstract=None,
    license=None,
    has_full_text=False,
    url=None,
    authors=[],
)


# ------------------------------------------------------------------ insert


def test_a_new_paper_is_inserted_and_reported_as_created(ingest_conn) -> None:
    document_id, created = upsert_document(ingest_conn, FULL, "pmc")
    ingest_conn.commit()
    assert created is True
    stored = row(ingest_conn, document_id)
    assert stored["source"] == "pmc" and stored["pmid"] == "40000001" and stored["doi"] == "10.1000/first"
    assert stored["title"] == "First title" and stored["pub_year"] == 2022 and stored["pub_date"] == date(2022, 3, 5)
    assert stored["abstract"] == "The first abstract." and stored["license"] == "CC BY 4.0"
    assert stored["has_full_text"] is True and stored["authors"] == [{"family": "Smith", "given": "Ada"}]


def test_the_database_refuses_a_paper_published_before_2020(ingest_conn) -> None:
    with pytest.raises(errors.CheckViolation):
        upsert_document(ingest_conn, article(pub_year=2019), "pubmed")
    ingest_conn.rollback()


# ------------------------------------------------------------------ update: never lose a known value


def test_a_second_ingest_never_replaces_a_known_value_with_null(ingest_conn) -> None:
    first, created_first = upsert_document(ingest_conn, FULL, "pmc")
    ingest_conn.commit()
    second, created_second = upsert_document(ingest_conn, SPARSE, "pubmed")
    ingest_conn.commit()
    assert (second, created_second) == (first, False)
    assert created_first is True
    stored = row(ingest_conn, first)
    assert stored["doi"] == "10.1000/first"  # kept
    assert stored["journal"] == "Journal of Tests"
    assert stored["pub_date"] == date(2022, 3, 5)
    assert stored["abstract"] == "The first abstract."
    assert stored["license"] == "CC BY 4.0"
    assert stored["url"] == "https://pubmed.ncbi.nlm.nih.gov/40000001/"
    assert stored["source"] == "pmc", "a pmc document must not be downgraded to pubmed"
    assert stored["has_full_text"] is True, "full text once stored must stay marked"
    assert stored["title"] == "Second title"  # the fresher metadata does replace the title
    assert conn_count(ingest_conn, "documents") == 1


def conn_count(conn: psycopg.Connection[Any], table: str) -> int:
    return conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]  # noqa: S608 - test literal


def test_an_upgrade_to_full_text_raises_the_source_and_the_flag(ingest_conn) -> None:
    document_id, _ = upsert_document(ingest_conn, SPARSE, "pubmed")
    ingest_conn.commit()
    again, created = upsert_document(ingest_conn, FULL, "pmc")
    ingest_conn.commit()
    assert (again, created) == (document_id, False)
    stored = row(ingest_conn, document_id)
    assert stored["source"] == "pmc" and stored["has_full_text"] is True
    assert stored["license"] == "CC BY 4.0" and stored["doi"] == "10.1000/first"


def test_a_missing_identifier_is_filled_in_on_the_second_pass(ingest_conn) -> None:
    document_id, _ = upsert_document(ingest_conn, article(pmid="40000002", pmcid=None), "pubmed")
    ingest_conn.commit()
    upsert_document(ingest_conn, article(pmid="40000002", pmcid="PMC777"), "pubmed")
    ingest_conn.commit()
    assert row(ingest_conn, document_id)["pmcid"] == "PMC777"


def test_a_paper_found_again_by_pmcid_alone_updates_the_same_row(ingest_conn) -> None:
    document_id, _ = upsert_document(ingest_conn, article(pmid="40000003", pmcid="PMC778"), "pubmed")
    ingest_conn.commit()
    again, created = upsert_document(ingest_conn, article(pmid=None, pmcid="PMC778", title="Via PMCID"), "pmc")
    ingest_conn.commit()
    assert (again, created) == (document_id, False)
    stored = row(ingest_conn, document_id)
    assert stored["pmid"] == "40000003" and stored["title"] == "Via PMCID"


def test_the_pmid_and_the_pmcid_on_two_different_rows_do_not_break_the_ingest(ingest_conn) -> None:
    """A PubMed record can name a PMCID that another row already owns; neither unique column may be touched."""
    by_pmid, _ = upsert_document(ingest_conn, article(pmid="40000004", pmcid=None, title="PMID row"), "pubmed")
    by_pmcid, _ = upsert_document(ingest_conn, article(pmid=None, pmcid="PMC779", title="PMCID row"), "pmc")
    ingest_conn.commit()
    merged, created = upsert_document(
        ingest_conn, article(pmid="40000004", pmcid="PMC779", title="Both ids", journal="Merged Journal"), "pubmed"
    )
    ingest_conn.commit()
    assert created is False
    assert merged == by_pmid, "the PMID match is preferred"
    pmid_row, pmcid_row = row(ingest_conn, by_pmid), row(ingest_conn, by_pmcid)
    assert pmid_row["pmid"] == "40000004" and pmid_row["pmcid"] is None, "no unique column was overwritten"
    assert pmid_row["title"] == "Both ids" and pmid_row["journal"] == "Merged Journal"
    assert pmcid_row["title"] == "PMCID row" and pmcid_row["pmid"] is None, "the other row is untouched"
    assert conn_count(ingest_conn, "documents") == 2


def test_nothing_is_committed_by_upsert_itself(ingest_conn, second_conn) -> None:
    upsert_document(ingest_conn, FULL, "pubmed")
    assert conn_count(second_conn(), "documents") == 0  # another connection sees nothing yet
    ingest_conn.commit()
    assert conn_count(second_conn(), "documents") == 1


# ------------------------------------------------------------------ chunks


def test_chunks_are_stored_with_tier_genes_and_embedding(ingest_conn) -> None:
    document_id, _ = upsert_document(ingest_conn, FULL, "pubmed")
    drafts = [DRAFT, ChunkDraft(chunk_index=1, section="results", text="Second chunk.", token_count=3)]
    ids = insert_chunks(ingest_conn, document_id, drafts, [VECTOR, VECTOR], [["HGNC:18618"], []])
    ingest_conn.commit()
    assert len(ids) == 2 and ids[0] < ids[1]
    rows = ingest_conn.execute("SELECT * FROM chunks ORDER BY chunk_index").fetchall()
    assert [r["id"] for r in rows] == ids
    assert [r["text"] for r in rows] == ["A stored chunk about LRRK2.", "Second chunk."]
    assert [r["section"] for r in rows] == ["abstract", "results"]
    assert all(r["evidence_tier"] == "literature" for r in rows)
    assert [list(r["gene_ids"]) for r in rows] == [["HGNC:18618"], []]
    assert [r["token_count"] for r in rows] == [5, 3]
    # pgvector hands back a Vector object, so ask it for a list (its own API) rather than len().
    assert len(rows[0]["embedding"].to_list()) == EMBEDDING_DIM
    assert rows[0]["embedding"].to_list()[0] == pytest.approx(0.25)


def test_the_same_chunk_index_twice_is_rejected_by_the_database(ingest_conn) -> None:
    document_id, _ = upsert_document(ingest_conn, FULL, "pubmed")
    insert_chunks(ingest_conn, document_id, [DRAFT], [VECTOR], [[]])
    with pytest.raises(errors.UniqueViolation):
        insert_chunks(ingest_conn, document_id, [DRAFT], [VECTOR], [[]])
    ingest_conn.rollback()


def test_an_embedding_of_the_wrong_length_never_reaches_the_database(ingest_conn) -> None:
    document_id, _ = upsert_document(ingest_conn, FULL, "pubmed")
    with pytest.raises(ValueError, match=f"expected {EMBEDDING_DIM}"):
        insert_chunks(ingest_conn, document_id, [DRAFT], [[0.1] * 1535], [[]])
    # The transaction is still usable: the guard refused before issuing SQL.
    insert_chunks(ingest_conn, document_id, [DRAFT], [VECTOR], [[]])
    ingest_conn.commit()
    assert conn_count(ingest_conn, "chunks") == 1


def test_a_chunk_for_an_unknown_document_is_rejected_by_the_foreign_key(ingest_conn) -> None:
    with pytest.raises(errors.ForeignKeyViolation):
        insert_chunks(ingest_conn, 999999, [DRAFT], [VECTOR], [[]])
    ingest_conn.rollback()


def test_document_has_chunks_only_after_a_chunk_exists(ingest_conn) -> None:
    document_id, _ = upsert_document(ingest_conn, FULL, "pubmed")
    ingest_conn.commit()
    assert document_has_chunks(ingest_conn, "40000001", None) is False
    insert_chunks(ingest_conn, document_id, [DRAFT], [VECTOR], [[]])
    ingest_conn.commit()
    assert document_has_chunks(ingest_conn, "40000001", None) is True
    assert document_has_chunks(ingest_conn, None, None) is False
    assert document_has_chunks(ingest_conn, "99999999", None) is False


def test_structured_abstract_text_is_stored_exactly_as_parsed(ingest_conn) -> None:
    paper = article(
        pmid="40000005",
        abstract=None,
        abstract_sections=[Section(name="BACKGROUND", text="Soft­hyphen and 10²."), Section(name="RESULTS", text="Curly “quotes”.")],
    )
    document_id, _ = upsert_document(ingest_conn, paper, "pubmed")
    ingest_conn.commit()
    assert row(ingest_conn, document_id)["abstract"] == "Soft­hyphen and 10².\n\nCurly “quotes”."
