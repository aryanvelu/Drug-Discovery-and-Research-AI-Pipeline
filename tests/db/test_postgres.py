"""Tests against a real Postgres (pgvector). Skipped unless RUN_DB_TESTS=1.

Every test works in its own temporary database (random name, created and dropped by the `temp_db_dsn`
fixture), so nothing here touches the `bioagents` database or any data in `bioagents_test`.
"""
from __future__ import annotations

import os
from pathlib import Path

import psycopg
import pytest
from pgvector import Vector
from psycopg import errors

from bioagents.config import EMBEDDING_DIM
from bioagents.db import applied_versions, apply_migrations, connect
from tests.db.helpers import count, insert_chunk, insert_document, insert_run

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

EXPECTED_TABLES = {"documents", "chunks", "runs", "run_steps", "citations", "schema_migrations"}


def table_names(conn: psycopg.Connection) -> set[str]:
    rows = conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'").fetchall()
    return {r["table_name"] for r in rows}


def unit_vector(position: int) -> Vector:
    values = [0.0] * EMBEDDING_DIM
    values[position] = 1.0
    return Vector(values)


# ------------------------------------------------------------------------------------ apply

def test_connect_fresh_database_without_vector_extension(raw_conn: psycopg.Connection) -> None:
    assert raw_conn.autocommit is False
    assert raw_conn.execute("SELECT 1 AS one").fetchone() == {"one": 1}  # rows are dicts


def test_applied_versions_empty_on_fresh_database(raw_conn: psycopg.Connection) -> None:
    assert applied_versions(raw_conn) == []
    assert "schema_migrations" not in table_names(raw_conn)  # the check did not create it


def test_apply_on_fresh_database_creates_all_tables(raw_conn: psycopg.Connection) -> None:
    assert apply_migrations(raw_conn) == ["0001_init", "0002_genes_dossier", "0003_dossier_integrity", "0004_finding_kinds"]
    assert table_names(raw_conn) >= EXPECTED_TABLES
    assert applied_versions(raw_conn) == ["0001_init", "0002_genes_dossier", "0003_dossier_integrity", "0004_finding_kinds"]
    ext = raw_conn.execute("SELECT 1 AS x FROM pg_extension WHERE extname = 'vector'").fetchone()
    assert ext is not None


def test_apply_creates_indexes(raw_conn: psycopg.Connection) -> None:
    apply_migrations(raw_conn)
    rows = raw_conn.execute("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'").fetchall()
    defs = {r["indexname"]: r["indexdef"] for r in rows}
    assert {"chunks_embedding_hnsw", "chunks_gene_ids_gin", "chunks_text_fts"} <= set(defs)
    assert "hnsw" in defs["chunks_embedding_hnsw"]
    assert "vector_cosine_ops" in defs["chunks_embedding_hnsw"]


def test_second_apply_is_a_noop(raw_conn: psycopg.Connection) -> None:
    assert apply_migrations(raw_conn) == ["0001_init", "0002_genes_dossier", "0003_dossier_integrity", "0004_finding_kinds"]
    stamp = raw_conn.execute("SELECT applied_at FROM schema_migrations WHERE version = '0001_init'").fetchone()
    assert apply_migrations(raw_conn) == []
    assert applied_versions(raw_conn) == ["0001_init", "0002_genes_dossier", "0003_dossier_integrity", "0004_finding_kinds"]
    assert count(raw_conn, "schema_migrations") == 4
    again = raw_conn.execute("SELECT applied_at FROM schema_migrations WHERE version = '0001_init'").fetchone()
    assert again == stamp


def test_apply_from_a_second_connection_is_a_noop(temp_db_dsn: str) -> None:
    first = connect(dsn=temp_db_dsn)
    second = connect(dsn=temp_db_dsn)
    try:
        assert apply_migrations(first) == ["0001_init", "0002_genes_dossier", "0003_dossier_integrity", "0004_finding_kinds"]
        assert apply_migrations(second) == []
    finally:
        first.close()
        second.close()


def test_vector_adapters_work_after_apply_on_the_same_connection(raw_conn: psycopg.Connection) -> None:
    """connect() ran before the extension existed; apply_migrations must re-register the adapters."""
    apply_migrations(raw_conn)
    doc = insert_document(raw_conn)
    chunk = insert_chunk(raw_conn, doc, embedding=unit_vector(0))
    raw_conn.commit()
    assert chunk > 0


def test_missing_directory_raises(raw_conn: psycopg.Connection, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        apply_migrations(raw_conn, tmp_path / "nope")


# --------------------------------------------------------------------------- broken migration

def test_broken_migration_rolls_back_and_leaves_no_bookkeeping_row(raw_conn: psycopg.Connection,
                                                                   write_migrations) -> None:
    directory = write_migrations({
        "0001_ok.sql": "CREATE TABLE t_ok (id INT);",
        # First statement succeeds, second fails: the whole file must roll back, including t_bad.
        "0002_bad.sql": "CREATE TABLE t_bad (id INT); SELECT 1/0;",
        "0003_never.sql": "CREATE TABLE t_never (id INT);",
    })
    with pytest.raises(psycopg.Error):
        apply_migrations(raw_conn, directory)

    assert applied_versions(raw_conn) == ["0001_ok"]
    tables = table_names(raw_conn)
    assert "t_ok" in tables
    assert "t_bad" not in tables  # partial effect rolled back
    assert "t_never" not in tables  # later file not attempted
    assert count(raw_conn, "schema_migrations", "version = %s", ("0002_bad",)) == 0


def test_connection_usable_after_failed_migration_and_fix_can_be_applied(raw_conn: psycopg.Connection,
                                                                         write_migrations) -> None:
    directory = write_migrations({"0001_bad.sql": "CREATE TABLE t (id INT); SELECT 1/0;"})
    with pytest.raises(psycopg.Error):
        apply_migrations(raw_conn, directory)
    (directory / "0001_bad.sql").write_text("CREATE TABLE t (id INT);", encoding="utf-8")
    assert apply_migrations(raw_conn, directory) == ["0001_bad"]
    assert "t" in table_names(raw_conn)


def test_syntax_error_migration_is_not_recorded(raw_conn: psycopg.Connection, write_migrations) -> None:
    directory = write_migrations({"0001_syntax.sql": "CREATE TABEL oops (id INT);"})
    with pytest.raises(errors.SyntaxError):
        apply_migrations(raw_conn, directory)
    assert applied_versions(raw_conn) == []


# ---------------------------------------------------------------------------------- constraints

def test_pub_year_2019_rejected(migrated_conn: psycopg.Connection) -> None:
    with pytest.raises(errors.CheckViolation):
        insert_document(migrated_conn, pub_year=2019)


def test_pub_year_2020_accepted(migrated_conn: psycopg.Connection) -> None:
    assert insert_document(migrated_conn, pub_year=2020) > 0


def test_unknown_document_source_rejected(migrated_conn: psycopg.Connection) -> None:
    with pytest.raises(errors.CheckViolation):
        insert_document(migrated_conn, source="arxiv")


def test_document_needs_pmid_or_pmcid(migrated_conn: psycopg.Connection) -> None:
    with pytest.raises(errors.CheckViolation):
        insert_document(migrated_conn, pmid=None, pmcid=None)


def test_document_with_only_pmcid_accepted(migrated_conn: psycopg.Connection) -> None:
    assert insert_document(migrated_conn, pmid=None, pmcid="PMC1", source="pmc") > 0


def test_duplicate_pmid_rejected(migrated_conn: psycopg.Connection) -> None:
    insert_document(migrated_conn, pmid="42")
    with pytest.raises(errors.UniqueViolation):
        insert_document(migrated_conn, pmid="42")


@pytest.mark.parametrize("tier", ["literature", "database", "computational_prediction"])
def test_valid_evidence_tiers_accepted(migrated_conn: psycopg.Connection, tier: str) -> None:
    doc = insert_document(migrated_conn)
    assert insert_chunk(migrated_conn, doc, evidence_tier=tier) > 0


@pytest.mark.parametrize("tier", ["opinion", "Literature", "", "prediction"])
def test_bad_evidence_tier_rejected(migrated_conn: psycopg.Connection, tier: str) -> None:
    doc = insert_document(migrated_conn)
    with pytest.raises(errors.CheckViolation):
        insert_chunk(migrated_conn, doc, evidence_tier=tier)


def test_duplicate_chunk_index_rejected(migrated_conn: psycopg.Connection) -> None:
    doc = insert_document(migrated_conn)
    insert_chunk(migrated_conn, doc, chunk_index=0)
    with pytest.raises(errors.UniqueViolation):
        insert_chunk(migrated_conn, doc, chunk_index=0)


def test_chunk_needs_existing_document(migrated_conn: psycopg.Connection) -> None:
    with pytest.raises(errors.ForeignKeyViolation):
        insert_chunk(migrated_conn, document_id=999_999)


def test_run_status_default_and_validation(migrated_conn: psycopg.Connection) -> None:
    run_id = insert_run(migrated_conn)
    assert migrated_conn.execute("SELECT status FROM runs WHERE id = %s", (run_id,)).fetchone()["status"] == "running"
    migrated_conn.rollback()
    with pytest.raises(errors.CheckViolation):
        insert_run(migrated_conn, status="finished")


def test_run_step_kind_validation(migrated_conn: psycopg.Connection) -> None:
    run_id = insert_run(migrated_conn)
    insert = (
        "INSERT INTO run_steps (run_id, step_index, kind, name, duration_ms, started_at) "
        "VALUES (%s, %s, %s, 'x', 5, now())"
    )
    migrated_conn.execute(insert, (run_id, 0, "tool"))
    with pytest.raises(errors.CheckViolation):
        migrated_conn.execute(insert, (run_id, 1, "thought"))


def test_run_step_index_unique_per_run(migrated_conn: psycopg.Connection) -> None:
    run_id = insert_run(migrated_conn)
    insert = (
        "INSERT INTO run_steps (run_id, step_index, kind, name, duration_ms, started_at) "
        "VALUES (%s, 0, 'llm', 'x', 5, now())"
    )
    migrated_conn.execute(insert, (run_id,))
    with pytest.raises(errors.UniqueViolation):
        migrated_conn.execute(insert, (run_id,))


_INSERT_CITATION = (
    "INSERT INTO citations (run_id, document_id, chunk_id, kind, claim, quote, quote_word_count, ref_number) "
    "VALUES (%s, %s, %s, %s, 'a claim', %s, %s, 1)"
)


@pytest.fixture
def citation_ids(migrated_conn: psycopg.Connection) -> tuple[str, int, int]:
    run_id = insert_run(migrated_conn)
    doc = insert_document(migrated_conn)
    chunk = insert_chunk(migrated_conn, doc)
    return run_id, doc, chunk


@pytest.mark.parametrize("words", [1, 40])
def test_quote_citation_word_count_boundaries_accepted(migrated_conn, citation_ids, words: int) -> None:
    run_id, doc, chunk = citation_ids
    migrated_conn.execute(_INSERT_CITATION, (run_id, doc, chunk, "quote", "w " * words, words))
    assert count(migrated_conn, "citations") == 1


@pytest.mark.parametrize("words", [41, 0, -1, 1000])
def test_quote_citation_word_count_out_of_range_rejected(migrated_conn, citation_ids, words: int) -> None:
    run_id, doc, chunk = citation_ids
    with pytest.raises(errors.CheckViolation):
        migrated_conn.execute(_INSERT_CITATION, (run_id, doc, chunk, "quote", "some quote", words))


def test_quote_citation_without_word_count_rejected(migrated_conn, citation_ids) -> None:
    run_id, doc, chunk = citation_ids
    with pytest.raises(errors.CheckViolation):
        migrated_conn.execute(_INSERT_CITATION, (run_id, doc, chunk, "quote", "some quote", None))


def test_quote_citation_without_chunk_rejected(migrated_conn, citation_ids) -> None:
    run_id, doc, _ = citation_ids
    with pytest.raises(errors.CheckViolation):
        migrated_conn.execute(_INSERT_CITATION, (run_id, doc, None, "quote", "some quote", 2))


def test_quote_citation_without_quote_text_rejected(migrated_conn, citation_ids) -> None:
    run_id, doc, chunk = citation_ids
    with pytest.raises(errors.CheckViolation):
        migrated_conn.execute(_INSERT_CITATION, (run_id, doc, chunk, "quote", None, 2))


def test_metadata_citation_with_quote_rejected(migrated_conn, citation_ids) -> None:
    run_id, doc, chunk = citation_ids
    with pytest.raises(errors.CheckViolation):
        migrated_conn.execute(_INSERT_CITATION, (run_id, doc, chunk, "metadata", "a quote", 2))


def test_metadata_citation_without_quote_accepted(migrated_conn, citation_ids) -> None:
    run_id, doc, _ = citation_ids
    migrated_conn.execute(_INSERT_CITATION, (run_id, doc, None, "metadata", None, None))
    assert count(migrated_conn, "citations", "kind = 'metadata'") == 1


def test_unknown_citation_kind_rejected(migrated_conn, citation_ids) -> None:
    run_id, doc, chunk = citation_ids
    with pytest.raises(errors.CheckViolation):
        migrated_conn.execute(_INSERT_CITATION, (run_id, doc, chunk, "paraphrase", "q", 1))


# ---------------------------------------------------------------------------------------- vector

def test_vector_round_trip(migrated_conn: psycopg.Connection) -> None:
    doc = insert_document(migrated_conn)
    values = [i / EMBEDDING_DIM for i in range(EMBEDDING_DIM)]
    chunk = insert_chunk(migrated_conn, doc, embedding=Vector(values))
    row = migrated_conn.execute("SELECT embedding FROM chunks WHERE id = %s", (chunk,)).fetchone()
    stored = [float(x) for x in row["embedding"].to_list()]
    assert len(stored) == EMBEDDING_DIM
    assert stored == pytest.approx(values, rel=1e-5, abs=1e-6)  # pgvector stores float32


def test_null_embedding_allowed(migrated_conn: psycopg.Connection) -> None:
    doc = insert_document(migrated_conn)
    chunk = insert_chunk(migrated_conn, doc, embedding=None)
    row = migrated_conn.execute("SELECT embedding FROM chunks WHERE id = %s", (chunk,)).fetchone()
    assert row["embedding"] is None


def test_wrong_embedding_dimension_rejected(migrated_conn: psycopg.Connection) -> None:
    doc = insert_document(migrated_conn)
    with pytest.raises(psycopg.Error):
        insert_chunk(migrated_conn, doc, embedding=Vector([0.1, 0.2, 0.3]))


def test_cosine_distance_orders_nearest_first(migrated_conn: psycopg.Connection) -> None:
    doc = insert_document(migrated_conn)
    near = insert_chunk(migrated_conn, doc, chunk_index=0, embedding=unit_vector(0))
    far = insert_chunk(migrated_conn, doc, chunk_index=1, embedding=unit_vector(1))
    rows = migrated_conn.execute(
        "SELECT id, embedding <=> %s AS dist FROM chunks ORDER BY dist", (unit_vector(0),)
    ).fetchall()
    assert [r["id"] for r in rows] == [near, far]
    assert rows[0]["dist"] == pytest.approx(0.0, abs=1e-6)
    assert rows[1]["dist"] == pytest.approx(1.0, abs=1e-6)


def test_gene_ids_array_round_trip(migrated_conn: psycopg.Connection) -> None:
    doc = insert_document(migrated_conn)
    row = migrated_conn.execute(
        "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids) "
        "VALUES (%s, 0, 'abstract', 't', 'literature', %s) RETURNING gene_ids",
        (doc, ["HGNC:613", "HGNC:11827"]),
    ).fetchone()
    assert row["gene_ids"] == ["HGNC:613", "HGNC:11827"]
    found = migrated_conn.execute("SELECT count(*) AS n FROM chunks WHERE gene_ids @> %s", (["HGNC:613"],)).fetchone()
    assert found["n"] == 1


# ----------------------------------------------------------------------------------------- cascade

def test_deleting_document_cascades_to_chunks(migrated_conn: psycopg.Connection) -> None:
    doc = insert_document(migrated_conn, pmid="1")
    other = insert_document(migrated_conn, pmid="2")
    for i in range(3):
        insert_chunk(migrated_conn, doc, chunk_index=i)
    insert_chunk(migrated_conn, other, chunk_index=0)
    assert count(migrated_conn, "chunks") == 4

    migrated_conn.execute("DELETE FROM documents WHERE id = %s", (doc,))

    assert count(migrated_conn, "chunks", "document_id = %s", (doc,)) == 0
    assert count(migrated_conn, "chunks", "document_id = %s", (other,)) == 1  # other document untouched


def test_deleting_run_cascades_to_steps_and_citations(migrated_conn: psycopg.Connection) -> None:
    run_id = insert_run(migrated_conn)
    doc = insert_document(migrated_conn)
    chunk = insert_chunk(migrated_conn, doc)
    migrated_conn.execute(
        "INSERT INTO run_steps (run_id, step_index, kind, name, duration_ms, started_at) "
        "VALUES (%s, 0, 'tool', 'x', 1, now())", (run_id,))
    migrated_conn.execute(_INSERT_CITATION, (run_id, doc, chunk, "quote", "q", 1))

    migrated_conn.execute("DELETE FROM runs WHERE id = %s", (run_id,))

    assert count(migrated_conn, "run_steps") == 0
    assert count(migrated_conn, "citations") == 0
    assert count(migrated_conn, "documents") == 1  # the cited document stays


def test_cited_document_cannot_be_deleted(migrated_conn: psycopg.Connection) -> None:
    """citations.document_id has no cascade: a document with citations is protected."""
    run_id = insert_run(migrated_conn)
    doc = insert_document(migrated_conn)
    migrated_conn.execute(_INSERT_CITATION, (run_id, doc, None, "metadata", None, None))
    with pytest.raises(errors.ForeignKeyViolation):
        migrated_conn.execute("DELETE FROM documents WHERE id = %s", (doc,))
