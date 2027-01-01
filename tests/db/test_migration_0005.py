"""Migration 0005 (embedding dimension 1536 -> 1024) against a real Postgres. Skipped unless RUN_DB_TESTS=1.

Contract 18.12: the local bge embedder produces 1024-dimensional vectors, pgvector fixes the dimension in the
column type, so `chunks.embedding` and its HNSW index have to follow. The part that matters for correctness is
the refusal: a stored 1536-dim vector cannot be re-projected to 1024, so a migration that silently converted
or dropped them would leave an index full of vectors that no longer mean anything while every row still looked
embedded. 0005 therefore refuses to run while any chunk holds an embedding and tells the owner to re-embed.

0005's 1024 is no longer the dimension in force: 0010 moves the column on to EMBEDDING_DIM for the default
OpenAI embedder. These tests still cover what 0005 does, and because `migrated_conn` applies every shipped
migration they also show where a fully migrated database ends up; 0010's own file is pinned in
tests/db/test_migration_0010.py.

Every test works in its own throw-away database (`temp_db_dsn`), so nothing here touches `bioagents` or any
data in `bioagents_test`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import psycopg
import pytest
from pgvector import Vector
from psycopg import errors

from bioagents.config import EMBEDDING_DIM
from bioagents.db import applied_versions, apply_migrations, connect
from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR
from bioagents.retrieval.local_embedder import LOCAL_EMBEDDING_DIM
from tests.db.helpers import count, insert_chunk, insert_document
# The one place that spells out the dimension 0001 created: it is history, so it lives in a single file.
from tests.db.test_init_sql import INIT_SQL_HISTORICAL_DIM as PREVIOUS_DIM
from tests.db.test_migration_0010 import VERSION as NEXT_DIM_VERSION

# The `db` marks are applied per class, not per module: the last class needs no database.

VERSION = "0005_embedding_dim"
# The dimension 0005 moved the column to: bge-large-en-v1.5's own size. It is history -- 0010 moved the
# column on to EMBEDDING_DIM -- so it is taken from the model it was chosen for, not from config.
DIM_0005 = LOCAL_EMBEDDING_DIM
# Migrations shipped after 0005 (0006_pathway_kind onwards). An upgrade from 0004 applies 0005 and then these;
# only 0010 touches chunks.embedding again, which TestWithoutADatabase pins.
LATER_VERSIONS = sorted(path.stem for path in DEFAULT_MIGRATIONS_DIR.glob("*.sql") if path.stem > VERSION)
INDEX = "chunks_embedding_hnsw"


# ------------------------------------------------------------------------------------------- helpers

def column_type(conn: psycopg.Connection) -> str:
    """The declared type of chunks.embedding, e.g. 'vector(1024)' -- pgvector keeps the size in the type."""
    row = conn.execute(
        "SELECT format_type(a.atttypid, a.atttypmod) AS type FROM pg_attribute a "
        "WHERE a.attrelid = 'chunks'::regclass AND a.attname = 'embedding' AND NOT a.attisdropped"
    ).fetchone()
    assert row is not None, "chunks.embedding is missing"
    return row["type"]


def index_defs(conn: psycopg.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'").fetchall()
    return {r["indexname"]: r["indexdef"] for r in rows}


def vector_of(dim: int, position: int = 0) -> Vector:
    values = [0.0] * dim
    values[position] = 1.0
    return Vector(values)


def migrations_up_to(tmp_path: Path, last: str = "0004_finding_kinds") -> Path:
    """A directory holding copies of the shipped migrations up to and including `last` (0005 excluded)."""
    directory = tmp_path / f"upto_{last}"
    directory.mkdir()
    copied = []
    for path in sorted(DEFAULT_MIGRATIONS_DIR.glob("*.sql")):
        if path.stem <= last:
            (directory / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            copied.append(path.stem)
    assert copied and VERSION not in copied
    return directory


@pytest.fixture
def pre_0005_conn(temp_db_dsn: str, tmp_path: Path) -> Any:
    """A database migrated to 0004 only: chunks.embedding is still vector(1536)."""
    conn = connect(dsn=temp_db_dsn)
    try:
        applied = apply_migrations(conn, migrations_up_to(tmp_path))
        assert VERSION not in applied
        assert column_type(conn) == f"vector({PREVIOUS_DIM})"
        yield conn
    finally:
        conn.close()


def store_old_embedding(conn: psycopg.Connection, *, rows: int = 1) -> int:
    """Write `rows` chunks that hold a 1536-dim vector, as a database embedded before wave 7 would."""
    document = insert_document(conn)
    for index in range(rows):
        insert_chunk(conn, document, chunk_index=index, embedding=vector_of(PREVIOUS_DIM, index))
    conn.commit()
    return document


# ====================================================================== the column and index after 0005

@pytest.mark.db
@pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests")
class TestWhatTheMigrationChanges:
    def test_the_migration_is_applied_and_recorded(self, migrated_conn: psycopg.Connection) -> None:
        assert VERSION in applied_versions(migrated_conn)

    def test_the_column_ends_up_at_the_configured_dimension(self, migrated_conn: psycopg.Connection) -> None:
        # EMBEDDING_DIM is pinned in tests/test_embedding_dim_not_hardcoded.py; here the point is that the
        # column and config agree, because a mismatch breaks every insert. `migrated_conn` has run every
        # migration, so the dimension it lands on is 0010's, not 0005's.
        assert column_type(migrated_conn) == f"vector({EMBEDDING_DIM})"

    def test_the_new_dimension_is_accepted_and_round_trips(self, migrated_conn: psycopg.Connection) -> None:
        document = insert_document(migrated_conn)
        values = [i / EMBEDDING_DIM for i in range(EMBEDDING_DIM)]
        chunk = insert_chunk(migrated_conn, document, embedding=Vector(values))
        row = migrated_conn.execute("SELECT embedding FROM chunks WHERE id = %s", (chunk,)).fetchone()
        stored = [float(x) for x in row["embedding"].to_list()]
        assert len(stored) == EMBEDDING_DIM
        assert stored == pytest.approx(values, rel=1e-5, abs=1e-6)  # pgvector stores float32

    def test_a_vector_of_the_wrong_dimension_is_rejected(self, migrated_conn: psycopg.Connection) -> None:
        # 0005's own 1024 is the wrong length here: `migrated_conn` has also run 0010. (0001's 1536 cannot
        # be used for this any more -- it is the dimension in force again.)
        document = insert_document(migrated_conn)
        with pytest.raises(psycopg.Error):
            insert_chunk(migrated_conn, document, embedding=vector_of(DIM_0005))

    def test_a_null_embedding_is_still_allowed(self, migrated_conn: psycopg.Connection) -> None:
        document = insert_document(migrated_conn)
        chunk = insert_chunk(migrated_conn, document, embedding=None)
        row = migrated_conn.execute("SELECT embedding FROM chunks WHERE id = %s", (chunk,)).fetchone()
        assert row["embedding"] is None  # a chunk waiting to be embedded

    def test_the_hnsw_cosine_index_is_rebuilt_under_the_same_name(self, migrated_conn: psycopg.Connection) -> None:
        defs = index_defs(migrated_conn)
        assert INDEX in defs
        assert "USING hnsw" in defs[INDEX]
        assert "vector_cosine_ops" in defs[INDEX]  # cosine, matching the normalised vectors we store
        assert "embedding" in defs[INDEX]

    def test_there_is_exactly_one_embedding_index(self, migrated_conn: psycopg.Connection) -> None:
        # The old index is dropped, not left beside the new one: two would double every write.
        hnsw = [name for name, definition in index_defs(migrated_conn).items() if "hnsw" in definition]
        assert hnsw == [INDEX]

    def test_the_other_chunk_indexes_survive(self, migrated_conn: psycopg.Connection) -> None:
        assert {"chunks_gene_ids_gin", "chunks_text_fts"} <= set(index_defs(migrated_conn))

    def test_the_index_is_valid_and_usable_for_a_nearest_neighbour_query(
        self, migrated_conn: psycopg.Connection
    ) -> None:
        document = insert_document(migrated_conn)
        near = insert_chunk(migrated_conn, document, chunk_index=0, embedding=vector_of(EMBEDDING_DIM, 0))
        far = insert_chunk(migrated_conn, document, chunk_index=1, embedding=vector_of(EMBEDDING_DIM, 1))
        rows = migrated_conn.execute(
            "SELECT id, embedding <=> %s AS dist FROM chunks ORDER BY embedding <=> %s",
            (vector_of(EMBEDDING_DIM, 0), vector_of(EMBEDDING_DIM, 0)),
        ).fetchall()
        assert [r["id"] for r in rows] == [near, far]
        valid = migrated_conn.execute(
            "SELECT i.indisvalid AS ok FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid WHERE c.relname = %s",
            (INDEX,),
        ).fetchone()
        assert valid["ok"] is True

    def test_applying_twice_changes_nothing(self, migrated_conn: psycopg.Connection) -> None:
        assert apply_migrations(migrated_conn) == []
        assert count(migrated_conn, "schema_migrations", "version = %s", (VERSION,)) == 1
        assert column_type(migrated_conn) == f"vector({EMBEDDING_DIM})"

    def test_a_stored_new_embedding_does_not_make_a_later_run_refuse(
        self, migrated_conn: psycopg.Connection
    ) -> None:
        # The guard must only fire while 0005 is pending; an embedded, up-to-date database re-runs cleanly.
        document = insert_document(migrated_conn)
        insert_chunk(migrated_conn, document, embedding=vector_of(EMBEDDING_DIM))
        migrated_conn.commit()
        assert apply_migrations(migrated_conn) == []


@pytest.mark.db
@pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests")
class TestUpgradingFromTheOldDimension:
    def test_an_empty_table_upgrades(self, pre_0005_conn: psycopg.Connection) -> None:
        assert count(pre_0005_conn, "chunks") == 0
        assert apply_migrations(pre_0005_conn) == [VERSION, *LATER_VERSIONS]
        assert column_type(pre_0005_conn) == f"vector({EMBEDDING_DIM})"

    def test_rows_with_no_embedding_do_not_block_the_upgrade(self, pre_0005_conn: psycopg.Connection) -> None:
        document = insert_document(pre_0005_conn)
        chunk = insert_chunk(pre_0005_conn, document, text="not embedded yet", embedding=None)
        pre_0005_conn.commit()
        assert apply_migrations(pre_0005_conn) == [VERSION, *LATER_VERSIONS]
        row = pre_0005_conn.execute("SELECT text, embedding FROM chunks WHERE id = %s", (chunk,)).fetchone()
        assert row["text"] == "not embedded yet" and row["embedding"] is None

    def test_the_upgrade_keeps_every_other_column(self, pre_0005_conn: psycopg.Connection) -> None:
        document = insert_document(pre_0005_conn, pmid="30000001", title="A paper", pub_year=2021)
        pre_0005_conn.execute(
            "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids) "
            "VALUES (%s, 0, 'results', 'kept text', 'database', %s)",
            (document, ["HGNC:613"]),
        )
        pre_0005_conn.commit()
        apply_migrations(pre_0005_conn)
        row = pre_0005_conn.execute("SELECT * FROM chunks").fetchone()
        assert (row["text"], row["section"], row["evidence_tier"]) == ("kept text", "results", "database")
        assert list(row["gene_ids"]) == ["HGNC:613"]
        assert pre_0005_conn.execute("SELECT title FROM documents").fetchone()["title"] == "A paper"


# ================================================= the refusal: stored vectors are never silently converted

@pytest.mark.db
@pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests")
class TestItRefusesWhileAnyEmbeddingIsStored:
    def test_a_single_stored_embedding_stops_the_migration(self, pre_0005_conn: psycopg.Connection) -> None:
        store_old_embedding(pre_0005_conn)
        with pytest.raises(errors.RaiseException):
            apply_migrations(pre_0005_conn)

    def test_the_message_says_it_refuses_and_counts_the_rows(self, pre_0005_conn: psycopg.Connection) -> None:
        store_old_embedding(pre_0005_conn, rows=3)
        with pytest.raises(errors.RaiseException) as exc:
            apply_migrations(pre_0005_conn)
        message = str(exc.value)
        assert "0005" in message and "refuses to run" in message
        assert "3" in message and "embedding" in message  # how many rows are in the way

    def test_the_owner_is_told_to_re_embed(self, pre_0005_conn: psycopg.Connection) -> None:
        store_old_embedding(pre_0005_conn)
        with pytest.raises(errors.RaiseException) as exc:
            apply_migrations(pre_0005_conn)
        hint = (exc.value.diag.message_hint or "") + str(exc.value)
        assert "re-embed" in hint
        assert "re-project" in hint or "reproject" in hint  # why conversion is not an option
        assert "local_embedder" in hint                      # what to re-embed with

    def test_nothing_is_changed_by_the_refused_migration(self, pre_0005_conn: psycopg.Connection) -> None:
        store_old_embedding(pre_0005_conn)
        with pytest.raises(errors.RaiseException):
            apply_migrations(pre_0005_conn)
        pre_0005_conn.rollback()
        assert column_type(pre_0005_conn) == f"vector({PREVIOUS_DIM})"  # column untouched
        assert INDEX in index_defs(pre_0005_conn)                        # index not left dropped
        assert VERSION not in applied_versions(pre_0005_conn)            # not recorded as applied
        row = pre_0005_conn.execute("SELECT embedding FROM chunks").fetchone()
        assert row["embedding"] is not None and len(row["embedding"].to_list()) == PREVIOUS_DIM

    def test_the_refusal_can_be_retried_after_clearing_the_embeddings(
        self, pre_0005_conn: psycopg.Connection
    ) -> None:
        # The documented recovery path: clear the old vectors, then re-run and re-embed.
        store_old_embedding(pre_0005_conn, rows=2)
        with pytest.raises(errors.RaiseException):
            apply_migrations(pre_0005_conn)
        pre_0005_conn.rollback()
        pre_0005_conn.execute("UPDATE chunks SET embedding = NULL WHERE embedding IS NOT NULL")
        pre_0005_conn.commit()
        assert apply_migrations(pre_0005_conn) == [VERSION, *LATER_VERSIONS]
        assert column_type(pre_0005_conn) == f"vector({EMBEDDING_DIM})"
        assert count(pre_0005_conn, "chunks") == 2  # the chunks themselves were kept, only the vectors went

    def test_the_connection_is_usable_after_the_refusal(self, pre_0005_conn: psycopg.Connection) -> None:
        store_old_embedding(pre_0005_conn)
        with pytest.raises(errors.RaiseException):
            apply_migrations(pre_0005_conn)
        pre_0005_conn.rollback()
        assert pre_0005_conn.execute("SELECT 1 AS one").fetchone() == {"one": 1}

    def test_one_embedded_row_among_many_empty_ones_is_enough_to_refuse(
        self, pre_0005_conn: psycopg.Connection
    ) -> None:
        document = insert_document(pre_0005_conn)
        for index in range(5):
            insert_chunk(pre_0005_conn, document, chunk_index=index, embedding=None)
        insert_chunk(pre_0005_conn, document, chunk_index=5, embedding=vector_of(PREVIOUS_DIM))
        pre_0005_conn.commit()
        with pytest.raises(errors.RaiseException) as exc:
            apply_migrations(pre_0005_conn)
        assert "1 chunk row" in str(exc.value)  # counted, not guessed from the table size


class TestWithoutADatabase:
    """What the Postgres tests above assume, checked where no database is needed (so it runs everywhere)."""

    def test_a_plpgsql_raise_arrives_as_psycopg_raise_exception(self) -> None:
        # The refusal is `RAISE EXCEPTION` in a DO block, which is SQLSTATE P0001.
        assert errors.RaiseException.sqlstate == "P0001"
        assert issubclass(errors.RaiseException, psycopg.Error)

    def test_the_migration_ships_and_only_0010_touches_the_embedding_column_after_it(self) -> None:
        # The upgrade tests above apply 0005 and then every later migration, so they rely on knowing which
        # of those touch the embedding column. 0010 does (it moves the column on to EMBEDDING_DIM, and
        # tests/db/test_migration_0010.py pins what it says); no other one may.
        versions = sorted(path.stem for path in DEFAULT_MIGRATIONS_DIR.glob("*.sql"))
        assert VERSION in versions
        touching = [
            later for later in LATER_VERSIONS
            if "embedding" in (DEFAULT_MIGRATIONS_DIR / f"{later}.sql").read_text(encoding="utf-8").lower()
        ]
        assert touching == [NEXT_DIM_VERSION]

    def test_the_file_states_the_refusal_the_recovery_and_the_dimension_it_moved_to(self) -> None:
        text = (DEFAULT_MIGRATIONS_DIR / f"{VERSION}.sql").read_text(encoding="utf-8")
        assert "refuses to run" in text.lower() and "re-embed" in text
        assert f"vector({DIM_0005})" in text  # 0005's own dimension, which is no longer the one in force
        assert "DROP INDEX chunks_embedding_hnsw" in text and "vector_cosine_ops" in text

    def test_the_partial_migration_directory_excludes_0005(self, tmp_path: Path) -> None:
        # The upgrade tests above only mean something if the helper really stops before 0005.
        directory = migrations_up_to(tmp_path)
        names = sorted(path.stem for path in directory.glob("*.sql"))
        assert names and VERSION not in names
        assert names == sorted(
            path.stem for path in DEFAULT_MIGRATIONS_DIR.glob("*.sql") if path.stem < VERSION
        )
        assert f"vector({PREVIOUS_DIM})" in (directory / "0001_init.sql").read_text(encoding="utf-8")
