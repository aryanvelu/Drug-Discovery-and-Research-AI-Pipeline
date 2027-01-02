"""Migration 0010 (embedding dimension 1024 -> 1536) where no database is needed.

0010 mirrors 0005. pgvector fixes the dimension in the column type, so moving to OpenAI
text-embedding-3-small means altering `chunks.embedding` and rebuilding its HNSW index. The part that
matters for correctness is the refusal: a stored 1024-dim vector cannot be re-projected to 1536, so a
migration that padded or dropped them would leave an index full of vectors that no longer mean anything
while every row still looked embedded. 0010 therefore refuses while any chunk holds an embedding, and the
hint names the command that clears, migrates and embeds again.

These are text checks on the shipped file, so they run everywhere. What 0010 does to a live database is
exercised by the Postgres tests in tests/db/test_migration_0005.py, which migrate from 0004 up through
every shipped migration and assert the column lands on EMBEDDING_DIM.
"""
from __future__ import annotations

from bioagents.config import EMBEDDING_DIM
from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR
from bioagents.retrieval.local_embedder import LOCAL_EMBEDDING_DIM

VERSION = "0010_embedding_dim_1536"
SQL_FILE = DEFAULT_MIGRATIONS_DIR / f"{VERSION}.sql"
# What the column held before 0010: the local bge model's size, set by 0005.
PREVIOUS_DIM = LOCAL_EMBEDDING_DIM
# Anything shipped after 0010. None of these may touch chunks.embedding again: the next dimension change
# is another migration of its own, with its own refusal.
LATER_VERSIONS = sorted(path.stem for path in DEFAULT_MIGRATIONS_DIR.glob("*.sql") if path.stem > VERSION)


def sql_text() -> str:
    return SQL_FILE.read_text(encoding="utf-8")


def test_the_migration_ships() -> None:
    assert SQL_FILE.is_file() and SQL_FILE.stat().st_size > 0
    assert VERSION in sorted(path.stem for path in DEFAULT_MIGRATIONS_DIR.glob("*.sql"))


def test_it_moves_the_column_to_the_configured_dimension() -> None:
    assert f"ALTER TABLE chunks ALTER COLUMN embedding TYPE vector({EMBEDDING_DIM});" in sql_text()


def test_the_hnsw_cosine_index_is_dropped_and_rebuilt_under_the_same_name() -> None:
    # The index is built for a dimension, so it is dropped and recreated rather than altered.
    text = sql_text()
    assert "DROP INDEX chunks_embedding_hnsw;" in text
    assert "CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);" in text


def test_the_file_states_the_refusal_and_the_recovery() -> None:
    """The reason has to survive in the file a future reader opens, not only in a commit message."""
    text = sql_text()
    assert "refuses to run" in text.lower()
    assert "chunks WHERE embedding IS NOT NULL" in text  # the guard counts rows rather than trusting a flag
    assert "re-embed" in text
    assert "re-project" in text or "reproject" in text   # why conversion is not an option
    assert f"{PREVIOUS_DIM}-dim" in text                 # which vectors it refuses to convert
    assert "reembed --yes" in text                       # the command that does the recovery


def test_nothing_after_0010_touches_the_embedding_column() -> None:
    for later in LATER_VERSIONS:
        text = (DEFAULT_MIGRATIONS_DIR / f"{later}.sql").read_text(encoding="utf-8")
        assert "embedding" not in text.lower(), later
