"""Text checks on migrations/0001_init.sql against the contract (no database)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from bioagents.config import EMBEDDING_DIM, MIN_PUB_YEAR
from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR

CONTRACT = Path(__file__).resolve().parents[2] / "docs" / "CONTRACT.md"
SQL_FILE = DEFAULT_MIGRATIONS_DIR / "0001_init.sql"
DIM_MIGRATION = DEFAULT_MIGRATIONS_DIR / "0005_embedding_dim.sql"
# The migration that sets the dimension in force. 0005 moved the column to the local model's 1024; 0010
# moved it on to EMBEDDING_DIM for the default (OpenAI) embedder. Both are kept: an applied migration is
# history, so each new dimension is a new file.
CURRENT_DIM_MIGRATION = DEFAULT_MIGRATIONS_DIR / "0010_embedding_dim_1536.sql"

TABLES = ["documents", "chunks", "runs", "run_steps", "citations"]

# 0001 is history, not current state: it was written when embeddings came from OpenAI at 1536 dims, and an
# applied migration must never be edited (every existing database has already run it with this text). The
# dimension in force lives in the newest dimension migration, 0010 -- which happens to be 1536 again, so
# this literal must not be read as "the current dimension".
INIT_SQL_HISTORICAL_DIM = 1536


def normalize(sql_text: str) -> str:
    """Drop comments, lowercase, and collapse whitespace so formatting differences do not matter."""
    text = re.sub(r"--[^\n]*", "", sql_text).lower()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s*([(),;=<>])\s*", r"\1", text).strip()


@pytest.fixture(scope="module")
def sql_text() -> str:
    return normalize(SQL_FILE.read_text(encoding="utf-8"))


def test_file_exists_and_not_empty() -> None:
    assert SQL_FILE.is_file()
    assert SQL_FILE.stat().st_size > 0


def test_creates_vector_extension_first(sql_text: str) -> None:
    assert sql_text.startswith("create extension if not exists vector;")


@pytest.mark.parametrize("table", TABLES)
def test_creates_each_table(sql_text: str, table: str) -> None:
    assert f"create table {table}(" in sql_text


def test_does_not_create_bookkeeping_table(sql_text: str) -> None:
    """schema_migrations belongs to the runner, not to 0001_init.sql."""
    assert "schema_migrations" not in sql_text


def test_exactly_five_domain_tables(sql_text: str) -> None:
    assert re.findall(r"create table (\w+)\(", sql_text) == TABLES


def test_init_still_holds_the_dimension_it_was_applied_with(sql_text: str) -> None:
    """0001 keeps its original vector(1536): an applied migration is history and is never rewritten."""
    assert f"embedding vector({INIT_SQL_HISTORICAL_DIM})" in sql_text


def test_the_dimension_in_force_comes_from_migration_0010_and_matches_config() -> None:
    """The current dimension is config's EMBEDDING_DIM, and 0010 is where the column was moved to it."""
    dim_sql = normalize(CURRENT_DIM_MIGRATION.read_text(encoding="utf-8"))
    assert f"alter table chunks alter column embedding type vector({EMBEDDING_DIM});" in dim_sql


def test_0005_rebuilds_the_hnsw_cosine_index() -> None:
    """The index is built for a dimension, so it is dropped and recreated rather than altered."""
    dim_sql = normalize(DIM_MIGRATION.read_text(encoding="utf-8"))
    assert "drop index chunks_embedding_hnsw;" in dim_sql
    assert "create index chunks_embedding_hnsw on chunks using hnsw(embedding vector_cosine_ops);" in dim_sql


def test_0005_explains_the_refusal_and_the_recovery_in_the_file() -> None:
    """The reason has to survive in the file a future reader opens, not only in the contract."""
    text = DIM_MIGRATION.read_text(encoding="utf-8")
    assert "refuses to run" in text.lower()
    assert "re-embed" in text
    assert "chunks WHERE embedding IS NOT NULL" in text  # the guard counts rows rather than trusting a flag


def test_a_dimension_change_is_a_new_migration_never_an_edit_to_0001(sql_text: str) -> None:
    """If config has moved away from 1536, 0001 must be untouched and a later migration must do the work."""
    if EMBEDDING_DIM == INIT_SQL_HISTORICAL_DIM:
        pytest.skip("the dimension is still the one 0001 created")
    assert f"vector({EMBEDDING_DIM})" not in sql_text
    later = sorted(p for p in DEFAULT_MIGRATIONS_DIR.glob("*.sql") if p.name > SQL_FILE.name)
    assert any(f"vector({EMBEDDING_DIM})" in normalize(p.read_text(encoding="utf-8")) for p in later)


def test_publication_year_floor_matches_config(sql_text: str) -> None:
    assert f"pub_year int not null check(pub_year>={MIN_PUB_YEAR})" in sql_text
    assert "pub_year>=2020" in sql_text


def test_citation_quote_is_limited_to_40_words(sql_text: str) -> None:
    assert "quote_word_count between 1 and 40" in sql_text


def test_citation_kinds_and_metadata_rule(sql_text: str) -> None:
    assert "kind in('quote','metadata')" in sql_text
    assert "kind='metadata' and quote is null" in sql_text
    assert "kind='quote' and chunk_id is not null and quote is not null" in sql_text


def test_evidence_tiers(sql_text: str) -> None:
    assert "evidence_tier in('literature','database','computational_prediction')" in sql_text


def test_document_rules(sql_text: str) -> None:
    assert "source in('pubmed','pmc')" in sql_text
    assert "check(pmid is not null or pmcid is not null)" in sql_text
    assert "pmid text unique" in sql_text
    assert "pmcid text unique" in sql_text


def test_run_status_and_step_kind_values(sql_text: str) -> None:
    assert "status in('running','ok','error','max_steps','refused')" in sql_text
    assert "kind in('llm','tool','guard')" in sql_text


def test_hnsw_cosine_index_on_embedding(sql_text: str) -> None:
    assert "create index chunks_embedding_hnsw on chunks using hnsw(embedding vector_cosine_ops);" in sql_text


def test_other_indexes(sql_text: str) -> None:
    assert "create index chunks_gene_ids_gin on chunks using gin(gene_ids);" in sql_text
    assert "create index chunks_text_fts on chunks using gin(to_tsvector('english',text));" in sql_text


def test_cascade_rules(sql_text: str) -> None:
    # normalize() removes spaces after ")", hence "(id)on delete cascade"
    assert "document_id bigint not null references documents(id)on delete cascade" in sql_text
    assert "run_id uuid not null references runs(id)on delete cascade" in sql_text
    # citations keep their document and chunk (no cascade from documents/chunks)
    assert "document_id bigint not null references documents(id)," in sql_text
    assert "chunk_id bigint references chunks(id)," in sql_text


def test_unique_constraints(sql_text: str) -> None:
    assert "unique(document_id,chunk_index)" in sql_text
    assert "unique(run_id,step_index)" in sql_text


def test_no_destructive_statements(sql_text: str) -> None:
    for word in ("drop ", "truncate ", "delete from"):
        assert word not in sql_text


def test_file_matches_the_contract_schema_block(sql_text: str) -> None:
    """The contract says 0001_init.sql is 'exactly this schema'."""
    doc = CONTRACT.read_text(encoding="utf-8")
    section = doc.split("## 8. Piece 0.2", 1)[1]
    match = re.search(r"```sql\n(.*?)```", section, flags=re.DOTALL)
    assert match, "no sql block found in contract section 8"
    assert normalize(match.group(1)) == sql_text
