"""Text checks on migrations/0001_init.sql against the contract (no database)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from bioagents.config import EMBEDDING_DIM, MIN_PUB_YEAR
from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR

CONTRACT = Path(__file__).resolve().parents[2] / "docs" / "CONTRACT.md"
SQL_FILE = DEFAULT_MIGRATIONS_DIR / "0001_init.sql"

TABLES = ["documents", "chunks", "runs", "run_steps", "citations"]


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


def test_embedding_column_dimension_matches_config(sql_text: str) -> None:
    assert f"embedding vector({EMBEDDING_DIM})" in sql_text
    assert "vector(1536)" in sql_text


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
