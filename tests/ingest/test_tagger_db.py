"""Gene terms and re-tagging against REAL Postgres (contract 12.2 and 12.7). Skipped unless RUN_DB_TESTS=1.

Each test owns a throw-away database (`temp_db_dsn`), so the committed re-tagging here can never touch rows
another test or the real knowledge base depends on.
"""
from __future__ import annotations

from typing import Any

import psycopg
import pytest

from bioagents.ingest.tagger import load_gene_terms, retag_chunks

pytestmark = pytest.mark.db

DOSSIER_TITLE = "Gene dossier: APOE (HGNC:613)"


def add_paper(conn: psycopg.Connection[Any], pmid: str, title: str) -> int:
    row = conn.execute(
        "INSERT INTO documents (source, pmid, title, pub_year) VALUES ('pubmed', %s, %s, 2023) RETURNING id",
        (pmid, title),
    ).fetchone()
    return int(row["id"])


def add_dossier_document(conn: psycopg.Connection[Any]) -> int:
    row = conn.execute(
        "INSERT INTO documents (source, title, pub_year) VALUES ('agent', %s, 2026) RETURNING id",
        (DOSSIER_TITLE,),
    ).fetchone()
    return int(row["id"])


def add_chunk(
    conn: psycopg.Connection[Any],
    document_id: int,
    index: int,
    text: str,
    genes: list[str],
    tier: str = "literature",
) -> int:
    row = conn.execute(
        "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids) "
        "VALUES (%s, %s, 'abstract', %s, %s, %s) RETURNING id",
        (document_id, index, text, tier, genes),
    ).fetchone()
    return int(row["id"])


def gene_ids(conn: psycopg.Connection[Any], chunk_id: int) -> list[str]:
    row = conn.execute("SELECT gene_ids FROM chunks WHERE id = %s", (chunk_id,)).fetchone()
    return list(row["gene_ids"])


# ------------------------------------------------------------------ load_gene_terms


def test_the_seeded_genes_are_read_with_their_aliases(ingest_conn) -> None:
    terms = load_gene_terms(ingest_conn)
    by_id = {t.hgnc_id: t.terms for t in terms}
    assert {t.terms[0] for t in terms} == {"APOE", "TREM2", "MAPT", "APP", "SNCA", "LRRK2", "GBA1"}
    assert by_id["HGNC:613"][0] == "APOE"
    assert "APOE4" in by_id["HGNC:613"], "migration 0003 adds the APOE4 spelling"
    assert [t.hgnc_id for t in terms] == sorted(t.hgnc_id for t in terms)


# ------------------------------------------------------------------ retag_chunks


def test_retagging_fixes_paper_chunks_from_the_current_gene_table(ingest_conn) -> None:
    paper = add_paper(ingest_conn, "50000001", "A study with no gene in the title")
    tagged = add_chunk(ingest_conn, paper, 0, "The APOE4 allele was enriched in carriers.", [])
    untagged = add_chunk(ingest_conn, paper, 1, "Microglia were counted in every section.", ["HGNC:999"])
    both = add_chunk(ingest_conn, paper, 2, "LRRK2 and APOE were both measured.", [])
    ingest_conn.commit()

    changed = retag_chunks(ingest_conn)

    assert changed == 3
    assert gene_ids(ingest_conn, tagged) == ["HGNC:613"]
    assert gene_ids(ingest_conn, untagged) == [], "a tag with no evidence in the text is removed"
    assert gene_ids(ingest_conn, both) == ["HGNC:18618", "HGNC:613"]


def test_a_gene_in_the_title_tags_every_chunk_of_that_paper(ingest_conn) -> None:
    paper = add_paper(ingest_conn, "50000002", "TREM2 variants and microglial function")
    first = add_chunk(ingest_conn, paper, 0, "No gene is named in this passage.", [])
    second = add_chunk(ingest_conn, paper, 1, "Another passage without a symbol.", [])
    ingest_conn.commit()
    retag_chunks(ingest_conn)
    assert gene_ids(ingest_conn, first) == ["HGNC:17761"]
    assert gene_ids(ingest_conn, second) == ["HGNC:17761"]


def test_dossier_chunks_of_an_agent_document_are_left_untouched(ingest_conn) -> None:
    """Contract 12.7: the curator sets the gene on a write-back chunk; re-tagging must not overwrite it."""
    dossier = add_dossier_document(ingest_conn)
    prediction = add_chunk(
        ingest_conn,
        dossier,
        0,
        "Docking of a compound against LRRK2 and MAPT suggests a pose.",  # names two other genes
        ["HGNC:613"],
        tier="computational_prediction",
    )
    paper = add_paper(ingest_conn, "50000003", "A paper title without genes")
    literature = add_chunk(ingest_conn, paper, 0, "APOE was measured in plasma.", [])
    ingest_conn.commit()

    changed = retag_chunks(ingest_conn)

    assert changed == 1, "only the paper chunk changed"
    assert gene_ids(ingest_conn, prediction) == ["HGNC:613"], "the curator's gene stands"
    assert gene_ids(ingest_conn, literature) == ["HGNC:613"]


def test_retagging_is_idempotent_and_reports_no_change_the_second_time(ingest_conn) -> None:
    paper = add_paper(ingest_conn, "50000004", "A study of APOE4 carriers")
    add_chunk(ingest_conn, paper, 0, "APOE4 and LRRK2 were measured.", [])
    ingest_conn.commit()
    assert retag_chunks(ingest_conn) == 1
    assert retag_chunks(ingest_conn) == 0


def test_retagging_commits_its_work(ingest_conn, second_conn) -> None:
    paper = add_paper(ingest_conn, "50000005", "A study of SNCA")
    chunk_id = add_chunk(ingest_conn, paper, 0, "No gene named here.", [])
    ingest_conn.commit()
    retag_chunks(ingest_conn)
    other = second_conn()
    assert gene_ids(other, chunk_id) == ["HGNC:11138"]


def test_retagging_an_empty_database_changes_nothing(ingest_conn) -> None:
    assert retag_chunks(ingest_conn) == 0


def test_a_chunk_order_is_stable_so_retagging_is_deterministic(ingest_conn) -> None:
    paper = add_paper(ingest_conn, "50000006", "Mixed genes")
    ids = [add_chunk(ingest_conn, paper, i, "APOE and MAPT and LRRK2.", []) for i in range(3)]
    ingest_conn.commit()
    retag_chunks(ingest_conn)
    for chunk_id in ids:
        assert gene_ids(ingest_conn, chunk_id) == ["HGNC:18618", "HGNC:613", "HGNC:6893"]
