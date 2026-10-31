"""`resolve_gene` and `findings_for_gene` against a real Postgres (docs/CONTRACT.md section 12.5).

Exact matching across four identifier columns plus an array of aliases, and the ambiguity rule, are
SQL behaviour, so they are tested here. Each test gets its own throw-away database (12.7).
"""
from __future__ import annotations

import os
from typing import Any

import psycopg
import pytest

from bioagents.dossier.store import findings_for_gene, insert_edges, insert_finding, resolve_gene
from bioagents.agents.claims import Edge, Entity, Finding
from tests.dossier.helpers import (
    APOE,
    MAPT,
    PROVENANCE,
    SNCA,
    count,
    must_fail,
    new_chunk,
    new_citation,
    new_document,
    new_run,
    raw_finding,
    write_back_chunk,
)

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

STATEMENT = "APOE is expressed in astrocytes."


# ------------------------------------------------------------------------------------ resolve_gene

@pytest.mark.parametrize(
    "term",
    [APOE, "APOE", "ENSG00000130203", "ApoE", "apolipoprotein E", "APOE4", "ApoE4"],
)
def test_apoe_resolves_from_id_symbol_ensembl_and_alias(
    migrated_conn: psycopg.Connection[Any], term: str
) -> None:
    gene = resolve_gene(migrated_conn, term)
    assert gene is not None
    assert gene["hgnc_id"] == APOE
    assert gene["symbol"] == "APOE"
    assert gene["uniprot_id"] == "P02649"


@pytest.mark.parametrize("term", ["apoe", "Apoe", "HGNC:613 ", " APOE", "APO", "NOTAGENE", "HGNC:0"])
def test_matching_is_exact_and_case_sensitive(migrated_conn: psycopg.Connection[Any], term: str) -> None:
    assert resolve_gene(migrated_conn, term) is None


def test_an_alias_shared_by_two_genes_resolves_to_none(migrated_conn: psycopg.Connection[Any]) -> None:
    """Two genes claiming "tau protein": attaching evidence to either would be a guess."""
    migrated_conn.execute(
        "INSERT INTO genes (hgnc_id, symbol, ensembl_id, name, aliases) "
        "VALUES ('HGNC:99991', 'FAKE1', 'ENSG09999991', 'fake gene 1', ARRAY['tau protein'])"
    )
    assert resolve_gene(migrated_conn, "tau protein") is None
    assert resolve_gene(migrated_conn, MAPT)["symbol"] == "MAPT"  # the stable ID still works


def test_a_symbol_beats_another_genes_alias(migrated_conn: psycopg.Connection[Any]) -> None:
    migrated_conn.execute(
        "INSERT INTO genes (hgnc_id, symbol, ensembl_id, name, aliases) "
        "VALUES ('HGNC:99992', 'FAKE2', 'ENSG09999992', 'fake gene 2', ARRAY['APOE'])"
    )
    gene = resolve_gene(migrated_conn, "APOE")
    assert gene is not None
    assert gene["hgnc_id"] == APOE


# ------------------------------------------------------------------------------- findings_for_gene

@pytest.fixture
def seeded(migrated_conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """Three APOE findings of different kinds and tiers, plus one SNCA finding."""
    conn = migrated_conn
    run_id = new_run(conn)
    document_id = new_document(conn)
    chunk_id = new_chunk(conn, document_id)
    citation_id = new_citation(conn, run_id, document_id, chunk_id=chunk_id, claim=STATEMENT)

    first = raw_finding(conn, run_id=run_id, statement=STATEMENT, citation_ids=[citation_id])
    apoe_doc_chunk = write_back_chunk(conn, evidence_tier="database", text="APOE expression is high in cortex.")
    second = raw_finding(
        conn, run_id=run_id, kind="expression_result", evidence_tier="database",
        statement="APOE expression is high in cortex.", chunk_id=apoe_doc_chunk,
    )
    third_chunk = write_back_chunk(
        conn, evidence_tier="computational_prediction", text="A predicted distance of 12 angstrom.",
        document_id=conn.execute(
            "SELECT document_id FROM chunks WHERE id = %s", (apoe_doc_chunk,)
        ).fetchone()["document_id"],
        chunk_index=1,
    )
    third = raw_finding(
        conn, run_id=run_id, kind="structure", evidence_tier="computational_prediction",
        statement="A predicted distance of 12 angstrom.", chunk_id=third_chunk, payload={"plddt": 91.0},
    )
    snca_chunk = write_back_chunk(
        conn, evidence_tier="database", hgnc_id=SNCA, symbol="SNCA", text="SNCA is a Parkinson gene.",
    )
    other = raw_finding(
        conn, run_id=run_id, hgnc_id=SNCA, kind="other", evidence_tier="database",
        statement="SNCA is a Parkinson gene.", chunk_id=snca_chunk,
    )
    return {"conn": conn, "run_id": run_id, "apoe": [first, second, third], "snca": other}


def test_findings_are_newest_first_and_scoped_to_the_gene(seeded: dict[str, Any]) -> None:
    rows = findings_for_gene(seeded["conn"], APOE)
    assert [row["id"] for row in rows] == list(reversed(seeded["apoe"]))
    assert {row["hgnc_id"] for row in rows} == {APOE}


def test_rows_are_json_safe(seeded: dict[str, Any]) -> None:
    import json

    rows = findings_for_gene(seeded["conn"], APOE)
    assert json.dumps(rows)  # run_id and created_at came back as strings
    assert rows[0]["run_id"] == seeded["run_id"]
    assert rows[0]["provenance"]["source"] == PROVENANCE.source


def test_kind_filter(seeded: dict[str, Any]) -> None:
    rows = findings_for_gene(seeded["conn"], APOE, kinds=["structure"])
    assert [row["kind"] for row in rows] == ["structure"]
    assert rows[0]["payload"] == {"plddt": 91.0}


def test_tier_filter(seeded: dict[str, Any]) -> None:
    rows = findings_for_gene(seeded["conn"], APOE, tiers=["literature"])
    assert [row["evidence_tier"] for row in rows] == ["literature"]


def test_kind_and_tier_filters_combine(seeded: dict[str, Any]) -> None:
    assert findings_for_gene(seeded["conn"], APOE, kinds=["structure"], tiers=["literature"]) == []
    rows = findings_for_gene(
        seeded["conn"], APOE, kinds=["structure", "expression_result"], tiers=["database"]
    )
    assert [row["kind"] for row in rows] == ["expression_result"]


def test_limit_takes_the_newest(seeded: dict[str, Any]) -> None:
    rows = findings_for_gene(seeded["conn"], APOE, limit=1)
    assert [row["id"] for row in rows] == [seeded["apoe"][-1]]


def test_unknown_gene_gives_an_empty_list_not_an_error(seeded: dict[str, Any]) -> None:
    assert findings_for_gene(seeded["conn"], "HGNC:999999") == []


def test_a_symbol_is_not_accepted_as_a_gene_id(seeded: dict[str, Any]) -> None:
    assert findings_for_gene(seeded["conn"], "APOE") == []


# --------------------------------------------------------------- insert_finding / insert_edges

def test_insert_finding_and_edges_do_not_commit(migrated_conn: psycopg.Connection[Any]) -> None:
    """Both take part in the caller's transaction, so `curate` can roll the whole write back."""
    conn = migrated_conn
    conn.commit()
    run_id = new_run(conn)
    chunk_id = write_back_chunk(conn, evidence_tier="database", text="A curated fact about APOE.")
    conn.commit()

    finding = Finding(
        hgnc_id=APOE, kind="other", evidence_tier="database", statement="A curated fact about APOE.",
        source_agent="test-agent", run_id=run_id, provenance=PROVENANCE,
    )
    finding_id = insert_finding(conn, finding, chunk_id)
    insert_edges(conn, finding_id, [
        Edge(subject=Entity(type="gene", id=APOE), predicate="measured_in", object=Entity(type="dataset", id="GTEx")),
    ])
    assert count(conn, "dossier_findings") == 1
    conn.rollback()
    assert count(conn, "dossier_findings") == 0
    assert count(conn, "graph_edges") == 0


def test_insert_edges_with_an_empty_list_is_a_noop(migrated_conn: psycopg.Connection[Any]) -> None:
    insert_edges(migrated_conn, 999_999, [])  # no finding needed: nothing is inserted
    assert count(migrated_conn, "graph_edges") == 0


def test_insert_finding_rejects_a_non_uuid_run_id(migrated_conn: psycopg.Connection[Any]) -> None:
    conn = migrated_conn
    chunk_id = write_back_chunk(conn, evidence_tier="database", text="A curated fact about APOE.")
    finding = Finding(
        hgnc_id=APOE, kind="other", evidence_tier="database", statement="A curated fact about APOE.",
        source_agent="test-agent", run_id="not-a-uuid", provenance=PROVENANCE,
    )
    with must_fail(conn):
        insert_finding(conn, finding, chunk_id)
