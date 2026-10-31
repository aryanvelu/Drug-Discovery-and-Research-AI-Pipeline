"""Migration 0003: nothing enters the dossier without evidence of its own tier.

Everything checked here lives in the database (docs/CONTRACT.md section 12.7), so these tests use a
real Postgres in a throw-away database. They go straight to SQL rather than through `curate`, because
the point is that the database refuses the row even if application code were wrong or bypassed.
"""
from __future__ import annotations

import os
from typing import Any

import psycopg
import pytest
from psycopg import errors

from tests.dossier.helpers import (
    APOE,
    SNCA,
    count,
    dossier_document,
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
EVIDENCE_MSG = "citation_ids must exist"
CHUNK_MSG = "finding chunk must be a write-back chunk of the same evidence tier"


@pytest.fixture
def paper(migrated_conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """A run, a published paper, one literature chunk and a quote citation whose claim is STATEMENT."""
    conn = migrated_conn
    run_id = new_run(conn)
    document_id = new_document(conn)
    chunk_id = new_chunk(conn, document_id)
    citation_id = new_citation(conn, run_id, document_id, chunk_id=chunk_id, claim=STATEMENT)
    return {
        "conn": conn, "run_id": run_id, "document_id": document_id,
        "chunk_id": chunk_id, "citation_id": citation_id,
    }


# ------------------------------------------------------------------- literature findings and chunks

def test_literature_finding_with_a_chunk_is_refused(paper: dict[str, Any]) -> None:
    """`dossier_findings_tier_evidence` forbids a chunk; the row is also caught by the evidence trigger,
    because a literature finding could only point at a literature chunk of an agent document, which
    the `chunks_agent_tier` trigger makes impossible."""
    with must_fail(paper["conn"], error=errors.RaiseException, message=CHUNK_MSG):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], kind="other", evidence_tier="literature",
            statement=STATEMENT, citation_ids=[paper["citation_id"]], chunk_id=paper["chunk_id"],
        )


def test_literature_finding_without_citations_is_refused(paper: dict[str, Any]) -> None:
    with must_fail(paper["conn"], error=errors.CheckViolation):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], kind="other", evidence_tier="literature",
            statement=STATEMENT, citation_ids=[],
        )


def test_literature_claim_without_citations_is_refused(paper: dict[str, Any]) -> None:
    with must_fail(paper["conn"], error=errors.CheckViolation):
        raw_finding(paper["conn"], run_id=paper["run_id"], statement=STATEMENT, citation_ids=[])


def test_literature_finding_with_a_citation_of_another_run_is_refused(paper: dict[str, Any]) -> None:
    conn = paper["conn"]
    other_run = new_run(conn)
    with must_fail(conn, error=errors.RaiseException, message=EVIDENCE_MSG):
        raw_finding(
            conn, run_id=other_run, statement=STATEMENT, citation_ids=[paper["citation_id"]],
        )


def test_literature_finding_whose_statement_differs_from_the_citation_claim_is_refused(
    paper: dict[str, Any],
) -> None:
    with must_fail(paper["conn"], error=errors.RaiseException, message=EVIDENCE_MSG):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], statement="A different statement entirely.",
            citation_ids=[paper["citation_id"]],
        )


def test_literature_finding_matching_its_citation_is_accepted(paper: dict[str, Any]) -> None:
    finding_id = raw_finding(
        paper["conn"], run_id=paper["run_id"], statement=STATEMENT, citation_ids=[paper["citation_id"]],
    )
    assert finding_id > 0
    assert count(paper["conn"], "dossier_findings") == 1


# --------------------------------------------------------------------------- non-literature findings

def test_non_literature_finding_without_a_chunk_is_refused(paper: dict[str, Any]) -> None:
    with must_fail(paper["conn"], error=errors.CheckViolation):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], kind="structure",
            evidence_tier="computational_prediction", statement="A predicted distance.", chunk_id=None,
        )


def test_prediction_pointing_at_a_papers_literature_chunk_is_refused(paper: dict[str, Any]) -> None:
    with must_fail(paper["conn"], error=errors.RaiseException, message=CHUNK_MSG):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], kind="structure",
            evidence_tier="computational_prediction", statement="A predicted distance.",
            chunk_id=paper["chunk_id"],
        )


def test_prediction_pointing_at_a_chunk_of_another_tier_is_refused(paper: dict[str, Any]) -> None:
    conn = paper["conn"]
    chunk_id = write_back_chunk(conn, evidence_tier="database", text="A curated fact.")
    with must_fail(conn, error=errors.RaiseException, message=CHUNK_MSG):
        raw_finding(
            conn, run_id=paper["run_id"], kind="other", evidence_tier="computational_prediction",
            statement="A predicted statement.", chunk_id=chunk_id,
        )


def test_prediction_with_its_own_write_back_chunk_is_accepted(paper: dict[str, Any]) -> None:
    conn = paper["conn"]
    chunk_id = write_back_chunk(conn, evidence_tier="computational_prediction", text="A predicted distance.")
    finding_id = raw_finding(
        conn, run_id=paper["run_id"], kind="structure", evidence_tier="computational_prediction",
        statement="A predicted distance.", chunk_id=chunk_id, payload={"plddt": 88.2},
    )
    assert finding_id > 0


def test_non_literature_finding_may_cite_another_runs_citation(paper: dict[str, Any]) -> None:
    """The run/claim rule is deliberately literature-only: a prediction's evidence is its own chunk."""
    conn = paper["conn"]
    other_run = new_run(conn)
    chunk_id = write_back_chunk(conn, evidence_tier="database", text="A curated fact.")
    finding_id = raw_finding(
        conn, run_id=other_run, kind="other", evidence_tier="database", statement="A curated fact.",
        chunk_id=chunk_id, citation_ids=[paper["citation_id"]],
    )
    assert finding_id > 0


# -------------------------------------------------------------------------------- citation existence

@pytest.mark.parametrize("tier", ["literature", "database"])
def test_citation_id_that_does_not_exist_is_refused(paper: dict[str, Any], tier: str) -> None:
    conn = paper["conn"]
    chunk_id = None if tier == "literature" else write_back_chunk(conn, evidence_tier="database", text=STATEMENT)
    with must_fail(conn, error=errors.RaiseException, message=EVIDENCE_MSG):
        raw_finding(
            conn, run_id=paper["run_id"], kind="other", evidence_tier=tier, statement=STATEMENT,
            citation_ids=[999_999], chunk_id=chunk_id,
        )


def test_one_bad_citation_id_among_good_ones_is_refused(paper: dict[str, Any]) -> None:
    with must_fail(paper["conn"], error=errors.RaiseException, message=EVIDENCE_MSG):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], statement=STATEMENT,
            citation_ids=[paper["citation_id"], 999_999],
        )


# --------------------------------------------------------------------------- dossier documents

def test_literature_chunk_on_a_dossier_document_is_refused(migrated_conn: psycopg.Connection[Any]) -> None:
    document_id = dossier_document(migrated_conn)
    with must_fail(migrated_conn, error=errors.RaiseException, message="cannot hold literature chunks"):
        new_chunk(migrated_conn, document_id, section="other", text="x", evidence_tier="literature")


def test_promoting_a_dossier_chunk_to_literature_is_refused(migrated_conn: psycopg.Connection[Any]) -> None:
    chunk_id = write_back_chunk(migrated_conn, evidence_tier="database", text="A curated fact.")
    with must_fail(migrated_conn, error=errors.RaiseException, message="cannot hold literature chunks"):
        migrated_conn.execute("UPDATE chunks SET evidence_tier = 'literature' WHERE id = %s", (chunk_id,))


def test_moving_a_literature_chunk_onto_a_dossier_document_is_refused(
    migrated_conn: psycopg.Connection[Any],
) -> None:
    conn = migrated_conn
    paper_document = new_document(conn)
    chunk_id = new_chunk(conn, paper_document)
    agent_document = dossier_document(conn)
    with must_fail(conn, error=errors.RaiseException, message="cannot hold literature chunks"):
        conn.execute("UPDATE chunks SET document_id = %s WHERE id = %s", (agent_document, chunk_id))


@pytest.mark.parametrize("tier", ["database", "computational_prediction"])
def test_non_literature_chunk_on_a_dossier_document_is_accepted(
    migrated_conn: psycopg.Connection[Any], tier: str
) -> None:
    assert write_back_chunk(migrated_conn, evidence_tier=tier, text="A statement.") > 0


def test_second_dossier_document_with_the_same_title_is_refused(migrated_conn: psycopg.Connection[Any]) -> None:
    dossier_document(migrated_conn)
    with must_fail(migrated_conn, error=errors.UniqueViolation):
        dossier_document(migrated_conn)


def test_dossier_documents_for_different_genes_are_fine(migrated_conn: psycopg.Connection[Any]) -> None:
    assert dossier_document(migrated_conn, "APOE", APOE) > 0
    assert dossier_document(migrated_conn, "SNCA", SNCA) > 0


def test_a_paper_may_share_a_title_with_a_dossier_document(migrated_conn: psycopg.Connection[Any]) -> None:
    """The unique index is partial (`WHERE source = 'agent'`), so real papers are not restricted."""
    title = f"Gene dossier: APOE ({APOE})"
    dossier_document(migrated_conn)
    assert new_document(migrated_conn, title=title) > 0
    assert new_document(migrated_conn, title=title) > 0


# ----------------------------------------------------------------------------- citations are frozen

def test_updating_a_citation_that_backs_a_finding_is_refused(paper: dict[str, Any]) -> None:
    conn = paper["conn"]
    raw_finding(conn, run_id=paper["run_id"], statement=STATEMENT, citation_ids=[paper["citation_id"]])
    with must_fail(conn, error=errors.RaiseException, message="backs a dossier finding"):
        conn.execute("UPDATE citations SET quote = 'something else' WHERE id = %s", (paper["citation_id"],))
    row = conn.execute("SELECT quote FROM citations WHERE id = %s", (paper["citation_id"],)).fetchone()
    assert row["quote"] == "expressed in astrocytes"


def test_deleting_a_citation_that_backs_a_finding_is_refused(paper: dict[str, Any]) -> None:
    conn = paper["conn"]
    raw_finding(conn, run_id=paper["run_id"], statement=STATEMENT, citation_ids=[paper["citation_id"]])
    with must_fail(conn, error=errors.RaiseException, message="backs a dossier finding"):
        conn.execute("DELETE FROM citations WHERE id = %s", (paper["citation_id"],))
    assert count(conn, "citations") == 1


def test_an_uncited_citation_can_still_be_changed_and_deleted(paper: dict[str, Any]) -> None:
    conn = paper["conn"]
    spare = new_citation(conn, paper["run_id"], paper["document_id"], chunk_id=paper["chunk_id"], ref_number=2)
    conn.execute("UPDATE citations SET ref_number = 3 WHERE id = %s", (spare,))
    conn.execute("DELETE FROM citations WHERE id = %s", (spare,))
    assert count(conn, "citations", "id = %s", (spare,)) == 0


# -------------------------------------------------------------------------------- statement content

@pytest.mark.parametrize("statement", ["", "   "])
def test_blank_statement_is_refused(paper: dict[str, Any], statement: str) -> None:
    """`btrim` with no second argument only strips spaces, so tabs and non-breaking spaces are the
    curator's job (`_content_problem` uses Python `str.strip`), not the database's."""
    # Cite a row whose own claim is the blank statement, so the evidence trigger passes and the CHECK is what
    # refuses the insert. Citing the fixture's citation would trip the claim-equality trigger first instead.
    citation_id = new_citation(
        paper["conn"], run_id=paper["run_id"], document_id=paper["document_id"],
        chunk_id=paper["chunk_id"], claim=statement,
    )
    with must_fail(paper["conn"], error=errors.CheckViolation):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], statement=statement,
            citation_ids=[citation_id],
        )


def test_unknown_gene_is_refused_by_the_foreign_key(paper: dict[str, Any]) -> None:
    with must_fail(paper["conn"], error=errors.ForeignKeyViolation):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], hgnc_id="HGNC:999999", statement=STATEMENT,
            citation_ids=[paper["citation_id"]],
        )


def test_unknown_run_is_refused_by_the_foreign_key(paper: dict[str, Any]) -> None:
    """A non-literature finding, so the evidence trigger passes and the foreign key is what refuses it;
    a literature finding with a run of its own is already caught by the run/claim rule above."""
    conn = paper["conn"]
    chunk_id = write_back_chunk(conn, evidence_tier="database", text="A curated fact.")
    with must_fail(conn, error=errors.ForeignKeyViolation):
        raw_finding(
            conn, run_id="00000000-0000-0000-0000-000000000000", kind="other", evidence_tier="database",
            statement="A curated fact.", chunk_id=chunk_id,
        )


@pytest.mark.parametrize("kind", ["hypothesis", "Structure", ""])
def test_unknown_finding_kind_is_refused(paper: dict[str, Any], kind: str) -> None:
    with must_fail(paper["conn"], error=errors.CheckViolation):
        raw_finding(
            paper["conn"], run_id=paper["run_id"], kind=kind, statement=STATEMENT,
            citation_ids=[paper["citation_id"]],
        )
